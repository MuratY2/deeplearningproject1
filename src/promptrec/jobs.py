"""GPU work as Hugging Face Jobs, driven from this repo through the Hub (configs/jobs.yaml).

The user starts one job by hand, once (`command` prints the line to paste). That job, and every rerun of it
(`start`, HfApi.rerun_job: same image, flavor, timeout and secret), runs the entry script `<jobs>/run.sh`, which
reads what to do from the results repo:

    python -m promptrec.jobs snapshot                     # git archive of HEAD -> <jobs>/code/, and <jobs>/run.sh
    python -m promptrec.jobs submit --id smoke1 --steps configs/jobs/smoke.yaml   # -> <jobs>/order.json
    python -m promptrec.jobs start --job <id of the user's first job>             # a new job runs the order
    python -m promptrec.jobs status --job <new job id>     # stage, flavor, credits; the order's done marker
    python -m promptrec.jobs logs --job <new job id> --tail 50
    python -m promptrec.jobs cancel --job <new job id>

Inside the job, `run-order` downloads order.json; when `<jobs>/done/<id>.json` exists it stops at once (a rerun
by mistake costs a minute, not hours). Otherwise it unpacks the order's code, runs the setup lines and then each
step with bash from the code folder, uploading the step's log every `log_minutes` and running its `push` command
every `push_minutes`, stops at the first failing step, and always ends by uploading the done marker.

Every Hub call goes through hub_upload, hub_download and hub_exists (the tests replace them with a folder).
Nothing here prints an environment variable; values of `redact_env` are masked in all output and logs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

import yaml

from promptrec.hub import load_hub_config, repo_id, retry_upload

DEFAULT_CONFIG = "configs/jobs.yaml"
ORDER_FORMAT = 1
RUN_SCRIPT = Path(__file__).with_name("jobs_run.sh")
ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
STEP_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def load_jobs_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def token() -> str:
    """The Hub token: HF_TOKEN in a job; a placeholder elsewhere."""
    return os.environ.get("HF_TOKEN") or "hf_dummy"


def results_repo() -> str:
    return repo_id(load_hub_config(), "results")


def hub_path(cfg: dict, *parts: str) -> str:
    """Path inside the results repo: <hub.folder>/<parts...>."""
    return "/".join([cfg["hub"]["folder"], *parts])


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- the Hub (replaced in tests)

def hub_upload(local: str | Path, path_in_repo: str, message: str) -> None:
    """Uploads one file to the results repo, tried again after an HTTP or connection error (configs/hub.yaml)."""
    from huggingface_hub import HfApi
    hc = load_hub_config()
    tries, wait = hc["upload"]["tries"], hc["upload"]["wait_seconds"]
    for attempt in range(1, tries + 1):
        try:
            HfApi(token=token()).upload_file(path_or_fileobj=str(local), path_in_repo=path_in_repo,
                                             repo_id=repo_id(hc, "results"), repo_type="dataset",
                                             commit_message=message)
            return
        except Exception as e:
            if attempt == tries or not retry_upload(e):
                raise
            print(f"upload of {path_in_repo} failed ({type(e).__name__}); try {attempt + 1} of {tries} in {wait} s",
                  flush=True)
            time.sleep(wait)
            wait *= 2


def hub_download(path_in_repo: str, dest: str | Path) -> Path:
    """Downloads one file of the results repo into the folder `dest` (as dest/<path_in_repo>), always the latest
    version. FileNotFoundError when it is not there."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    try:
        return Path(hf_hub_download(results_repo(), path_in_repo, repo_type="dataset", local_dir=str(dest),
                                    force_download=True, token=token()))
    except EntryNotFoundError as e:
        raise FileNotFoundError(path_in_repo) from e


def hub_exists(path_in_repo: str) -> bool:
    from huggingface_hub import HfApi
    return HfApi(token=token()).file_exists(results_repo(), path_in_repo, repo_type="dataset")


def _upload_json(obj: dict, path_in_repo: str, message: str) -> None:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / Path(path_in_repo).name
        p.write_text(json.dumps(obj, indent=2) + "\n")
        hub_upload(p, path_in_repo, message)


# ---------------------------------------------------------------- snapshot

def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def tarball_name(cfg: dict, sha: str) -> str:
    return f"{cfg['code_prefix']}{sha[:cfg['sha_chars']]}.tar.gz"


def head_tarball(cfg: dict, repo: Path) -> str:
    return tarball_name(cfg, _git(repo, "rev-parse", "HEAD").strip())


def render_run_script(cfg: dict, repo: str) -> str:
    """jobs_run.sh with its @...@ fields filled in."""
    j = cfg["job"]
    fields = {"REPO": repo, "FOLDER": cfg["hub"]["folder"], "ORDER": cfg["hub"]["order"], "ROOT": j["root"],
              "CODE": j["runner_code"], "VENV": j["runner_venv"], "PACKAGES": " ".join(j["runner_packages"])}
    text = RUN_SCRIPT.read_text()
    for k, v in fields.items():
        text = text.replace(f"@{k}@", v)
    left = re.findall(r"@[A-Z]+@", text)
    if left:
        raise ValueError(f"jobs_run.sh: fields without a value: {left}")
    return text


def cmd_snapshot(cfg: dict, args) -> list[str]:
    repo = Path(args.repo).resolve()
    dirty = _git(repo, "status", "--porcelain", "--untracked-files=no").strip()
    if dirty and not args.allow_dirty:
        raise SystemExit("uncommitted changes to tracked files (the snapshot is HEAD, without them): commit first, "
                         "or pass --allow-dirty\n" + dirty)
    name = head_tarball(cfg, repo)
    with tempfile.TemporaryDirectory() as d:
        tar, script = Path(d) / name, Path(d) / cfg["hub"]["run_script"]
        _git(repo, "archive", "--format=tar.gz", "-o", str(tar), "HEAD")
        script.write_text(render_run_script(cfg, results_repo()))
        paths = [hub_path(cfg, cfg["hub"]["code"], name), hub_path(cfg, cfg["hub"]["run_script"])]
        hub_upload(tar, paths[0], f"jobs: code snapshot {name}")
        hub_upload(script, paths[1], "jobs: entry script")
    for p in paths:
        print("uploaded", p)
    return paths


# ---------------------------------------------------------------- submit

def load_steps(path: str | Path) -> list[dict]:
    """The steps of a steps file (configs/jobs/*.yaml), checked."""
    with open(path) as f:
        doc = yaml.safe_load(f) or {}
    steps = doc.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{path}: needs a non-empty list `steps`")
    allowed = {"name", "run", "push", "push_minutes", "timeout_minutes"}
    names = set()
    for s in steps:
        extra = set(s) - allowed
        if extra:
            raise ValueError(f"{path}: unknown keys {sorted(extra)} in step {s.get('name')!r}")
        name, run = s.get("name"), s.get("run")
        if not isinstance(name, str) or not STEP_NAME_RE.match(name) or name in names:
            raise ValueError(f"{path}: step name {name!r} must be unique and match {STEP_NAME_RE.pattern}")
        names.add(name)
        for key in ("run", "push"):
            v = s.get(key)
            if key == "run" and not (isinstance(v, str) and v.strip()):
                raise ValueError(f"{path}: step {name!r} needs a `run` command")
            if v is not None and (not isinstance(v, str) or "\n" in v.strip()):
                raise ValueError(f"{path}: step {name!r}: `{key}` must be one bash command line")
        for key in ("push_minutes", "timeout_minutes"):
            if key in s and not (isinstance(s[key], (int, float)) and s[key] > 0):
                raise ValueError(f"{path}: step {name!r}: `{key}` must be a positive number")
    return [{k: (v.strip() if isinstance(v, str) else v) for k, v in s.items()} for s in steps]


def build_order(cfg: dict, order_id: str, steps: list[dict], code_path: str) -> dict:
    if not isinstance(order_id, str) or not ID_RE.match(order_id):
        raise ValueError(f"order id {order_id!r} must match {ID_RE.pattern}")
    return {"format": ORDER_FORMAT, "id": order_id, "created_at": now(), "code": code_path,
            "setup": list(cfg["setup"]), "steps": steps}


def cmd_submit(cfg: dict, args) -> dict:
    steps = load_steps(args.steps)
    code = args.code or head_tarball(cfg, Path(args.repo).resolve())
    code_path = hub_path(cfg, cfg["hub"]["code"], code)
    order = build_order(cfg, args.id, steps, code_path)
    if hub_exists(hub_path(cfg, cfg["hub"]["done"], f"{args.id}.json")):
        raise SystemExit(f"order {args.id!r} already ran (its done marker is on the Hub): choose a new id")
    if not hub_exists(code_path):
        raise SystemExit(f"{code_path} is not on the Hub: run `python -m promptrec.jobs snapshot` first")
    path = hub_path(cfg, cfg["hub"]["order"])
    _upload_json(order, path, f"jobs: order {args.id}")
    print("uploaded", path, "| order", args.id, "| code", code_path, "|", len(steps), "steps")
    return order


# ---------------------------------------------------------------- run-order (inside the job)

class Output:
    """Writes lines to stdout and to an optional log file, with the values of `redact_env` masked."""

    def __init__(self, secrets: list[str]):
        self.secrets = sorted({s for s in secrets if s}, key=len, reverse=True)
        self.lock = threading.Lock()
        self.log = None

    def clean(self, text: str) -> str:
        for s in self.secrets:
            text = text.replace(s, "***")
        return text

    def write(self, text: str) -> None:
        text = self.clean(text)
        with self.lock:
            sys.stdout.write(text)
            sys.stdout.flush()
            if self.log is not None:
                self.log.write(text)
                self.log.flush()

    def line(self, text: str) -> None:
        self.write(text.rstrip("\n") + "\n")


def gpu_info() -> list[str]:
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    return [l.strip() for l in p.stdout.splitlines() if l.strip()] if p.returncode == 0 else []


def _stream(pipe, out: Output, prefix: str = "") -> threading.Thread:
    def pump():
        for line in iter(pipe.readline, ""):
            out.write(prefix + line)
        pipe.close()
    t = threading.Thread(target=pump, daemon=True)
    t.start()
    return t


def _kill(p: subprocess.Popen, grace: float) -> None:
    """Stops a process started with its own session, and everything it started."""
    if p.poll() is not None:
        return
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, None)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


class Runner:
    def __init__(self, cfg: dict, order: dict, work: Path, out: Output):
        self.cfg, self.order, self.work, self.out = cfg, order, work, out
        self.code = work / "code"
        self.logs = work / "logs" / order["id"]
        self.stop = None              # set to a signal name by SIGTERM / SIGINT
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}   # run-order's own PYTHONPATH (run.sh)
        env.update({cfg["order_id_env"]: order["id"], "PYTHONUNBUFFERED": "1"})
        self.env = env

    def log_path(self, step: str) -> str:
        return hub_path(self.cfg, self.cfg["hub"]["logs"], self.order["id"], f"{step}.log")

    def upload_log(self, step: str, local: Path) -> None:
        try:
            hub_upload(local, self.log_path(step), f"jobs: log {self.order['id']}/{step}")
        except Exception as e:      # a failed log upload must not stop the work
            self.out.line(f"[run-order] log upload of {step} failed: {type(e).__name__}")

    def _start(self, command: str, prefix: str = "") -> tuple[subprocess.Popen, threading.Thread]:
        p = subprocess.Popen(["bash", "-c", command], cwd=self.code, env=self.env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
        return p, _stream(p.stdout, self.out, prefix)

    def run_command(self, name: str, command: str, timeout_min: float, push: str | None = None,
                    push_min: float | None = None) -> dict:
        """Runs one command with bash from the code folder; its output goes to stdout and to logs/<name>.log."""
        c = self.cfg
        self.logs.mkdir(parents=True, exist_ok=True)
        local = self.logs / f"{name}.log"
        res = {"name": name, "status": None, "exit_code": None, "seconds": None, "push_exit_codes": []}
        with open(local, "a") as log:
            self.out.log = log
            self.out.line(f"[run-order] {now()} step {name}: {command}")
            t0 = time.monotonic()
            p, pump = self._start(command)
            last_log = last_push = t0
            pusher = None
            while p.poll() is None:
                time.sleep(c["poll_seconds"])
                t = time.monotonic()
                if self.stop or t - t0 > timeout_min * 60:
                    res["status"] = "terminated" if self.stop else "timeout"
                    self.out.line(f"[run-order] step {name}: {res['status']}, stopping it")
                    _kill(p, c["kill_grace_seconds"])
                    break
                if push and t - last_push >= push_min * 60 and (pusher is None or pusher[0].poll() is not None):
                    if pusher is not None:
                        res["push_exit_codes"].append(pusher[0].returncode)
                    self.out.line(f"[run-order] step {name}: push")
                    pusher, last_push = self._start(push, "[push] "), t
                if t - last_log >= c["log_minutes"] * 60:
                    self.upload_log(name, local)
                    last_log = t
            p.wait()
            pump.join()
            res["exit_code"] = p.returncode
            if pusher is not None:
                pusher[0].wait()
                pusher[1].join()
                res["push_exit_codes"].append(pusher[0].returncode)
            if res["status"] is None:
                res["status"] = "ok" if p.returncode == 0 else "failed"
            if push:        # once after the step, whatever its status: finished work of a resumable step is kept
                self.out.line(f"[run-order] step {name}: final push")
                pp, pt = self._start(push, "[push] ")
                try:
                    pp.wait(timeout=c["push_timeout_minutes"] * 60)
                except subprocess.TimeoutExpired:
                    _kill(pp, c["kill_grace_seconds"])
                pt.join()
                res["push_exit_codes"].append(pp.returncode)
                if pp.returncode != 0 and res["status"] == "ok":
                    res["status"] = "push_failed"
            res["seconds"] = round(time.monotonic() - t0, 1)
            self.out.line(f"[run-order] {now()} step {name}: {res['status']} (exit code {res['exit_code']}, "
                          f"{res['seconds']} s)")
            self.out.log = None
        self.upload_log(name, local)
        return res


def unpack(tar: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with tarfile.open(tar) as t:
        t.extractall(dest, filter="data")


def cmd_run_order(cfg: dict, args) -> int:
    out = Output([os.environ.get(k, "") for k in cfg["redact_env"]])
    work = Path(args.work or cfg["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    order = json.loads(hub_download(hub_path(cfg, cfg["hub"]["order"]), work / "hub").read_text())
    oid = order.get("id")
    if not isinstance(oid, str) or not ID_RE.match(oid):
        out.line("[run-order] order.json has no valid id: nothing run")
        return 2
    done_path = hub_path(cfg, cfg["hub"]["done"], f"{oid}.json")
    if hub_exists(done_path):
        out.line(f"[run-order] order {oid} already ran ({done_path}): nothing to do")
        return 0
    gpus = gpu_info()
    free = shutil.disk_usage(work).free / 1e9
    out.line(f"[run-order] {now()} order {oid} | code {order.get('code')} | GPU: {'; '.join(gpus) or 'none'} | "
             f"free disk {free:.1f} GB")
    runner = Runner(cfg, order, work, out)

    def on_signal(signum, frame):
        runner.stop = signal.Signals(signum).name
    old = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    done = {"format": ORDER_FORMAT, "id": oid, "code": order.get("code"), "started_at": now(), "finished_at": None,
            "gpu": [g.split(",")[0].strip() for g in gpus], "free_disk_gb": round(free, 1), "ok": False,
            "setup": None, "steps": [], "error": None}
    try:
        if order.get("format") != ORDER_FORMAT:
            raise ValueError(f"order format {order.get('format')!r}, expected {ORDER_FORMAT}")
        tar = hub_download(order["code"], work / "hub")
        unpack(tar, runner.code)
        setup = " && ".join(f"( {line} )" for line in order.get("setup") or []) or "true"
        done["setup"] = runner.run_command("setup", setup, cfg["setup_timeout_minutes"])
        if done["setup"]["status"] == "ok":
            for s in order["steps"]:
                if runner.stop:
                    break
                r = runner.run_command(s["name"], s["run"], s.get("timeout_minutes", cfg["step_timeout_minutes"]),
                                       s.get("push"), s.get("push_minutes", cfg["push_minutes"]))
                done["steps"].append(r)
                if r["status"] != "ok":
                    break
        ran = {r["name"] for r in done["steps"]}
        done["steps"] += [{"name": s["name"], "status": "skipped", "exit_code": None, "seconds": None,
                           "push_exit_codes": []} for s in order["steps"] if s["name"] not in ran]
        done["ok"] = done["setup"]["status"] == "ok" and all(r["status"] == "ok" for r in done["steps"])
    except Exception as e:
        done["error"] = out.clean(f"{type(e).__name__}: {e}")
        out.line(f"[run-order] error: {done['error']}")
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        done["finished_at"] = now()
        done = json.loads(out.clean(json.dumps(done)))
        _upload_json(done, done_path, f"jobs: order {oid} {'done' if done['ok'] else 'FAILED'}")
        out.line(f"[run-order] {now()} order {oid}: {'ok' if done['ok'] else 'FAILED'} -> {done_path}")
    return 0 if done["ok"] else 1


# ---------------------------------------------------------------- the user's command and job control

def user_command(cfg: dict, repo: str) -> str:
    """The one line the user pastes once: one level of double quotes, no single quotes, no $ (bash, PowerShell
    and cmd read it the same way)."""
    j, root = cfg["job"], cfg["job"]["root"]
    script = f"{cfg['hub']['folder']}/{cfg['hub']['run_script']}"
    inner = (f"pip install -q huggingface_hub && hf download {repo} {script} --repo-type dataset --local-dir {root} "
             f"&& exec bash {root}/{script}")
    secrets = " ".join(f"--secrets {s}" for s in j["secrets"])
    detach = "--detach " if j["detach"] else ""         # print the job id and return, instead of following the log
    line = (f"hf jobs run {detach}--flavor {j['flavor']} --timeout {j['timeout']} {secrets} {j['image']} "
            f"bash -c \"{inner}\"")
    bad = [ch for ch in ("'", "$", "`", "%") if ch in line] + (["inner quote"] if '"' in inner else [])
    if bad:
        raise ValueError(f"configs/jobs.yaml gives a command that the shells would read differently: {bad}")
    return line


def cmd_command(cfg: dict, args) -> str:
    line = user_command(cfg, results_repo())
    print("Paste this once, on your own computer, after `pip install -U huggingface_hub` and `hf auth login`")
    print("(a token with write access). The same line works in bash, Windows PowerShell and Windows cmd:\n")
    print(line)
    print("\nIt prints a job id and returns. The job runs whatever order is on the Hub and stops by itself.")
    return line


def _api():
    from huggingface_hub import HfApi
    return HfApi(token=token())


def _ns() -> str:
    return load_hub_config()["namespace"]


def cmd_start(cfg: dict, args) -> str:
    job = _api().rerun_job(job_id=args.job, namespace=_ns())
    print("started job", job.id, job.url)
    return job.id


def _job_line(job) -> str:
    st = job.status
    msg = f" ({st.message})" if st and st.message else ""
    return f"{job.id} | {st.stage if st else '?'}{msg} | created {job.created_at} | flavor {job.flavor}"


def cmd_status(cfg: dict, args) -> None:
    api = _api()
    if args.job:
        print(_job_line(api.inspect_job(job_id=args.job, namespace=_ns())))
    else:
        jobs = sorted(api.list_jobs(namespace=_ns()), key=lambda j: str(j.created_at), reverse=True)
        for j in jobs[:cfg["status_jobs"]]:
            print(_job_line(j))
    try:
        c = api.get_credits(namespace=_ns())
        print(f"credits: {c.balance_usd:.2f} USD ({c.billing_mode})")
    except Exception as e:
        print(f"credits: not readable ({type(e).__name__})")
    with tempfile.TemporaryDirectory() as d:
        try:
            order = json.loads(hub_download(hub_path(cfg, cfg["hub"]["order"]), d).read_text())
        except FileNotFoundError:
            print("no order on the Hub")
            return
        try:
            done = json.loads(hub_download(hub_path(cfg, cfg["hub"]["done"], f"{order['id']}.json"), d).read_text())
        except FileNotFoundError:
            print(f"order {order['id']} ({len(order['steps'])} steps): not finished")
            return
    steps = ", ".join(f"{s['name']} {s['status']}" for s in done["steps"])
    print(f"order {done['id']}: {'ok' if done['ok'] else 'FAILED'} | setup {done['setup'] and done['setup']['status']}"
          f" | {steps} | GPU {done['gpu']} | {done['finished_at']}" + (f" | {done['error']}" if done["error"] else ""))


def cmd_logs(cfg: dict, args) -> None:
    for line in _api().fetch_job_logs(job_id=args.job, namespace=_ns(), follow=False,
                                      tail=args.tail or cfg["logs_tail"]):
        print(line)


def cmd_cancel(cfg: dict, args) -> None:
    _api().cancel_job(job_id=args.job, namespace=_ns())
    print("cancelled job", args.job)


# ---------------------------------------------------------------- smoke (a step of configs/jobs/smoke.yaml)

def cmd_smoke(cfg: dict, args) -> dict:
    """GPU check: versions, the dataset's first row, the adapter's folder, one SDXL-Turbo render scored by the
    project's CLIP scorer against itself (must be 1). Uploads the result as <jobs>/logs/<id>/smoke.json."""
    import diffusers
    import torch
    import transformers
    from datasets import load_dataset

    from promptrec.eval.metrics import ClipImageScorer
    from promptrec.experiments.recreate_test import adapter_info
    from promptrec.gen.pipelines import Generator, load_generator_config
    sc = cfg["smoke"]
    oid = args.order_id or os.environ.get(cfg["order_id_env"])
    if not oid:
        raise SystemExit(f"no order id: pass --order-id or set {cfg['order_id_env']}")
    versions = {"torch": torch.__version__, "cuda": torch.version.cuda, "diffusers": diffusers.__version__,
                "transformers": transformers.__version__}
    gpu = torch.cuda.get_device_name(0)
    print("versions", versions, "| GPU", gpu, flush=True)
    row = next(iter(load_dataset(repo_id(load_hub_config(), "dataset"), split=sc["dataset_split"], streaming=True)))
    adapter = adapter_info(sc["adapter"])
    print("first row", row["image_name"], "| adapter", adapter and adapter["path"], flush=True)
    gen = Generator(sc["generator"], load_generator_config()[sc["generator"]], device="cuda")
    t0 = time.perf_counter()
    image = gen.render(row["prompt"], seed=sc["seed"])
    torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    with open(sc["metrics_config"]) as f:
        clip_cfg = yaml.safe_load(f)["metrics"]["clip"]
    clip = ClipImageScorer(clip_cfg["model"], clip_cfg["revision"], clip_cfg["batch_size"], device="cuda")
    self_score = float(clip.similarity([image], [image])[0])
    ok = abs(self_score - 1.0) <= sc["self_score_tolerance"] and adapter is not None
    result = {"ok": ok, "gpu": gpu, "versions": versions, "image_name": row["image_name"],
              "adapter": adapter and adapter["path"], "generator": sc["generator"], "seed": sc["seed"],
              "render_seconds": round(secs, 2), "clip_self": self_score}
    _upload_json(result, hub_path(cfg, cfg["hub"]["logs"], oid, sc["result"]), f"jobs: smoke {oid}")
    print(json.dumps(result), flush=True)
    if not ok:
        raise SystemExit("smoke test failed: " + ("no finished adapter on the Hub" if adapter is None
                                                  else f"CLIP self-similarity {self_score}"))
    return result


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m promptrec.jobs", description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("snapshot")
    p.add_argument("--repo", default=".")
    p.add_argument("--allow-dirty", action="store_true")
    p = sub.add_parser("submit")
    p.add_argument("--id", required=True)
    p.add_argument("--steps", required=True)
    p.add_argument("--code", help="tarball name in <jobs>/code/ (default: the one of HEAD)")
    p.add_argument("--repo", default=".")
    p = sub.add_parser("run-order")
    p.add_argument("--work", help="default: work_dir of the config")
    for name in ("start", "logs", "cancel"):
        p = sub.add_parser(name)
        p.add_argument("--job", required=True)
        if name == "logs":
            p.add_argument("--tail", type=int)
    sub.add_parser("status").add_argument("--job")
    sub.add_parser("command")
    sub.add_parser("smoke").add_argument("--order-id")
    args = ap.parse_args(argv)
    cfg = load_jobs_config(args.config)
    fn = {"snapshot": cmd_snapshot, "submit": cmd_submit, "run-order": cmd_run_order, "start": cmd_start,
          "status": cmd_status, "logs": cmd_logs, "cancel": cmd_cancel, "command": cmd_command,
          "smoke": cmd_smoke}[args.cmd]
    r = fn(cfg, args)
    return r if args.cmd == "run-order" else 0


if __name__ == "__main__":
    sys.exit(main())
