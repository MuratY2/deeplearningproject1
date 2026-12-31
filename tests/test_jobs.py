"""promptrec.jobs with the Hub replaced by a folder on disk (CPU only, tiny shell steps)."""
import io
import json
import re
import shlex
import shutil
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import promptrec.jobs as jobs

ROOT = Path(__file__).resolve().parents[1]
SECRET = "secret-value-123"


@pytest.fixture
def cfg():
    c = jobs.load_jobs_config(ROOT / "configs" / "jobs.yaml")
    c.update(log_minutes=0.0005, push_minutes=0.0005, poll_seconds=0.05, kill_grace_seconds=1)
    return c


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A folder that stands for the results repo; counts the uploads."""
    root = tmp_path / "hub"
    root.mkdir()
    uploads = []

    def upload(local, path_in_repo, message):
        dest = root / path_in_repo
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, dest)
        uploads.append(path_in_repo)

    def download(path_in_repo, dest):
        src = root / path_in_repo
        if not src.exists():
            raise FileNotFoundError(path_in_repo)
        out = Path(dest) / path_in_repo
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
        return out

    monkeypatch.setattr(jobs, "hub_upload", upload)
    monkeypatch.setattr(jobs, "hub_download", download)
    monkeypatch.setattr(jobs, "hub_exists", lambda p: (root / p).exists())
    monkeypatch.setattr(jobs, "results_repo", lambda: "me/results")
    monkeypatch.setenv("HF_TOKEN", SECRET)
    return SimpleNamespace(root=root, uploads=uploads)


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "src").mkdir(parents=True)
    (r / "src" / "a.py").write_text("print('a')\n")
    (r / "README").write_text("x\n")
    _git(r, "init", "-q")
    _git(r, "add", ".")
    _git(r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    return r


def test_snapshot_has_tracked_files_only(cfg, hub, repo, capsys):
    (repo / "untracked.txt").write_text("no\n")
    paths = jobs.cmd_snapshot(cfg, SimpleNamespace(repo=str(repo), allow_dirty=False))
    name = jobs.head_tarball(cfg, repo)
    assert name.startswith(cfg["code_prefix"]) and len(name) == len(cfg["code_prefix"]) + cfg["sha_chars"] + 7
    assert paths == [f"jobs/code/{name}", "jobs/run.sh"]
    with tarfile.open(hub.root / paths[0]) as t:
        names = {m.name for m in t.getmembers() if m.isfile()}
    assert names == {"README", "src/a.py"}
    script = (hub.root / "jobs/run.sh").read_text()
    assert not re.search(r"@[A-Z]+@", script) and 'REPO="me/results"' in script
    assert "uploaded jobs/run.sh" in capsys.readouterr().out


def test_snapshot_refuses_dirty_tree(cfg, hub, repo):
    (repo / "README").write_text("changed\n")
    with pytest.raises(SystemExit):
        jobs.cmd_snapshot(cfg, SimpleNamespace(repo=str(repo), allow_dirty=False))
    assert not hub.uploads
    jobs.cmd_snapshot(cfg, SimpleNamespace(repo=str(repo), allow_dirty=True))
    assert len(hub.uploads) == 2


def test_run_script_is_valid_bash(cfg):
    p = subprocess.run(["bash", "-n", str(jobs.RUN_SCRIPT)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    script = jobs.render_run_script(cfg, "me/results")
    p = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "/w/code" in script and "run-order" in script and "HF_TOKEN" not in script


def _steps_file(tmp_path, steps):
    p = tmp_path / "steps.yaml"
    p.write_text(yaml.safe_dump({"steps": steps}))
    return p


def test_submit_writes_order(cfg, hub, repo, tmp_path):
    jobs.cmd_snapshot(cfg, SimpleNamespace(repo=str(repo), allow_dirty=False))
    steps = _steps_file(tmp_path, [{"name": "a", "run": "echo a", "push": "echo p"}, {"name": "b", "run": "echo b"}])
    order = jobs.cmd_submit(cfg, SimpleNamespace(id="run_1-x", steps=str(steps), code=None, repo=str(repo)))
    saved = json.loads((hub.root / "jobs/order.json").read_text())
    assert saved == order
    assert saved["format"] == 1 and saved["id"] == "run_1-x" and saved["setup"] == cfg["setup"]
    assert saved["code"] == f"jobs/code/{jobs.head_tarball(cfg, repo)}"
    assert [s["name"] for s in saved["steps"]] == ["a", "b"] and saved["steps"][0]["push"] == "echo p"
    assert set(saved) == {"format", "id", "created_at", "code", "setup", "steps"}


@pytest.mark.parametrize("bad", ["", "a b", "a/b", "../x", "x;y", "ü"])
def test_submit_refuses_bad_id(cfg, hub, repo, tmp_path, bad):
    jobs.cmd_snapshot(cfg, SimpleNamespace(repo=str(repo), allow_dirty=False))
    steps = _steps_file(tmp_path, [{"name": "a", "run": "echo a"}])
    with pytest.raises(ValueError):
        jobs.cmd_submit(cfg, SimpleNamespace(id=bad, steps=str(steps), code=None, repo=str(repo)))
    assert not (hub.root / "jobs/order.json").exists()


def test_submit_refuses_finished_id_and_missing_code(cfg, hub, repo, tmp_path):
    steps = _steps_file(tmp_path, [{"name": "a", "run": "echo a"}])
    args = SimpleNamespace(id="old", steps=str(steps), code=None, repo=str(repo))
    with pytest.raises(SystemExit, match="snapshot"):
        jobs.cmd_submit(cfg, args)
    jobs.cmd_snapshot(cfg, SimpleNamespace(repo=str(repo), allow_dirty=False))
    (hub.root / "jobs/done").mkdir(parents=True)
    (hub.root / "jobs/done/old.json").write_text("{}")
    with pytest.raises(SystemExit, match="already ran"):
        jobs.cmd_submit(cfg, args)
    assert not (hub.root / "jobs/order.json").exists()


@pytest.mark.parametrize("steps", [[], [{"name": "a"}], [{"name": "a", "run": "x"}, {"name": "a", "run": "y"}],
                                   [{"name": "a b", "run": "x"}], [{"name": "a", "run": "x\ny"}],
                                   [{"name": "a", "run": "x", "colour": 1}]])
def test_bad_steps_files(tmp_path, steps):
    with pytest.raises(ValueError):
        jobs.load_steps(_steps_file(tmp_path, steps))


def test_committed_smoke_steps():
    steps = jobs.load_steps(ROOT / "configs" / "jobs" / "smoke.yaml")
    assert [s["name"] for s in steps] == ["smoke"] and "promptrec.jobs smoke" in steps[0]["run"]


def _put_order(cfg, hub, tmp_path, order_id, steps, setup=("echo setup-ran > setup.txt",)):
    """A code tarball (one file) and an order on the fake Hub."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        data = b"marker\n"
        info = tarfile.TarInfo("CODE_MARKER")
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))
    code = hub.root / "jobs/code/promptrec-abc.tar.gz"
    code.parent.mkdir(parents=True, exist_ok=True)
    code.write_bytes(buf.getvalue())
    order = jobs.build_order({**cfg, "setup": list(setup)}, order_id, steps, "jobs/code/promptrec-abc.tar.gz")
    (hub.root / "jobs/order.json").write_text(json.dumps(order))
    return order


def _run(cfg, tmp_path):
    return jobs.cmd_run_order(cfg, SimpleNamespace(work=str(tmp_path / "work")))


def test_run_order_runs_steps_logs_and_pushes(cfg, hub, tmp_path, capsys):
    pushes = tmp_path / "pushes.txt"
    steps = [
        {"name": "one", "run": "cat CODE_MARKER && cat setup.txt && echo id=$PROMPTREC_ORDER_ID && echo $HF_TOKEN"
                               " && echo one >> order.txt"},
        {"name": "two", "run": "sleep 0.4 && echo two >> order.txt", "push": f"echo pushed >> {pushes}",
         "push_minutes": 0.002},
    ]
    _put_order(cfg, hub, tmp_path, "o1", steps)
    assert _run(cfg, tmp_path) == 0
    code = tmp_path / "work" / "code"
    assert (code / "order.txt").read_text() == "one\ntwo\n"          # in order, from the code folder
    log1 = (hub.root / "jobs/logs/o1/one.log").read_text()
    assert "marker" in log1 and "setup-ran" in log1 and "id=o1" in log1 and "***" in log1
    assert (hub.root / "jobs/logs/o1/setup.log").exists() and (hub.root / "jobs/logs/o1/two.log").exists()
    assert len(pushes.read_text().splitlines()) >= 2                  # during the step and once after it
    assert hub.uploads.count("jobs/logs/o1/two.log") >= 2             # during the step and at its end
    done = json.loads((hub.root / "jobs/done/o1.json").read_text())
    assert done["ok"] and done["setup"]["status"] == "ok"
    assert [(s["name"], s["status"], s["exit_code"]) for s in done["steps"]] == [("one", "ok", 0), ("two", "ok", 0)]
    assert all(s["seconds"] >= 0 for s in done["steps"]) and done["steps"][1]["push_exit_codes"][-1] == 0
    assert "gpu" in done and hub.uploads[-1] == "jobs/done/o1.json"
    out = capsys.readouterr().out
    assert "free disk" in out and "GPU" in out
    for text in [out, log1, (hub.root / "jobs/done/o1.json").read_text()]:
        assert SECRET not in text

    # a second run of the same order does nothing
    n = len(hub.uploads)
    (code / "order.txt").unlink()
    assert _run(cfg, tmp_path) == 0
    assert "nothing to do" in capsys.readouterr().out
    assert len(hub.uploads) == n and not (code / "order.txt").exists()


def test_run_order_stops_at_first_failure(cfg, hub, tmp_path, capsys):
    pushes = tmp_path / "pushes.txt"
    steps = [{"name": "a", "run": "echo a >> order.txt"},
             {"name": "b", "run": "echo b >> order.txt && exit 3", "push": f"echo pushed >> {pushes}",
              "push_minutes": 60},
             {"name": "c", "run": "echo c >> order.txt"}]
    _put_order(cfg, hub, tmp_path, "o2", steps)
    assert _run(cfg, tmp_path) == 1
    assert (tmp_path / "work/code/order.txt").read_text() == "a\nb\n"
    assert pushes.read_text() == "pushed\n"                           # after a failed step too (resumable work)
    done = json.loads((hub.root / "jobs/done/o2.json").read_text())
    assert not done["ok"]
    assert [(s["name"], s["status"], s["exit_code"]) for s in done["steps"]] == [
        ("a", "ok", 0), ("b", "failed", 3), ("c", "skipped", None)]
    assert SECRET not in capsys.readouterr().out


def test_run_order_failed_setup_and_failed_push(cfg, hub, tmp_path):
    _put_order(cfg, hub, tmp_path, "o3", [{"name": "a", "run": "echo a"}], setup=("true", "exit 7", "touch no"))
    assert _run(cfg, tmp_path) == 1
    done = json.loads((hub.root / "jobs/done/o3.json").read_text())
    assert done["setup"]["status"] == "failed" and done["setup"]["exit_code"] == 7
    assert done["steps"] == [{"name": "a", "status": "skipped", "exit_code": None, "seconds": None,
                              "push_exit_codes": []}]
    assert not (tmp_path / "work/code/no").exists()

    _put_order(cfg, hub, tmp_path, "o4", [{"name": "a", "run": "true", "push": "exit 5"}])
    assert _run(cfg, tmp_path) == 1
    done = json.loads((hub.root / "jobs/done/o4.json").read_text())
    assert done["steps"][0]["status"] == "push_failed" and done["steps"][0]["push_exit_codes"][-1] == 5


def test_run_order_step_timeout(cfg, hub, tmp_path):
    _put_order(cfg, hub, tmp_path, "o5", [{"name": "slow", "run": "sleep 30", "timeout_minutes": 0.005},
                                          {"name": "next", "run": "true"}])
    assert _run(cfg, tmp_path) == 1
    done = json.loads((hub.root / "jobs/done/o5.json").read_text())
    assert [s["status"] for s in done["steps"]] == ["timeout", "skipped"]
    assert done["steps"][0]["seconds"] < 10


def test_run_order_missing_code_still_writes_done(cfg, hub, tmp_path):
    order = jobs.build_order(cfg, "o6", [{"name": "a", "run": "true"}], "jobs/code/missing.tar.gz")
    (hub.root / "jobs").mkdir(parents=True, exist_ok=True)
    (hub.root / "jobs/order.json").write_text(json.dumps(order))
    assert _run(cfg, tmp_path) == 1
    done = json.loads((hub.root / "jobs/done/o6.json").read_text())
    assert not done["ok"] and "missing.tar.gz" in done["error"]


def test_command_survives_all_shells(cfg, capsys):
    line = jobs.user_command(cfg, "me/results")
    assert "'" not in line and "$" not in line and line.count('"') == 2
    words = shlex.split(line)
    j = cfg["job"]
    assert words[:3] == ["hf", "jobs", "run"]
    flags = {words[i]: words[i + 1] for i in range(3, len(words) - 1) if words[i].startswith("--")
             and words[i] in ("--flavor", "--timeout", "--secrets")}
    assert flags == {"--flavor": j["flavor"], "--timeout": j["timeout"], "--secrets": j["secrets"][0]}
    assert [w for w in words[3:words.index(j["image"])] if w.startswith("-")] == ["--detach", "--flavor", "--timeout", "--secrets"]
    attached = jobs.user_command({**cfg, "job": {**j, "detach": False}}, "me/results")
    assert "--detach" not in attached and attached == line.replace("--detach ", "")
    assert words[words.index(j["image"]) + 1:words.index(j["image"]) + 3] == ["bash", "-c"]
    assert "hf download me/results jobs/run.sh --repo-type dataset --local-dir /w" in words[-1]
    assert words[-1].endswith("bash /w/jobs/run.sh")


def test_command_prints_no_token(cfg, hub, capsys):
    jobs.cmd_command(cfg, SimpleNamespace())
    out = capsys.readouterr().out
    assert SECRET not in out and "hf jobs run" in out


def test_job_control_calls(cfg, monkeypatch, capsys):
    calls = []

    class Job:
        id, url, flavor, created_at = "j2", "https://hf.co/jobs/me/j2", "a10g-large", "2026-12-20"
        status = SimpleNamespace(stage="RUNNING", message=None)

    class Api:
        def rerun_job(self, **kw):
            calls.append(("rerun", kw))
            return Job()

        def inspect_job(self, **kw):
            calls.append(("inspect", kw))
            return Job()

        def get_credits(self, **kw):
            return SimpleNamespace(balance_usd=9.5, billing_mode="prepaid")

        def fetch_job_logs(self, **kw):
            calls.append(("logs", kw))
            return ["l1", "l2"]

        def cancel_job(self, **kw):
            calls.append(("cancel", kw))

    monkeypatch.setattr(jobs, "_api", lambda: Api())
    monkeypatch.setattr(jobs, "_ns", lambda: "me")
    monkeypatch.setattr(jobs, "hub_download", lambda p, d: (_ for _ in ()).throw(FileNotFoundError(p)))
    assert jobs.cmd_start(cfg, SimpleNamespace(job="j1")) == "j2"
    jobs.cmd_status(cfg, SimpleNamespace(job="j2"))
    jobs.cmd_logs(cfg, SimpleNamespace(job="j2", tail=None))
    jobs.cmd_cancel(cfg, SimpleNamespace(job="j2"))
    out = capsys.readouterr().out
    assert "j2 https://hf.co/jobs/me/j2" in out and "RUNNING" in out and "9.50 USD" in out and "l2" in out
    assert calls[0] == ("rerun", {"job_id": "j1", "namespace": "me"})
    assert calls[2] == ("logs", {"job_id": "j2", "namespace": "me", "follow": False, "tail": cfg["logs_tail"]})


def test_token_placeholder(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert jobs.token() == "hf_dummy"
    monkeypatch.setenv("HF_TOKEN", SECRET)
    assert jobs.token() == SECRET


def test_run_order_sigterm_stops_the_step_and_writes_done(cfg, hub, tmp_path):
    """The job's end (timeout or cancel) sends SIGTERM: the step is stopped and the marker still written."""
    _put_order(cfg, hub, tmp_path, "o7", [{"name": "long", "run": "kill -TERM $PPID; sleep 30"},
                                          {"name": "next", "run": "true"}])
    assert _run(cfg, tmp_path) == 1
    done = json.loads((hub.root / "jobs/done/o7.json").read_text())
    assert [s["status"] for s in done["steps"]] == ["terminated", "skipped"] and done["steps"][0]["seconds"] < 10
