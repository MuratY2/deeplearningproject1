"""Web site of our own for the live demo, on the server that demo_app's Gradio page starts. Settings:
configs/demo_site.yaml (and configs/demo_app.yaml through it).

    python -m promptrec.experiments.demo_site serve --config configs/demo_site.yaml [--no-share] [--port N] [--stub]
        [--recording <folder>]
    python -m promptrec.experiments.demo_site record --url <page address> --image <file> --name <name> --out <folder>
        [--renders N] [--new-seeds N]
    python -m promptrec.experiments.demo_site bundle --recording <folder> --out <file.html>
    python -m promptrec.experiments.demo_site push-recording --recording <folder>
    python -m promptrec.experiments.demo_site fetch-recording --out <folder>

Loads the models once (LiveDemo), launches the Gradio page of demo_app as before (with its queue, its options and its
public link) and adds, under `base` of the config (default /site), a page of our own (files in promptrec/site/static,
found next to the package, not in the working folder) and these routes:

  GET  <base>/                       the page (index.html; <base> alone redirects here); <base>/<file> its other files,
                                     <base>/fonts/<file> its fonts
  GET  <base>/api/info               what the page needs to draw itself (JSON): render choices, generator, method, limits,
                                     hardware (the GPUs the models run on), score (name and model of the similarity),
                                     recording (whether api/recording has one)
  GET  <base>/api/recording          the recorded run the page plays at rest (demo_recording: recording.json with its
                                     pictures' file names turned into URLs); 404 when the server has none
  GET  <base>/api/recording/file/{name}  a picture of the recording; only the names its recording.json lists
  POST <base>/api/recover            multipart form: image (the picture file), renders (one of renders.choices).
                                     202 {"job", "status": "queued", "position", "events", "input"} at once; 503 "busy"
                                     when the FIFO is full; 400/413/415 with a message for a bad request
  GET  <base>/api/events/{job}       server-sent events (JSON in `data`, its number in `id`): queued, started, waiting,
                                     candidates, render (with the URL of its thumbnail), scores, search_end, final, then
                                     result or error. A late or reconnecting client gets every event it has not seen
                                     (Last-Event-ID); a finished job's stream answers 204 to a reconnect (the browser
                                     stops), 404 for an unknown job
  GET  <base>/api/image/{job}/{name} a picture the job registered: input, best, fresh, new<index> (PNG, to download)
                                     and <the same>_view (JPEG display copies, settings `display`), r<number>
                                     (thumbnails), sheet (PNG, not shown by the page); nothing else (the name is a key,
                                     never a path)
  POST <base>/api/render             JSON {"job": id, "prompt": optional edited text}: the job's returned prompt (or the
                                     edited text, as the Gradio page's "Generate with this prompt" allows) on the next new
                                     seed of the picture (DemoApp.generate). 202 at once with the render's state (below);
                                     a job whose render still waits or runs gets that render back; 503 "busy" when
                                     render.max_waiting renders wait; 409 before the job has its prompt
  GET  <base>/api/render/{id}        the render's state: {"render", "status", "poll"} and, by status, queued: position;
                                     running; done: prompt, seed, index, score, seconds, message, url, download;
                                     error: message. 404 for an unknown id (renders are dropped with their job)
A picture in an answer is {"url": display copy, "download": PNG}; URLs are relative to the page (<base>/), so the page
works the same through the public link. A position is the number of requests that run before this one.

The recording: `serve --recording <folder>`, else (not with --stub) recording.name of the config, fetched from the Hub
results repo (folder <recording.hub_dir>/<name>/) into recording.local_dir; when that fails the server starts without
one and says so in one log line. `record` makes one from a running site (demo_recording has the format).

One at a time: one worker thread runs everything, each request under DemoApp.lock, the lock the Gradio page's two
handlers hold too; so the site and the page never use the models at the same time. Order (Site._next): when the
worker is free, a waiting render on a new seed (a few seconds) goes before a waiting job (minutes); renders among
themselves and jobs among themselves are first come, first served; a running job is never interrupted. The pages poll
a render's state instead of holding a request open. The progress steps of LiveDemo.run are turned into events
(thumbnails, pictures) by one more thread, in order, so the run's own timing does not pay for the encoding.
Seeds are sent as strings: a 63-bit seed does not fit a browser's number.
"""

# no `from __future__ import annotations`: FastAPI reads the routes' annotations (Request) as objects
import argparse
import asyncio
import io
import json
import logging
import mimetypes
import re
import secrets
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path

import yaml

from promptrec.experiments import demo_app as da
from promptrec.experiments import demo_recording as dr
from promptrec.experiments import live_demo as ld

log = logging.getLogger("promptrec.demo_site")
CONFIG = "configs/demo_site.yaml"
PACKAGE, STATIC, INDEX = "promptrec.site", "static", "index.html"     # the page's files: promptrec/site/static/
SIZE_UNITS = {"B": 1, "KB": 1 << 10, "MB": 1 << 20, "GB": 1 << 30, "TB": 1 << 40}   # as Gradio reads max_file_size
MEDIA = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
FONTS = "fonts"                                 # the page's fonts and their licences: promptrec/site/static/fonts/
FILE_MEDIA = {".woff2": "font/woff2"}           # media types mimetypes may not know
TERMINAL = ("result", "error")
BASE_RE = re.compile(r"(/[A-Za-z0-9_-]+)+")
# the page may load only its own files and talk only to its own server
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; font-src 'self' data:; "
       "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


# --------------------------------------------------------------------------
# settings and small helpers (no web framework needed)

def _positive(x, name: str, kind=int):
    if isinstance(x, bool) or not isinstance(x, kind if kind is not float else (int, float)) or x <= 0:
        raise ValueError(f"{name} must be a {'whole ' if kind is int else ''}number > 0, not {x!r}")


def load_site_config(path: str | Path = CONFIG) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg["base"], str) or not BASE_RE.fullmatch(cfg["base"]):
        raise ValueError(f"base must be a path like /site (letters, digits, - and _; no trailing /), not {cfg['base']!r}")
    r = cfg["renders"]
    if not isinstance(r["choices"], list) or not r["choices"]:
        raise ValueError(f"renders.choices must be a non-empty list, not {r['choices']!r}")
    for x in r["choices"]:
        _positive(x, "every renders.choices entry")
    if r["default"] not in r["choices"]:
        raise ValueError(f"renders.default {r['default']!r} is not one of renders.choices {r['choices']}")
    u = cfg["upload"]
    if not u["formats"] or set(u["formats"]) - set(MEDIA):
        raise ValueError(f"upload.formats must be some of {sorted(MEDIA)}, not {u['formats']!r}")
    if cfg["pictures"]["format"] not in MEDIA:
        raise ValueError(f"pictures.format must be one of {sorted(MEDIA)}, not {cfg['pictures']['format']!r}")
    for name, x in [("upload.max_pixels", u["max_pixels"]), ("upload.form_overhead", u["form_overhead"]),
                    ("thumbs.size", cfg["thumbs"]["size"]), ("thumbs.quality", cfg["thumbs"]["quality"]),
                    ("queue.max_waiting", cfg["queue"]["max_waiting"]), ("jobs.keep_finished", cfg["jobs"]["keep_finished"]),
                    ("jobs.id_bytes", cfg["jobs"]["id_bytes"]), ("events.retry_ms", cfg["events"]["retry_ms"]),
                    ("render.max_waiting", cfg["render"]["max_waiting"]), ("render.poll_ms", cfg["render"]["poll_ms"]),
                    ("render.max_prompt_chars", cfg["render"]["max_prompt_chars"]), ("display.quality", cfg["display"]["quality"])]:
        _positive(x, name)
    if cfg["display"]["max_side"] is not None:
        _positive(cfg["display"]["max_side"], "display.max_side (or null)")
    for name, x in [("events.keep_alive_seconds", cfg["events"]["keep_alive_seconds"]),
                    ("events.poll_seconds", cfg["events"]["poll_seconds"])]:
        _positive(x, name, float)
    if not isinstance(cfg["score"]["name"], str) or not isinstance(cfg["stub"]["score_name"], str):
        raise ValueError("score.name and stub.score_name must be texts")
    dr.check_config(cfg["recording"])
    return cfg


def parse_size(size) -> int:
    """Bytes of a size as Gradio's max_file_size takes it: a whole number of bytes, or e.g. "20mb" (1 MB = 1024 KB)."""
    if isinstance(size, int) and not isinstance(size, bool) and size > 0:
        return size
    m = re.fullmatch(r"\s*(\d+)\s*([A-Za-z]+)\s*", str(size))
    if not m or m.group(2).upper() not in SIZE_UNITS or int(m.group(1)) <= 0:
        raise ValueError(f"a file size is a number of bytes or a number with one of {list(SIZE_UNITS)}, not {size!r}")
    return int(m.group(1)) * SIZE_UNITS[m.group(2).upper()]


def human_size(n: int) -> str:
    """The largest unit in which n is a whole number ("20 MB")."""
    unit = max((u for u, v in SIZE_UNITS.items() if n % v == 0), key=SIZE_UNITS.get)
    return f"{n // SIZE_UNITS[unit]} {unit}"


def encode(image, fmt: str, quality: int | None = None) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format=fmt, **({} if quality is None else {"quality": quality}))
    return buf.getvalue()


def thumbnail(image, size: int, quality: int) -> bytes:
    """JPEG of the image with its longer side at most `size` (aspect kept)."""
    from PIL import Image
    im = image.convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    return encode(im, "JPEG", quality)


def page_files() -> dict[str, tuple[bytes, str]]:
    """The page's files, read once from the package: {file name: (bytes, media type)}, the fonts as "fonts/<name>".
    Only these are served."""
    folder = resources.files(PACKAGE).joinpath(STATIC)
    out = {}
    for prefix, where in (("", folder), (FONTS + "/", folder.joinpath(FONTS))):
        if not where.is_dir():
            continue
        for f in where.iterdir():
            if f.is_file() and not f.name.startswith("."):
                ext = f.name[f.name.rfind("."):] if "." in f.name else ""
                media = FILE_MEDIA.get(ext) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
                text = media.startswith("text/") or media.endswith("javascript")
                out[prefix + f.name] = (f.read_bytes(), f"{media}; charset=utf-8" if text else media)
    if INDEX not in out:
        raise RuntimeError(f"the page's {INDEX} is missing from {PACKAGE}/{STATIC} (package data not installed?)")
    return out


def hardware(devices: dict) -> str:
    """The GPUs the models run on, e.g. "2x Tesla T4" (each device once; "CPU" for a CPU)."""
    from collections import Counter
    names = []
    for d in dict.fromkeys(str(x) for x in devices.values()):
        names.append(ld._gpu_name(d) if d.startswith("cuda") else "CPU")
    return ", ".join(f"{n}x {name}" if n > 1 else name for name, n in Counter(names).items())


class SiteError(Exception):
    """A request the site refuses: HTTP status, a short code and a message for the visitor."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


# --------------------------------------------------------------------------
# jobs

class Job:
    """One visitor's request: its picture, its events (kept in memory) and the pictures it registered."""

    def __init__(self, job_id: str, renders: int, image):
        self.id, self.renders, self.image = job_id, renders, image
        self.events: list[dict] = []
        self.pictures: dict[str, tuple[bytes, str]] = {}
        self.finished = False                   # a result or an error event was added
        self.prompt = None                      # the returned prompt, once there is one
        self.gen_state = None                   # DemoApp.generate's {"key", "next"} for this job's new seeds
        self.pending = None                     # its RenderTask that waits or runs (one at a time)
        self.tasks: list = []                   # all its RenderTasks (dropped with the job)
        self.position = None                    # the last place in line it was told
        self.lock = threading.Lock()

    def add(self, event: dict) -> None:
        with self.lock:
            self.events.append(event)
            self.finished = self.finished or event["type"] in TERMINAL

    def since(self, start: int) -> tuple[list[dict], bool]:
        """The events from number `start` on, and whether the job is finished (both read at once)."""
        with self.lock:
            return self.events[start:], self.finished

    def picture(self, name: str, data: bytes, media: str) -> str:
        with self.lock:
            self.pictures[name] = (data, media)
        return f"api/image/{self.id}/{name}"


class RenderTask:
    """One render on a new seed of a job's picture. Its fields change under Site._cond."""

    def __init__(self, task_id: str, job: Job, prompt: str):
        self.id, self.job, self.prompt = task_id, job, prompt
        self.status = "queued"                  # queued, running, done, error
        self.answer: dict = {}                  # done: prompt, seed, ...; error: message


class Site:
    """The routes' logic, on a DemoApp (whose `demo` is a LiveDemo or the stub). Call `install(app)` once."""

    def __init__(self, cfg: dict, app: da.DemoApp, recording: dr.Recording | None = None):
        self.cfg, self.app, self.demo, self.texts = cfg, app, app.demo, cfg["texts"]
        self.recording = recording              # the recorded run the page plays at rest (or None)
        from promptrec.experiments.demo_stub import STUB
        self.stub = self.demo.gen_spec.get("model") == STUB  # stand-in models: the page must not claim GPUs or CLIP
        self.hardware = cfg["texts"]["stub_hardware"] if self.stub else hardware(self.demo.cfg["devices"])
        dc = self.demo.cfg
        for r in cfg["renders"]["choices"]:
            try:
                ld.check_renders(r, dc["k"], dc["max_renders"])
            except ValueError as e:
                raise ValueError(f"renders.choices: {e}") from None
        self.max_bytes = parse_size(app.cfg["server"]["max_file_size"])
        self.files = page_files()
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._waiting: deque[Job] = deque()
        self._running = None                    # the Job or RenderTask the worker runs
        self._cond = threading.Condition()
        self._stop = False
        self._out = ThreadPoolExecutor(max_workers=1, thread_name_prefix="demo-site-events")     # events, in order
        self._render_queue: deque[RenderTask] = deque()
        self._tasks: dict[str, RenderTask] = {}
        self._worker: threading.Thread | None = None

    # -- the worker --------------------------------------------------------

    def start(self) -> None:
        if self._worker is None:
            self._worker = threading.Thread(target=self._work, name="demo-site-worker", daemon=True)
            self._worker.start()

    def close(self) -> None:
        """Stops the worker after its current job and the event thread after its queued events."""
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._worker is not None:
            self._worker.join()
        self._out.shutdown(wait=True)

    def _next(self):
        """What the free worker runs next (under _cond): the oldest waiting render on a new seed, else the oldest
        waiting job. Renders take seconds and jobs minutes, so a render never waits behind a job that has not started."""
        if self._render_queue:
            return self._render_queue.popleft()
        return self._waiting.popleft()

    def _ahead_of_jobs(self) -> int:
        """Requests that run before the first waiting job (under _cond): the running one and every waiting render."""
        return (self._running is not None) + len(self._render_queue)

    def _tell_positions(self) -> None:
        """Sends each waiting job its place in line when it changed (under _cond)."""
        for i, job in enumerate(self._waiting):
            place = self._ahead_of_jobs() + i
            if job.position != place:
                job.position = place
                self._publish(job, {"type": "queued", "position": place})

    def _work(self) -> None:
        while True:
            with self._cond:
                while not self._waiting and not self._render_queue and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                item = self._running = self._next()
                if isinstance(item, RenderTask):
                    item.status = "running"
                self._tell_positions()
            try:
                if isinstance(item, RenderTask):
                    self._run_render(item)
                else:
                    self._run(item)
            except Exception as e:                              # recover and generate catch the run's own problems
                log.exception("request %s failed", item.id)
                message = self.texts["failed"].format(error=e)
                if isinstance(item, RenderTask):
                    self._finish_render(item, "error", {"message": message})
                else:
                    self._publish(item, {"type": "error", "message": message})
            finally:
                with self._cond:
                    self._running = None

    def _run(self, job: Job) -> None:
        self._publish(job, {"type": "started", "renders": job.renders})
        lock = self.app.lock
        if not lock.acquire(blocking=False):                   # the Gradio page has the models
            self._publish(job, {"type": "waiting"})
            lock.acquire()
        try:
            out = self.app.recover(job.image, job.renders, on_event=lambda e: self._publish(job, e))
        finally:
            lock.release()
        self._publish(job, {"type": "recovered", "out": out})

    def _run_render(self, task: RenderTask) -> None:
        """DemoApp.generate (it holds DemoApp.lock) on the job's next new seed; only this thread changes gen_state, and
        a job has one render at a time, so the seed index of a job counts up in the order of its requests."""
        job = task.job
        out, job.gen_state = self.app.generate(job.image, task.prompt, job.gen_state)
        if "image" not in out:
            self._finish_render(task, "error", {"message": out["message"]})
            return
        urls = self._register(job, f"new{out['index']}", out["image"])
        self._finish_render(task, "done", {"prompt": task.prompt, "seed": str(out["seed"]), "index": out["index"],
                                           "score": out["score"], "seconds": out["seconds"], "message": out["message"], **urls})

    def _finish_render(self, task: RenderTask, status: str, answer: dict) -> None:
        with self._cond:
            task.status, task.answer = status, answer
            if task.job.pending is task:
                task.job.pending = None

    # -- events --------------------------------------------------------------

    def _publish(self, job: Job, step: dict) -> None:
        self._out.submit(self._emit, job, step)

    def _emit(self, job: Job, step: dict) -> None:
        """Turns a step into the visitor's event (pictures registered, seeds as text) and adds it to the job."""
        try:
            event = self._visible(job, step)
        except Exception as e:
            log.exception("job %s: event %s could not be made", job.id, step.get("type"))
            if step["type"] != "recovered":
                return                                          # a lost progress event does not stop the job
            event = {"type": "error", "message": self.texts["failed"].format(error=e)}
        job.add(event)
        if job.finished:
            self._prune()

    def _register(self, job: Job, name: str, image) -> dict:
        """Two pictures of one image: `name`, the lossless download file, and `name`_view, the JPEG the page shows.
        Returns {"url": display copy, "download": file}."""
        pic, d = self.cfg["pictures"]["format"], self.cfg["display"]
        side = d["max_side"] or max(self.demo.gen_spec["width"], self.demo.gen_spec["height"])
        download = job.picture(name, encode(image, pic), MEDIA[pic])
        return {"url": job.picture(f"{name}_view", thumbnail(image, side, d["quality"]), MEDIA["JPEG"]), "download": download}

    @staticmethod
    def _urls(job: Job, name: str) -> dict:
        return {"url": f"api/image/{job.id}/{name}_view", "download": f"api/image/{job.id}/{name}"}

    def _visible(self, job: Job, s: dict) -> dict:
        t, th = s["type"], self.cfg["thumbs"]
        if t in ("queued", "started", "waiting", "error", "scores"):
            return dict(s)
        if t == "candidates":
            return {x: s[x] for x in ("type", "candidates", "captions", "trained", "k", "renders", "search_kind")}
        if t == "render":
            url = job.picture(f"r{s['number']}", thumbnail(s["image"], th["size"], th["quality"]), MEDIA["JPEG"])
            return {"type": t, "number": s["number"], "candidate": s["candidate"], "seed_index": s["seed_index"],
                    "seed": str(s["seed"]), "prompt": s["prompt"], "score": s["score"], "thumb": url}
        if t == "search_end":
            return {"type": t, "kind": s["kind"], "renders": s["renders"], "best": {**s["best"], "seed": str(s["best"]["seed"])},
                    "mean_pick": s["mean_pick"]}
        if t == "final":
            out = {"type": t}
            for which in ("best", "fresh"):
                d = {x: v for x, v in s[which].items() if x != "image"}
                out[which] = {**d, "seed": str(d["seed"]), **self._register(job, which, s[which]["image"])}
            return out
        if t == "recovered":
            return self._result(job, s["out"])
        raise ValueError(f"unknown step {t!r}")

    def _result(self, job: Job, out: dict) -> dict:
        if "result" not in out:                                 # DemoApp.recover's message of a failed run
            return {"type": "error", "message": out["message"]}
        r, pic = out["result"], self.cfg["pictures"]["format"]
        for which in ("best", "fresh"):                         # (already there from the final step of a run)
            if which not in job.pictures:
                self._register(job, which, r["images"][which])
        sheet = job.picture("sheet", encode(out["sheet"], pic), MEDIA[pic])
        b, f = r["best"], r["fresh"]
        job.prompt = out["prompt"]
        return {"type": "result", "prompt": out["prompt"], "pick": f["pick"], "message": out["message"],
                "seconds": out["seconds"], "renders": r["renders"], "renders_made": r["renders_made"],
                "generator": r["generator"], "search_kind": r["search_kind"],
                "best": {"prompt": b["prompt"], "seed": str(b["seed"]), "seed_index": b["seed_index"], "score": b["score"],
                         **self._urls(job, "best")},
                "fresh": {"prompt": f["prompt"], "seed": str(f["seed"]), "score": f["score"], **self._urls(job, "fresh")},
                "input": self._urls(job, "input"), "sheet": sheet}

    def _prune(self) -> None:
        """Drops the oldest finished jobs beyond jobs.keep_finished (waiting and running jobs stay)."""
        with self._cond:
            done = [j for j in self._jobs.values() if j.finished and j.pending is None]
            for j in done[:max(0, len(done) - self.cfg["jobs"]["keep_finished"])]:
                del self._jobs[j.id]
                for task in j.tasks:
                    self._tasks.pop(task.id, None)

    def flush(self) -> None:
        """Waits until every step published so far is an event (tests)."""
        self._out.submit(lambda: None).result()

    # -- what the routes call ----------------------------------------------

    def job(self, job_id: str) -> Job:
        with self._cond:
            job = self._jobs.get(job_id)
        if job is None:
            raise SiteError(404, "unknown_job", self.texts["unknown_job"])
        return job

    def check_renders(self, renders) -> int:
        choices = self.cfg["renders"]["choices"]
        text = str(renders).strip() if isinstance(renders, (str, int)) and not isinstance(renders, bool) else ""
        if not text.isdigit() or int(text) not in choices:
            raise SiteError(400, "bad_renders", self.texts["bad_renders"].format(choices=", ".join(map(str, choices))))
        return int(text)

    def check_room(self) -> None:
        with self._cond:
            if len(self._waiting) >= self.cfg["queue"]["max_waiting"]:
                raise SiteError(503, "busy", self.texts["busy"])

    def read_picture(self, data: bytes):
        """The uploaded file as an RGB PIL image (EXIF rotation applied, as Gradio's image input does)."""
        from PIL import Image, ImageOps
        u = self.cfg["upload"]
        if not data:
            raise SiteError(400, "no_file", self.texts["no_file"])
        if len(data) > self.max_bytes:
            raise SiteError(413, "too_large", self.texts["too_large"].format(limit=human_size(self.max_bytes)))
        not_image = SiteError(415, "not_image", self.texts["not_image"].format(formats=", ".join(u["formats"])))
        try:
            with Image.open(io.BytesIO(data), formats=list(u["formats"])) as im:
                if im.width * im.height > u["max_pixels"]:
                    raise SiteError(413, "too_many_pixels", self.texts["too_many_pixels"].format(limit=u["max_pixels"] / 1e6))
                im.load()
                return ImageOps.exif_transpose(im).convert("RGB")
        except SiteError:
            raise
        except Exception:                                       # not a picture, a broken one, or a decompression bomb
            raise not_image from None

    def submit(self, data: bytes, renders) -> dict:
        """A new job for the uploaded file: checked, queued, answered at once."""
        renders = self.check_renders(renders)
        self.check_room()
        image = self.read_picture(data)
        shown = ld.fit_input(image, self.demo.cfg["input_max_side"])     # the input as the method reads it
        job = Job(secrets.token_urlsafe(self.cfg["jobs"]["id_bytes"]), renders, image)
        inp = self._register(job, "input", shown)
        with self._cond:
            if self._stop:
                raise SiteError(503, "busy", self.texts["busy"])
            if len(self._waiting) >= self.cfg["queue"]["max_waiting"]:
                raise SiteError(503, "busy", self.texts["busy"])
            self._jobs[job.id] = job
            self._waiting.append(job)
            self._tell_positions()
            ahead = job.position
            self._cond.notify_all()
        log.info("job %s: %d renders, %d before it", job.id, renders, ahead)
        return {"job": job.id, "status": "queued", "position": ahead, "events": f"api/events/{job.id}", "input": inp}

    def image(self, job_id: str, name: str) -> tuple[bytes, str]:
        job = self.job(job_id)
        with job.lock:
            found = job.pictures.get(name)
        if found is None:
            raise SiteError(404, "unknown_image", self.texts["unknown_job"])
        return found

    def request_render(self, job_id, prompt=None) -> dict:
        """Queues the job's returned prompt (or the edited `prompt`) on the next new seed of its picture; answers the
        render's state at once. A job whose render still waits or runs gets that render back (whatever `prompt`)."""
        if not isinstance(job_id, str):
            raise SiteError(400, "bad_request", self.texts["bad_request"])
        job, rc = self.job(job_id), self.cfg["render"]
        if job.prompt is None:
            raise SiteError(409, "not_finished", self.texts["not_finished"])
        if prompt is not None and not isinstance(prompt, str):
            raise SiteError(400, "bad_request", self.texts["bad_request"])
        if prompt is not None and len(prompt) > rc["max_prompt_chars"]:
            raise SiteError(400, "prompt_too_long", self.texts["prompt_too_long"].format(limit=rc["max_prompt_chars"]))
        text = prompt.strip() if prompt and prompt.strip() else job.prompt
        with self._cond:
            if job.pending is not None:
                return self._render_state(job.pending)
            if self._stop or len(self._render_queue) >= rc["max_waiting"]:
                raise SiteError(503, "busy", self.texts["render_busy"])
            task = RenderTask(secrets.token_urlsafe(self.cfg["jobs"]["id_bytes"]), job, text)
            self._tasks[task.id] = task
            job.pending = task
            job.tasks.append(task)
            self._render_queue.append(task)
            self._tell_positions()                              # waiting jobs move back by one
            self._cond.notify_all()
            log.info("render %s for job %s: %d renders waiting", task.id, job.id, len(self._render_queue))
            return self._render_state(task)

    def _render_state(self, task: RenderTask) -> dict:
        """What the visitor is told about a render (under _cond)."""
        out = {"render": task.id, "status": task.status, "poll": f"api/render/{task.id}"}
        if task.status == "queued":
            out["position"] = (self._running is not None) + self._render_queue.index(task)
        return {**out, **task.answer}

    def render_state(self, task_id: str) -> dict:
        with self._cond:
            task = self._tasks.get(task_id)
            if task is None:
                raise SiteError(404, "unknown_render", self.texts["unknown_render"])
            return self._render_state(task)

    def info(self) -> dict:
        dc, gs, u = self.demo.cfg, self.demo.gen_spec, self.cfg["upload"]
        with self._cond:
            waiting, running, renders = len(self._waiting), self._running is not None, len(self._render_queue)
        return {"renders": dict(self.cfg["renders"]),
                "generator": {"name": dc["generator"], "size": [gs["width"], gs["height"]]},
                "method": {"candidates": self.demo.settings["captions"]["n_candidates"], "k": dc["k"],
                           "search_kind": dc["search"]["kind"], "rule": dc["search"]["rule"],
                           "mean_pick_min_renders": dc["search"]["mean_pick_min_renders"]},
                "upload": {"max_bytes": self.max_bytes, "max_size": human_size(self.max_bytes), "formats": list(u["formats"]),
                           "max_pixels": u["max_pixels"]},
                "queue": {"max_waiting": self.cfg["queue"]["max_waiting"], "waiting": waiting, "running": running,
                          "renders_max_waiting": self.cfg["render"]["max_waiting"], "renders_waiting": renders},
                "render": {"poll_ms": self.cfg["render"]["poll_ms"], "max_prompt_chars": self.cfg["render"]["max_prompt_chars"]},
                "display": {"max_side": self.cfg["display"]["max_side"] or max(gs["width"], gs["height"])},
                "hardware": self.hardware,
                "recording": self.recording is not None,       # whether api/recording has one (the page asks only then)
                "score": {"name": self.cfg["stub"]["score_name"] if self.stub else self.cfg["score"]["name"],
                          "model": dc["clip"]["model"]},
                "hints": self.cfg["hints"]}

    async def stream(self, job: Job, start: int):
        """The text of the event stream from event number `start` on; ends when the job is finished."""
        ev = self.cfg["events"]
        yield f"retry: {ev['retry_ms']}\n\n"
        i, quiet = start, time.monotonic()
        while True:
            new, finished = job.since(i)
            for n, e in enumerate(new, start=i):
                yield f"id: {n}\ndata: {json.dumps(e)}\n\n"
            i += len(new)
            if finished:
                return
            now = time.monotonic()
            if new:
                quiet = now
            elif now - quiet >= ev["keep_alive_seconds"]:
                yield ": keep-alive\n\n"
                quiet = now
            await asyncio.sleep(ev["poll_seconds"])

    # -- the routes ------------------------------------------------------------

    def install(self, app) -> None:
        """Adds the page and the routes to a FastAPI app (the one Gradio's launch returns) and starts the worker."""
        from fastapi import Request
        from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
        from starlette.concurrency import run_in_threadpool
        from starlette.formparsers import MultiPartParser
        base, files = self.cfg["base"], self.files
        overhead = self.cfg["upload"]["form_overhead"]

        def refuse(e: SiteError) -> JSONResponse:
            return JSONResponse({"status": e.code, "message": e.message}, status_code=e.status,
                                headers={"Cache-Control": "no-store"})

        def answer(data: dict, status: int = 200) -> JSONResponse:
            return JSONResponse(data, status_code=status, headers={"Cache-Control": "no-store"})

        def file(name: str) -> Response:
            if name not in files:
                return refuse(SiteError(404, "not_found", self.texts["unknown_job"]))
            data, media = files[name]
            return Response(data, media_type=media, headers={"Content-Security-Policy": CSP, "Cache-Control": "no-cache",
                                                             "X-Content-Type-Options": "nosniff"})

        def to_page():                                          # relative, so it holds behind the public link too
            return RedirectResponse(base.rsplit("/", 1)[1] + "/")

        def index():
            return file(INDEX)

        def static(name: str):
            return file(name) if "/" not in name else file("")     # a font only by its own route

        def info():
            return answer(self.info())

        def fonts(name: str):
            return file(f"{FONTS}/{name}")

        def recording():
            if self.recording is None:
                return refuse(SiteError(404, "no_recording", self.texts["no_recording"]))
            return answer(dr.served(self.recording))

        def recording_file(name: str):
            found = None if self.recording is None else self.recording.files.get(name)    # a key, never a path
            if found is None:
                return refuse(SiteError(404, "not_found", self.texts["no_recording"]))
            return Response(found[0], media_type=found[1], headers={"X-Content-Type-Options": "nosniff",
                                                                    "Cache-Control": "no-cache"})

        def too_large() -> SiteError:
            return SiteError(413, "too_large", self.texts["too_large"].format(limit=human_size(self.max_bytes)))

        async def bounded(request: Request):
            """The request body, stopped as soon as it is longer than an upload may be (with or without a length)."""
            seen = 0
            async for chunk in request.stream():
                seen += len(chunk)
                if seen > self.max_bytes + overhead:
                    raise too_large()
                yield chunk

        async def recover(request: Request):
            try:
                size = request.headers.get("content-length", "")
                if size.isdigit() and int(size) > self.max_bytes + overhead:
                    raise too_large()                           # refused before it is read
                if not request.headers.get("content-type", "").startswith("multipart/form-data"):
                    raise SiteError(400, "bad_request", self.texts["bad_request"])
                parser = MultiPartParser(request.headers, bounded(request), max_files=1, max_fields=1,
                                         max_part_size=overhead)
                try:
                    form = await parser.parse()
                except SiteError:
                    raise
                except Exception:
                    raise SiteError(400, "bad_request", self.texts["bad_request"]) from None
                try:
                    upload, renders = form.get("image"), form.get("renders")
                    if not hasattr(upload, "read"):
                        raise SiteError(400, "no_file", self.texts["no_file"])
                    self.check_renders(renders)                 # before the picture is read
                    data = await upload.read(self.max_bytes + 1)
                finally:
                    await form.close()
                return answer(await run_in_threadpool(self.submit, data, renders), 202)
            except SiteError as e:
                return refuse(e)

        def events(job: str, request: Request):
            try:
                j = self.job(job)
            except SiteError as e:
                return refuse(e)
            last = request.headers.get("last-event-id", "")
            start = int(last) + 1 if last.isdigit() else 0
            seen, finished = j.since(0)
            if finished and start >= len(seen):
                return Response(status_code=204)                # seen everything: the browser stops reconnecting
            return StreamingResponse(self.stream(j, start), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        def image(job: str, name: str):
            try:
                data, media = self.image(job, name)
            except SiteError as e:
                return refuse(e)
            return Response(data, media_type=media, headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private"})

        async def render(request: Request):
            try:
                try:
                    body = await request.json()
                except Exception:
                    raise SiteError(400, "bad_request", self.texts["bad_request"]) from None
                if not isinstance(body, dict) or set(body) - {"job", "prompt"}:
                    raise SiteError(400, "bad_request", self.texts["bad_request"])
                return answer(await run_in_threadpool(self.request_render, body.get("job"), body.get("prompt")), 202)
            except SiteError as e:
                return refuse(e)

        def render_state(task: str):
            try:
                return answer(self.render_state(task))
            except SiteError as e:
                return refuse(e)

        app.add_api_route(base, to_page, methods=["GET"], include_in_schema=False)
        app.add_api_route(base + "/", index, methods=["GET"], include_in_schema=False)
        app.add_api_route(base + "/api/info", info, methods=["GET"], include_in_schema=False)
        app.add_api_route(base + "/api/recording", recording, methods=["GET"], include_in_schema=False)
        app.add_api_route(base + "/api/recording/file/{name}", recording_file, methods=["GET"], include_in_schema=False)
        app.add_api_route(base + "/fonts/{name}", fonts, methods=["GET"], include_in_schema=False)
        app.add_api_route(base + "/api/recover", recover, methods=["POST"], include_in_schema=False)
        app.add_api_route(base + "/api/events/{job}", events, methods=["GET"], include_in_schema=False)
        app.add_api_route(base + "/api/image/{job}/{name}", image, methods=["GET"], include_in_schema=False)
        app.add_api_route(base + "/api/render", render, methods=["POST"], include_in_schema=False)
        app.add_api_route(base + "/api/render/{task}", render_state, methods=["GET"], include_in_schema=False)
        app.add_api_route(base + "/{name}", static, methods=["GET"], include_in_schema=False)
        self.start()


def load_shown_recording(cfg: dict, folder: str | None, stub: bool) -> dr.Recording | None:
    """The recording `serve` shows: `folder` if given (it must be a whole recording), else, unless `stub`, the config's
    recording.name from the Hub; a failed download is one log line and no recording."""
    rc = cfg["recording"]
    if folder is not None:
        return dr.load_recording(folder, rc["format"])
    if stub:
        log.info("no recording (--stub fetches none from the Hub; give --recording <folder> to show one)")
        return None
    try:
        return dr.fetch_recording(rc, Path(rc["local_dir"]) / rc["name"])
    except Exception as e:
        log.warning("no recording: %s from the Hub failed (%s: %s); the page starts with the upload",
                    dr.hub_path(rc, rc["name"]), type(e).__name__, str(e).splitlines()[0][:200] if str(e) else "")
        return None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve", help="load the models and serve the Gradio page and the site")
    s.add_argument("--no-share", action="store_true", help="no public link (overrides demo_app.yaml's server.share)")
    s.add_argument("--port", type=int, default=None, help="local port (default: demo_app.yaml's server.port)")
    s.add_argument("--stub", action="store_true",
                   help="no model: stand-in parts (demo_stub) and stub.output_dir; for working on the page")
    s.add_argument("--recording", default=None,
                   help="folder of the recording the page plays at rest (default: recording.name from the Hub)")
    r = sub.add_parser("record", help="record one run of a running site (a plain HTTP client of its routes)")
    r.add_argument("--url", required=True, help="the page's address, e.g. http://127.0.0.1:7860/site/")
    r.add_argument("--image", required=True)
    r.add_argument("--renders", type=int, default=None, help="default: recording.renders")
    r.add_argument("--new-seeds", type=int, default=None, help="renders on a new seed after the run (default: recording.new_seeds)")
    r.add_argument("--name", required=True)
    r.add_argument("--out", required=True, help="the recording's folder (must not exist)")
    b = sub.add_parser("bundle", help="one self-contained HTML file that plays a recording from disk")
    b.add_argument("--recording", required=True)
    b.add_argument("--out", required=True)
    pu = sub.add_parser("push-recording", help="upload a recording to the Hub results repo (<hub_dir>/<name>/)")
    pu.add_argument("--recording", required=True)
    fe = sub.add_parser("fetch-recording", help="download the configured recording from the Hub")
    fe.add_argument("--out", required=True, help="the recording's folder (replaced once the download is whole)")
    fe.add_argument("--name", default=None, help="default: recording.name")
    for x in (s, r, b, pu, fe):
        x.add_argument("--config", default=CONFIG)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_site_config(args.config)
    rc = cfg["recording"]
    if args.command == "record":
        dr.record(args.url, args.image, rc["renders"] if args.renders is None else args.renders,
                  rc["new_seeds"] if args.new_seeds is None else args.new_seeds, args.name, args.out, rc, cfg["events"])
        return
    if args.command == "bundle":
        dr.bundle(dr.load_recording(args.recording, rc["format"]), page_files(), args.out)
        return
    if args.command == "push-recording":
        dr.push_recording(args.recording, rc)
        return
    if args.command == "fetch-recording":
        dr.fetch_recording(rc, args.out, args.name)
        return
    app_cfg = da.load_app_config(cfg["demo_app"])
    if args.no_share:
        app_cfg["server"]["share"] = False
    if args.port is not None:
        app_cfg["server"]["port"] = args.port
    recording = load_shown_recording(cfg, args.recording, args.stub)       # before the models: a bad folder fails at once
    t = time.perf_counter()
    if args.stub:
        from promptrec.experiments.demo_stub import stub_demo
        app_cfg["output"] = {**app_cfg["output"], "dir": cfg["stub"]["output_dir"], "push": False}
        demo = stub_demo(app_cfg["live_demo"], cfg["stub"])
    else:
        demo = ld.LiveDemo(app_cfg["live_demo"])
    log.info("models loaded in %.0f s", time.perf_counter() - t)
    app = da.DemoApp(app_cfg, demo)
    site = Site(cfg, app, recording)
    page = da.build(app_cfg, app)
    da.serve(page, app_cfg, on_launch=site.install, path=cfg["base"].lstrip("/") + "/")


if __name__ == "__main__":
    main()
