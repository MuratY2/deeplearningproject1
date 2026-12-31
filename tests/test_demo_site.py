"""Web site of the live demo (configs/demo_site.yaml): the routes on a stub LiveDemo (demo_stub: LiveDemo's own run
with stand-in parts), through FastAPI's test client, and once on the server Gradio launches."""
import io
import json
import re
import threading
import time
from pathlib import Path

import pytest
import yaml
from PIL import Image

from promptrec.experiments import demo_app as da
from promptrec.experiments import demo_site as ds
from promptrec.experiments import live_demo as ld
from promptrec.experiments.demo_stub import stub_demo

pytest.importorskip("fastapi")
from fastapi import FastAPI                                     # noqa: E402
from fastapi.testclient import TestClient                       # noqa: E402

SITE = "configs/demo_site.yaml"
WAIT = 20                                                       # seconds a test waits for a thread at most


def _png(color=(200, 30, 30), size=(40, 30), fmt="PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, fmt)
    return buf.getvalue()


class Made:
    """A site on the stub demo, its DemoApp, and a test client of a FastAPI app with the routes."""

    def __init__(self, tmp_path, site_cfg=None, app_cfg=None):
        cfg = ds.load_site_config(SITE)
        cfg["stub"].update(sample_seconds=0, render_seconds=0, size=32)
        cfg["thumbs"]["size"] = 16
        for k, v in (site_cfg or {}).items():
            cfg[k] = {**cfg[k], **v} if isinstance(v, dict) else v
        acfg = da.load_app_config(cfg["demo_app"])
        acfg["output"] = {**acfg["output"], "dir": str(tmp_path / "out"), "push": False}
        for k, v in (app_cfg or {}).items():
            acfg[k] = {**acfg[k], **v}
        self.cfg, self.app_cfg = cfg, acfg
        self.demo = stub_demo(acfg["live_demo"], cfg["stub"])
        self.app = da.DemoApp(acfg, self.demo)
        self.site = ds.Site(cfg, self.app)
        self.api = FastAPI()
        self.site.install(self.api)
        self.client = TestClient(self.api)
        self.base = cfg["base"]

    def post(self, data=None, renders="8", name="a.png", media="image/png"):
        files = {} if data is None else {"image": (name, data, media)}
        return self.client.post(f"{self.base}/api/recover", files=files, data={} if renders is None else {"renders": renders})

    def events(self, job, last=None):
        """Every event of the job's stream (the stream ends when the job is finished) and the raw lines."""
        headers = {} if last is None else {"Last-Event-ID": str(last)}
        with self.client.stream("GET", f"{self.base}/api/events/{job}", headers=headers) as r:
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
            lines = list(r.iter_lines())
        ids = [int(x[4:]) for x in lines if x.startswith("id: ")]
        evs = [json.loads(x[6:]) for x in lines if x.startswith("data: ")]
        assert len(ids) == len(evs)
        return ids, evs, lines

    def get(self, url):
        """A URL of an answer (relative to the page) fetched as the page would."""
        return self.client.get(f"{self.base}/{url}")

    def ask_render(self, job, prompt=None):
        body = {"job": job} if prompt is None else {"job": job, "prompt": prompt}
        return self.client.post(f"{self.base}/api/render", json=body)

    def render(self, job, prompt=None):
        """A render on a new seed, asked for and polled (as the page does) until it is done or failed."""
        r = self.ask_render(job, prompt)
        assert r.status_code == 202, r.text
        state = r.json()
        _wait(lambda: self.get(state["poll"]).json()["status"] in ("done", "error"), "the render")
        return self.get(state["poll"]).json()


@pytest.fixture
def made(tmp_path):
    m = Made(tmp_path)
    yield m
    m.site.close()


def _wait(cond, what):
    t = time.monotonic()
    while not cond():
        if time.monotonic() - t > WAIT:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.01)


def _types(job, made):
    made.site.flush()
    return [e["type"] for e in made.site.job(job).events]


# --------------------------------------------------------------------------
# settings

def test_config():
    cfg = ds.load_site_config(SITE)
    app_cfg = da.load_app_config(cfg["demo_app"])
    demo_cfg = ld.load_config(app_cfg["live_demo"])
    for r in cfg["renders"]["choices"]:
        assert ld.check_renders(r, demo_cfg["k"], demo_cfg["max_renders"]) == r
    assert cfg["renders"]["default"] in cfg["renders"]["choices"] and demo_cfg["k"] in cfg["renders"]["choices"]
    assert cfg["base"] == "/site" and set(cfg["upload"]["formats"]) <= set(ds.MEDIA)
    assert ds.parse_size(app_cfg["server"]["max_file_size"]) == 20 * 1024 * 1024
    assert ds.human_size(20 * 1024 * 1024) == "20 MB" and ds.human_size(1536) == "1536 B" and ds.human_size(2048) == "2 KB"


def test_sizes_are_read_as_gradio_reads_them():
    gr_utils = pytest.importorskip("gradio.utils")
    for size in ("20mb", "1 KB", "3gb", "512b", 777):
        assert ds.parse_size(size) == gr_utils._parse_file_size(size), size
    for bad in ("20", "mb", "-1mb", "1.5mb", "3 parsecs", 0, True):
        with pytest.raises(ValueError):
            ds.parse_size(bad)


@pytest.mark.parametrize("change, match", [
    ({"base": "/site/"}, "base"), ({"base": "site"}, "base"), ({"base": "/../x"}, "base"),
    ({"renders": {"choices": [], "default": 8}}, "choices"),
    ({"renders": {"choices": [8, 16], "default": 32}}, "default"),
    ({"renders": {"choices": [8, 2.5], "default": 8}}, "choices"),
    ({"upload": {"formats": ["PNG", "GIF"]}}, "formats"),
    ({"pictures": {"format": "BMP"}}, "pictures.format"),
    ({"queue": {"max_waiting": 0}}, "queue.max_waiting"),
    ({"events": {"poll_seconds": 0}}, "poll_seconds"),
    ({"render": {"poll_ms": 0}}, "poll_ms"),
    ({"display": {"quality": 0}}, "display.quality"),
    ({"display": {"max_side": -5}}, "display.max_side"),
])
def test_bad_config_stops(tmp_path, change, match):
    raw = yaml.safe_load(open(SITE))
    for k, v in change.items():
        raw[k] = {**raw[k], **v} if isinstance(v, dict) else v
    path = tmp_path / "site.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=match):
        ds.load_site_config(path)


def test_render_choices_must_fit_the_demo(tmp_path):
    with pytest.raises(ValueError, match="renders.choices"):
        Made(tmp_path, site_cfg={"renders": {"choices": [4, 8], "default": 8}})      # k = 8


def test_every_setting_is_used():
    """Every key of demo_site.yaml is read by the code (hints go to the page whole, as /api/info)."""
    raw = yaml.safe_load(open(SITE))
    code = "".join(Path(m.__file__).read_text() for m in (ds, __import__("promptrec.experiments.demo_stub", fromlist=["x"]),
                                                           __import__("promptrec.experiments.demo_recording", fromlist=["x"])))
    for top, v in raw.items():
        assert f'"{top}"' in code, top
        if isinstance(v, dict) and top != "hints":
            for key in v:
                assert f'"{key}"' in code, f"{top}.{key}"


# --------------------------------------------------------------------------
# the page and its files

def test_page_and_static_files(made):
    r = made.client.get(made.base, follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "site/"             # relative: holds behind a proxy
    r = made.client.get(made.base + "/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html") and "<main>" in r.text
    assert "default-src 'none'" in r.headers["content-security-policy"]
    for name, media in (("app.js", "javascript"), ("style.css", "text/css")):
        r = made.client.get(f"{made.base}/{name}")
        assert r.status_code == 200 and media in r.headers["content-type"], name
    files = ds.page_files()
    fonts = {f"fonts/ibm-plex-sans-latin-{w}-normal.woff2" for w in (400, 600)}
    assert set(files) == {"index.html", "app.js", "style.css", "fonts/OFL-IBM-Plex-Sans.txt"} | fonts
    for name in fonts:
        r = made.client.get(f"{made.base}/{name}")
        assert r.status_code == 200 and r.headers["content-type"] == "font/woff2" and r.content[:4] == b"wOF2", name
        assert name.split("/")[1] in files["style.css"][0].decode(), name                 # the page uses each font
    assert "font-src 'self' data:" in made.client.get(made.base + "/").headers["content-security-policy"]
    page = files["index.html"][0].decode() + files["app.js"][0].decode() + files["style.css"][0].decode()
    assert not re.search(r"(?:src|href)=\"(?:https?:)?//|https?://", page)              # no outside requests
    assert not re.search(r"(?:src|href)=\"/|fetch\(\"/|EventSource\(`/", page)          # relative addresses only
    assert "EventSource" in files["app.js"][0].decode()


def test_info(made):
    info = made.client.get(f"{made.base}/api/info").json()
    assert info["renders"] == made.cfg["renders"] and info["method"] == {
        "candidates": 16, "k": 8, "search_kind": "race", "rule": {"name": "ucb", "bonus": 0.03}, "mean_pick_min_renders": 2}
    assert info["generator"] == {"name": made.demo.cfg["generator"], "size": [32, 32]}
    assert info["upload"]["max_bytes"] == 20 * 1024 * 1024 and info["upload"]["max_size"] == "20 MB"
    assert info["queue"] == {"max_waiting": made.cfg["queue"]["max_waiting"], "waiting": 0, "running": False,
                             "renders_max_waiting": made.cfg["render"]["max_waiting"], "renders_waiting": 0}
    assert info["render"] == {"poll_ms": made.cfg["render"]["poll_ms"], "max_prompt_chars": made.cfg["render"]["max_prompt_chars"]}
    assert info["display"] == {"max_side": 32}                  # null: the generator's size
    assert info["hints"]["seconds"] == {"8": 60, "32": 125, "48": 170}
    assert info["hardware"] == made.cfg["texts"]["stub_hardware"]                  # the stub claims no GPU and no CLIP
    assert info["score"] == {"name": made.cfg["stub"]["score_name"], "model": made.demo.cfg["clip"]["model"]}
    assert ds.hardware({"proposer": "cpu", "render": "cpu"}) == "CPU"
    assert info["recording"] is False


# --------------------------------------------------------------------------
# a whole job

def test_a_whole_job(made, tmp_path):
    r = made.post(_png(), renders="16")
    assert r.status_code == 202
    ans = r.json()
    job = ans["job"]
    assert ans == {"job": job, "status": "queued", "position": 0, "events": f"api/events/{job}",
                   "input": {"url": f"api/image/{job}/input_view", "download": f"api/image/{job}/input"}}
    assert len(job) >= 20 and re.fullmatch(r"[A-Za-z0-9_-]+", job)
    ids, evs, lines = made.events(job)
    assert lines[0] == f"retry: {made.cfg['events']['retry_ms']}" and ids == list(range(len(evs)))
    kinds = [e["type"] for e in evs]
    k, n = 8, 16
    assert kinds == (["queued", "started", "candidates"] + ["render"] * k + ["scores"] + ["render"] * (n - k)
                     + ["search_end", "final", "result"])
    assert evs[0] == {"type": "queued", "position": 0} and evs[1] == {"type": "started", "renders": n}
    cands = evs[2]
    assert len(cands["candidates"]) == 16 and len(cands["captions"]) == 16 and cands["k"] == k and cands["search_kind"] == "race"
    renders = [e for e in evs if e["type"] == "render"]
    assert [e["number"] for e in renders] == list(range(1, n + 1))
    assert [e["candidate"] for e in renders[:k]] == list(range(k)) and all(e["score"] is None for e in renders[:k])
    assert all(isinstance(e["score"], float) for e in renders[k:]) and all(isinstance(e["seed"], str) for e in renders)
    assert all(e["prompt"] == cands["candidates"][e["candidate"]] for e in renders)
    assert evs[3 + k]["numbers"] == list(range(1, k + 1))
    for e in renders:                                           # every thumbnail is there, small, a JPEG
        img = made.get(e["thumb"])
        assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
        assert max(Image.open(io.BytesIO(img.content)).size) <= made.cfg["thumbs"]["size"]
    res = evs[-1]
    assert res["renders"] == n and res["search_kind"] == "race" and res["pick"] == "mean_pick"
    for pic, size in ((res["best"], (32, 32)), (res["fresh"], (32, 32)), (res["input"], (40, 30))):
        _check_pair(made, pic, size, side=32)                  # display: at most the generator's size (32 here)
    assert made.get(res["sheet"]).headers["content-type"] == "image/png"               # download only; not shown
    for which in ("best", "fresh"):                             # the final event names the same two pictures
        assert {x: evs[-2][which][x] for x in ("url", "download")} == {x: res[which][x] for x in ("url", "download")}
    assert set(evs[-2]["best"]) == {"prompt", "seed", "seed_index", "score", "score_rendered_again", "url", "download"}
    assert evs[-3]["best"]["seed"] == res["best"]["seed"]
    # the same as LiveDemo.run on that picture without a callback (the stub is deterministic)
    plain = made.demo.run(Image.open(io.BytesIO(_png())).convert("RGB"), renders=n)
    assert res["prompt"] == plain["fresh"]["prompt"] and res["best"]["prompt"] == plain["best"]["prompt"]
    assert res["best"]["seed"] == str(plain["best"]["seed"]) and res["best"]["score"] == plain["best"]["score"]
    assert res["fresh"]["seed"] == str(plain["fresh"]["seed"]) and res["fresh"]["score"] == plain["fresh"]["score"]
    assert made.get(res["best"]["download"]).content == ds.encode(plain["images"]["best"], "PNG")
    # the run is saved as on the Gradio page
    assert (tmp_path / "out" / "recover" / plain["name"] / "result.json").exists()


def _check_pair(made, pic, size, side=None):
    """A picture of an answer: the display copy (JPEG, longer side at most `side`) and the PNG download, both loading."""
    view, png = made.get(pic["url"]), made.get(pic["download"])
    assert view.status_code == png.status_code == 200
    assert view.headers["content-type"] == "image/jpeg" and png.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(png.content)).size == size
    shown = Image.open(io.BytesIO(view.content))
    assert shown.format == "JPEG" and shown.size == (size if side is None else
                                                     tuple(round(x * min(1, side / max(size))) for x in size))
    assert pic["url"] == pic["download"] + "_view"


def test_display_copies_follow_the_settings(tmp_path):
    made = Made(tmp_path, site_cfg={"display": {"max_side": 20, "quality": 50}})
    try:
        job = made.post(_png(size=(40, 30)), renders="8").json()
        res = made.events(job["job"])[1][-1]
        _check_pair(made, res["input"], (40, 30), side=20)
        _check_pair(made, res["best"], (32, 32), side=20)
        _check_pair(made, made.render(job["job"]), (32, 32), side=20)
        assert job["input"] == res["input"]
    finally:
        made.site.close()


def test_late_connection_and_reconnect_replay_the_events(made):
    job = made.post(_png(), renders="8").json()["job"]
    _, first, _ = made.events(job)
    _, again, _ = made.events(job)                              # a late client: everything from the start
    assert again == first
    ids, rest, _ = made.events(job, last=5)                     # a reconnect: what it has not seen
    assert ids[0] == 6 and rest == first[6:]
    r = made.client.get(f"{made.base}/api/events/{job}", headers={"Last-Event-ID": str(len(first) - 1)})
    assert r.status_code == 204                                 # finished and seen: the browser stops reconnecting
    ids, evs, _ = made.events(job, last="nonsense")
    assert evs == first


def test_render_on_a_new_seed(made):
    """New seeds of a job count up in order (eval index 1, 2, 3), with the returned or the edited prompt."""
    from promptrec.seeds import derive_seed
    job = made.post(_png(), renders="8").json()["job"]
    res = made.events(job)[1][-1]
    key = made.app.image_key(Image.open(io.BytesIO(_png())).convert("RGB"))
    seed = lambda i: str(derive_seed(made.demo.seed_cfg, "eval", key, i))
    out = made.render(job)
    assert set(out) == {"render", "status", "poll", "prompt", "seed", "index", "score", "seconds", "message", "url", "download"}
    assert out["status"] == "done" and out["poll"] == f"api/render/{out['render']}"
    assert out["index"] == 1 and out["seed"] == seed(1) and out["prompt"] == res["prompt"]
    assert out["download"].endswith("/new1")
    _check_pair(made, out, (32, 32))
    out2 = made.render(job, "  a red square  ")
    assert out2["index"] == 2 and out2["seed"] == seed(2) and out2["prompt"] == "a red square"     # edited text
    out3 = made.render(job, "   ")
    assert out3["index"] == 3 and out3["seed"] == seed(3) and out3["prompt"] == res["prompt"]      # empty: returned
    assert len({out["render"], out2["render"], out3["render"]}) == 3
    assert made.get(out["poll"]).json() == out                   # a finished render stays readable


def test_a_render_waits_for_a_running_job_and_goes_before_waiting_jobs(made):
    """Asked for while a job runs, a render waits (no refusal), then runs before a job that was queued before it."""
    done = made.post(_png((5, 5, 5)), renders="8").json()["job"]
    made.events(done)
    order, gate = [], threading.Event()
    real_run, real_prompt = made.demo.run, made.demo.render_prompt

    def run(image, **kw):
        order.append(("job", image.getpixel((0, 0))))
        gate.wait(WAIT)
        return real_run(image, **kw)

    def render_prompt(image, prompt, seed):
        order.append(("render", image.getpixel((0, 0))))
        return real_prompt(image, prompt, seed)
    made.demo.run, made.demo.render_prompt = run, render_prompt
    a = made.post(_png((1, 0, 0)), renders="8").json()["job"]
    _wait(lambda: order == [("job", (1, 0, 0))], "job a to run")
    b = made.post(_png((2, 0, 0)), renders="8").json()
    assert b["position"] == 1
    asked = made.ask_render(done)
    assert asked.status_code == 202
    state = asked.json()
    assert state["status"] == "queued" and state["position"] == 1          # behind the running job only
    assert made.ask_render(done).json()["render"] == state["render"]       # one pending render per job
    assert made.ask_render(done, "another prompt").json()["render"] == state["render"]
    made.site.flush()
    assert [e["position"] for e in made.site.job(b["job"]).events if e["type"] == "queued"] == [1, 2]   # b moved back
    info = made.client.get(f"{made.base}/api/info").json()["queue"]
    assert (info["waiting"], info["renders_waiting"], info["running"]) == (1, 1, True)
    time.sleep(0.2)
    assert made.get(state["poll"]).json()["status"] == "queued"            # a running job is not interrupted
    gate.set()
    _wait(lambda: made.get(state["poll"]).json()["status"] == "done", "the render")
    assert made.events(b["job"])[1][-1]["type"] == "result" and made.events(a)[1][-1]["type"] == "result"
    assert order == [("job", (1, 0, 0)), ("render", (5, 5, 5)), ("job", (2, 0, 0))]
    assert made.get(state["poll"]).json()["index"] == 1 and made.render(done)["index"] == 2


def test_render_line_full_and_unknown_render(tmp_path):
    made = Made(tmp_path, site_cfg={"render": {"max_waiting": 1}})
    try:
        jobs = []
        for i in range(3):
            jobs.append(made.post(_png((i, 9, 9)), renders="8").json()["job"])
            made.events(jobs[-1])
        with made.app.lock:                                     # as if the Gradio page had the models
            first = made.ask_render(jobs[0]).json()
            _wait(lambda: made.get(first["poll"]).json()["status"] == "running", "the first render to be taken")
            second = made.ask_render(jobs[1])
            assert second.status_code == 202 and second.json()["position"] == 1
            full = made.ask_render(jobs[2])
            assert full.status_code == 503 and full.json() == {"status": "busy", "message": made.cfg["texts"]["render_busy"]}
            assert made.ask_render(jobs[0]).json()["render"] == first["render"]   # running: the same render back
            assert made.ask_render(jobs[1]).json()["render"] == second.json()["render"]
        for st in (first, second.json()):
            _wait(lambda: made.get(st["poll"]).json()["status"] == "done", "the renders")
        assert made.ask_render(jobs[2]).status_code == 202                       # room again
        for bad in ("x" * 22, "..", first["render"] + "x"):
            r = made.get(f"api/render/{bad}")
            assert r.status_code == 404 and r.json()["status"] in ("unknown_render", "not_found"), bad
    finally:
        made.site.close()


def test_renders_are_dropped_with_their_job(tmp_path):
    made = Made(tmp_path, site_cfg={"jobs": {"keep_finished": 1}})
    try:
        a = made.post(_png((1, 2, 3)), renders="8").json()["job"]
        made.events(a)
        out = made.render(a)
        b = made.post(_png((3, 2, 1)), renders="8").json()["job"]
        made.events(b)
        made.site.flush()
        assert made.get(out["poll"]).status_code == 404 and made.get(out["download"]).status_code == 404
    finally:
        made.site.close()


# --------------------------------------------------------------------------
# one at a time: the FIFO and the lock shared with the Gradio page

def test_queue_waits_in_order_and_says_busy_when_full(tmp_path):
    made = Made(tmp_path, site_cfg={"queue": {"max_waiting": 2}, "events": {"keep_alive_seconds": 0.05, "poll_seconds": 0.01}})
    order = []
    real = made.demo.run

    def run(image, **kw):
        order.append(image.getpixel((0, 0)))
        return real(image, **kw)
    made.demo.run = run
    try:
        made.app.lock.acquire()                                 # as if the Gradio page were running a request
        a = made.post(_png((1, 0, 0)), renders="8").json()
        _wait(lambda: "waiting" in _types(a["job"], made), "job a to wait for the lock")
        lines = []
        reader = threading.Thread(target=lambda: lines.extend(made.events(a["job"])[2]))
        reader.start()
        b = made.post(_png((2, 0, 0)), renders="8").json()
        c = made.post(_png((3, 0, 0)), renders="8").json()
        assert (a["position"], b["position"], c["position"]) == (0, 1, 2)
        full = made.post(_png((4, 0, 0)), renders="8")
        assert full.status_code == 503 and full.json() == {"status": "busy", "message": made.cfg["texts"]["busy"]}
        info = made.client.get(f"{made.base}/api/info").json()["queue"]
        assert info == {"max_waiting": 2, "waiting": 2, "running": True, "renders_max_waiting": 5, "renders_waiting": 0}
        time.sleep(0.2)
        assert order == []                                      # nothing ran while the lock was held
    finally:
        made.app.lock.release()
    try:
        for j in (a, b, c):
            assert made.events(j["job"])[1][-1]["type"] == "result"
        reader.join(WAIT)
        assert order == [(1, 0, 0), (2, 0, 0), (3, 0, 0)]       # first in, first out
        assert ": keep-alive" in lines                          # the waiting stream stayed alive
        evs_c = [e for e in made.events(c["job"])[1] if e["type"] == "queued"]
        assert [e["position"] for e in evs_c] == [2, 1]         # moved up when b started
        assert made.post(_png((5, 0, 0)), renders="8").status_code == 202       # room again
    finally:
        made.site.close()


def test_the_gradio_handlers_and_the_site_share_one_lock(made):
    gr = pytest.importorskip("gradio")
    page = da.build(made.app_cfg, made.app)
    fns = {f.api_name: f for f in page.fns.values()}
    gate, busy, most = threading.Event(), [0], [0]
    real_render = made.demo.gen.render

    def slow_render(prompt, seed):                              # every render of a site job waits for the gate
        busy[0] += 1
        most[0] = max(most[0], busy[0])
        try:
            gate.wait(WAIT)
            return real_render(prompt, seed)
        finally:
            busy[0] -= 1

    made.demo.gen.render = slow_render
    job = made.post(_png(), renders="8").json()["job"]
    _wait(lambda: "candidates" in _types(job, made), "the site job to start rendering")
    done = {}

    def gradio_recover():
        done["recover"] = fns["recover"].fn(Image.open(io.BytesIO(_png((9, 9, 9)))).convert("RGB"), 8)

    def gradio_generate():
        done["generate"] = fns["generate"].fn(Image.open(io.BytesIO(_png((9, 9, 9)))).convert("RGB"), "a cat", None)

    threads = [threading.Thread(target=gradio_recover), threading.Thread(target=gradio_generate)]
    for t in threads:
        t.start()
    time.sleep(0.3)
    assert not done and "result" not in _types(job, made)       # the page's requests wait for the site's job
    gate.set()
    for t in threads:
        t.join(WAIT)
    assert done["recover"][0] and done["generate"][3].startswith("Rendered")
    assert made.events(job)[1][-1]["type"] == "result" and most[0] == 1      # never two renders at once
    # and the other way round: while the page holds the lock, a site render waits its turn, then is made
    with made.app.lock:
        state = made.ask_render(job).json()
        time.sleep(0.2)
        assert made.get(state["poll"]).json()["status"] in ("queued", "running")
    _wait(lambda: made.get(state["poll"]).json()["status"] == "done", "the render after the page let go")
    # a site render holds the lock: a Gradio handler waits for it
    gen_gate, real_prompt = threading.Event(), made.demo.render_prompt
    made.demo.render_prompt = lambda *a: (gen_gate.wait(WAIT), real_prompt(*a))[1]
    state = made.ask_render(job).json()
    _wait(lambda: made.get(state["poll"]).json()["status"] == "running", "the site render to run")
    late = threading.Thread(target=lambda: done.update(again=fns["generate"].fn(
        Image.open(io.BytesIO(_png((9, 9, 9)))).convert("RGB"), "a cat", None)))
    late.start()
    time.sleep(0.2)
    assert "again" not in done
    gen_gate.set()
    late.join(WAIT)
    assert done["again"][3].startswith("Rendered") and made.get(state["poll"]).json()["status"] == "done"


# --------------------------------------------------------------------------
# what the routes refuse

def test_bad_render_counts(made):
    for bad in ("7", "100", "8.0", "abc", "", " ", "-8", "1e1"):
        r = made.post(_png(), renders=bad)
        assert r.status_code == 400 and r.json()["status"] == "bad_renders", bad
        assert "8, 16, 32, 48" in r.json()["message"]
    assert made.post(_png(), renders=None).json()["status"] == "bad_renders"
    assert made.post(None, renders="8").json()["status"] in ("no_file", "bad_request")
    assert not made.site._jobs


def test_too_large_and_not_a_picture(tmp_path):
    made = Made(tmp_path, site_cfg={"upload": {"max_pixels": 2000}}, app_cfg={"server": {"max_file_size": "4kb"}})
    try:
        big = made.post(b"\x89PNG" + bytes(5000), renders="8")
        assert big.status_code == 413 and big.json() == {"status": "too_large", "message": "The picture is too large (at most 4 KB)."}
        r = made.client.post(f"{made.base}/api/recover", content=b"x" * (4096 + 65536 + 1),
                             headers={"content-type": "multipart/form-data; boundary=x"})
        assert r.status_code == 413                             # refused by its length, before it is read
        boundary = "b0undary"

        def multipart(data: bytes) -> bytes:
            return (f"--{boundary}\r\nContent-Disposition: form-data; name=\"renders\"\r\n\r\n8\r\n--{boundary}\r\n"
                    f"Content-Disposition: form-data; name=\"image\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n"
                    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()

        def chunked(body: bytes):                               # no Content-Length: the body is counted as it comes
            return made.client.post(f"{made.base}/api/recover", content=iter([body[i:i + 1000] for i in range(0, len(body), 1000)]),
                                    headers={"content-type": f"multipart/form-data; boundary={boundary}"})
        r = chunked(multipart(bytes(4096 + 65536 + 1)))
        assert r.status_code == 413 and r.json()["status"] == "too_large"
        r = chunked(multipart(_png()))
        assert r.status_code == 202
        made.events(r.json()["job"])
        for data, name, media in ((b"just some text", "a.png", "image/png"), (_png(fmt="GIF"), "a.gif", "image/gif"),
                                  (_png()[:40], "cut.png", "image/png"), (b"<svg xmlns='http://www.w3.org/2000/svg'/>", "a.svg", "image/svg+xml")):
            r = made.post(data, renders="8", name=name, media=media)
            assert r.status_code == 415 and r.json()["status"] == "not_image", name
        r = made.post(_png(size=(60, 40)), renders="8")         # 2400 pixels
        assert r.status_code == 413 and r.json()["status"] == "too_many_pixels"
        ok = made.post(_png(size=(40, 30), fmt="JPEG"), renders="8", name="lies.png", media="image/png")
        assert ok.status_code == 202                            # judged by its content, not its name or type
        r = made.client.post(f"{made.base}/api/recover", data={"renders": "8"},
                             headers={"content-type": "application/x-www-form-urlencoded"})
        assert r.status_code == 400
        assert list(made.site._jobs)[-1] == ok.json()["job"] and made.events(ok.json()["job"])[1][-1]["type"] == "result"
    finally:
        made.site.close()


def test_unknown_jobs_and_names(made):
    job = made.post(_png(), renders="8").json()["job"]
    made.events(job)
    for url in (f"api/events/{'x' * 22}", f"api/image/{'x' * 22}/input", "api/events/..", "api/image/../input"):
        r = made.get(url)
        assert r.status_code == 404, url
    r = made.client.post(f"{made.base}/api/render", json={"job": "nope"})
    assert r.status_code == 404 and r.json() == {"status": "unknown_job", "message": made.cfg["texts"]["unknown_job"]}
    for bad in ({"job": 5}, {"job": job, "prompt": 5}, {"job": job, "seed": 1}, ["x"]):
        assert made.client.post(f"{made.base}/api/render", json=bad).status_code == 400, bad
    r = made.client.post(f"{made.base}/api/render", content=b"not json", headers={"content-type": "application/json"})
    assert r.status_code == 400
    long = "a" * (made.cfg["render"]["max_prompt_chars"] + 1)
    r = made.client.post(f"{made.base}/api/render", json={"job": job, "prompt": long})
    assert r.status_code == 400 and r.json()["status"] == "prompt_too_long"


def test_no_request_reaches_the_file_system(made):
    job = made.post(_png(), renders="8").json()["job"]
    made.events(job)
    secret = Path(ds.__file__).read_bytes()
    names = ["../../../../etc/passwd", "..%2F..%2Fetc%2Fpasswd", "%2e%2e%2f%2e%2e%2fdemo_site.py", "..", ".", "",
             "input/../best", "/etc/passwd", "%00", "input%00.png", "r1.jpg", "INPUT", "input ", "__init__.py",
             "..%5c..%5cdemo_site.py", "pictures", "events"]
    own = {data for data, _ in made.site.job(job).pictures.values()}
    for name in names:
        r = made.client.get(f"{made.base}/api/image/{job}/{name}")
        # the client itself folds "input/../best" into "best": then the answer is the job's own picture, nothing else
        assert r.status_code in (400, 404, 405) or (r.status_code == 200 and r.content in own), (name, r.status_code)
        assert b"root:" not in r.content and secret[:200] not in r.content
    for name in ("../experiments/demo_site.py", "..%2Fexperiments%2Fdemo_site.py", "%2e%2e/__init__.py", "__init__.py",
                 "static", "static%2Fapp.js", "../../../configs/demo_site.yaml", ".hidden", "fonts",
                 "fonts/..%2Fapp.js", "fonts/..%2F..%2F__init__.py", "fonts/.hidden", "fonts%2F..%2Fapp.js"):
        r = made.client.get(f"{made.base}/{name}")
        assert r.status_code in (400, 404, 405), (name, r.status_code)
        assert secret[:200] not in r.content and b"demo_app:" not in r.content
    assert made.get(f"api/image/{job}/input").status_code == 200   # the job's own names still work


def test_render_before_the_result_and_a_failed_job(made):
    gate = threading.Event()
    real = made.demo.gen.render
    made.demo.gen.render = lambda p, s: (gate.wait(WAIT), real(p, s))[1]
    job = made.post(_png(), renders="8").json()["job"]
    r = made.ask_render(job)
    assert r.status_code == 409 and r.json()["status"] == "not_finished"
    gate.set()
    made.events(job)

    def broken(*a, **k):
        raise RuntimeError("out of memory")
    made.demo.run = broken
    job = made.post(_png((0, 0, 9)), renders="8").json()["job"]
    evs = made.events(job)[1]
    assert evs[-1] == {"type": "error", "message": made.app_cfg["texts"]["failed"].format(error="out of memory")}
    assert made.client.post(f"{made.base}/api/render", json={"job": job}).status_code == 409


def test_only_the_last_finished_jobs_are_kept(tmp_path):
    made = Made(tmp_path, site_cfg={"jobs": {"keep_finished": 2}})
    try:
        jobs = []
        for i in range(4):
            jobs.append(made.post(_png((i, 1, 1)), renders="8").json()["job"])
            made.events(jobs[-1])
        made.site.flush()
        assert list(made.site._jobs) == jobs[2:]
        assert made.get(f"api/events/{jobs[0]}").status_code == 404
        assert made.get(f"api/image/{jobs[0]}/input").status_code == 404
        assert made.get(f"api/image/{jobs[3]}/input").status_code == 200
    finally:
        made.site.close()


# --------------------------------------------------------------------------
# the server Gradio launches, and the command

def test_routes_on_the_launched_gradio_server(made):
    pytest.importorskip("gradio")
    import httpx
    page = da.build(made.app_cfg, made.app)
    app, local_url, share_url = page.launch(share=False, server_name="127.0.0.1", prevent_thread_lock=True, quiet=True)
    try:
        assert share_url is None
        made.site.install(app)
        with httpx.Client(base_url=local_url.rstrip("/") + made.base + "/", timeout=WAIT) as c:
            assert c.get("").status_code == 200 and "<main>" in c.get("").text
            assert c.get("api/info").json()["method"]["k"] == 8
            r = c.post("api/recover", files={"image": ("a.png", _png(), "image/png")}, data={"renders": "8"})
            assert r.status_code == 202
            job = r.json()["job"]
            with c.stream("GET", f"api/events/{job}") as s:
                evs = [json.loads(x[6:]) for x in s.iter_lines() if x.startswith("data: ")]
            assert evs[-1]["type"] == "result" and c.get(evs[-1]["best"]["url"]).status_code == 200
        assert httpx.get(local_url, timeout=WAIT).status_code == 200            # the Gradio page is still there
    finally:
        page.close()


def test_serve_command(tmp_path, monkeypatch, capsys):
    got = {}

    def fake_serve(page, cfg, on_launch=None, path=""):
        got.update(page=page, cfg=cfg, on_launch=on_launch, path=path)
    monkeypatch.setattr(da, "serve", fake_serve)
    monkeypatch.setattr(da, "build", lambda cfg, app: ("page", app))
    monkeypatch.setattr(ld.LiveDemo, "__init__", lambda self, path: pytest.fail("--stub must not load the models"))
    ds.main(["serve", "--stub", "--no-share", "--port", "7999"])
    cfg = got["cfg"]
    site_cfg = ds.load_site_config(SITE)
    assert cfg["server"]["share"] is False and cfg["server"]["port"] == 7999 and got["path"] == "site/"
    assert cfg["output"]["dir"] == site_cfg["stub"]["output_dir"] and cfg["output"]["push"] is False
    site = got["on_launch"].__self__
    assert isinstance(site, ds.Site) and site.app is got["page"][1]
    assert da.load_app_config(site_cfg["demo_app"])["server"]["share"] is True              # the file is unchanged
    with pytest.raises(SystemExit):
        ds.main([])


def test_serve_prints_the_site_link(capsys):
    class Page:
        def launch(self, **kw):
            return "app", "http://127.0.0.1:7860/", "https://abc.gradio.live"

        def block_thread(self):
            pass

        def close(self):
            pass
    seen = []
    da.serve(Page(), da.load_app_config("configs/demo_app.yaml"), on_launch=seen.append, path="site/")
    out = capsys.readouterr().out
    assert seen == ["app"] and "local address: http://127.0.0.1:7860/site/" in out
    assert "public link: https://abc.gradio.live/site/" in out and "Anyone who has this link" in out
