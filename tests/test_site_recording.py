"""Recordings of the demo site (demo_recording): record a run of a stub site over real HTTP (the plain urllib
client), read and check the folder, bundle it into one self-contained HTML file, and serve it on the site's routes."""
import hashlib
import io
import json
import re
import socket
import threading
import time
from pathlib import Path

import pytest
from PIL import Image

from promptrec.experiments import demo_app as da
from promptrec.experiments import demo_recording as dr
from promptrec.experiments import demo_site as ds
from promptrec.experiments.demo_stub import stub_demo

pytest.importorskip("fastapi")
uvicorn = pytest.importorskip("uvicorn")
from fastapi import FastAPI                                     # noqa: E402
from fastapi.testclient import TestClient                       # noqa: E402

SITE = "configs/demo_site.yaml"
WAIT = 30


def _site(tmp_path, recording=None):
    cfg = ds.load_site_config(SITE)
    cfg["stub"].update(sample_seconds=0, render_seconds=0, size=32)
    cfg["thumbs"]["size"] = 16
    cfg["render"]["poll_ms"] = 20
    acfg = da.load_app_config(cfg["demo_app"])
    acfg["output"] = {**acfg["output"], "dir": str(tmp_path / "out"), "push": False}
    app = da.DemoApp(acfg, stub_demo(acfg["live_demo"], cfg["stub"]))
    site = ds.Site(cfg, app, recording)
    api = FastAPI()
    site.install(api)
    return cfg, site, api


class Served:
    """The site's app on a real local HTTP server (a thread), so the recorder talks HTTP as it would to a real one."""

    def __init__(self, api):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        t = time.monotonic()
        while not self.server.started:
            assert time.monotonic() - t < WAIT, "the test server did not start"
            time.sleep(0.02)
        self.url = f"http://127.0.0.1:{self.port}/site/"

    def close(self):
        self.server.should_exit = True
        self.thread.join(WAIT)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """One recording of an 8-render stub run with one render on a new seed (made once for the module)."""
    tmp = tmp_path_factory.mktemp("rec")
    cfg, site, api = _site(tmp)
    served = Served(api)
    image = tmp / "in.png"
    Image.new("RGB", (40, 30), (200, 30, 30)).save(image)
    try:
        folder = dr.record(served.url, image, 8, 1, "test_run", tmp / "recording", cfg["recording"], cfg["events"])
    finally:
        served.close()
        site.close()
    return cfg, folder


def test_record_writes_a_whole_recording(recorded):
    cfg, folder = recorded
    data = json.loads((folder / dr.FILE).read_text())
    assert set(data) == {"format", "name", "recorded_at", "info", "renders", "replay", "accepted", "events", "new_seeds", "files"}
    assert data["format"] == cfg["recording"]["format"] and data["name"] == "test_run" and data["renders"] == 8
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", data["recorded_at"])
    assert data["replay"] == {"speeds": cfg["recording"]["speeds"], "default": cfg["recording"]["default_speed"]}
    assert data["info"]["hardware"] == cfg["texts"]["stub_hardware"] and data["info"]["renders"] == cfg["renders"]
    types = [e["event"]["type"] for e in data["events"]]
    assert types[0] == "queued" and types[-1] == "result" and "error" not in types
    assert types.index("started") < types.index("candidates") < types.index("render") < types.index("scores") \
        < types.index("search_end") < types.index("final") < types.index("result")
    times = [e["t"] for e in data["events"]]
    assert times == sorted(times) and times[0] >= 0
    renders = [e["event"] for e in data["events"] if e["event"]["type"] == "render"]
    assert [r["number"] for r in renders] == list(range(1, 9)) and all(r["thumb"] == f"r{r['number']}.jpg" for r in renders)
    result = data["events"][-1]["event"]
    assert "sheet" not in result and "download" not in result["best"] and result["best"]["url"] == "best_view.jpg"
    assert data["accepted"] == {"status": "queued", "position": 0, "input": {"url": "input_view.jpg"}}
    (seed,) = data["new_seeds"]
    states = [s["state"] for s in seed["states"]]
    assert states[-1]["status"] == "done" and states[-1]["url"] == f"new{states[-1]['index']}_view.jpg" and seed["asked"] <= seed["states"][0]["t"]
    assert all("render" not in s and "poll" not in s and "download" not in s for s in states)
    # every picture the page shows is there with its hash, and only those (no PNG downloads)
    assert dr.picture_names(data) == set(data["files"])
    for name, meta in data["files"].items():
        raw = (folder / name).read_bytes()
        assert name.endswith(".jpg") and len(raw) == meta["size"] and hashlib.sha256(raw).hexdigest() == meta["sha256"]
    assert sorted(p.name for p in folder.iterdir()) == sorted([dr.FILE, *data["files"]])
    text = (folder / dr.FILE).read_text()
    assert "api/" not in text and "http" not in text
    assert not list(folder.parent.glob(".recording.tmp-*"))          # the temporary folder was renamed


def test_record_never_overwrites(recorded, tmp_path):
    cfg, folder = recorded
    with pytest.raises(FileExistsError):
        dr.record("http://127.0.0.1:9/site/", "x.png", 8, 0, "again", folder, cfg["recording"], cfg["events"])


def test_load_recording_checks_every_file(recorded, tmp_path):
    cfg, folder = recorded
    rec = dr.load_recording(folder, cfg["recording"]["format"])
    assert rec.name == "test_run" and set(rec.files) == set(rec.data["files"])
    import shutil
    bad = tmp_path / "bad"
    shutil.copytree(folder, bad)
    (bad / "r1.jpg").write_bytes(b"not the same")
    with pytest.raises(ValueError, match="sha256"):
        dr.load_recording(bad, cfg["recording"]["format"])
    (bad / "r1.jpg").write_bytes((folder / "r1.jpg").read_bytes())
    dr.load_recording(bad, cfg["recording"]["format"])
    data = json.loads((folder / dr.FILE).read_text())
    data["files"]["../../etc/passwd.jpg"] = {"size": 1, "sha256": "0"}
    (bad / dr.FILE).write_text(json.dumps(data))
    with pytest.raises(ValueError, match="file name"):
        dr.load_recording(bad, cfg["recording"]["format"])
    with pytest.raises(ValueError, match="format"):
        dr.load_recording(folder, cfg["recording"]["format"] + 1)


def test_bundle_is_one_file_that_loads_nothing(recorded, tmp_path):
    cfg, folder = recorded
    out = tmp_path / "demo.html"
    ds.main(["bundle", "--recording", str(folder), "--out", str(out)])
    assert [p.name for p in tmp_path.iterdir()] == ["demo.html"]
    html = out.read_text()
    assert not re.search(r"https?://", html)
    tags = re.findall(r"<(\w+)[^>]*\s(?:src|href)\s*=\s*\"([^\"]*)\"", html)
    assert all(tag == "a" or value.startswith("data:") for tag, value in tags), tags
    assert not re.search(r"url\((?!\"data:)", html)                 # fonts inlined
    assert html.count("data:font/woff2;base64,") == 2
    assert "<script src=" not in html and "<link" not in html
    assert "Content-Security-Policy" in html and "default-src 'none'" in html
    for word in ("alert(", "confirm(", "prompt("):
        assert word not in html.replace('$("prompt")', "")
    data = json.loads(re.search(r'<script type="application/json" id="recording-data">(.*?)</script>', html, re.S).group(1))
    assert data == json.loads((folder / dr.FILE).read_text())     # the recording inside equals the folder's
    files = json.loads(re.search(r'<script type="application/json" id="recording-files">(.*?)</script>', html, re.S).group(1))
    assert set(files) == set(data["files"]) and all(v.startswith("data:image/jpeg;base64,") for v in files.values())


def test_recording_routes(recorded, tmp_path):
    cfg, folder = recorded
    rec = dr.load_recording(folder, cfg["recording"]["format"])
    _, site, api = _site(tmp_path, rec)
    try:
        c = TestClient(api)
        r = c.get("/site/api/recording")
        assert r.status_code == 200
        got = r.json()
        assert c.get("/site/api/info").json()["recording"] is True
        assert got == dr.served(rec) and got["events"][-1]["event"]["best"]["url"] == "api/recording/file/best_view.jpg"
        for name, (raw, media) in rec.files.items():
            p = c.get(f"/site/{dr.FILE_ROUTE}{name}")
            assert p.status_code == 200 and p.content == raw and p.headers["content-type"] == media
        for name in ("recording.json", "..%2Frecording.json", "../recording.json", "r1", ".hidden.jpg", "%2e%2e%2fr1.jpg",
                     "nothere.jpg", "%2e%2e", ""):
            p = c.get(f"/site/{dr.FILE_ROUTE}{name}")
            assert p.status_code in (404, 405) or (p.status_code == 200 and p.content in {v[0] for v in rec.files.values()}), name
            assert b'"format"' not in p.content
        # the client itself folds "file/.." into api/recording: then the answer is that route's own JSON, nothing else
        p = c.get(f"/site/{dr.FILE_ROUTE}..")
        assert p.status_code == 404 or p.json() == got
    finally:
        site.close()
    _, site, api = _site(tmp_path)
    try:
        c = TestClient(api)
        assert c.get("/site/api/recording").status_code == 404
        assert c.get(f"/site/{dr.FILE_ROUTE}r1.jpg").status_code == 404
    finally:
        site.close()


def test_serve_without_a_recording_still_starts(monkeypatch, tmp_path):
    cfg = ds.load_site_config(SITE)

    def broken(*a, **k):
        raise OSError("no network")
    monkeypatch.setattr(dr, "fetch_recording", broken)
    assert ds.load_shown_recording(cfg, None, stub=False) is None
    assert ds.load_shown_recording(cfg, None, stub=True) is None
    with pytest.raises(FileNotFoundError):
        ds.load_shown_recording(cfg, str(tmp_path / "missing"), stub=True)       # a folder given must be there


def test_push_and_fetch_use_the_results_repo(recorded, monkeypatch, tmp_path):
    cfg, folder = recorded
    rc = cfg["recording"]
    import promptrec.hub as hub
    sent = {}
    monkeypatch.setattr(hub, "upload_folder_retrying", lambda h, **kw: sent.update(kw))
    path = dr.push_recording(folder, rc)
    assert path == f"{rc['hub_dir']}/test_run" and sent["path_in_repo"] == path and sent["repo_type"] == "dataset"
    assert sent["repo_id"] == hub.repo_id(hub.load_hub_config(), "results") and sent["folder_path"] == str(folder)
    import huggingface_hub
    import shutil

    def fake_download(repo, repo_type, allow_patterns, local_dir):
        assert repo == sent["repo_id"] and repo_type == "dataset" and allow_patterns == [f"{path}/*"]
        shutil.copytree(folder, Path(local_dir) / path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    out = tmp_path / "fetched"
    rec = dr.fetch_recording(rc, out, "test_run")
    assert rec.data == json.loads((folder / dr.FILE).read_text()) and [p.name for p in tmp_path.iterdir()] == ["fetched"]


def test_script_json_keeps_no_angle_bracket_and_reads_back():
    from promptrec.experiments.demo_recording import _script_json
    obj = {"prompt": "a </script><!-- <script> b", "n": [1, "x<y"]}
    text = _script_json(obj)
    assert "<" not in text and json.loads(text) == obj


def test_recording_name_must_be_a_plain_name(tmp_path):
    from promptrec.experiments import demo_recording as dr
    rc = {"timeout_seconds": 60, "format": 1}
    with pytest.raises(ValueError, match="letters, digits"):
        dr.record("http://127.0.0.1:9/site/", tmp_path / "a.png", 8, 0, "../x", tmp_path / "out", rc, {"keep_alive_seconds": 15})
    folder = tmp_path / "rec"
    folder.mkdir()
    data = {"format": 1, "name": "a/b", "recorded_at": "", "info": {}, "renders": 8, "replay": {}, "accepted": {},
            "events": [], "new_seeds": [], "files": {}}
    (folder / "recording.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="not a recording's name"):
        dr.load_recording(folder, 1)
