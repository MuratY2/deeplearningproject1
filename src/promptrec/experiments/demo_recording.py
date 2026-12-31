"""Recordings of the demo site: one real run of the page, kept so the page can play it with no GPU. Settings: block
`recording` of configs/demo_site.yaml. The commands are those of demo_site:

    python -m promptrec.experiments.demo_site record --url http://127.0.0.1:7860/site/ --image a.png \\
        [--renders 32] [--new-seeds 2] --name knight_n32 --out <folder>
    python -m promptrec.experiments.demo_site bundle --recording <folder> --out demo.html
    python -m promptrec.experiments.demo_site push-recording --recording <folder>
    python -m promptrec.experiments.demo_site fetch-recording --out <folder>

record is a plain HTTP client of the site's public routes (the standard library's urllib, nothing else): it reads
api/info, posts the picture as the page does, reads the event stream to its end and keeps every event with the
seconds since the job was accepted, downloads every picture the page shows (thumbnails and JPEG display copies, not
the PNG downloads or the overview sheet), then asks for renders on a new seed one after another, polling as the page
does. The folder it writes (in a temporary folder, then renamed) holds recording.json and the pictures:

  format        number of this layout (recording.format)
  name          the recording's name
  recorded_at   UTC time the recording was finished (ISO 8601, "Z")
  info          the answer of api/info when the recording started (hardware, generator, method, score)
  renders       the number of renders asked for
  replay        {"speeds", "default"}: the replay speeds the page offers
  accepted      {"status", "position", "input": {"url": file}}: the answer to the upload, without the job id
  events        [{"t": seconds since accepted, "event": the event as the stream sent it}], in order
  new_seeds     [{"asked": seconds, "states": [{"t": seconds, "state": render state}]}], one per render on a new seed;
                a state is kept when it differs from the one before; the last one is "done"
  files         {file name: {"size", "sha256"}} for every picture of the folder

In an event or a state a picture's "url" (and a render's "thumb") is the file name in the folder; "download" (PNG
links), the result's "sheet" and a render state's "render" and "poll" (they carry ids) are left out, so the file holds
no job id, render id or token. `served` turns the names into the site's URLs (api/recording/file/<name>); `bundle`
writes one HTML file with everything inlined, which plays the recording from disk with no request at all.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import mimetypes
import re
import secrets
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("promptrec.demo_recording")
FILE = "recording.json"
PICTURE_KEYS = ("url", "thumb")                 # the keys of events and states that hold a picture
DROPPED = ("download", "sheet", "render", "poll")   # keys that carry ids, or name files the page does not show
TERMINAL = ("result", "error")
NAME_RE = re.compile(r"[A-Za-z0-9_-]+\.(?:jpg|png|webp)")
RECORDING_NAME_RE = re.compile(r"[A-Za-z0-9_-]+")      # a recording's name is a folder name on the Hub
EXT = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
MEDIA = {v: k for k, v in EXT.items()}
FILE_ROUTE = "api/recording/file/"              # the site's route of a recording's pictures (relative to the page)
STYLE_TAG = '<link rel="stylesheet" href="style.css">'
SCRIPT_TAG = '<script src="app.js" defer></script>'
FONT_URL = re.compile(r'url\("(fonts/[A-Za-z0-9_.-]+)"\)')
# the bundle may load nothing at all: everything it shows is in the file
BUNDLE_CSP = ("default-src 'none'; img-src data:; font-src data:; style-src 'unsafe-inline'; "
              "script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'")


def check_config(rc: dict) -> None:
    for key in ("format", "renders", "timeout_seconds", "reconnects", "default_speed"):
        x = rc[key]
        if isinstance(x, bool) or not isinstance(x, (int, float)) or x <= 0:
            raise ValueError(f"recording.{key} must be a number > 0, not {x!r}")
    if rc["new_seeds"] is None or isinstance(rc["new_seeds"], bool) or not isinstance(rc["new_seeds"], int) or rc["new_seeds"] < 0:
        raise ValueError(f"recording.new_seeds must be a whole number >= 0, not {rc['new_seeds']!r}")
    if not rc["speeds"] or rc["default_speed"] not in rc["speeds"]:
        raise ValueError(f"recording.default_speed {rc['default_speed']!r} is not one of recording.speeds {rc['speeds']!r}")
    for key in ("name", "hub_dir", "local_dir"):
        if not isinstance(rc[key], str) or not rc[key].strip("/"):
            raise ValueError(f"recording.{key} must be a non-empty text, not {rc[key]!r}")


def map_pictures(obj, fn):
    """A copy of obj with fn applied to every picture value (keys PICTURE_KEYS)."""
    if isinstance(obj, dict):
        return {k: fn(v) if k in PICTURE_KEYS and isinstance(v, str) else map_pictures(v, fn) for k, v in obj.items()}
    if isinstance(obj, list):
        return [map_pictures(x, fn) for x in obj]
    return obj


def picture_names(obj) -> set[str]:
    seen: set[str] = set()
    map_pictures(obj, lambda v: seen.add(v) or v)
    return seen


def _drop(obj):
    if isinstance(obj, dict):
        return {k: _drop(v) for k, v in obj.items() if k not in DROPPED}
    if isinstance(obj, list):
        return [_drop(x) for x in obj]
    return obj


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------
# a plain HTTP client of the site

class SiteClient:
    """The site's public routes over HTTP (urllib). `base`: the page's address, e.g. http://127.0.0.1:7860/site/."""

    def __init__(self, base: str, timeout: float):
        self.base = base if base.endswith("/") else base + "/"
        self.timeout = timeout

    def url(self, path: str) -> str:
        return urllib.parse.urljoin(self.base, path)

    def _open(self, req: urllib.request.Request) -> tuple[int, bytes, str]:
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, r.read(), r.headers.get("content-type", "")
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers.get("content-type", "")

    def get(self, path: str) -> tuple[int, bytes, str]:
        return self._open(urllib.request.Request(self.url(path)))

    def json(self, path: str, body: dict | None = None) -> tuple[int, dict]:
        if body is None:
            req = urllib.request.Request(self.url(path))
        else:
            req = urllib.request.Request(self.url(path), data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
        status, data, _ = self._open(req)
        return status, json.loads(data)

    def post_picture(self, path: str, fields: dict[str, str], name: str, filename: str, data: bytes,
                     media: str) -> tuple[int, dict]:
        """A multipart form as the page's FormData sends it: the text fields and one file."""
        boundary = "----promptrec" + secrets.token_hex(12)
        parts = []
        for k, v in fields.items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                     f"Content-Type: {media}\r\n\r\n".encode() + data + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        req = urllib.request.Request(self.url(path), data=b"".join(parts), method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        status, body, _ = self._open(req)
        return status, json.loads(body)

    def events(self, path: str, reconnects: int):
        """The job's events in order, as dicts; reconnects a dropped stream with Last-Event-ID (as a browser does)
        and ends after a terminal event or when the server answers 204 (nothing more to send)."""
        last, tries = None, 0
        while True:
            headers = {"Accept": "text/event-stream"}
            if last is not None:
                headers["Last-Event-ID"] = str(last)
            try:
                with urllib.request.urlopen(urllib.request.Request(self.url(path), headers=headers),
                                            timeout=self.timeout) as r:
                    if r.status == 204:
                        return
                    ev_id, data = None, []
                    for raw in r:
                        line = raw.decode("utf-8").rstrip("\r\n")
                        if line.startswith("id:"):
                            ev_id = int(line[3:].strip())
                        elif line.startswith("data:"):
                            data.append(line[5:].lstrip(" "))
                        elif line == "" and data:
                            event = json.loads("\n".join(data))
                            last, data = ev_id, []
                            yield event
                            if event["type"] in TERMINAL:
                                return
                return                                          # the server closed a finished stream
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"the event stream answered {e.code}: {e.read()[:200]!r}") from None
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                tries += 1
                if tries > reconnects:
                    raise RuntimeError(f"the event stream dropped {tries} times (last: {e})") from None
                log.warning("event stream dropped (%s); reconnecting after event %s", e, last)
                time.sleep(1)


class _Pictures:
    """Downloads the pictures an answer names into `folder`, once each; maps their URLs to file names."""

    def __init__(self, client: SiteClient, folder: Path):
        self.client, self.folder = client, folder
        self.names: dict[str, str] = {}                 # URL -> file name
        self.files: dict[str, dict] = {}                # file name -> size, sha256

    def __call__(self, url: str) -> str:
        if url in self.names:
            return self.names[url]
        status, data, media = self.client.get(url)
        media = media.split(";")[0].strip()
        if status != 200 or media not in EXT:
            raise RuntimeError(f"the picture {url} answered {status} ({media})")
        name = url.rstrip("/").rsplit("/", 1)[-1] + EXT[media]
        if not NAME_RE.fullmatch(name) or name in self.files:
            raise RuntimeError(f"the picture {url} has no usable file name ({name!r})")
        (self.folder / name).write_bytes(data)
        self.names[url], self.files[name] = name, {"size": len(data), "sha256": _sha256(data)}
        return name


def record(base_url: str, image: str | Path, renders: int, new_seeds: int, name: str, out: str | Path,
           rc: dict, events_cfg: dict) -> Path:
    """Records one run of the site at `base_url` (see the module text). `rc`: block `recording`; `events_cfg`: block
    `events` (the client's read timeout must be above the keep-alive interval). Returns the recording's folder."""
    if rc["timeout_seconds"] <= events_cfg["keep_alive_seconds"]:
        raise ValueError("recording.timeout_seconds must be longer than events.keep_alive_seconds")
    out, image = Path(out), Path(image)
    if not RECORDING_NAME_RE.fullmatch(name):
        raise ValueError(f"--name {name!r}: letters, digits, _ and - only")
    if out.exists():
        raise FileExistsError(f"{out} exists already; choose another --out (a recording is never overwritten)")
    client = SiteClient(base_url, rc["timeout_seconds"])
    status, info = client.json("api/info")
    if status != 200:
        raise RuntimeError(f"api/info answered {status}")
    if renders not in info["renders"]["choices"]:
        raise ValueError(f"--renders {renders} is not one of the site's choices {info['renders']['choices']}")
    data = image.read_bytes()
    media = mimetypes.guess_type(image.name)[0] or "application/octet-stream"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.tmp-{secrets.token_hex(4)}"
    tmp.mkdir()
    try:
        status, accepted = client.post_picture("api/recover", {"renders": str(renders)}, "image", image.name, data, media)
        t0 = time.monotonic()
        if status != 202:
            raise RuntimeError(f"the upload was refused ({status}): {accepted.get('message')}")
        ids = {accepted["job"]}
        pictures = _Pictures(client, tmp)

        def keep(obj):
            return map_pictures(_drop(obj), pictures)

        events = []
        for ev in client.events(accepted["events"], rc["reconnects"]):
            events.append({"t": round(time.monotonic() - t0, 3), "event": keep(ev)})
            log.info("%7.2f s  %s", events[-1]["t"], ev["type"])
        if not events or events[-1]["event"]["type"] != "result":
            last = events[-1]["event"] if events else {}
            raise RuntimeError(f"the run did not end with a result: {last.get('message', last.get('type'))}")
        seeds = []
        for i in range(new_seeds):
            asked = time.monotonic() - t0
            status, state = client.json("api/render", {"job": accepted["job"]})
            if status != 202:
                raise RuntimeError(f"the render on a new seed was refused ({status}): {state.get('message')}")
            ids.add(state["render"])
            states = [{"t": round(time.monotonic() - t0, 3), "state": keep(state)}]
            while state["status"] in ("queued", "running"):
                time.sleep(info["render"]["poll_ms"] / 1000)
                status, state = client.json(state["poll"])
                if status != 200:
                    raise RuntimeError(f"the render's state answered {status}: {state.get('message')}")
                kept = keep(state)
                if kept != states[-1]["state"]:
                    states.append({"t": round(time.monotonic() - t0, 3), "state": kept})
            if state["status"] != "done":
                raise RuntimeError(f"the render on a new seed failed: {state.get('message')}")
            seeds.append({"asked": round(asked, 3), "states": states})
            log.info("new seed %d: %s", i + 1, state.get("score"))
        rec = {"format": rc["format"], "name": name,
               "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "info": info, "renders": renders,
               "replay": {"speeds": list(rc["speeds"]), "default": rc["default_speed"]},
               "accepted": keep({k: accepted[k] for k in ("status", "position", "input")}),
               "events": events, "new_seeds": seeds,
               "files": dict(sorted(pictures.files.items()))}
        text = json.dumps(rec, indent=1, ensure_ascii=False)
        for secret in ids:
            if secret in text:
                raise RuntimeError("an id of the job or of a render is still in the recording")
        if "api/" in text:
            raise RuntimeError("a URL of the site is still in the recording")
        (tmp / FILE).write_text(text + "\n", encoding="utf-8")
        load_recording(tmp, rc["format"])                       # what was written reads back
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    log.info("recorded %d events, %d new seeds, %d pictures into %s", len(events), len(seeds), len(pictures.files), out)
    return out


# --------------------------------------------------------------------------
# reading, serving, bundling

class Recording:
    """A recording read from its folder and checked: `data` (recording.json) and `files` {name: (bytes, media)}."""

    def __init__(self, folder: Path, data: dict, files: dict[str, tuple[bytes, str]]):
        self.folder, self.data, self.files = folder, data, files

    @property
    def name(self) -> str:
        return self.data["name"]


def load_recording(folder: str | Path, fmt: int) -> Recording:
    """Reads and checks a recording folder: its format, every listed file (name, size, sha256), and that every
    picture the events name is listed. Only the listed files are read (nothing else of the folder is ever served)."""
    folder = Path(folder)
    data = json.loads((folder / FILE).read_text(encoding="utf-8"))
    if data.get("format") != fmt:
        raise ValueError(f"{folder}: recording format {data.get('format')!r}, this code reads {fmt}")
    for key in ("name", "recorded_at", "info", "renders", "replay", "accepted", "events", "new_seeds", "files"):
        if key not in data:
            raise ValueError(f"{folder}: recording.json has no {key!r}")
    if not isinstance(data["name"], str) or not RECORDING_NAME_RE.fullmatch(data["name"]):
        raise ValueError(f"{folder}: {data['name']!r} is not a recording's name (letters, digits, _ and - only)")
    files = {}
    for name, meta in data["files"].items():
        if not NAME_RE.fullmatch(name):
            raise ValueError(f"{folder}: {name!r} is not a recording's file name")
        raw = (folder / name).read_bytes()
        if len(raw) != meta["size"] or _sha256(raw) != meta["sha256"]:
            raise ValueError(f"{folder}: {name} does not match its size or sha256 in {FILE}")
        files[name] = (raw, MEDIA[name[name.rindex("."):]])
    missing = picture_names(data) - set(files)
    if missing:
        raise ValueError(f"{folder}: the events name pictures that are not listed: {sorted(missing)}")
    return Recording(folder, data, files)


def served(rec: Recording) -> dict:
    """recording.json with every picture's file name turned into the site's URL of it (relative to the page)."""
    return map_pictures(rec.data, lambda name: FILE_ROUTE + name)


def _data_uri(data: bytes, media: str) -> str:
    return f"data:{media};base64,{base64.b64encode(data).decode()}"


def _script_json(obj) -> str:
    """JSON that may stand inside <script>: every "<" is written as its escape (the same text to JSON.parse), so no
    text of a prompt can end the element or open a comment in it."""
    return json.dumps(obj, ensure_ascii=False).replace("<", "\\u003c")


def bundle(rec: Recording, page: dict[str, tuple[bytes, str]], out: str | Path) -> Path:
    """One self-contained HTML file: the page (`page`: demo_site.page_files()) with its CSS and script inlined, the
    fonts as data: URIs, recording.json unchanged in <script type="application/json" id="recording-data"> and its
    pictures as data: URIs in id="recording-files". It opens from disk and makes no request."""
    html, css, js = (page[n][0].decode("utf-8") for n in ("index.html", "style.css", "app.js"))
    for tag in (STYLE_TAG, SCRIPT_TAG, "</body>", '<meta charset="utf-8">'):
        if html.count(tag) != 1:
            raise ValueError(f"index.html must hold {tag!r} exactly once (the bundle replaces it)")

    def font(m):
        name = m.group(1)
        if name not in page:
            raise ValueError(f"style.css names {name}, which is not one of the page's files")
        return f'url("{_data_uri(*page[name])}")'
    css = FONT_URL.sub(font, css)
    if "url(" in FONT_URL.sub("", css).replace('url("data:', ""):
        raise ValueError("style.css refers to a file the bundle cannot inline")
    if "</script" in js.lower() or "</style" in css.lower():
        raise ValueError("app.js or style.css holds a closing tag; it cannot be inlined")
    pictures = {name: _data_uri(data, media) for name, (data, media) in rec.files.items()}
    html = html.replace('<meta charset="utf-8">',
                        f'<meta charset="utf-8">\n<meta http-equiv="Content-Security-Policy" content="{BUNDLE_CSP}">')
    html = html.replace(STYLE_TAG, f"<style>\n{css}\n</style>").replace(SCRIPT_TAG, "")
    html = html.replace("</body>",
                        f'<script type="application/json" id="recording-data">{_script_json(rec.data)}</script>\n'
                        f'<script type="application/json" id="recording-files">{_script_json(pictures)}</script>\n'
                        f"<script>\n{js}\n</script>\n</body>")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp-{secrets.token_hex(4)}")
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(out)
    log.info("bundled %s (%d pictures, %.1f MB) into %s", rec.name, len(pictures), out.stat().st_size / 1e6, out)
    return out


# --------------------------------------------------------------------------
# the Hub (results repo, folder <hub_dir>/<name>/)

def hub_path(rc: dict, name: str) -> str:
    return f"{rc['hub_dir'].strip('/')}/{name}"


def push_recording(folder: str | Path, rc: dict) -> str:
    from promptrec.hub import load_hub_config, repo_id, upload_folder_retrying
    rec = load_recording(folder, rc["format"])                  # only a whole, checked recording goes up
    hub = load_hub_config()
    repo, path = repo_id(hub, "results"), hub_path(rc, rec.name)
    upload_folder_retrying(hub, folder_path=str(rec.folder), path_in_repo=path, repo_id=repo, repo_type="dataset",
                           allow_patterns=[FILE, *rec.files], commit_message=f"{path}: demo site recording")
    log.info("pushed %s to %s/%s", rec.folder, repo, path)
    return path


def fetch_recording(rc: dict, out: str | Path, name: str | None = None) -> Recording:
    """Downloads the recording `name` (default recording.name) from the Hub results repo into `out` (the recording's
    folder; replaced only once the new copy is whole and checked) and returns it."""
    from huggingface_hub import snapshot_download

    from promptrec.hub import load_hub_config, repo_id
    name = name or rc["name"]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.tmp-{secrets.token_hex(4)}"
    try:
        snapshot_download(repo_id(load_hub_config(), "results"), repo_type="dataset",
                          allow_patterns=[f"{hub_path(rc, name)}/*"], local_dir=str(tmp))
        got = tmp / hub_path(rc, name)
        load_recording(got, rc["format"])
        old = out.parent / f".{out.name}.old-{secrets.token_hex(4)}"
        if out.exists():
            out.rename(old)
        got.rename(out)
        shutil.rmtree(old, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log.info("fetched recording %s into %s", name, out)
    return load_recording(out, rc["format"])
