"""Web page of the live demo (configs/demo_app.yaml): the handlers with a fake LiveDemo, the config, and the page."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from promptrec.experiments import demo_app as da
from promptrec.experiments import live_demo as ld
from promptrec.seeds import derive_seed, load_seed_config

APP = "configs/demo_app.yaml"


class FakeDemo:
    """What DemoApp uses of LiveDemo: cfg, seed_cfg, run, save, sheet, render_prompt, push."""

    def __init__(self, fail=None, best_prompt=None, kind="promptminer"):
        self.cfg = {"k": 3, "renders": 4, "max_renders": 20, "input_max_side": 16, "seeds": {"key_chars": 16},
                    "search": {"kind": kind, "rule": {"name": "ucb", "bonus": 0.03}, "mean_pick_min_renders": 2}}
        self.seed_cfg = load_seed_config()
        self.runs, self.renders, self.pushed, self.fail, self.best_prompt = [], [], [], fail, best_prompt
        self.kinds = []

    def run(self, image, renders=None, name=None, search_kind=None):
        """As LiveDemo.run: a race beyond the first k renders returns its mean pick ("a red cat"), whose 3 renders
        were not the closest one when best_prompt is given (closest render on seed index 2)."""
        if self.fail == "run":
            raise RuntimeError("out of memory")
        ld.check_renders(renders, self.cfg["k"], self.cfg["max_renders"])
        kind = self.cfg["search"]["kind"] if search_kind is None else search_kind
        self.runs.append(renders)
        self.kinds.append(search_kind)
        key = ld.image_key(ld.fit_input(image, self.cfg["input_max_side"]), self.cfg["seeds"]["key_chars"])
        best = Image.new("RGB", (8, 8), (200, 0, 0))
        mean_pick = kind == "race" and renders > self.cfg["k"]
        search = None if renders <= self.cfg["k"] else (
            {"kind": "race", "mean_pick": {"prompt": "a red cat", "candidate": 1, "mean": 0.79, "renders": 3}} if kind == "race"
            else {"start": "best_of_top"})
        return {"name": f"{key}_n{renders}", "renders": renders, "seconds": {"a": 1.25, "b": 2.0}, "search_kind": kind,
                "search": search,
                "best": {"prompt": self.best_prompt or "a red cat", "seed": 5, "seed_index": 2 if mean_pick else 0, "score": 0.81234},
                "fresh": {"prompt": "a red cat", "pick": "mean_pick" if mean_pick else "closest_render", "seed": 6, "score": 0.7},
                "images": {"best": best, "fresh": best, "input": image, "first": [best]}}

    def save(self, result, out_dir):
        folder = Path(out_dir) / result["name"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "result.json").write_text(json.dumps(ld.json_part(result)))
        return folder

    def sheet(self, result):
        return Image.new("RGB", (30, 10), "white")

    def render_prompt(self, image, prompt, seed):
        if self.fail == "render":
            raise RuntimeError("generator broke")
        self.renders.append((prompt, seed))
        key = ld.image_key(ld.fit_input(image, self.cfg["input_max_side"]), self.cfg["seeds"]["key_chars"])
        return {"prompt": prompt, "seed": seed, "score": 0.65432, "seconds": 0.5, "image_key": key,
                "generator": {"name": "fake", "size": [8, 8]}, "image": Image.new("RGB", (8, 8), (0, 0, 200))}

    def push(self, out_dir, message="live demo runs"):
        if self.fail == "push":
            raise RuntimeError("no network")
        self.pushed.append(str(out_dir))
        return "repo/live_demo"


def _cfg(tmp_path, **output):
    cfg = da.load_app_config(APP)
    cfg["output"] = {**cfg["output"], "dir": str(tmp_path / "out"), **output}
    return cfg


def _picture(color=(10, 200, 30), size=(12, 20)):
    return Image.new("RGB", size, color)


def test_config():
    cfg = da.load_app_config(APP)
    assert cfg["live_demo"] == "configs/live_demo.yaml" and Path(cfg["live_demo"]).exists()
    assert cfg["generate"]["first_index"] == 1 and cfg["server"]["share"] is True and cfg["output"]["push"] is False
    assert cfg["images"]["format"] == "png"
    demo_cfg = ld.load_config(cfg["live_demo"])
    assert da.renders_slider(demo_cfg) == {"minimum": demo_cfg["k"], "maximum": demo_cfg["max_renders"], "value": demo_cfg["renders"]}
    assert da.launch_kwargs(cfg) == {"share": True, "server_name": cfg["server"]["name"], "server_port": cfg["server"]["port"],
                                     "max_file_size": cfg["server"]["max_file_size"]}
    assert da.queue_kwargs(cfg) == {"max_size": cfg["queue"]["max_size"], "default_concurrency_limit": 1, "api_open": False}


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_config_refuses_index_0_and_bad_values(tmp_path, bad):
    cfg = yaml.safe_load(open(APP))
    cfg["generate"]["first_index"] = bad
    path = tmp_path / "app.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="first_index"):
        da.load_app_config(path)


def test_recover_returns_the_pieces_and_saves(tmp_path):
    demo = FakeDemo()
    app = da.DemoApp(_cfg(tmp_path), demo)
    out = app.recover(_picture(), 5.0)                          # a slider value may arrive as a float
    assert demo.runs == [5] and isinstance(demo.runs[0], int)
    assert out["prompt"] == "a red cat" and out["score"] == 0.812 and out["seconds"] == 3.2
    assert out["best"].getpixel((0, 0)) == (200, 0, 0) and out["sheet"].size == (30, 10)
    folder = Path(out["folder"])
    assert folder.parent == tmp_path / "out" / "recover" and (folder / "result.json").exists()
    assert out["message"] == app.texts["recovered"].format(renders=5, seconds=3.2)
    assert not demo.pushed                                      # push is off by default


def test_recover_tells_when_the_closest_render_had_another_prompt(tmp_path):
    app = da.DemoApp(_cfg(tmp_path), FakeDemo(best_prompt="a red cat, by bob"))
    out = app.recover(_picture(), 4)
    assert out["prompt"] == "a red cat" and "a red cat, by bob" in out["message"]


def test_recover_with_a_race_config(tmp_path):
    """The page keeps the config's kind (run gets no search_kind). Beyond the first renders a race returns its mean
    pick: the text box shows it, the picture and score stay the closest render's, and the message says which is which."""
    demo = FakeDemo(kind="race")
    app = da.DemoApp(_cfg(tmp_path), demo)
    out = app.recover(_picture(), 6)
    assert demo.kinds == [None] and demo.runs == [6]
    assert out["prompt"] == "a red cat" and out["score"] == 0.812 and out["best"].getpixel((0, 0)) == (200, 0, 0)
    assert out["message"] == app.texts["recovered_mean"].format(renders=6, seconds=3.2, pick_renders=3, seed_index=2)
    assert "closest render shown came from it too" in out["message"]
    other = FakeDemo(kind="race", best_prompt="a red cat, by bob")
    out = da.DemoApp(_cfg(tmp_path), other).recover(_picture(), 6)
    assert out["prompt"] == "a red cat" and out["message"] == app.texts["recovered_mean_other"].format(
        renders=6, seconds=3.2, pick_renders=3, seed_index=2, best_prompt="a red cat, by bob")
    assert "a red cat, by bob" in out["message"] and "average" in out["message"]
    # with renders = k a race is the first renders alone: the closest render's prompt, as for PromptMiner
    out = da.DemoApp(_cfg(tmp_path), FakeDemo(kind="race")).recover(_picture(), 3)
    assert out["message"] == app.texts["recovered"].format(renders=3, seconds=3.2)


def test_recover_problems_give_a_message(tmp_path):
    app = da.DemoApp(_cfg(tmp_path), FakeDemo())
    assert app.recover(None, 4) == {"message": app.texts["no_image"]}
    out = app.recover(_picture(), 2)                            # below k: check_renders refuses it
    assert set(out) == {"message"} and "between k" in out["message"]
    out = da.DemoApp(_cfg(tmp_path), FakeDemo(fail="run")).recover(_picture(), 4)
    assert out == {"message": app.texts["failed"].format(error="out of memory")}
    assert not (tmp_path / "out").exists()


def test_generate_counts_the_seed_index_per_image(tmp_path):
    demo, seed_cfg = FakeDemo(), load_seed_config()
    app = da.DemoApp(_cfg(tmp_path), demo)
    a, b = _picture(), _picture((0, 0, 0), (40, 30))
    key_a, key_b = app.image_key(a), app.image_key(b)
    assert key_a == ld.image_key(ld.fit_input(a, 16), 16) and key_a != key_b
    out1, state = app.generate(a, "  my edited prompt ", None)
    assert demo.renders[-1] == ("my edited prompt", derive_seed(seed_cfg, "eval", key_a, 1))       # the text box's prompt
    assert out1["index"] == 1 and out1["seed"] == demo.renders[-1][1] and out1["score"] == 0.654 and state == {"key": key_a, "next": 2}
    out2, state = app.generate(a, "another prompt", state)
    assert out2["index"] == 2 and out2["seed"] == derive_seed(seed_cfg, "eval", key_a, 2) and state["next"] == 3
    out3, state = app.generate(b, "another prompt", state)     # a new picture starts again at first_index
    assert out3["index"] == 1 and out3["seed"] == derive_seed(seed_cfg, "eval", key_b, 1) and state == {"key": key_b, "next": 2}
    out4, _ = app.generate(a, "another prompt", state)
    assert out4["index"] == 1
    # never the run's fresh seed (index 0) nor a search seed
    used = {s for _, s in demo.renders}
    assert derive_seed(seed_cfg, "eval", key_a, 0) not in used and derive_seed(seed_cfg, "search", key_a, 0) not in used
    assert out1["message"] == app.texts["generated_done"].format(seed=out1["seed"], index=1, seconds=0.5)
    # every call is logged: JSON and PNG
    js, png = (Path(f) for f in out1["files"])
    rec = json.loads(js.read_text())
    assert js.parent == tmp_path / "out" / "generate" / key_a and js.name.startswith("1_") and png.with_suffix(".json") == js
    assert rec["prompt"] == "my edited prompt" and rec["seed"] == out1["seed"] and rec["seed_index"] == 1
    assert rec["image_key"] == key_a and rec["score"] == pytest.approx(0.65432) and rec["seconds"] == 0.5 and rec["seed_purpose"] == "eval"
    assert Image.open(png).getpixel((0, 0)) == (0, 0, 200)
    assert len(list((tmp_path / "out" / "generate").rglob("*.json"))) == 4
    assert not list((tmp_path / "out").rglob("*.tmp*"))


def test_generate_problems_give_a_message_and_keep_the_state(tmp_path):
    app = da.DemoApp(_cfg(tmp_path), FakeDemo())
    state = {"key": "abc", "next": 4}
    assert app.generate(None, "a cat", state) == ({"message": app.texts["no_image"]}, state)
    for empty in ("", "   \n", None):
        assert app.generate(_picture(), empty, state) == ({"message": app.texts["no_prompt"]}, state)
    out, st = da.DemoApp(_cfg(tmp_path), FakeDemo(fail="render")).generate(_picture(), "a cat", state)
    assert out == {"message": app.texts["failed"].format(error="generator broke")} and st is state
    assert not (tmp_path / "out").exists()


def test_push_when_the_config_says_so(tmp_path):
    demo = FakeDemo()
    app = da.DemoApp(_cfg(tmp_path, push=True), demo)
    app.recover(_picture(), 4)
    app.generate(_picture(), "a cat", None)
    assert demo.pushed == [str(tmp_path / "out")] * 2
    bad = FakeDemo(fail="push")
    out = da.DemoApp(_cfg(tmp_path, push=True), bad).recover(_picture(), 4)
    assert out["prompt"] == "a red cat" and app.texts["push_failed"].format(error="no network") in out["message"]


# --------------------------------------------------------------------------
# every key of the config is read; no setting is written into the code

class Tracked(dict):
    def __init__(self, d, path, seen):
        super().__init__({k: Tracked(v, f"{path}{k}.", seen) if isinstance(v, dict) else v for k, v in d.items()})
        self.path, self.seen = path, seen

    def __getitem__(self, k):
        self.seen.add(self.path + k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        self.seen.add(self.path + k)
        return super().get(k, default)


def _leaves(d, path=""):
    return {x for k, v in d.items() for x in (_leaves(v, f"{path}{k}.") if isinstance(v, dict) else {path + k})}


def test_every_config_key_is_read(tmp_path, monkeypatch):
    raw = yaml.safe_load(open(APP))
    raw["output"]["dir"] = str(tmp_path / "out")
    seen = set()
    cfg = Tracked(raw, "", seen)
    demo = FakeDemo()
    monkeypatch.setattr(da, "load_app_config", lambda path: cfg)
    monkeypatch.setattr(ld, "LiveDemo", lambda path: demo if path == raw["live_demo"] else None)
    built = {}
    monkeypatch.setattr(da, "build", lambda c, app: built.update(app=app) or "page")
    monkeypatch.setattr(da, "serve", lambda page, c: built.update(page=page))
    da.main(["--config", APP])
    app = built["app"]
    assert built["page"] == "page" and app.demo is demo
    da.page_spec(cfg, demo.cfg), da.launch_kwargs(cfg), da.queue_kwargs(cfg)
    app.recover(None, 4), app.recover(_picture(), 4), app.generate(_picture(), "", None), app.generate(_picture(), "a", None)
    da.DemoApp(cfg, FakeDemo(fail="run")).recover(_picture(), 4)
    da.DemoApp(cfg, FakeDemo(best_prompt="x")).recover(_picture(), 4)
    da.DemoApp(cfg, FakeDemo(kind="race")).recover(_picture(), 4)
    da.DemoApp(cfg, FakeDemo(kind="race", best_prompt="x")).recover(_picture(), 4)
    cfg["output"]["push"] = True
    da.DemoApp(cfg, FakeDemo(fail="push")).recover(_picture(), 4)
    assert _leaves(raw) - seen == set()


def test_no_setting_is_written_into_the_code():
    import ast
    tree = ast.parse(Path(da.__file__).read_text())
    docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))
            and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    consts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and id(n) not in docs]
    strings = [c for c in consts if isinstance(c, str)]
    cfg = yaml.safe_load(open(APP))
    settings = list(cfg["texts"].values()) + [cfg["server"]["max_file_size"], cfg["server"]["name"], cfg["output"]["dir"],
                                              cfg["live_demo"], cfg["texts"]["title"]]
    for v in settings:
        assert not any(v.strip().split("\n")[0][:20] in c for c in strings), v
    numbers = {c for c in consts if isinstance(c, (int, float)) and not isinstance(c, bool)}
    assert numbers <= {0, 1}, numbers                          # 1: CONCURRENCY and the index steps; no other number


# --------------------------------------------------------------------------
# the page (needs gradio)

def test_build_the_page(tmp_path):
    gr = pytest.importorskip("gradio")
    cfg = _cfg(tmp_path)
    demo = FakeDemo()
    page = da.build(cfg, da.DemoApp(cfg, demo))
    assert isinstance(page, gr.Blocks) and page.title == cfg["texts"]["title"] and page.analytics_enabled is False
    fns = {f.api_name: f for f in page.fns.values()}
    assert set(fns) == {"recover", "generate"}
    for f in fns.values():                                      # one queue group, one request at a time
        assert f.concurrency_limit == 1 and f.concurrency_id == da.QUEUE_GROUP and f.queue
    assert page._queue.max_size == cfg["queue"]["max_size"]
    blocks = list(page.blocks.values())
    slider = [b for b in blocks if isinstance(b, gr.Slider)]
    assert len(slider) == 1 and (slider[0].minimum, slider[0].maximum, slider[0].value) == (3, 20, 4)
    buttons = {b.value for b in blocks if isinstance(b, gr.Button)}
    assert buttons == {cfg["texts"]["recover"], cfg["texts"]["generate"]}
    prompt = [b for b in blocks if isinstance(b, gr.Textbox) and b.label == cfg["texts"]["prompt"]]
    assert len(prompt) == 1 and prompt[0].interactive
    images = [b for b in blocks if isinstance(b, gr.Image)]
    assert len(images) == 4 and all(b.format == "png" for b in images)
    # the handlers through the page's functions: a failure skips the outputs instead of clearing them
    rec = fns["recover"].fn(_picture(), 4)
    assert rec[0] == "a red cat" and rec[2] == 0.812 and rec[-1].startswith("Done")
    rec = fns["recover"].fn(None, 4)
    assert rec[-1] == cfg["texts"]["no_image"] and all(x == gr.skip() for x in rec[:-1])
    gen = fns["generate"].fn(_picture(), "a cat", None)
    assert gen[2] == str(demo.renders[-1][1]) and gen[4]["next"] == 2
    gen = fns["generate"].fn(_picture(), "", {"key": "k", "next": 3})
    assert gen[3] == cfg["texts"]["no_prompt"] and gen[4] == {"key": "k", "next": 3} and gen[0] == gr.skip()


class FakePage:
    def __init__(self, share_url):
        self.share_url, self.calls = share_url, []

    def launch(self, **kw):
        self.calls.append(("launch", kw))
        return None, "http://127.0.0.1:7860/", self.share_url

    def block_thread(self):
        self.calls.append(("block", None))

    def close(self):
        self.calls.append(("close", None))


def test_serve_prints_the_links(capsys):
    cfg = da.load_app_config(APP)
    page = FakePage("https://abc.gradio.live")
    da.serve(page, cfg)
    assert page.calls == [("launch", {**da.launch_kwargs(cfg), "prevent_thread_lock": True}), ("block", None), ("close", None)]
    out = capsys.readouterr().out
    assert "public link: https://abc.gradio.live" in out and "Anyone who has this link" in out
    page = FakePage(None)                                       # the public link could not be made: still serves locally
    da.serve(page, cfg)
    out = capsys.readouterr().out
    assert "could not be made" in out and "http://127.0.0.1:7860/" in out and ("block", None) in page.calls
