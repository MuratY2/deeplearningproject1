import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from test_picture_training import cfg as base_fixture  # noqa: F401
from test_picture_training import models
from test_small_copy import TinyVae, _args, _writer, cfg, work  # noqa: F401

from promptrec.experiments import restore as R
from promptrec.train import forecast as F
from promptrec.train import small_copy as C


@pytest.fixture()
def fitted(cfg, base_fixture, work, tmp_path):                                                   # noqa: F811
    """Tiny networks 1 and 2 and a correction fitted with the forecasts, by the commands; the settings as files."""
    rng = np.random.default_rng(0)
    (work / "pictures").mkdir()
    for i in range(12):
        Image.fromarray(np.kron(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8), np.ones((8, 8, 1), dtype=np.uint8))).save(work / "pictures" / f"p{i}.png")
    cfg["copy"].update(side=[16, 16])
    cfg["words"].update(steps=6)
    cfg["base"] = str(tmp_path / "base.yaml")
    F.cmd_copies(cfg, base_fixture, work, _args(until=2), TinyVae())
    F.cmd_latents(cfg, base_fixture, work, _args(until=2), TinyVae())
    for arm in ("reader", "seen"):
        F.cmd_train(cfg, base_fixture, work, _args(arm=arm, until=20, total=20))
    C.cmd_record(cfg, base_fixture, work, _args(until=5), models(), TinyVae())
    C.cmd_words(cfg, base_fixture, work, _args(), _writer, TinyVae())
    F.cmd_tell(cfg, base_fixture, work, _args(arm="seen", recorded=work), TinyVae())
    C.cmd_follow(cfg, base_fixture, work, _args(arm="untrained", until=5, forecast="seen"), models())
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(base_fixture))))
    (tmp_path / "small.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(cfg))))
    return {"small_copy": str(tmp_path / "small.yaml"), "reader": "forecast_reader.pt", "words_seed": 0, "show_every": 2,
            "widths": {16: {"seen": "forecast_seen.pt", "correction": "arms/untrained/correction.npz"}}}


def _restorer(c, work):                                                                          # noqa: F811
    return R.Restorer(c, "cpu", lambda name: work / name, {"generator": models(), "vae": TinyVae(), "writer": _writer, "enlarge": lambda im: im.resize((64, 64), Image.LANCZOS)})


def test_one_picture_at_a_time_gives_what_the_commands_give(fitted, cfg, base_fixture, work, tmp_path, monkeypatch):             # noqa: F811
    d = tmp_path / "in"
    (d / "images").mkdir(parents=True)
    whole = Image.open(work / "pictures/p3.png")
    whole.save(d / "images/a.png")
    (d / "seeds.json").write_text(json.dumps({"a": 77}))
    F.cmd_tell(cfg, base_fixture, work, _args(arm="seen", data=d))
    C.cmd_words(cfg, base_fixture, work, _args(data=d), _writer)
    C.cmd_draw(cfg, base_fixture, work, _args(arm="untrained", data=d, out=tmp_path / "out", name="x", forecast="seen"), models(), TinyVae())
    told, seen = [], []
    monkeypatch.setattr(F, "seed_of", lambda t, how, tries: told.append(t) or {"seed": 77, "top": [[77, 9.5]]})
    r = _restorer(fitted, work)
    out = r(C.found(whole, 16, 75), lambda *v: seen.append(v))
    assert np.abs(np.asarray(out["picture"], int) - np.asarray(Image.open(tmp_path / "out/x/a.png"), int)).max() <= 1
    assert (out["seed"], out["score"], out["fitted_for"]) == (77, 9.5, 16) and told[0].shape == (4, 8, 8) and out["words"] == json.loads((d / "words.json").read_text())["prompts"]["a"]
    assert [n for n, _ in seen] == ["seed", "enlarged", "words", "forecast", "step 2", "step 4", "picture"] == [*list(out["seconds"])[:4], "step 2", "step 4", "picture"]
    R.save(out, tmp_path / "saved/a", copy=C.found(whole, 16, 75))
    assert sorted(p.name for p in (tmp_path / "saved/a").iterdir()) == ["copy.png", "enlarged.png", "forecast.png", "picture.png", "steps.json"]
    assert json.loads((tmp_path / "saved/a/steps.json").read_text())["words"] == out["words"]


def test_without_a_seed_the_enlarged_copy_is_the_answer(fitted, work, monkeypatch):               # noqa: F811
    monkeypatch.setattr(F, "seed_of", lambda *a: {"seed": None, "top": []})
    r = _restorer(fitted, work)
    copy = C.found(Image.open(work / "pictures/p3.png"), 16, 75)
    out = r(copy)
    assert out["seed"] is None and out["picture"] == out["enlarged"] and "words" not in out and list(out["seconds"]) == ["seed", "enlarged"]
    for bad in (copy.resize((12, 12)), copy.resize((24, 24)), copy.resize((16, 12))):               # narrower or wider than anything fitted, not square
        with pytest.raises(ValueError):
            r(bad)
    torch.save({**torch.load(work / "forecast_seen.pt"), "update": 19}, work / "forecast_seen.pt")   # another network 2 than the correction was fitted with
    with pytest.raises(SystemExit):
        _restorer(fitted, work)


def test_an_original_of_our_own(fitted, cfg, base_fixture, work):                                 # noqa: F811
    """Drawn as the recorded originals were: the same prompt and seed give the recorded picture."""
    row = C.by_people([r for r in json.loads((work / "rows.json").read_text())["rows"] if r["part"] == "train"], cfg)["record"][2]
    z = torch.from_numpy(C.recorded(work)[1]["end"][2:3].astype(np.float32))
    a, b = _restorer(fitted, work).make(row["prompt"], row["seed"]), C.Pictures(base_fixture, "cpu", TinyVae()).decode(z)[0]
    assert np.abs(np.asarray(a, int) - np.asarray(b, int)).max() <= 2


def test_the_settings():
    c = yaml.safe_load(open("configs/restore.yaml"))
    small = C.load_config(c["small_copy"])
    assert list(c["widths"]) == [small["test_copy"]["side"], C.load_config("configs/small_copy_64.yaml")["test_copy"]["side"]]
    assert SimpleNamespace(**c).reader.endswith("forecast_reader.pt") and all(w["seen"].endswith("forecast_seen.pt") for w in c["widths"].values())
