"""Drawing and grading with picture tokens (promptrec.experiments.picture_tokens) on tiny random networks."""
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from promptrec.experiments import picture_tokens as X
from promptrec.gen.picture_tokens import draw, new_scheduler
from test_picture_training import _train, cfg, models, recorded, work  # noqa: F401  (fixtures)

E1 = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(1))


class Decoder:
    dtype = torch.float32

    def decode(self, x):
        return SimpleNamespace(sample=torch.nn.functional.interpolate(x[:, :3], scale_factor=8.0))


def close(image, pictures):
    a = np.asarray(image, np.float32)
    d = [float(np.abs(a - np.asarray(p, np.float32)).mean()) for p in pictures]
    return {m: d for m in ("dreamsim", "lpips", "dino", "layout", "clip", "psnr")}


@pytest.fixture()
def bench(cfg, work, recorded):  # noqa: F811
    cfg.update(steps=4, train={**cfg["train"], "updates": 2})
    _train(cfg, work, "ours")
    return X.Bench(cfg, work, "cpu", models(), Decoder(), close)


def test_the_config_is_consistent():
    c = yaml.safe_load(open("configs/picture_tokens.yaml"))
    X.check_conditions(c)
    assert all(a in c["conditions"] and b in c["conditions"] for a, b in c["report"]["pairs"])
    with pytest.raises(ValueError):
        X.check_conditions({"arms": {}, "conditions": {"a": {"weights": "none", "text": "ours", "noise": "read", "scale": 1.0, "guidance": 7.0}}})
    with pytest.raises(ValueError):
        X.check_conditions({"arms": {}, "conditions": {"a": {"weights": "ours", "text": "ours", "noise": "read", "scale": 1.0, "guidance": 7.0}}})


def test_tokens_of_zeros_are_no_tokens(bench):
    tr = bench.tr
    s = lambda: new_scheduler(tr.spec, 4, tr.schedule)                                # noqa: E731
    text = tr.states(["a red house"])
    plain = draw(tr.unet, tr.net, s(), E1, tr.empty, text, None, 1.0, 7.0)
    zero = draw(tr.unet, tr.net, s(), E1, tr.empty, text, torch.zeros(1, 5, 16), 1.0, 7.0)
    some = draw(tr.unet, tr.net, s(), E1, tr.empty, text, torch.ones(1, 5, 16), 1.0, 7.0)
    assert torch.allclose(plain, zero, atol=1e-5) and not torch.allclose(plain, some, atol=1e-3)
    assert tr.net.switch.tokens is None
    # guidance 1 leaves out the plain generator, with the same result
    near = draw(tr.unet, tr.net, s(), E1, tr.empty, text, torch.ones(1, 5, 16), 1.0, 1.0 + 1e-6)
    assert torch.allclose(draw(tr.unet, tr.net, s(), E1, tr.empty, text, torch.ones(1, 5, 16), 1.0, 1), near, atol=1e-4)


def test_weights_are_exchanged(bench):
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    f = bench.features([image])
    c = {"weights": "published", "text": "empty", "scale": 1.0, "guidance": 7.0, "noise": "read"}
    a = bench.draw(c, f, E1, ["x"])
    b = bench.draw({**c, "weights": "ours"}, f, E1, ["x"])
    again = bench.draw(c, f, E1, ["x"])
    assert torch.equal(a, again) and not torch.allclose(a, b, atol=1e-4)
    assert torch.equal(bench.draw({"weights": "none", "text": "empty", "guidance": 7.0, "noise": "read"}, None, E1, ["x"]),
                       draw(bench.tr.unet, bench.tr.net, new_scheduler(bench.tr.spec, 4, bench.tr.schedule), E1, bench.tr.empty, bench.tr.empty, None, 1.0, 7.0))


def test_from_pictures_to_the_report(bench, cfg, work, tmp_path):  # noqa: F811
    data, out, rng = tmp_path / "in", tmp_path / "out", np.random.default_rng(0)
    (data / "images").mkdir(parents=True)
    (data / "captions").mkdir()
    rows = [{"image_id": f"q{i}", "seed": i} for i in range(3)]
    (data / "images.json").write_text(json.dumps(rows))
    for r in rows:
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(data / "images" / f"{r['image_id']}.png")
        (data / "captions" / f"{r['image_id']}.json").write_text(json.dumps({"candidates": ["a", "b"]}))
        X.write_json(out / "kept" / f"{r['image_id']}.json", {"prompt": "a red house"})
    names = ["prompt", "published_low", "ours", "ours_drawn_other_noise"]
    X.cmd_draw(cfg, data, out, work, "cpu", "1/1", names, bench)
    r = X.report(cfg, out)
    assert r["pictures"] == 3 and set(r["means"]) == set(names) and set(r["pairs"]) == {"ours - published_low", "ours - prompt", "ours - ours_drawn_other_noise", "published_low - prompt"}
    a, b = [json.loads((out / n / "q1.json").read_text()) for n in ("ours", "ours_drawn_other_noise")]
    assert a["noise_seed"] == 1 != b["noise_seed"]
    # drawn together or alone, the same picture
    one = {**cfg, "draw_batch": 1}
    shutil.copytree(out / "kept", tmp_path / "one" / "kept")
    X.cmd_draw(one, data, tmp_path / "one", work, "cpu", "1/1", ["ours"], bench)
    p, q = [np.asarray(Image.open(d / "pictures" / "q2" / "ours.png"), np.int16) for d in (out, tmp_path / "one")]
    assert np.abs(p - q).max() <= 1
    X.cmd_draw(cfg, data, out, work, "cpu", "1/1", names, None)                       # nothing left to do: no models are loaded
    longer = {**cfg, "train": {**cfg["train"], "updates": 3}}
    with pytest.raises(SystemExit, match="not finished"):
        X.cmd_draw(longer, data, out, work, "cpu", "1/1", names, None)
    h = json.loads((work / "arms" / "ours" / "history.json").read_text())
    h["history"][-1]["update"] = 99
    (work / "arms" / "ours" / "history.json").write_text(json.dumps(h))
    with pytest.raises(SystemExit):                                                   # other weights must not be mixed in
        X.cmd_draw(cfg, data, out, work, "cpu", "1/1", names, None)
