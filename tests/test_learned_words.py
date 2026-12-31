"""The experiment on learned words (promptrec.experiments.learned_words), on a tiny network and fake scores."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from promptrec.experiments import learned_words as L
from tests.test_known_noise import CFG as NET, net  # noqa: F401  (the tiny network)

CFG = yaml.safe_load(open(L.CONFIG))


class Close:
    """Brighter pictures are 'closer'."""
    def __call__(self, original, pictures):
        v = [float(np.asarray(p, dtype=np.float32).mean()) / 255 for p in pictures]
        return {m: v if m not in ("dreamsim", "lpips") else [1 - x for x in v] for m in ("dreamsim", "lpips", "dino", "layout", "clip")}


@pytest.fixture()
def bench(net, monkeypatch):  # noqa: F811
    from promptrec.gen.known_noise import KnownNoise  # noqa: F401
    cfg = {**CFG, "prompts": 3, "net": NET}
    monkeypatch.setattr(L, "render_prompts", lambda gen, prompts, seed, batch: [Image.new("RGB", (8, 8), (len(p) * 7 % 256,) * 3) for p in prompts])
    noise = lambda seed: torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(int(seed)))   # noqa: E731
    grey = lambda end: Image.new("RGB", (8, 8), (int(end.abs().mean() * 1000) % 256,) * 3)               # noqa: E731
    return SimpleNamespace(cfg=cfg, net=net, gen=None, close=Close(), noise=noise, picture=grey)


def test_settings_are_fair():
    a = CFG["arms"]
    assert a["known"]["rounds"] * a["known"]["steps"] == a["anywhere"]["steps"]                       # as many gradient steps
    assert {k: v for k, v in a["known"].items() if k != "noise"} == {k: v for k, v in a["other_noise"].items() if k != "noise"}
    assert a["known"]["words"] == a["anywhere"]["words"] and a["known"]["lr"] == a["anywhere"]["lr"]
    assert not set(CFG["choose"]) & {CFG["grade"][0]}
    assert len(CFG["net"]["power"]) == 4 and {len(r) for r in CFG["net"]["power"]} == {33}
    named = {x for p in CFG["report"]["pairs"] for x in p}
    assert named <= set(a) | {"start"} and CFG["report"]["reference"] in a


def test_shards_cover_everything_once():
    rows = list(range(7))
    assert sorted(L.shard(rows, "1/2") + L.shard(rows, "2/2")) == rows
    with pytest.raises(ValueError):
        L.shard(rows, "3/2")


def test_every_way_starts_from_the_kept_prompt(bench):
    row, texts = {"image_id": "a", "seed": 11}, ["a red house", "sea", "a very long green tree", "x " * 9, "boat"]
    first = L.start(bench, None, row, texts)
    assert first["prompts"] == texts[:3] and first["prompt"] == texts[first["kept"]] and first["kept"] == L.keep(first["scores"], CFG["choose"])
    z = bench.net.draw(bench.net.states("boat at night"), bench.noise(11))[1]
    arm = {"way": "known", "noise": "read", "words": 2, "rounds": 2, "steps": 3, "lr": .01}
    rec, pictures, words = L.run_arm(bench, arm, None, z, row, first, texts)
    assert len(pictures) == len(rec["rounds"]) == 3 and words[0] is None and words[-1].shape == (2, 16)
    assert rec["prompt"] == first["prompt"] and {r["noise_seed"] for r in rec["rounds"]} == {11} and len(rec["rounds"][1]["losses"]) == 3
    json.dumps(rec)
    other, _, _ = L.run_arm(bench, {**arm, "noise": "other"}, None, z, row, first, texts)
    assert other["rounds"][0]["noise_seed"] != 11
    any_, _, w = L.run_arm(bench, {"way": "anywhere", "noise": "read", "words": 2, "steps": 6, "lr": .01}, None, z, row, first, texts)
    assert len(any_["rounds"]) == 2 and any_["rounds"][0]["latent_error"] == pytest.approx(rec["rounds"][0]["latent_error"]) and w[-1].shape == (2, 16)
    more, p, w = L.run_arm(bench, {"way": "draw", "n": 2}, None, z, row, first, texts)
    assert len(p) == 1 and w is None and more["prompt"] == texts[more["rounds"][0]["place"]]
    with pytest.raises(ValueError):
        L.run_arm(bench, {"way": "draw", "n": 3}, None, z, row, first, texts)


def test_report_compares_the_same_pictures(tmp_path):
    def rec(v):
        return {"rounds": [{"scores": {m: [x] and x for m in CFG["grade"]}} for x in v], "seconds": 2.0}
    for i in range(4):
        L.write_json(tmp_path / "known" / f"p{i}.json", rec([.3, .25, .2 + i / 100]))
        if i < 3:                                               # one picture is not finished in the other arm: left out everywhere
            L.write_json(tmp_path / "anywhere" / f"p{i}.json", rec([.3, .29]))
    r = L.report(CFG, tmp_path)
    assert r["pictures"] == 3 and r["means"]["known"]["dreamsim"] == pytest.approx(.21) and r["means"]["start"]["dreamsim"] == pytest.approx(.3)
    assert r["pairs"]["known - anywhere"]["dreamsim"]["mean"] == pytest.approx(-.08) and r["pairs"]["known - start"]["dreamsim"]["high"] < 0
    assert r["by_round"]["known"]["dreamsim"] == pytest.approx([.3, .25, .21]) and "known - more_prompts" not in r["pairs"]
    with pytest.raises(SystemExit):
        L.report(CFG, tmp_path / "empty")
