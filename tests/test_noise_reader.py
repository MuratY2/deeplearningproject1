import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from promptrec.train import noise_reader as N

CFG = yaml.safe_load(open(N.CONFIG))


def pictures(tmp_path, n=6):
    """Latents that hold their seed's noise under a pattern."""
    rows, rng = [{"image_id": f"p{i}", "seed": 100 + i} for i in range(n)], np.random.default_rng(0)
    for name in ("clean", "damaged"):
        (tmp_path / name).mkdir()
        for r in rows:
            np.save(tmp_path / name / f"{r['image_id']}.npy", (0.5 * N.noise_of(r["seed"], (4, 8, 8)) + rng.normal(size=(4, 8, 8))).astype(np.float32))
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    return rows


def test_training_learns_stops_and_goes_on_to_the_same_network(tmp_path):
    pictures(tmp_path)
    cfg = {**CFG, "model": {"width": 8, "dilations": [1], "groups": 4}, "train": {**CFG["train"], "steps": 8, "save_every": 4, "hold_out": 2, "batch": 2}}
    args = dict(rows=tmp_path / "rows.json", latents=[tmp_path / "clean", tmp_path / "damaged"], device="cpu", steps=None)
    N.cmd_train(cfg, SimpleNamespace(out=tmp_path / "whole.pt", **args))
    d = torch.load(tmp_path / "whole.pt", weights_only=True)
    assert d["step"] == 8 and [len(x["held"]) for x in d["log"]] == [2, 2] and d["made_from"]["pictures"] == ["p0", "p1", "p2", "p3"]

    def replace(a, b):  # a session that ends right after the first save
        shutil.move(a, b)
        raise KeyboardInterrupt
    old = N.os.replace
    try:
        N.os.replace = replace
        with pytest.raises(KeyboardInterrupt):
            N.cmd_train(cfg, SimpleNamespace(out=tmp_path / "parts.pt", **args))
    finally:
        N.os.replace = old
    assert torch.load(tmp_path / "parts.pt", weights_only=True)["step"] == 4
    N.cmd_train(cfg, SimpleNamespace(out=tmp_path / "parts.pt", **args))
    a, b = (N.load_reader(tmp_path / f"{x}.pt").state_dict() for x in ("whole", "parts"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    with pytest.raises(SystemExit):
        N.cmd_train({**cfg, "train": {**cfg["train"], "lr": 1.0}}, SimpleNamespace(out=tmp_path / "whole.pt", **args))


def test_reader_keeps_the_shape_and_ignores_brightness_of_the_latent():
    net = N.NoiseReader(**CFG["model"]).eval()
    z = np.random.default_rng(0).normal(size=(4, 16, 16)).astype(np.float32)
    assert net.read(z).shape == z.shape and np.allclose(net.read(z), net.read(3 * z + 1), atol=1e-4)


def test_drawn_damage_stays_in_its_ranges_and_is_known_to_the_damage_code():
    from PIL import Image
    from promptrec.experiments.seed_report import damaged
    rng, im = np.random.default_rng(0), Image.new("RGB", (64, 64), "red")
    seen = set()
    for _ in range(40):
        steps = N.draw_damage(CFG["damage"]["kinds"], rng)
        seen.add(tuple(k for s in steps for k in s))
        assert damaged(im, steps).size == im.size
        for s in steps:
            if "jpeg" in s:
                assert isinstance(s["jpeg"], int) and 8 <= s["jpeg"] <= 90
    assert len(seen) == len(CFG["damage"]["kinds"])


def test_a_network_changes_the_key_of_the_search_and_no_network_does_not(tmp_path):
    from promptrec.gen.seed_search import settings_key
    sc = yaml.safe_load(open(CFG["search"]))
    (tmp_path / "a.pt").write_bytes(b"a")
    assert settings_key(sc) == settings_key({**sc, "reader": None}) == "6d97bbf12778b6ed"
    assert settings_key({**sc, "reader": str(tmp_path / "a.pt")}) != settings_key(sc)
