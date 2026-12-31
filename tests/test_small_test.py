import argparse
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from promptrec.experiments import small_test as T
from promptrec.train.small_copy import load_config


def _args(**k):
    return argparse.Namespace(**{"names": [], "read": None, "seeded": None, "listed": False, "users": None, "device": "cpu", **k})


def _cfg(tmp_path, times=1):
    c = load_config("configs/small_test.yaml")
    small = tmp_path / "small.yaml"
    small.write_text("test_copy: {side: 16, quality: 75}\nenlarge: plain\n")
    return {**c, "small_copy": str(small), "times": times, "fine_from": 8}


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "in"
    (d / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in "abcd":
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(d / f"images/{i}.png")
    (d / "seeds.json").write_text(json.dumps({"a": 1, "b": 2, "c": 3}))                      # d does not count
    return d


def test_the_settings_for_64_pixels():
    a, b = load_config("configs/small_test.yaml"), load_config("configs/small_test_64.yaml")
    assert {k for k in a if a[k] != b[k]} == {"small_copy", "times", "fine_from"} and load_config(b["small_copy"])["test_copy"]["side"] == 64


def test_fine_looks_only_at_fine_detail():
    y, x = np.mgrid[:64, :64]
    wave = lambda n, size, shift=0.0: size * np.sin(2 * np.pi * n * x / 64 + shift)                                     # noqa: E731
    pic = lambda v: Image.fromarray(np.repeat(np.clip(128 + v, 0, 255).round().astype(np.uint8)[..., None], 3, 2))      # noqa: E731
    a = pic(wave(2, 60) + wave(16, 40))
    assert T.fine(a, a, 8) == pytest.approx(1) and T.fine(a, pic(wave(3, 60) + wave(16, 20)), 8) > 0.98                 # other shapes, the same detail
    assert abs(T.fine(a, pic(wave(2, 60) + wave(16, 40, np.pi / 2)), 8)) < 0.05 and T.fine(a, pic(0 * x), 8) == 0


def test_ssim():
    rng = np.random.default_rng(0)
    y, x = np.mgrid[:64, :64]
    pic = lambda v: Image.fromarray(np.repeat(np.clip(v, 0, 255).round().astype(np.uint8)[..., None], 3, 2))            # noqa: E731
    a = pic(128 + 50 * np.sin(x / 5) + 40 * np.cos(y / 7))
    noisy = [pic(np.asarray(a, float)[..., 0] + s * rng.normal(size=(64, 64))) for s in (5, 20)]
    assert T.ssim(a, a) == pytest.approx(1) and 1 > T.ssim(a, noisy[0]) > T.ssim(a, noisy[1]) > 0
    flat = [pic(np.full((64, 64), v)) for v in (100, 120)]                                      # no structure: only the brightness term is left
    assert T.ssim(*flat) == pytest.approx((2 * 100 * 120 + 2.55 ** 2) / (100 ** 2 + 120 ** 2 + 2.55 ** 2), abs=1e-6)


def test_rivals(data, tmp_path):
    out, seen = tmp_path / "pics", []

    def enlarge(im):
        seen.append(im.size)
        return im.resize((im.width * 4, im.height * 4), Image.NEAREST)
    T.cmd_rivals(_cfg(tmp_path, times=2), _args(data=data, out=out), enlarge)
    T.cmd_rivals(_cfg(tmp_path, times=2), _args(data=data, out=out), enlarge)                 # nothing is made twice
    assert seen == [(16, 16), (64, 64)] * 3
    assert {p.name: sorted(f.stem for f in p.iterdir()) for p in out.iterdir()} == {n: ["a", "b", "c"] for n in ("small", "cubic", "esrgan", "esrgan2")}
    assert Image.open(out / "small/a.png").size == (16, 16) and all(Image.open(out / n / "a.png").size == (64, 64) for n in ("cubic", "esrgan", "esrgan2"))


def test_a_changed_picture_is_scored_again(data, tmp_path):
    out, calls = tmp_path / "pics", []
    (out / "ours").mkdir(parents=True)
    for i in "abd":
        Image.open(data / f"images/{i}.png").save(out / f"ours/{i}.png")

    def scores(a, b):
        calls.append(1)
        d = float(np.abs(np.asarray(a, float) - np.asarray(b, float)).mean())
        return {"lpips": d, "dreamsim": d, "psnr": -d, "ssim": 1 - d, "fine": 1 - d}
    run = lambda **k: T.cmd_grade({**_cfg(tmp_path), **k}, _args(data=data, out=out, names=["ours"]), scores)           # noqa: E731
    run()
    run()
    assert len(calls) == 2
    run(fine_from=4)                                                                           # the detail starts elsewhere: all again, and back
    run()
    assert len(calls) == 6
    old = json.loads((out / "grades.json").read_text())
    del old["ours"]["a"]["ssim"]
    (out / "grades.json").write_text(json.dumps(old))
    run()                                                                                      # scored before this score was added
    assert len(calls) == 7
    calls.clear()
    calls.extend([1, 1])
    Image.new("RGB", (64, 64)).save(out / "ours/b.png")
    run()
    g = json.loads((out / "grades.json").read_text())["ours"]
    assert len(calls) == 3 and sorted(g) == ["a", "b"] and g["a"]["lpips"] == 0 < g["b"]["lpips"]
    (out / "ours/b.png").unlink()
    run()
    assert list(json.loads((out / "grades.json").read_text())["ours"]) == ["a"]


def test_report(data, tmp_path):
    out = tmp_path / "pics"
    out.mkdir()
    s = lambda v: {"lpips": v, "dreamsim": v, "psnr": 30 - v, "ssim": 1 - v, "fine": 1 - v, "made_from": "x"}           # noqa: E731
    (out / "grades.json").write_text(json.dumps({"ours": {"a": s(0.1), "b": s(0.2), "c": s(0.9), "d": s(9.0)}, "esrgan": {i: s(0.5) for i in "abcd"}}))
    (tmp_path / "read.json").write_text(json.dumps({"a": 1, "b": 2}))
    (tmp_path / "users.json").write_text(json.dumps({"a": "x", "b": "x", "c": "y", "d": "y"}))
    a = _args(data=data, out=out, names=["ours", "esrgan"], users=tmp_path / "users.json")
    with pytest.raises(SystemExit, match="listed"):                                            # whose seeds?
        T.cmd_report(_cfg(tmp_path), a)
    a.listed = True
    r = T.cmd_report(_cfg(tmp_path), a)["against"]["esrgan"]
    assert r["pictures"] == 3 and r["users"] == 2 and r["scores"]["lpips"]["difference"] == pytest.approx(-0.1)          # d does not count
    assert (r["scores"]["psnr"]["closer"], r["scores"]["psnr"]["further"]) == (2, 1) == (r["scores"]["lpips"]["closer"], r["scores"]["lpips"]["further"])
    assert r["scores"]["lpips"]["low_users"] == pytest.approx(-0.35) and r["scores"]["lpips"]["high_users"] == pytest.approx(0.4)
    a.read = tmp_path / "read.json"
    with pytest.raises(SystemExit, match="listed"):
        T.cmd_report(_cfg(tmp_path), a)
    a.listed = False
    r = T.cmd_report(_cfg(tmp_path), a)                                                        # no seed for c: Real-ESRGAN's picture is the answer there
    v = r["against"]["esrgan"]["scores"]["lpips"]
    assert r["read"] == 2 and v["difference"] == pytest.approx(-0.7 / 3) and (v["closer"], v["further"]) == (2, 0)
    assert json.loads((out / "report_ours.json").read_text()) == json.loads(json.dumps(r))
    assert r["wrong"] == [] and not r["listed"]
    (tmp_path / "read.json").write_text(json.dumps({"a": 1, "b": 7}))                          # a wrong seed: its picture counts, and the report says so
    again = T.cmd_report(_cfg(tmp_path), a)
    assert again["wrong"] == ["b"] and again["against"] == r["against"]
    grades = json.loads((out / "grades.json").read_text())                                     # a second version of ours, also drawn from the read seeds
    (out / "grades.json").write_text(json.dumps({**grades, "twin": {"a": s(0.3), "b": s(0.3)}}))
    a.names, a.seeded = ["ours", "twin"], ["ours", "twin"]
    v = T.cmd_report(_cfg(tmp_path), a)["against"]["twin"]
    assert v["pictures"] == 3 and v["scores"]["lpips"]["difference"] == pytest.approx(-0.1)


def test_nothing_of_ours_is_missing_from_the_command_line():
    assert all(w in T.__doc__ for w in ("rivals", "grade", "report")) and Path(T.CONFIG).exists()


def test_copies_made_in_other_ways():
    from promptrec.train.small_copy import found
    im, usual = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)), {"side": 16, "quality": 75}
    assert np.array_equal(T.copy_of(im, {}, usual), found(im, 16, 75))
    assert T.copy_of(im, {"side": 8}, usual).size == (8, 8)
    assert np.array_equal(T.copy_of(im, {"format": "PNG", "filter": "NEAREST"}, usual), im.resize((16, 16), Image.NEAREST))
    kinds = load_config("configs/small_test.yaml")["kinds"]
    assert len({T.copy_of(im, {**k, "side": 16}, usual).tobytes() for n, k in kinds.items() if "px" not in n}) == 8


def test_a_seed_is_found_when_it_passes_every_cut_of_a_try():
    import torch
    noises = torch.randn(3, 4, 16, 16, generator=torch.Generator().manual_seed(0))
    told = noises.clone()
    told[1] = torch.randn(4, 16, 16, generator=torch.Generator().manual_seed(1))                # tells of another noise
    big = told[2].flatten().abs().topk(8).indices
    told[2].view(-1)[big] *= -3                                                                 # right except for the cells it says most of
    assert T.passes(told, noises, [[[8, 0.5], [512, 4.0]]], 7.5).tolist() == [True, False, False]
    assert T.passes(told, noises, [[[8, 0.5], [512, 4.0]], [[256, 1.0], [1024, 4.0]]], 7.5).tolist() == [True, False, True]
    assert not T.passes(told, noises, [[[8, 0.5], [512, 4.0]]], 99).any()


def test_how_the_reader_copes_with_other_copies(data, tmp_path):
    import torch
    from promptrec.train.noise_reader import noise_of
    cfg, seeds, n = _cfg(tmp_path), json.loads((data / "seeds.json").read_text()), 8
    base = tmp_path / "base.yaml"
    base.write_text(f"latent: {n}\n")
    search = tmp_path / "search.yaml"
    search.write_text("min_score: 7.5\n")
    (tmp_path / "small.yaml").write_text(json.dumps({"test_copy": {"side": 16, "quality": 75}, "base": str(base), "forecast": {"search": {"settings": str(search), "tries": [[[8, 0.5], [128, 4.0]]]}}}))
    cfg["kinds"], asked = {"ours": {}, "narrow": {"side": 8}}, []

    class Net:
        grid = 16

        def tell(self, copies, sides, noises):
            assert copies.shape == (1, 16, 16, 3) and not noises.any()
            asked.append(int(sides[0]))
            true = torch.from_numpy(noise_of(seeds["abc"[(len(asked) - 1) % 3]], (4, n, n)).astype(np.float32))[None]
            return true if sides[0] == 16 else -true
    (tmp_path / "pics").mkdir()
    out = T.cmd_kinds(cfg, _args(data=data, out=tmp_path / "pics", reader=None), Net())
    assert asked == [16] * 3 + [8] * 3 and (out["ours"]["found"], out["narrow"]["found"]) == (3, 0)
    assert out["ours"]["score"][1] > 10 and json.loads((tmp_path / "pics/kinds.json").read_text()) == out
