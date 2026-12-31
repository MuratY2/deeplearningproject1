import numpy as np
import pytest
import yaml
from PIL import Image

from promptrec.experiments import seed_report as R

CFG = yaml.safe_load(open(R.CONFIG))


def test_grading_counts_right_wrong_and_not_found():
    found = {"/x/a.png": {"seed": 5, "top": [[5, 30.0], [9, 6.0]], "seconds": 1.0},
             "b": {"seed": None, "top": [[8, 6.5]], "seconds": 9.0, "retried": True},
             "c": {"seed": 3, "top": [[3, 8.0], [4, 5.0]], "seconds": 3.0}}
    g = R.graded(found, {"a": 5, "b": 1, "c": 4})
    assert (g["Images"], g["Right"], g["NotFound"], g["Wrong"], g["Retried"], g["LowestRight"], g["HighestWrong"], g["Seconds"]) == (3, 1, 1, 1, 1, 30.0, 8.0, 3.0)
    with pytest.raises(SystemExit):
        R.graded({"a": {"error": "size"}}, {"a": 5})
    t = R.write_macros(R.blind_macros("", g) | R.blind_macros("Fresh", g))
    assert "\\newcommand{\\sdRight}{1}" in t and "\\newcommand{\\sdFreshNotFound}{1}" in t and "\\newcommand{\\sdFirstPass}{1}" in t


def test_a_true_seed_must_pass_the_stages_not_only_the_last_score():
    from promptrec.gen.cuda_noise import cuda_randn
    sc = yaml.safe_load(open(CFG["search"]))
    noise = cuda_randn(5, (4 * 64 * 64,))
    good = R.trace(noise.reshape(4, 64, 64), noise, sc)
    assert set(good) == {"8", "16", "48", "128", "1024"} and R.passes(good, sc) == (True, True)
    assert R.passes({**good, "8": 0.1}, sc) == (False, True) and R.passes({**good, "48": 0.1}, sc) == (False, False)
    assert R.passes({**good, "1024": 7.0}, sc) == (False, False)
    m = R.trace_macros("X", [good, {**good, "8": 0.1}, {**good, "1024": 7.0}], sc)
    assert (m["XImages"], m["XAbove"], m["XFirst"], m["XFound"], m["XLowest"]) == (3, 2, 1, 2, "7.0")


def test_drawn_pictures_and_seeds_were_never_seen():
    f = {**CFG["fresh"], "random": {"split": "validation", "n": 5}, "samplers": {**CFG["fresh"]["samplers"], "each": 2}}
    rows = [{"image_id": f"{s}{i}", "split": s, "seed": i % 40, "sampler": "8" if s == "validation" else str(i % 9), "width": 512, "height": 512 if i % 5 else 640}
            for s in ("validation", "train") for i in range(60)]
    seen = [{"image_id": "validation1", "seed": 2}]
    out = R.pick(rows, seen, f)
    every = out["random"] + out["samplers"]
    assert len(out["random"]) == 5 and {r["split"] for r in out["random"]} == {"validation"} and "8" not in {r["sampler"] for r in out["samplers"]}
    assert len({r["seed"] for r in every}) == len(every) and 2 not in {r["seed"] for r in every} and "validation1" not in {r["image_id"] for r in every}
    assert all(r["height"] == 512 for r in every) and max(sum(r["sampler"] == c for r in out["samplers"]) for c in f["samplers"]["codes"]) <= 2
    assert out == R.pick(rows, seen, f)


def test_every_damage_changes_the_picture_and_keeps_its_size():
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (512, 512, 3), dtype=np.uint8))
    for name, steps in CFG["damage"]["kinds"].items():
        out = R.damaged(im, steps)
        assert out.size == im.size and out.mode == "RGB" and name.isalpha()
        assert (np.asarray(out) == np.asarray(im)).all() == (name == "AsMade")
    with pytest.raises(ValueError):
        R.damaged(im, [{"rotate": 5}])


def test_pictures_for_the_blind_search(tmp_path):
    import json
    from types import SimpleNamespace
    rng = np.random.default_rng(1)
    for i in "abc":
        Image.fromarray(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8)).save(tmp_path / f"{i}.png")
    (tmp_path / "l.json").write_text(json.dumps([{"image_id": i} for i in "abc"]))
    R.cmd_pictures(CFG, SimpleNamespace(images=[tmp_path / "l.json"], pictures=tmp_path, out=tmp_path / "o", limit=2))
    assert sorted(x.name for x in (tmp_path / "o").iterdir()) == ["a.png", "b.png"]
    got = np.asarray(Image.open(tmp_path / "o" / "a.png"))
    assert (got == np.asarray(R.damaged(Image.open(tmp_path / "a.png"), CFG["damage"]["kinds"][CFG["damage"]["blind"]["kind"]]))).all()


def test_comparison_numbers_come_from_the_report():
    c = CFG["comparison"]
    d = {"mean": -0.0507, "low": -0.0867, "high": 0.00006, "a_lower": 30, "n": 42}
    report = {"seconds": {"found": {"joined": 33.6, "pm": 310.1}}, "means": {k: {"n": 42, **{x: 0.2764 for x in c["metrics"]}} for k in c["means"].values()},
              "pairs": {"all": {k: {x: d for x in c["metrics"]} for k in c["pairs"].values()}}}
    v = R.comparison_macros(report, c)
    assert v["CmpJoinedDreamSim"] == "0.276" and v["CmpJoinedMinusPmDreamSim"] == "$-0.051$ $[-0.087, +0.000]$"
    assert v["CmpJoinedMinusPmDreamSimLower"] == 30 and v["CmpPmSearchSeconds"] == "310" and all(k.isalpha() for k in v)
