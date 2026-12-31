"""Sampling only on a grid of prompts and seeds (configs/sample_grid.yaml): stored candidates of the 50 test images,
no search, compared with the stored searches of other runs at equal renders."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from promptrec.experiments import recreate_test as rt
from promptrec.experiments.sibling_test import judge

GRID, JOINED, RECREATE, PM = "configs/sample_grid.yaml", "configs/joined_test.yaml", "configs/recreate_test.yaml", "configs/pm_test.yaml"


def test_sample_grid_config_is_consistent():
    cfg, joined, rec = rt.load_config(GRID), rt.load_config(JOINED), rt.load_config(RECREATE)
    pm = yaml.safe_load(open(PM))
    assert cfg["hub_prefix"] not in (joined["hub_prefix"], rec["hub_prefix"])
    assert cfg["source"] == joined["source"] == rec["source"] and cfg["sib"] == joined["sib"]     # the same 50 test images
    # stored candidates only: the captions the recreation test's searches used, the joined candidates of notebook 17
    props = cfg["proposers"]
    assert props == {"zero_shot": {"kind": "stored"}, "joined": {"kind": "stored", "path": f"{joined['hub_prefix']}/candidates/joined"}}
    assert rec["proposers"]["zero_shot"] == joined["proposers"]["zero_shot"] == {"kind": "stored"}
    assert joined["proposers"]["joined"]["kind"] == "concat"
    text = Path(GRID).read_text()
    assert not re.search(r"^\s*seed_index:", text, re.M) and not re.search(r"kind:\s*(model|adapter|concat)", text)
    assert cfg["searches"] == {} and cfg["finals"]["traces"] == [] and cfg["finals"]["compare"] == []
    assert cfg["seeds"] == joined["seeds"] == rec["seeds"] and cfg["metrics"] == joined["metrics"]
    assert cfg["search_budget"] == joined["search_budget"] == rec["search_budget"] == pm["search"]["max_query"]
    # pools: wild targets rendered with the search generator; each grid has the renders every budget and prediction needs
    rc = cfg["report"]
    assert set(rc["compare_at"]) <= set(rc["budgets"]) and rc["family"] == {} and rc["pairs"] == []
    assert cfg["pools"]["grid_captions"]["proposers"] == ["zero_shot"] and cfg["pools"]["grid_joined"]["proposers"] == ["joined"]
    # the deep grid: the same candidates and seeds as grid_joined, then more seeds (its first seeds repeat that grid)
    deep, shallow = cfg["pools"]["grid_joined_deep"], cfg["pools"]["grid_joined"]
    assert {k: v for k, v in deep.items() if k != "n_seeds"} == {k: v for k, v in shallow.items() if k != "n_seeds"}
    assert deep["n_seeds"] > shallow["n_seeds"]
    assert cfg["render"]["batch"] == shallow["n_seeds"] < deep["n_seeds"]      # the deep grid in batches of the size that fitted a T4
    for pool, pc in cfg["pools"].items():
        assert pc["target"] == "wild" and pc["render"] == pm["search"]["generator"]
        assert pc["n_candidates"] * pc["n_seeds"] >= max(rc["budgets"] + [p["n"] for p in cfg["predictions"]])
        assert pc["n_candidates"] >= cfg["check"]["min_candidates"]
    assert (cfg["pools"]["grid_joined"]["n_candidates"] ==
            joined["pools"]["wild_turbo_16"]["n_candidates"] == joined["proposers"]["turbo_t05"]["sampling"]["n_candidates"])
    # the three traces are the ones the other runs write, all on the wild targets
    listed = rt.read_traces(cfg)
    assert listed == [f"{pm['hub_prefix']}/search", f"{rec['hub_prefix']}/search/plus_wild", f"{joined['hub_prefix']}/search/plus_joined_wild"]
    assert rec["searches"]["plus_wild"]["target"] == joined["searches"]["plus_joined_wild"]["target"] == "wild"
    assert all(v == listed for v in rc["promptminer"].values()) and set(rc["promptminer"]) == set(cfg["pools"])
    # predictions: valid sides, names unique, the budget within both sides
    names = [p["name"] for p in cfg["predictions"]]
    assert len(names) == len(set(names)) == 5
    for p in cfg["predictions"]:
        assert set(p) <= {"name", "text", "a", "b", "n", "low_above", "mean_above"} and ("low_above" in p or "mean_above" in p)
        assert p["n"] in rc["budgets"]
        for side in (p["a"], p["b"]):
            if "pool" in side:
                pc = cfg["pools"][side["pool"]]
                assert rt.allowed(cfg, side["pool"], side["proposer"]) and p["n"] <= pc["n_candidates"] * pc["n_seeds"]
            else:
                assert set(side) == {"trace"} and side["trace"] in listed and p["n"] <= cfg["search_budget"]


def test_a_negative_mean_bound_is_judged_as_written():
    d = {"mean": -0.005, "low": -0.012, "high": 0.002}
    assert judge(d, {"mean_above": -0.01}) is True
    assert judge({**d, "mean": -0.015}, {"mean_above": -0.01}) is False
    assert judge(d, {"mean_above": 0.0}) is False


def test_pull_fetches_the_stored_candidates_and_the_traces_of_other_runs(tmp_path, monkeypatch):
    import huggingface_hub
    cfg = rt.load_config(GRID)
    asked = {}
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: asked.update(kw))
    sib = tmp_path / "sibling_test"                      # what the made-up download left: one image and its own targets
    (sib / "images.json").parent.mkdir()
    (sib / "images.json").write_text(json.dumps([{"image_id": "img0"}]))
    for g in cfg["sib"]["targets"]["generators"]:
        (sib / "targets" / g).mkdir(parents=True)
        (sib / "targets" / g / "img0.png").write_bytes(b"")
    rt.cmd_pull(cfg, argparse.Namespace(root=str(tmp_path)))
    pats = asked["allow_patterns"]
    for p in ("sample_grid/**", "sibling_test/images.json", "sibling_test/images/*", "rank_test/candidates/*.json",
              "joined_test/candidates/joined/**", "pm_test/search/*.json", "recreate_test/search/plus_wild/*.json",
              "joined_test/search/plus_joined_wild/*.json"):
        assert p in pats, p
    assert not {"joined_test/**", "recreate_test/**"} & set(pats)          # not the other runs' whole folders (renders, embeddings)
    assert len(pats) == len(set(pats))


def test_read_traces_lists_each_search_once():
    cfg = {"report": {"promptminer": {"a": ["x/search", "y/search/s"], "b": ["x/search"]}}, "finals": {"traces": [{"path": "z/search/t"}, {"path": "y/search/s"}]}}
    assert rt.read_traces(cfg) == ["x/search", "y/search/s", "z/search/t"]


def _fake_run(tmp_path, monkeypatch, gap: float):
    """Made-up units of both grids and made-up traces for 4 images: the grids' closest render is `gap` above the traces'
    best within the same budget (a constant per image, so the bootstrap interval is a point)."""
    cfg = rt.load_config(GRID)
    root, ids = tmp_path, [f"img{i}" for i in range(4)]
    work = root / cfg["hub_prefix"]
    (root / "sibling_test").mkdir()
    (root / "sibling_test" / "images.json").write_text(json.dumps([{"image_id": i, "prompt": "p"} for i in ids]))
    base = 0.7
    for pool, pc in cfg["pools"].items():
        prop = pc["proposers"][0]
        name = rt.unit_name(pool, prop)
        for i in ids:
            t = np.eye(16)[0]
            sims = np.full((pc["n_candidates"], pc["n_seeds"]), base + gap)          # every render as close: best of N = base + gap
            e = sims[..., None] * t + np.sqrt(1 - sims[..., None] ** 2) * np.eye(16)[1]
            for kind in ("emb", "plan"):
                (work / kind / name).mkdir(parents=True, exist_ok=True)
            np.savez(work / "emb" / name / f"{i}.npz", clip=e, dino=e, target_clip=t, target_dino=t)
            (work / "plan" / name / f"{i}.json").write_text(json.dumps({
                "image_id": i, "candidates": [f"c{k}" for k in range(pc["n_candidates"])], "seeds": list(range(pc["n_seeds"])),
                "blank": 0, "seconds": 50.0, "best": [0, 0], "best_clip": base + gap, "generator": pc["render"], "target": pc["target"]}))
    for path in rt.read_traces(cfg):
        (root / path).mkdir(parents=True)
        for i in ids:
            k = 1 if path == "pm_test/search" else 8
            recs = [{"prompt": f"p{q}", "score": base} for q in range(101 - k)]
            d = {"image_id": i, "records": recs, "seconds": 150.0, "parsed_share": 0.9}
            if k > 1:
                d["stage1"] = {"k": k, "prompts": [f"s{q}" for q in range(k)], "scores": [base] * k, "best": 0}
            (root / path / f"{i}.json").write_text(json.dumps(d))
    monkeypatch.setattr(rt, "_boot", lambda: {"n_resamples": 200, "confidence": 0.95, "seed": 0})
    monkeypatch.setattr(rt, "_text_embed", lambda texts, cfg, device: np.random.default_rng(len(texts)).normal(size=(len(texts), 16)))
    return cfg, argparse.Namespace(root=str(root), device="cpu")


@pytest.mark.parametrize("gap, held", [(-0.005, [False, False, False, True, True]), (0.02, [True] * 5), (-0.02, [False] * 5)])
def test_report_and_check_of_the_grids(tmp_path, monkeypatch, capsys, gap, held):
    cfg, args = _fake_run(tmp_path, monkeypatch, gap)
    rt.cmd_report(cfg, args)
    out = capsys.readouterr().out
    rep = json.loads((tmp_path / cfg["hub_prefix"] / "report.json").read_text())
    assert rep["proposers"] == ["zero_shot", "joined"]
    assert set(rep["units"]) == {"grid_captions__zero_shot", "grid_joined__joined", "grid_joined_deep__joined"}
    for unit in rep["units"].values():
        assert set(unit["curve"]) == {"1", "8", "16", "32", "64", "96"}
    assert set(rep["traces"]) == set(rt.read_traces(cfg)) and "96" in rep["traces"]["pm_test/search"]["curve"]
    assert [p["held"] for p in rep["predictions"]] == held, out
    for p in rep["predictions"]:
        assert p["observed"]["mean"] == pytest.approx(gap)
    assert out.count("HELD") + out.count("FAILED") == 5 and "SKIPPED" not in out
    rt.cmd_check(cfg, args)
    out = capsys.readouterr().out
    assert "pilot check passed" in out and "estimated time for all 50 images on two GPUs: 1.0 h" in out      # 50 / 2 x (50 + 50 + 50) s
