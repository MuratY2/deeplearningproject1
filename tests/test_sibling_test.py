import argparse
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from promptrec.eval.sets import unit
from promptrec.experiments import sibling_test as st
from promptrec.seeds import load_seed_config

BOOT = {"n_resamples": 200, "confidence": 0.95, "seed": 0}


def test_config_is_consistent():
    cfg = st.load_config()
    from promptrec.experiments.rank_test import load_config as rank_cfg
    from promptrec.gen.pipelines import load_generator_config
    assert cfg["images"] == rank_cfg()["images"]          # the same 50 images as tests 2, A and B
    vlm, pm = st.load_parts(cfg)
    assert vlm["n_candidates"] >= cfg["check"]["min_candidates"]
    gens = load_generator_config()
    q = cfg["promptminer"]["budget"]
    assert q <= pm["search"]["max_query"]
    for name, s in cfg["settings"].items():
        assert s["generator"] in gens and s["target"] in ("own", "wild")
        assert cfg["report"]["reference"] in s["items"]
        if s["target"] == "own":
            assert s["generator"] in cfg["targets"]["generators"] and "input" in s["extra_tags"]
        assert set(s["items"]) <= {"true_prompt", "qwen_cliptext_pick", "blip", f"pm_q{q}"}
    for name in cfg["promptminer"]["settings"]:
        s = cfg["settings"][name]
        assert s["generator"] == pm["search"]["generator"] and pm["search"]["seed_tag"] in s["extra_tags"]
        assert f"pm_q{q}" in s["items"]
    assert set(cfg["render"]["batch"]) >= {s["generator"] for s in cfg["settings"].values()}
    assert all(len(sha) == 64 for sha in cfg["pmcheck"]["files"].values())
    assert cfg["pmcheck"]["test_seed"] in cfg["pmcheck"]["cuda_seeds"]
    names = [p["name"] for p in cfg["predictions"]]
    assert len(names) == len(set(names))
    for p in cfg["predictions"]:
        s = cfg["settings"][p["setting"]]
        assert p["item"] in s["items"] and p.get("minus_item", p["item"]) in s["items"]
        assert any(k in p for k in ("mean_above", "mean_below", "low_above", "high_below", "low_below"))
        if "best_of" in p:
            assert s["target"] == "wild" and p["best_of"] in cfg["report"]["best_of_n"]


def test_tag_seeds_and_disjoint_seeds():
    cfg, seed_cfg = st.load_config(), load_seed_config()
    vlm, pm = st.load_parts(cfg)
    s = cfg["settings"]["own_sdxl_turbo"]
    tags = st.tag_seeds(seed_cfg, "img", s, cfg["targets"])
    assert list(tags)[:2] == ["input", "search0"] and list(tags)[2] == "eval0" and len(tags) == 2 + s["n_eval_seeds"]
    assert len(set(tags.values())) == len(tags)
    other = st.tag_seeds(seed_cfg, "img", cfg["settings"]["own_sd15"], cfg["targets"])
    assert other["eval0"] == tags["eval0"] and other["input"] == tags["input"]   # shared by every prompt and setting
    from promptrec.experiments.rank_test import render_seeds
    old = render_seeds(seed_cfg, "img", 1, 2)                                      # the tags of tests 2, A and B
    assert tags["search0"] == old["search0"] and tags["eval1"] == old["eval1"]
    st.check_seeds(seed_cfg, [f"i{k}" for k in range(5)], cfg, vlm, pm)
    with pytest.raises(ValueError):
        st.tag_seeds(seed_cfg, "img", {"extra_tags": ["bogus"], "n_eval_seeds": 1}, cfg["targets"])


def test_small_helpers():
    assert st.resolve_items(["b", "a"], {"a": "x", "b": "y"}) == [{"item": "b", "prompt": "y"}, {"item": "a", "prompt": "x"}]
    with pytest.raises(ValueError):
        st.resolve_items(["a"], {"a": "  "})
    assert st.pick_index([0.1, 0.5, 0.5]) == 1
    assert st.chunks([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert st.target_key("i", "sd15") != st.target_key("i", "sdxl_turbo")


def test_psnr_and_verdict():
    ramp = np.tile(np.linspace(0, 255, 64), (64, 1))                      # images with a layout: left-right and
    a = Image.fromarray(np.stack([ramp] * 3, axis=-1).astype(np.uint8))   # top-bottom brightness ramps
    near = Image.fromarray(np.clip(np.asarray(a).astype(int) + 3, 0, 255).astype(np.uint8)).resize((128, 128))
    far = Image.fromarray(np.stack([ramp.T] * 3, axis=-1).astype(np.uint8))
    assert st.psnr_small(a, a, 16) == float("inf")
    assert st.psnr_small(a, near, 16) > 30 > 20 > st.psnr_small(a, far, 16)
    rows = [{"noise": "cuda", "seed": 42, "psnr": 31.0}, {"noise": "cuda", "seed": 0, "psnr": 12.0},
            {"noise": "cpu", "seed": 42, "psnr": 13.0}]
    v = st.pmcheck_verdict(rows, 42, 6.0, 20.0)
    assert v["cuda"]["match"] and v["cuda"]["margin"] == pytest.approx(18.0) and not v["cpu"]["match"]
    assert not st.pmcheck_verdict([{"noise": "cuda", "seed": 42, "psnr": 14.0}, {"noise": "cuda", "seed": 0, "psnr": 12.0}],
                                  42, 6.0, 20.0)["cuda"]["match"]


def test_score_unit_uses_eval_tags_and_reports_single_seeds():
    rng = np.random.default_rng(1)
    tags = ["input", "eval0", "eval1", "eval2"]
    y = unit(rng.normal(size=8))
    true = unit(rng.normal(size=(4, 8)))
    true[0] = y                                  # the true prompt on the target's seed is the target
    cap = unit(y[None, :] + 0.05 * rng.normal(size=(4, 8)))
    rows = {r["item"]: r for r in st.score_unit(["true_prompt", "cap"], tags, np.stack([true, cap]), y, "true_prompt")}
    assert rows["true_prompt"]["seen_input"] == pytest.approx(1.0)
    assert rows["true_prompt"]["same_seed"] == pytest.approx(1.0)
    assert rows["true_prompt"]["sibling"] == pytest.approx(rows["true_prompt"]["self_sim"])
    assert rows["cap"]["seen"] == pytest.approx(float((cap[1:] @ y).mean()))
    assert rows["cap"]["gap"] > 0.3 and rows["cap"]["self_sim"] > 0.9
    with pytest.raises(ValueError):
        st.score_unit(["a"], tags, np.stack([true, cap]), y, "a")


def test_quantity_and_judge():
    per = pd.DataFrame([{"image_id": f"i{k}", "item": it, "seen": s + 0.01 * k, "seen_search0": s + 0.03 + 0.01 * k, "sibling": b}
                        for k in range(6) for it, s, b in (("a", 0.80, 0.70), ("t", 0.78, 0.78))])
    d = st.quantity(per, {"item": "a", "minus_item": "t", "field": "sibling"}, BOOT)
    assert d["mean"] == pytest.approx(-0.08)
    assert st.judge(d, {"mean_below": -0.03, "high_below": 0.0}) and not st.judge(d, {"mean_above": 0.0})
    infl = st.quantity(per, {"item": "a", "field": "seen_search0", "minus_field": "seen"}, BOOT)
    assert infl["mean"] == pytest.approx(0.03) and st.judge(infl, {"mean_above": 0.015, "mean_below": 0.06, "low_above": 0.0})
    assert st.judge(d, {"low_below": 0.0})
    with pytest.raises(ValueError):
        st.judge(d, {"name": "x"})
    curve = st.best_of_n({"i0": np.array([0.1, 0.5, 0.3]), "i1": np.array([0.2, 0.2, 0.8])}, [1, 3], BOOT)
    assert curve[1]["mean"] == pytest.approx(0.35) and curve[3]["mean"] == pytest.approx(0.65)


# ---- end to end on made-up embeddings (no model): plan -> score -> report -> check ----

def _tiny_cfg():
    cfg = st.load_config()
    cfg["images"] = dict(cfg["images"], n=6)
    cfg["settings"]["own_sdxl_turbo"]["n_eval_seeds"] = 6
    cfg["settings"]["own_sd15"]["n_eval_seeds"] = 4
    cfg["settings"]["wild_sdxl_turbo"]["n_eval_seeds"] = 10
    cfg["report"]["best_of_n"] = [1, 5, 10]
    for p in cfg["predictions"]:
        if "best_of" in p:
            p["best_of"] = 10
    return cfg


def _fake_run(tmp_path, cfg, break_input=False):
    rng = np.random.default_rng(0)
    root, work = tmp_path, tmp_path / cfg["hub_prefix"]
    seed_cfg = load_seed_config()
    _, pm = st.load_parts(cfg)
    q, d = cfg["promptminer"]["budget"], 24
    images = [{"image_id": f"img{k}", "prompt": f"true prompt {k}"} for k in range(cfg["images"]["n"])]
    work.mkdir(parents=True)
    (work / "images.json").write_text(json.dumps(images))
    for r in images:
        iid = r["image_id"]
        for g in cfg["targets"]["generators"]:
            st._atomic_write_json(work / "candidates" / g / f"{iid}.json", {
                "image_id": iid, "candidates": [{"idx": i, "text": f"caption {i} of {iid} {g}", "clip_text": 0.2 + 0.01 * i}
                                               for i in range(20)], "pick_idx": 19})
            st._atomic_write_json(work / "base" / g / f"{iid}.json", {"image_id": iid, "base_prompt": f"blip {iid} {g}"})
        recs = [{"query": i + 1, "prompt": f"pm {i} {iid}", "score": 0.5 + 0.003 * i, "best_so_far": 0.5 + 0.003 * i,
                 "parsed": True} for i in range(pm["search"]["max_query"])]
        st._atomic_write_json(work / "search" / "own_sdxl_turbo" / f"{iid}.json", {
            "image_id": iid, "base_prompt": f"blip {iid} sdxl_turbo", "records": recs, "renders": len(recs),
            "seconds": 100.0, "parsed_share": 0.9})
        st._atomic_write_json(root / "pm_test" / "evaluate" / f"{iid}.json", {"image_id": iid, "items": [
            {"item": "true_prompt", "prompt": r["prompt"]}, {"item": "qwen_cliptext_pick", "prompt": f"wild caption {iid}"}]})
        for name, s_cfg in cfg["settings"].items():
            plan = st._plan(work, root, name, cfg, r, seed_cfg)
            tags = list(plan["tags"])
            mean = unit(rng.normal(size=d))
            spread = 0.108                                                   # self-similarity of the true prompt about 0.78
            y = unit(mean + spread * rng.normal(size=d))                     # the target: one output of the true prompt
            emb = []
            for it in plan["items"]:
                if it["item"] == "true_prompt":
                    x = unit(mean[None, :] + spread * rng.normal(size=(len(tags), d)))
                    if "input" in tags and not break_input:
                        x[tags.index("input")] = y
                elif it["item"] == "blip":
                    x = unit(mean[None, :] + 0.4 * rng.normal(size=(len(tags), d)))
                else:   # captions and the search: the target plus the same own detail on every seed
                    x = unit(y[None, :] + 0.6 * unit(rng.normal(size=d))[None, :] + 0.01 * rng.normal(size=(len(tags), d)))
                    if it["item"].startswith("pm_q"):
                        x[tags.index("search0")] = unit(y + 0.01 * rng.normal(size=d))
                emb.append(x)
            emb = np.stack(emb).astype(np.float32)
            st._save_npz(work / "emb" / name / f"{iid}.npz", clip=emb, dino=emb, target_clip=y.astype(np.float32),
                         target_dino=y.astype(np.float32))
            st._atomic_write_json(work / "plan" / name / f"{iid}.json", {**plan, "blank": 0, "seconds": 10.0})
            assert st._unit_done(work, name, plan)
            assert plan["items"][0] == {"item": "true_prompt", "prompt": r["prompt"]}
            if name == "own_sdxl_turbo":
                assert plan["items"][-1] == {"item": f"pm_q{q}", "prompt": recs[q - 1]["prompt"]}
                assert plan["items"][1]["prompt"] == f"caption 19 of {iid} sdxl_turbo"
    st._append_timing(work, "propose_shard0", {"targets": 2, "seconds_per_target": 20.0, "device": "cpu"})
    return root, work


def _args(root, **kw):
    return argparse.Namespace(root=str(root), device="cpu", shard=0, n_shards=1, settings=None, message="m", **kw)


def test_score_report_and_check_on_made_up_units(tmp_path, monkeypatch, capsys):
    cfg = _tiny_cfg()
    root, work = _fake_run(tmp_path, cfg)
    monkeypatch.setattr(st, "_minilm", lambda texts, refs, device: np.full(len(texts), 0.5))
    monkeypatch.setattr(st, "_boot", lambda: BOOT)
    st.cmd_score(cfg, _args(root))
    df = pd.read_csv(work / "scores.csv")
    assert len(df) == 6 * (4 + 3 + 2) and "true_prompt" not in df.columns
    pm_rows = df[df["item"] == "pm_q100"]
    assert pm_rows["inloop"].notna().all() and df[df["item"] != "pm_q100"]["inloop"].isna().all()
    assert df[df["setting"] == "own_sd15"]["seen_input"].notna().all()
    st.cmd_report(cfg, _args(root))
    rep = json.loads((work / "report.json").read_text())
    out = capsys.readouterr().out
    held = {p["name"]: p["held"] for p in rep["predictions"]}
    assert len(held) == len(cfg["predictions"])
    # the made-up captions copy the seen image, so they beat the true prompt there and lose on its siblings
    assert held["sd15_caption_fits_the_seen_image_better"] and held["sd15_caption_worse_on_siblings"]
    assert held["sd15_caption_renders_are_more_alike"] and not held["turbo_true_prompt_wins_on_the_seen_image"]
    pm = rep["settings"]["own_sdxl_turbo"]["promptminer"]
    assert pm["inflation"]["mean"] > 0 and pm["reported_inloop"]["mean"] == pytest.approx(0.5 + 0.003 * 99)
    curve = rep["best_of_n"]["wild_sdxl_turbo"]["qwen_cliptext_pick"]
    assert curve["1"]["mean"] < curve["5"]["mean"] < curve["10"]["mean"]
    assert rep["settings"]["own_sd15"]["clip"]["true_prompt"]["same_seed"]["mean"] == pytest.approx(1.0)
    assert "HELD" in out and "FAILED" in out and "best of N seeds" in out
    st.cmd_check(cfg, _args(root))
    assert "pilot check passed" in capsys.readouterr().out


def test_check_fails_when_the_target_is_not_reproduced(tmp_path):
    cfg = _tiny_cfg()
    root, _ = _fake_run(tmp_path, cfg, break_input=True)
    with pytest.raises(SystemExit, match="not reproducible"):
        st.cmd_check(cfg, _args(root))


def test_plan_needs_the_earlier_steps(tmp_path):
    cfg = _tiny_cfg()
    work = tmp_path / cfg["hub_prefix"]
    row = {"image_id": "x", "prompt": "p"}
    with pytest.raises(SystemExit, match="propose"):
        st._plan(work, tmp_path, "own_sd15", cfg, row, load_seed_config())
    st._atomic_write_json(work / "candidates" / "sd15" / "x.json", {"candidates": [{"idx": 0, "text": "c"}]})
    with pytest.raises(SystemExit, match="pick"):
        st._plan(work, tmp_path, "own_sd15", cfg, row, load_seed_config())
    with pytest.raises(SystemExit, match="pull"):
        st._plan(work, tmp_path, "wild_sdxl_turbo", cfg, row, load_seed_config())
