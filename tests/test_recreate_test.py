import argparse
import json

import numpy as np
import pytest

from promptrec.experiments import recreate_test as rt
from promptrec.seeds import load_seed_config


def test_config_is_consistent():
    cfg = rt.load_config()
    from promptrec.gen.pipelines import load_generator_config
    gens, targets = load_generator_config(), set(cfg["sib"]["targets"]["generators"]) | {"wild"}
    assert set(cfg["proposers"]) >= {"zero_shot"} and cfg["proposers"]["zero_shot"]["kind"] == "stored"
    for p in cfg["pools"].values():
        assert p["target"] in targets and p["render"] in gens and p["n_candidates"] >= 1 and p["n_seeds"] >= 1
    listed = [p for paths in cfg["report"]["promptminer"].values() for p in paths]
    for name, sc in cfg["searches"].items():
        assert sc["target"] in targets and sc["proposer"] in cfg["proposers"] and sc["start"] in ("pick", "best_of_top")
        assert f"{cfg['hub_prefix']}/search/{name}" in listed
        if sc["start"] == "best_of_top":
            pc = cfg["pools"][sc["pool"]]
            assert pc["target"] == sc["target"] and pc["render"] == "sdxl_turbo" and 1 <= sc["k"] <= pc["n_candidates"]
            assert sc["k"] < cfg["search_budget"]
    fc = cfg["finals"]
    assert {t["path"] for t in fc["traces"]} == set(listed) and all(t["target"] in targets for t in fc["traces"])
    assert all(a in listed and b in listed for a, b in fc["compare"])
    for pool, paths in cfg["report"]["promptminer"].items():
        assert pool in cfg["pools"] and cfg["pools"][pool]["render"] == "sdxl_turbo"
    for own, other in cfg["report"]["family"].values():
        a, b = cfg["pools"][own], cfg["pools"][other]
        assert a["target"] == b["target"] and a["render"] != b["render"]
        assert (a["n_candidates"], a["n_seeds"]) == (b["n_candidates"], b["n_seeds"])
    assert set(cfg["report"]["compare_at"]) <= set(cfg["report"]["budgets"])
    names = [p["name"] for p in cfg["predictions"]]
    assert len(names) == len(set(names))
    for p in cfg["predictions"]:
        for side in (p["a"], p["b"]):
            if "pool" in side:
                assert side["pool"] in cfg["pools"] and side["proposer"] in cfg["proposers"]
                pc = cfg["pools"][side["pool"]]
                assert p["n"] <= pc["n_candidates"] * pc["n_seeds"]
            elif "final" in side:
                assert side["final"] in listed and side["stat"] in ("reported", "fresh", "fresh_robust", "fresh_dino")
            else:
                assert side["trace"] in listed and p["n"] <= cfg["search_budget"]
        assert any(k in p for k in ("mean_above", "mean_below", "low_above", "high_below", "low_below"))


def test_seeds_and_units():
    cfg, seed_cfg = rt.load_config(), load_seed_config()
    from promptrec.experiments.rank_test import render_seeds as old
    s = rt.render_seeds(seed_cfg, cfg, "img", 3)
    assert len(set(s)) == 3 and s[0] == old(seed_cfg, "img", 1, 0)["search0"]      # seed 0 = PromptMiner's search seed
    assert rt.render_seeds(seed_cfg, cfg, "img", 2) == s[:2]
    u = rt.units(cfg, ["zero_shot", "trained"])
    assert len(u) == 2 * len(cfg["pools"]) and len(set(u)) == len(u)
    gens = [cfg["pools"][p]["render"] for p, _ in u]
    assert gens == sorted(gens)                                                   # one generator after the other
    assert rt.unit_name("a", "b") == "a__b"


def test_curve_best_and_trace():
    sims = np.array([[0.1, 0.5], [0.9, 0.3]])
    c = rt.curve(sims, [1, 2, 4, 8])
    assert set(c) == {1, 2, 4} and c[1] == pytest.approx(0.45) and c[4] == pytest.approx(0.9)
    assert c[1] < c[2] < c[4]
    assert rt.best_index(sims) == (1, 0)
    search = {"records": [{"prompt": "a", "score": 0.2}, {"prompt": "b", "score": 0.6}, {"prompt": "a", "score": 0.4}]}
    scores = rt.trace_scores(search)
    assert rt.trace_best(scores, 1) == 0.2 and rt.trace_best(scores, 3) == 0.6
    with pytest.raises(ValueError):
        rt.trace_best(scores, 4)
    assert rt.top_prompts(search, 2) == [("b", 0.6), ("a", 0.4)]
    staged = {"stage1": {"prompts": ["x", "y"], "scores": [0.5, 0.7]}, "records": [{"prompt": "y", "score": 0.69}, {"prompt": "z", "score": 0.8}]}
    assert rt.trace_scores(staged) == [0.5, 0.7, 0.8]                 # the repeated render of the start is left out
    assert rt.top_prompts(staged, 3) == [("z", 0.8), ("y", 0.7), ("x", 0.5)]
    assert rt.text_order(np.eye(3), np.array([0.1, 0.9, 0.2]), 2) == [1, 2]
    assert rt.robust_pick([0.9, 0.8], np.array([[0.5, 0.5], [0.8, 0.8]])) == 1 and rt.robust_pick([0.9, 0.8], np.zeros((2, 0))) == 0
    assert rt.renders_within(100, 20, 4) == 20 and rt.renders_within(10, 20, 4) == 0


def _fake(tmp_path, monkeypatch, trained: bool):
    """Made-up units: closeness to the target is set per pool, so every comparison has a known sign."""
    cfg = rt.load_config()
    root = tmp_path
    sib, work = root / cfg["sib"]["hub_prefix"], root / cfg["hub_prefix"]
    ids = [f"img{i}" for i in range(8)]
    sib.mkdir(parents=True)
    (sib / "images.json").write_text(json.dumps([{"image_id": i, "prompt": "p"} for i in ids]))
    rng = np.random.default_rng(0)
    level = {"turbo_turbo": 0.8, "sd15_sd15": 0.8, "sd15_turbo": 0.5, "wild_sd15": 0.6, "wild_turbo": 0.4}
    props = ["zero_shot", "trained"] if trained else ["zero_shot"]
    for prop in props:
        for pool, pc in cfg["pools"].items():
            name = rt.unit_name(pool, prop)
            for i in ids:
                t = rng.normal(size=16)
                t /= np.linalg.norm(t)
                mix = level[pool] + (0.1 if prop == "trained" and pool != "sd15_sd15" else 0.0)
                e = mix * t + (1 - mix) * rng.normal(size=(pc["n_candidates"], pc["n_seeds"], 16)) / 4
                (work / "emb" / name).mkdir(parents=True, exist_ok=True)
                np.savez(work / "emb" / name / f"{i}.npz", clip=e, dino=e, target_clip=t, target_dino=t)
                (work / "plan" / name).mkdir(parents=True, exist_ok=True)
                (work / "plan" / name / f"{i}.json").write_text(json.dumps({
                    "image_id": i, "candidates": [f"c{k}" for k in range(pc["n_candidates"])], "seeds": list(range(pc["n_seeds"])),
                    "blank": 0, "seconds": 10.0, "best": [0, 0], "generator": pc["render"], "target": pc["target"]}))
        if prop != "zero_shot":
            (work / "candidates" / prop / "wild").mkdir(parents=True)
            (work / "candidates" / prop / "wild" / "img0.json").write_text("{}")
    fresh = {"sibling_test/search/own_sdxl_turbo": 0.4, "recreate_test/search/pm_caption": 0.5, "recreate_test/search/plus_own": 0.6,
             "pm_test/search": 0.3, "recreate_test/search/plus_wild": 0.4}
    fc = cfg["finals"]
    for path, top in (("sibling_test/search/own_sdxl_turbo", 0.5), ("recreate_test/search/pm_caption", 0.7), ("pm_test/search", 0.5),
                      ("recreate_test/search/plus_own", 0.8), ("recreate_test/search/plus_wild", 0.6)):
        for i in ids:
            (root / path).mkdir(parents=True, exist_ok=True)
            k = 8 if "plus" in path else 1
            recs = [{"prompt": f"p{q}", "score": float(top * (q + k) / 100), "best_so_far": float(top * (q + k) / 100)} for q in range(101 - k)]
            d = {"image_id": i, "records": recs, "renders": len(recs), "seconds": 150.0, "parsed_share": 0.9}
            if k > 1:
                d["stage1"] = {"k": k, "prompts": [f"s{q}" for q in range(k)], "scores": [float(top * (q + 1) / 100) for q in range(k)], "best": k - 1}
            (root / path / f"{i}.json").write_text(json.dumps(d))
            t = rng.normal(size=16)
            t /= np.linalg.norm(t)
            n_seeds = fc["recheck_seeds"] + fc["eval_seeds"]
            e = fresh[path] * t + (1 - fresh[path]) * rng.normal(size=(fc["top"], n_seeds, 16)) / 4
            f = work / "final" / path.replace("/", "__")
            f.mkdir(parents=True, exist_ok=True)
            np.savez(f / f"{i}.npz", clip=e, dino=e, target_clip=t, target_dino=t)
            (f / f"{i}.json").write_text(json.dumps({"image_id": i, "prompts": ["a", "b", "c"], "search_scores": [top, top - 0.01, top - 0.02],
                                                     "recheck_seeds": list(range(fc["recheck_seeds"])), "eval_seeds": list(range(fc["eval_seeds"])),
                                                     "blank": 0}))
    monkeypatch.setattr(rt, "_boot", lambda: {"n_resamples": 200, "confidence": 0.95, "seed": 0})
    monkeypatch.setattr(rt, "_text_embed", lambda texts, cfg, device: np.random.default_rng(len(texts)).normal(size=(len(texts), 16)))
    return cfg, argparse.Namespace(root=str(root), device="cpu")


def test_report_and_check_on_made_up_units(tmp_path, monkeypatch, capsys):
    cfg, args = _fake(tmp_path, monkeypatch, trained=True)
    rt.cmd_report(cfg, args)
    out = capsys.readouterr().out
    rep = json.loads((tmp_path / cfg["hub_prefix"] / "report.json").read_text())
    assert rep["proposers"] == ["zero_shot", "trained"]
    c = rep["units"]["turbo_turbo__zero_shot"]["curve"]
    assert c["1"]["mean"] < c["8"]["mean"] < c["96"]["mean"] and "64" in c
    assert "64" not in rep["units"]["sd15_sd15__zero_shot"]["curve"]            # 16 x 2 renders only
    assert rep["family"]["sd15__zero_shot"]["1"]["low"] > 0                      # the own family was made closer
    assert rep["proposer"]["wild_sd15__trained"]["1"]["mean"] > 0
    assert rep["proposer"]["wild_sd15__trained__text_pick"]["mean"] > 0 and "text_pick" in rep["units"]["turbo_turbo__zero_shot"]
    assert rt.text_pick(np.eye(3), np.array([0.1, 0.9, 0.2])) == 1
    held = {p["name"]: p["held"] for p in rep["predictions"]}
    assert all(v is True for k, v in held.items() if k != "robust_pick_helps"), (held, out)      # that one is noise in the made-up data
    assert set(rep["finals"]["recreate_test/search/plus_own"]) >= {"reported", "fresh", "inflation", "fresh_robust", "robust_minus_returned"}
    assert rep["finals"]["recreate_test/search/plus_own - sibling_test/search/own_sdxl_turbo"]["fresh"]["low"] > 0
    assert rep["traces"]["recreate_test/search/plus_own"]["curve"]["100"]["mean"] == pytest.approx(0.8)
    assert "PromptMiner, recreate_test/search/pm_caption" in out and "sample and select, turbo_turbo__trained" in out
    rt.cmd_check(cfg, args)
    assert "pilot check passed" in capsys.readouterr().out


def test_report_without_the_trained_predictor(tmp_path, monkeypatch, capsys):
    cfg, args = _fake(tmp_path, monkeypatch, trained=False)
    rt.cmd_report(cfg, args)
    out = capsys.readouterr().out
    rep = json.loads((tmp_path / cfg["hub_prefix"] / "report.json").read_text())
    assert rep["proposers"] == ["zero_shot"] and not rep["proposer"]
    held = {p["name"]: p["held"] for p in rep["predictions"]}
    assert held["trained_family_gap"] is None and held["sampling_beats_promptminer_at_equal_renders"] is True
    assert out.count("SKIPPED") == sum("trained" in (p["a"].get("proposer"), p["b"].get("proposer")) for p in cfg["predictions"]) == 4


def test_check_reports_blank_renders(tmp_path, monkeypatch):
    cfg, args = _fake(tmp_path, monkeypatch, trained=False)
    p = tmp_path / cfg["hub_prefix"] / "plan" / "sd15_sd15__zero_shot" / "img0.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), "blank": 2}))
    with pytest.raises(SystemExit, match="blank"):
        rt.cmd_check(cfg, args)


# --------------------------------------------------------------------------
# decoding test: the same code with configs/decode_test.yaml

DECODE = "configs/decode_test.yaml"


def test_decode_config_is_consistent():
    cfg, main = rt.load_config(DECODE), rt.load_config()
    from promptrec.experiments.sibling_test import load_parts
    vlm, _ = load_parts(cfg["sib"])
    props = cfg["proposers"]
    assert props["zero_shot"]["kind"] == "stored" and cfg["hub_prefix"] != main["hub_prefix"]
    seeds = [p["seed_index"] for p in props.values() if p["kind"] in ("adapter", "model")]
    used = {vlm["seed_index"]} | {p["seed_index"] for p in main["proposers"].values() if "seed_index" in p}
    assert len(seeds) == len(set(seeds)) and not set(seeds) & used                # no sampling seed is shared with another run
    for p in props.values():
        assert p["kind"] in ("stored", "adapter", "model", "concat")
        if p["kind"] in ("adapter", "model"):
            s = rt.sampling_of(vlm, p)
            assert 1 <= s["n_candidates"] <= s["n_sample"] and (s["temperature"] > 0 or s["n_sample"] == 1)
        if p["kind"] == "concat":
            assert len(p["parts"]) == 2 and all(props[q]["kind"] in ("adapter", "model") for q in p["parts"])
    assert rt.max_candidates(cfg, "both_t0") == 1 and rt.max_candidates(cfg, "both_t05") == 8
    assert rt.max_candidates(cfg, "zero_shot") is None
    assert not cfg["searches"] and not cfg["finals"]["traces"] and not cfg["report"]["promptminer"]
    assert all(a in props and b in props for a, b in cfg["report"]["pairs"])
    assert set(cfg["report"]["compare_at"]) <= set(cfg["report"]["budgets"])
    for p in cfg["predictions"]:
        for side in (p["a"], p["b"]):
            pc = cfg["pools"][side["pool"]]
            cap = min(rt.max_candidates(cfg, side["proposer"]) or pc["n_candidates"], pc["n_candidates"])
            assert side["proposer"] in props and p["n"] <= cap * pc["n_seeds"]
        assert any(k in p for k in ("mean_above", "mean_below", "low_above", "high_below", "low_below"))


def test_sampling_settings_and_joined_candidates():
    vlm = {"temperature": 1.0, "n_sample": 48, "model": "m"}
    assert rt.sampling_of(vlm, {}) == vlm
    assert rt.sampling_of(vlm, {"sampling": {"temperature": 0, "n_sample": 1}}) == {"temperature": 0, "n_sample": 1, "model": "m"}
    with pytest.raises(ValueError, match="unknown"):
        rt.sampling_of(vlm, {"sampling": {"model": "other"}})
    assert rt.concat_candidates([["a", "b", "c"], ["x", "y"]], ", ") == ["a, x", "b, y"]


def _decode_root(tmp_path, cfg, ids):
    from PIL import Image
    sib = tmp_path / cfg["sib"]["hub_prefix"]
    sib.mkdir(parents=True)
    (sib / "images.json").write_text(json.dumps([{"image_id": i, "prompt": "p"} for i in ids]))
    for sub in ("images", "targets/sdxl_turbo"):
        (sib / sub).mkdir(parents=True)
        for i in ids:
            Image.new("RGB", (8, 8)).save(sib / sub / f"{i}.png")


def test_propose_with_decoding_settings_and_joined_prompts(tmp_path, monkeypatch):
    import promptrec.vlm.propose as propose
    cfg = rt.load_config(DECODE)
    _decode_root(tmp_path, cfg, ["img0", "img1"])
    loads = []

    class Fake:
        def __init__(self, cfg, device="cuda"):
            self.cfg = cfg
            loads.append(cfg.get("adapter"))

        def sample(self, image, seed, instruction=None):
            c = self.cfg
            texts = [f"{'trained' if c.get('adapter') else 'caption'} t{c['temperature']} {k}" for k in range(c["n_candidates"])]
            return texts, {"n_sampled": len(texts), "n_empty": 0, "n_kept": len(texts), "n_prompt_tokens": 1, "oom_retries": 0}

    monkeypatch.setattr(propose, "Proposer", Fake)
    monkeypatch.setattr(rt, "adapter_info", lambda p: {"repo": p["repo"], "path": p["path"] + "/adapter", "revision": "abc12345", "updates": 1})
    monkeypatch.setattr(rt, "_device_name", lambda: "cpu")
    monkeypatch.setattr(rt, "_empty_cache", lambda: None)
    args = argparse.Namespace(root=str(tmp_path), device="cpu", shard=0, n_shards=1)
    rt.cmd_propose(cfg, args)
    assert len(loads) == 2 and loads[0] is not None and loads[1] is None        # the model is loaded once with and once without the adapter
    work = tmp_path / cfg["hub_prefix"]
    both = json.loads((work / "candidates/both_t05/wild/img1.json").read_text())
    assert len(both["candidates"]) == 8 and both["candidates"][3]["text"] == "trained t0.5 3, caption t0.5 3"
    greedy = json.loads((work / "candidates/trained_t0/sdxl_turbo/img0.json").read_text())
    assert [c["text"] for c in greedy["candidates"]] == ["trained t0 0"] and greedy["sampling"]["temperature"] == 0
    other = json.loads((work / "candidates/trained_t05/sdxl_turbo/img0.json").read_text())
    assert other["sample_seed"] != greedy["sample_seed"] and other["sampling"]["n_sample"] == 24
    assert set(rt.available(args, cfg)) == set(cfg["proposers"])
    loads.clear()
    rt.cmd_propose(cfg, args)
    assert loads == []                                                          # finished work is skipped without loading a model


def test_decode_report_and_check_on_made_up_units(tmp_path, monkeypatch, capsys):
    cfg = rt.load_config(DECODE)
    ids = [f"img{i}" for i in range(8)]
    _decode_root(tmp_path, cfg, ids)
    work, rng = tmp_path / cfg["hub_prefix"], np.random.default_rng(0)
    level = {"zero_shot": 0.5, "zero_shot_t0": 0.6, "zero_shot_t05": 0.55, "trained_t0": 0.58, "trained_t05": 0.5, "both_t0": 0.7, "both_t05": 0.65}
    for prop in cfg["proposers"]:
        for pool, pc in cfg["pools"].items():
            name, n_c = rt.unit_name(pool, prop), min(pc["n_candidates"], rt.max_candidates(cfg, prop) or pc["n_candidates"])
            for i in ids:
                t = rng.normal(size=16)
                t /= np.linalg.norm(t)
                e = level[prop] * t + (1 - level[prop]) * rng.normal(size=(n_c, pc["n_seeds"], 16)) / 4
                (work / "emb" / name).mkdir(parents=True, exist_ok=True)
                np.savez(work / "emb" / name / f"{i}.npz", clip=e, dino=e, target_clip=t, target_dino=t)
                (work / "plan" / name).mkdir(parents=True, exist_ok=True)
                (work / "plan" / name / f"{i}.json").write_text(json.dumps({
                    "image_id": i, "candidates": [f"c{k}" for k in range(n_c)], "seeds": list(range(pc["n_seeds"])),
                    "blank": 0, "seconds": 10.0, "best": [0, 0], "generator": pc["render"], "target": pc["target"]}))
        if prop != "zero_shot":
            (work / "candidates" / prop / "wild").mkdir(parents=True)
            (work / "candidates" / prop / "wild" / "img0.json").write_text("{}")
    monkeypatch.setattr(rt, "_boot", lambda: {"n_resamples": 200, "confidence": 0.95, "seed": 0})
    monkeypatch.setattr(rt, "_text_embed", lambda texts, cfg, device: np.random.default_rng(len(texts)).normal(size=(len(texts), 16)))
    args = argparse.Namespace(root=str(tmp_path), device="cpu")
    rt.cmd_report(cfg, args)
    out = capsys.readouterr().out
    rep = json.loads((work / "report.json").read_text())
    assert rep["proposers"] == list(cfg["proposers"]) and not rep["finals"] and not rep["traces"]
    assert set(rep["units"]["turbo_turbo__trained_t0"]["curve"]) == {"1", "2"}       # one prompt on two seeds
    assert "8" in rep["units"]["turbo_turbo__both_t05"]["curve"]
    assert rep["proposer"]["turbo_turbo__both_t0__minus__zero_shot_t0"]["1"]["low"] > 0
    assert set(rep["proposer"]["wild_sd15__trained_t0__minus__zero_shot_t0"]) == {"1"}      # one prompt only in that pool
    assert "8" in rep["proposer"]["wild_turbo__trained_t05__minus__zero_shot_t05"]
    held = {p["name"]: p["held"] for p in rep["predictions"]}
    assert all(v is not None for v in held.values()) and "SKIPPED" not in out                 # every prediction is judged
    assert held["joined_prompt_helps_turbo"] and held["greedy_beats_sampling_zero_shot"], (held, out)   # made clearly closer above
    rt.cmd_check(cfg, args)
    assert "pilot check passed" in capsys.readouterr().out


# --------------------------------------------------------------------------
# training data for the search-trained predictor: the same code with configs/distill_data.yaml

DISTILL = "configs/distill_data.yaml"


def test_distill_config_is_consistent():
    cfg = rt.load_config(DISTILL)
    assert "sibling" not in cfg["source"] and cfg["sib"]["hub_prefix"] == cfg["hub_prefix"]
    assert cfg["sib"]["targets"]["generators"] == [] and cfg["sib"]["images"]["split"] == "train"   # the test images are validation images
    assert rt.load_config()["sib"]["images"]["split"] == "validation"
    p = cfg["proposers"]["zero_shot"]
    assert p["kind"] == "model" and rt.max_candidates(cfg, "zero_shot") == 16
    (name, sc), = cfg["searches"].items()
    pc = cfg["pools"][sc["pool"]]
    assert pc["target"] == sc["target"] == "wild" and pc["render"] == "sdxl_turbo" and sc["k"] <= pc["n_candidates"]
    guided = cfg["search_budget"] - sc["k"]
    assert 0 < sc["warmup_steps"] < guided                                        # some steps may change style and description
    fc = cfg["finals"]
    assert [t["path"] for t in fc["traces"]] == [f"{cfg['hub_prefix']}/search/{name}"] and fc["include_text_pick"]
    assert fc["eval_seeds"] >= 1 and fc["recheck_seeds"] >= 1
    assert cfg["predictions"] == [] and cfg["render"]["keep_png"] == []
    with pytest.raises(ValueError, match="source needs"):
        import yaml
        bad = {**yaml.safe_load(open(DISTILL)), "source": {"hub_prefix": "x"}}
        (path := __import__("pathlib").Path(__import__("tempfile").mkdtemp()) / "bad.yaml").write_text(yaml.safe_dump(bad))
        rt.load_config(path)


def test_draw_order_keeps_earlier_draws():
    ok = list(range(100, 160))
    a, b = rt.draw_order(ok, 10, 3), rt.draw_order(ok, 25, 3)
    assert b[:10] == a and len(set(b)) == 25 and set(b) <= set(ok) and a != sorted(a)
    assert rt.draw_order(ok, 10, 4) != a
    with pytest.raises(ValueError):
        rt.draw_order(ok, 61, 3)


def test_checked_prompts_and_label():
    search = {"records": [{"prompt": "c", "score": 0.50}, {"prompt": "x", "score": 0.70}, {"prompt": "y", "score": 0.65},
                          {"prompt": "z", "score": 0.40}],
              "stage1": {"prompts": ["a", "b", "c"], "scores": [0.30, 0.45, 0.50], "best": 2}}
    assert rt.checked_prompts(search, 2, False) == (["x", "y"], [0.70, 0.65], None)
    prompts, scores, pick = rt.checked_prompts(search, 2, True)                   # the CLIP-text pick "a" is added with its own score
    assert (prompts, scores, pick) == (["x", "y", "a"], [0.70, 0.65, 0.30], 2)
    assert rt.checked_prompts(search, 6, True)[2] == 5 and len(rt.checked_prompts(search, 6, True)[0]) == 6   # already among the best: not added twice
    with pytest.raises(ValueError):
        rt.checked_prompts({"records": search["records"]}, 2, True)
    plan = {"image_id": "i", "prompts": prompts, "search_scores": scores, "text_pick": pick}
    sims = np.array([[0.50, 0.52, 0.90, 0.92],        # x: lucky on the search seed only
                     [0.66, 0.68, 0.60, 0.62],        # y: the best over the three search seeds
                     [0.40, 0.42, 0.30, 0.34]])       # a
    row = rt.label_row(plan, sims, 2)
    assert row["target"] == "y" and row["target_index"] == 1 and row["returned"] == "x"
    assert row["target_fresh"] == pytest.approx(0.61) and row["returned_fresh"] == pytest.approx(0.91)   # evaluation seeds do not choose
    assert row["text_pick"] == "a" and row["text_pick_fresh"] == pytest.approx(0.32)
    with pytest.raises(ValueError, match="no evaluation seed"):
        rt.label_row(plan, sims[:, :2], 2)


class _FakeSplit:
    def __init__(self, n):
        from PIL import Image
        self.rows = [{"image": Image.new("RGB", (8, 8) if i % 3 else (4, 4), (i, 0, 0)), "image_name": f"im{i:03d}.png", "prompt": f"prompt {i}",
                      "seed": i, "step": 50, "cfg": 7.0, "sampler": "k_lms", "width": 8 if i % 3 else 4, "height": 8 if i % 3 else 4}
                     for i in range(n)]

    def __getitem__(self, key):
        return [r[key] for r in self.rows] if isinstance(key, str) else self.rows[key]


def test_images_labels_and_resume_on_made_up_data(tmp_path, monkeypatch, capsys):
    import datasets
    cfg = rt.load_config(DISTILL)
    cfg["source"]["images"].update(n=6, size=[8, 8])
    cfg["sib"] = {**cfg["source"], "targets": {"generators": []}}
    calls = []
    monkeypatch.setattr(datasets, "load_dataset", lambda repo, split: calls.append(split) or _FakeSplit(30))
    monkeypatch.setattr(rt, "_boot", lambda: {"n_resamples": 200, "confidence": 0.95, "seed": 0})
    args = argparse.Namespace(root=str(tmp_path))
    rt.cmd_images(cfg, args)
    work = tmp_path / cfg["hub_prefix"]
    rows = json.loads((work / "images.json").read_text())
    assert calls == ["train"] and len(rows) == 6 and all(int(r["image_id"][2:]) % 3 for r in rows)        # only the wanted size
    assert all((work / "images" / f"{r['image_id']}.png").exists() for r in rows)
    rt.cmd_images(cfg, args)
    assert calls == ["train"]                                                     # nothing is loaded again
    cfg["source"]["images"]["n"] = 8
    rt.cmd_images(cfg, args)
    more = json.loads((work / "images.json").read_text())
    assert [r["image_id"] for r in more[:6]] == [r["image_id"] for r in rows] and len(more) == 8

    fname = "distill_data__search__teacher"
    (work / "final" / fname).mkdir(parents=True)
    for n, r in enumerate(more[:5]):                                              # 5 of 8 images are finished
        t, u = np.eye(16)[0], np.eye(16)[1 + n]
        level = np.array([[0.5, 0.5, 0.5, 0.5], [0.8, 0.8, 0.7, 0.7], [0.3, 0.3, 0.3, 0.3], [0.4, 0.4, 0.4, 0.4]])   # cosine to the target; prompt 1 is the best
        e = level[:, :, None] * t + np.sqrt(1 - level[:, :, None] ** 2) * u
        np.savez(work / "final" / fname / f"{r['image_id']}.npz", clip=e, dino=e, target_clip=t, target_dino=t)
        (work / "final" / fname / f"{r['image_id']}.json").write_text(json.dumps({
            "image_id": r["image_id"], "prompts": ["returned", "robust one", "third", "caption pick"], "search_scores": [0.6, 0.58, 0.5, 0.45],
            "text_pick": 3, "recheck_seeds": [1, 2], "eval_seeds": [3, 4], "blank": 0}))
    rt.cmd_labels(cfg, args)
    out = capsys.readouterr().out
    labels = json.loads((work / "labels" / f"{fname}.json").read_text())
    assert len(labels) == 5 and all(x["target"] == "robust one" and x["text_pick"] == "caption pick" for x in labels)
    assert labels[0]["true_prompt"] == more[0]["prompt"] and labels[0]["target_fresh"] > labels[0]["returned_fresh"] > labels[0]["text_pick_fresh"]
    assert "5 labels of 8 images" in out and "label - pick" in out


def test_search_eval_config_is_consistent():
    import yaml
    cfg, main, decode = rt.load_config("configs/search_eval.yaml"), rt.load_config(), rt.load_config(DECODE)
    from promptrec.experiments.sibling_test import load_parts
    vlm, _ = load_parts(cfg["sib"])
    props = cfg["proposers"]
    runs = yaml.safe_load(open("configs/train_search.yaml"))["runs"]
    assert {p["path"] for p in props.values() if p["kind"] == "adapter"} == {"predictor/search", "predictor/control"} and {"search", "control"} <= set(runs)
    assert props["zero_shot_t0"] == decode["proposers"]["zero_shot_t0"]                 # the greedy caption of the decoding test
    seeds = [p["seed_index"] for n, p in props.items() if p["kind"] == "adapter"]
    used = {vlm["seed_index"]} | {p["seed_index"] for c in (main, decode) for p in c["proposers"].values() if "seed_index" in p}
    assert len(seeds) == len(set(seeds)) and not set(seeds) & used
    for name, p in props.items():
        if p["kind"] in ("adapter", "model"):
            s_ = rt.sampling_of(vlm, p)
            assert 1 <= s_["n_candidates"] <= s_["n_sample"] and (s_["temperature"] > 0 or s_["n_sample"] == 1)
    assert cfg["sib"]["images"]["split"] != rt.load_config(DISTILL)["sib"]["images"]["split"]   # test images are not training images
    assert all(a in props and b in props for a, b in cfg["report"]["pairs"])
    for p in cfg["predictions"]:
        for side in (p["a"], p["b"]):
            pc = cfg["pools"][side["pool"]]
            cap = min(rt.max_candidates(cfg, side["proposer"]) or pc["n_candidates"], pc["n_candidates"])
            assert side["proposer"] in props and p["n"] <= cap * pc["n_seeds"]


# --------------------------------------------------------------------------
# more images for the key table: the same code with configs/recreate_more.yaml

MORE = "configs/recreate_more.yaml"


def test_recreate_more_config_is_consistent():
    cfg, main = rt.load_config(MORE), rt.load_config()
    ic = cfg["sib"]["images"]
    assert ic["split"] == main["sib"]["images"]["split"] and ic["exclude"] == f"{main['sib']['hub_prefix']}/images.json"   # new images of the same split
    assert cfg["search_budget"] == main["search_budget"] and cfg["finals"]["eval_seeds"] == main["finals"]["eval_seeds"]
    assert cfg["finals"]["top"] == main["finals"]["top"] and cfg["finals"]["recheck_seeds"] == main["finals"]["recheck_seeds"]
    assert cfg["searches"]["plus"]["k"] == main["searches"]["plus_wild"]["k"]
    assert (cfg["pools"]["wild_turbo"]["n_candidates"], cfg["pools"]["wild_turbo"]["n_seeds"]) == \
           (main["pools"]["wild_turbo"]["n_candidates"], main["pools"]["wild_turbo"]["n_seeds"])
    assert {s["start"] for s in cfg["searches"].values()} == {"blip", "text_pick", "best_of_top"}
    listed = [p for paths in cfg["report"]["promptminer"].values() for p in paths]
    assert listed == [f"{cfg['hub_prefix']}/search/{n}" for n in cfg["searches"]] == [t["path"] for t in cfg["finals"]["traces"]]
    assert all(a in listed and b in listed for a, b in cfg["finals"]["compare"])
    names = [p["name"] for p in cfg["predictions"]]
    assert len(names) == len(set(names))
    for p in cfg["predictions"]:
        for side in (p["a"], p["b"]):
            if "pool" in side:
                pc = cfg["pools"][side["pool"]]
                assert side["proposer"] in cfg["proposers"] and p["n"] <= pc["n_candidates"] * pc["n_seeds"]
            elif "final" in side:
                assert side["final"] in listed and side["stat"] in ("reported", "fresh", "fresh_robust", "fresh_dino")
            else:
                assert side["trace"] in listed and p.get("n_b", p["n"]) <= cfg["search_budget"]


def test_images_of_an_earlier_test_are_not_drawn_again():
    names = [f"im{i}.png" for i in range(10)]
    assert rt.without_excluded([0, 2, 3, 5, 9], names, [{"image_id": "im2"}, {"image_id": "im9"}, {"image_id": "other"}]) == [0, 3, 5]
    with pytest.raises(ValueError, match="no image of this split"):
        rt.without_excluded([0, 1], names, [{"image_id": "elsewhere"}])


def test_search_starts_from_blip_and_from_the_caption_pick(tmp_path, monkeypatch):
    cfg = rt.load_config(MORE)
    work = tmp_path / cfg["hub_prefix"]
    args = argparse.Namespace(root=str(tmp_path), device="cpu")
    (work / "base" / "pm_blip").mkdir(parents=True)
    (work / "base" / "pm_blip" / "img0.json").write_text(json.dumps({"image_id": "img0", "base_prompt": "a blip caption"}))
    assert rt._search_start(args, cfg, "pm_blip", cfg["searches"]["pm_blip"], "img0", None) == ("a blip caption", None)
    t = np.eye(4)[0]
    for sub, body in (("plan", None), ("emb", None)):
        (work / sub / "wild_turbo__zero_shot").mkdir(parents=True)
    (work / "plan" / "wild_turbo__zero_shot" / "img0.json").write_text(json.dumps({"image_id": "img0", "candidates": ["far", "near", "middle"]}))
    np.savez(work / "emb" / "wild_turbo__zero_shot" / "img0.npz", clip=np.ones((3, 2, 4)), dino=np.ones((3, 2, 4)), target_clip=t, target_dino=t)

    class Clip:
        def embed_text(self, texts):
            return np.array([{"far": [0.1, 1, 0, 0], "near": [1, 0.1, 0, 0], "middle": [0.5, 0.5, 0, 0]}[x] for x in texts])

    assert rt._search_start(args, cfg, "pm_caption", cfg["searches"]["pm_caption"], "img0", Clip()) == ("near", None)
    start, stage = rt._search_start(args, cfg, "plus", {**cfg["searches"]["plus"], "k": 2}, "img0", Clip())
    assert stage["prompts"] == ["near", "middle"] and stage["k"] == 2


def test_a_short_first_stage_does_not_cost_the_search_renders():
    """A first stage of m prompts and its search make `budget` renders together, also when the pool had fewer
    candidates than the configured k (then m < k)."""
    assert rt.search_queries(100, None) == 100
    full = {"k": 8, "prompts": [f"p{i}" for i in range(8)], "scores": [0.1] * 8, "best": 0}
    short = {"k": 8, "prompts": [f"p{i}" for i in range(5)], "scores": [0.1] * 5, "best": 0}
    for stage in (full, short):
        q = rt.search_queries(100, stage)
        search = {"stage1": stage, "records": [{"prompt": stage["prompts"][0], "score": 0.1}] + [{"prompt": f"n{i}", "score": 0.2} for i in range(q - 1)]}
        assert len(rt.trace_scores(search)) == 100
    assert rt.search_queries(100, full) == 93 and rt.search_queries(100, short) == 96


def test_evaluation_seeds_are_batched_the_same_for_every_method():
    """The batches that hold evaluation seeds do not depend on the number of re-check seeds."""
    ev = list(range(10, 18))
    with_recheck, without = rt.final_batches([1, 2], ev, 5), rt.final_batches([], ev, 5)
    assert with_recheck == [[1, 2], [10, 11, 12, 13, 14], [15, 16, 17]] and without == with_recheck[1:]
    assert [s for b in with_recheck for s in b] == [1, 2] + ev                    # the order the embeddings are stored in
    assert rt.final_batches([1, 2, 3, 4, 5, 6], [], 4) == [[1, 2, 3, 4], [5, 6]] and rt.final_batches([], [], 4) == []
