"""Our own search stage on the 150 new originals (configs/race_more.yaml): stored captions and trained prompts joined
with reuse on CPU, two races, no pools; and the joined-candidate rule shared with the live demo."""
import argparse
import json
import re
from pathlib import Path

import pytest
import yaml

from promptrec.experiments import live_demo as ld
from promptrec.experiments import race
from promptrec.experiments import recreate_test as rt

RACE, JMORE, MORE, PM = "configs/race_more.yaml", "configs/joined_more.yaml", "configs/recreate_more.yaml", "configs/pm_test.yaml"


def test_race_more_config_is_consistent():
    cfg, jmore, more = rt.load_config(RACE), rt.load_config(JMORE), rt.load_config(MORE)
    pm = yaml.safe_load(open(PM))
    assert cfg["hub_prefix"] == "race_more" and cfg["hub_prefix"] not in (jmore["hub_prefix"], more["hub_prefix"])
    assert cfg["source"] == jmore["source"] == more["source"] and cfg["sib"] == jmore["sib"]        # the same 150 images
    props = cfg["proposers"]
    assert props["zero_shot"] == jmore["proposers"]["zero_shot"] == {"kind": "stored", "path": "recreate_more/candidates/zero_shot"}
    assert props["turbo_t05"] == {"kind": "stored", "path": f"{jmore['hub_prefix']}/candidates/turbo_t05"} and jmore["proposers"]["turbo_t05"]["kind"] == "adapter"
    assert props["joined"] == {**jmore["proposers"]["joined"], "reuse": True}                       # notebook 19's join, with reuse
    text = Path(RACE).read_text()
    assert "kind: adapter" not in text and "kind: model" not in text and "seed_index" not in text   # nothing is sampled
    assert cfg["pools"] == {} and "batch" not in cfg["render"]
    assert list(cfg["searches"]) == ["race_joined", "race_captions"]
    a, b = cfg["searches"]["race_joined"], cfg["searches"]["race_captions"]
    assert {k: v for k, v in a.items() if k != "proposer"} == {k: v for k, v in b.items() if k != "proposer"}
    assert (a["proposer"], b["proposer"]) == ("joined", "zero_shot") and a["kind"] == "race" and a["target"] == "wild"
    assert len(re.findall(r"\bname:\s*ucb", text)) == 1                                             # the rule is written once
    race.check_rule(a["rule"])
    assert a["n_candidates"] == 16 and a["mean_pick_min_renders"] >= 1
    assert cfg["search_budget"] == jmore["search_budget"] == more["search_budget"] == pm["search"]["max_query"] == 100
    assert cfg["seeds"] == jmore["seeds"] == more["seeds"] and cfg["metrics"] == jmore["metrics"]
    fc = cfg["finals"]
    own = [f"{cfg['hub_prefix']}/search/{n}" for n in cfg["searches"]]
    assert [t["path"] for t in fc["traces"]] == own and all(t["target"] == "wild" for t in fc["traces"])
    assert fc["top"] == 1 and fc["recheck_seeds"] == 0 and fc["compare"] == [] and not fc.get("include_text_pick")
    assert fc["eval_seeds"] == jmore["finals"]["eval_seeds"] == more["finals"]["eval_seeds"] and fc["batch"] == jmore["finals"]["batch"]
    rc = cfg["report"]
    assert rc["budgets"] == [8, 16, 32, 48, 64, 100] and set(rc["compare_at"]) <= set(rc["budgets"]) and max(rc["budgets"]) == cfg["search_budget"]
    assert rc["promptminer"] == {} and rc["family"] == {} and rc["pairs"] == []
    stored = [f"{more['hub_prefix']}/search/pm_blip", f"{more['hub_prefix']}/search/plus", f"{jmore['hub_prefix']}/search/plus_joined"]
    assert rc["traces"] == stored + own and rt.report_traces(cfg) == stored + own and rt.read_traces(cfg) == stored + own
    assert "pm_blip" in more["searches"] and "plus" in more["searches"] and "plus_joined" in jmore["searches"]
    # predictions: unique names, a bound each, sides this run has (its report's traces at budgets it reports, its own finals)
    preds = cfg["predictions"]
    assert len({q["name"] for q in preds}) == len(preds) >= 6
    for q in preds:
        assert any(k in q for k in ("mean_above", "low_above")) and q["text"]
        for side, n in ((q["a"], q.get("n")), (q["b"], q.get("n_b", q.get("n")))):
            if "trace" in side:
                assert side["trace"] in rc["traces"] and n in rc["budgets"]
            else:
                assert side["final"] in own and side["stat"] in ("fresh", "fresh_mean_pick") and n is None
    gate = {q["name"]: q for q in preds}
    assert gate["race_beats_promptminer_at_100"]["low_above"] == 0.0 and gate["race_not_below_sample_then_search_at_100"]["mean_above"] == -0.005
    assert rt.targets_of(cfg) == ["wild"] and rt.search_seed_count(cfg) == 100 - 16 + 1


def test_concat_with_reuse_is_the_live_demos_join():
    caps, tr = [f"c{j}" for j in range(5)], ["t0", "t1"]
    assert rt.concat_candidates([tr, caps], ", ", reuse=True) == ["t0, c0", "t1, c1", "t0, c2", "t1, c3", "t0, c4"]
    assert rt.concat_candidates([[], caps], ", ", reuse=True) == caps                                 # no trained prompt: captions alone
    assert rt.concat_candidates([tr, caps], ", ") == ["t0, c0", "t1, c1"]                             # without reuse: the shorter list
    full = [f"t{j}" for j in range(7)]
    assert rt.concat_candidates([full, caps], ", ", reuse=True) == rt.concat_candidates([full, caps], ", ")
    assert rt.concat_candidates([tr, []], ", ", reuse=True) == [] and rt.concat_candidates([], ", ", reuse=True) == []
    for trained in ([], tr, full, ["t0"] * 5):
        for reuse in (True, False):
            out, _ = ld.join_candidates(trained, caps, ", ", reuse)
            assert out == rt.concat_candidates([trained, caps], ", ", reuse=reuse)
    cfg = rt.load_config(RACE)
    assert rt.max_candidates(cfg, "joined") is None                                                    # the captions' number (not capped)
    cfg["proposers"]["zero_shot"]["sampling"] = {"n_candidates": 16}
    cfg["proposers"]["turbo_t05"]["sampling"] = {"n_candidates": 4}
    assert rt.max_candidates(cfg, "joined") == 16
    cfg["proposers"]["joined"]["reuse"] = False
    assert rt.max_candidates(cfg, "joined") == 4
    cfg["proposers"]["joined"]["reuse"] = "yes"
    with pytest.raises(ValueError, match="reuse"):
        rt.check_settings(cfg)


def _stored(root: Path, ids, n_trained):
    (root / "recreate_more").mkdir(parents=True)
    (root / "recreate_more" / "images.json").write_text(json.dumps([{"image_id": i, "prompt": "p"} for i in ids]))
    for i, n in zip(ids, n_trained):
        for path, texts in (("recreate_more/candidates/zero_shot", [f"cap {k} of {i}" for k in range(16)]),
                            ("joined_more/candidates/turbo_t05", [f"by bob, trained {k}, by bob" for k in range(n)])):
            f = root / path / "wild" / f"{i}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"candidates": [{"idx": k, "text": t} for k, t in enumerate(texts)]}))


def test_propose_joins_stored_parts_without_a_model(tmp_path, monkeypatch):
    import promptrec.vlm.propose as propose

    class NoModel:
        def __init__(self, *args, **kwargs):
            raise AssertionError("no model may be loaded to join stored candidates")

    monkeypatch.setattr(propose, "Proposer", NoModel)
    monkeypatch.setattr(rt, "adapter_info", lambda p: (_ for _ in ()).throw(AssertionError("no Hub call")))
    cfg, ids = rt.load_config(RACE), ["img0", "img1", "img2"]
    _stored(tmp_path, ids, [16, 4, 0])
    args = argparse.Namespace(root=str(tmp_path), device="cpu", shard=0, n_shards=1)
    rt.cmd_propose(cfg, args)                                         # pools: {}: the searches' target is joined
    work = tmp_path / "race_more" / "candidates" / "joined" / "wild"
    out = {i: json.loads((work / f"{i}.json").read_text()) for i in ids}
    texts = {i: [c["text"] for c in d["candidates"]] for i, d in out.items()}
    assert texts["img0"][3] == "by bob, trained 3, cap 3 of img0" and len(texts["img0"]) == 16        # repeated items removed
    assert len(texts["img1"]) == 16 and texts["img1"][5] == "by bob, trained 1, cap 5 of img1"         # 4 trained prompts used again
    assert texts["img2"] == [f"cap {k} of img2" for k in range(16)]                                     # none: the captions alone
    assert out["img1"]["reuse"] is True and out["img1"]["joiner"] == ", "
    assert rt._candidates(args, cfg, "joined", "wild", "img1") == texts["img1"]
    stamp = {p: p.stat().st_mtime_ns for p in work.glob("*.json")}
    rt.cmd_propose(cfg, args)                                         # finished: nothing written again
    assert {p: p.stat().st_mtime_ns for p in work.glob("*.json")} == stamp
    # without reuse (notebook 19's rule) the same code keeps the shorter list and writes no `reuse` key
    cfg["proposers"]["joined"]["reuse"] = False
    cfg["hub_prefix"] = "no_reuse"
    rt.cmd_propose(cfg, args)
    d = json.loads((tmp_path / "no_reuse" / "candidates" / "joined" / "wild" / "img1.json").read_text())
    assert len(d["candidates"]) == 4 and "reuse" not in d


def test_pull_fetches_what_the_run_needs(tmp_path, monkeypatch):
    import huggingface_hub
    cfg = rt.load_config(RACE)
    asked = {}
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: asked.update(kw))
    rt.cmd_pull(cfg, argparse.Namespace(root=str(tmp_path)))
    pats = asked["allow_patterns"]
    for p in ("race_more/**", "recreate_more/images.json", "recreate_more/images/*", "recreate_more/candidates/zero_shot/**",
              "joined_more/candidates/turbo_t05/**", "recreate_more/search/pm_blip/*.json", "recreate_more/search/plus/*.json",
              "joined_more/search/plus_joined/*.json"):
        assert p in pats, p
    assert "joined_more/**" not in pats and len(pats) == len(set(pats))


def test_notebook_runs_the_main_race_first():
    nb = json.loads(Path("notebooks/23_race_more_v1.0.0.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert 'CONFIG = "configs/race_more.yaml"' in code and "Qwen" not in code
    order = [code.index(x) for x in ('run("propose"', '["search", "final"], extra="--limit 2"', "search --only race_joined",
                                     "final --only race_joined", "search --only race_captions", "final --only race_captions", 'run("report"')]
    assert order == sorted(order)
    for name in ("race_joined", "race_captions"):
        assert name in rt.load_config(RACE)["searches"]
