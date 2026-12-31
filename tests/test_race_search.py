"""Searches of kind `race` in the recreation test (search, final, check, report) on made-up files with a fake
generator and a fake CLIP, and the pieces they share with PromptMiner's traces."""
import argparse
import copy
import json
import math

import numpy as np
import pytest
from PIL import Image

from promptrec.experiments import recreate_test as rt
from promptrec.seeds import derive_seed, load_seed_config

JMORE = "configs/joined_more.yaml"
IDS = ["img0", "img1"]
STORED = ["cand C", "cand A", "cand B"]                  # stored order; CLIP-text order is A, B, C
TEXT = {"cand A": 0.9, "cand B": 0.8, "cand C": 0.1}     # text closeness to the target
LEVEL = {"cand A": 0.4, "cand B": 0.7, "cand C": 0.5}    # a render's score on a seed the table does not name (e.g. evaluation seeds)
TABLE = {("cand A", 0): 0.9, ("cand A", 1): 0.3,         # A: lucky on seed 0, poor on seed 1
         ("cand B", 0): 0.7, ("cand B", 1): 0.72, ("cand B", 2): 0.7, ("cand C", 0): 0.5}
BUDGET = 6


def _q(x):
    return round(x * 255) / 255                           # what survives the fake image's 8-bit channel


def _vec(s):
    return np.array([s, math.sqrt(max(0.0, 1 - s * s)), 0.0, 0.0])


class FakeGen:
    made, calls, seed_index = 0, [], {}

    def __init__(self, name, spec, device="cuda"):
        FakeGen.made += 1

    def render(self, prompt, seed):
        FakeGen.calls.append((prompt, seed))
        s = TABLE.get((prompt, FakeGen.seed_index.get(seed)), LEVEL[prompt])
        im = Image.new("RGB", (2, 2), (round(s * 255), 0, 0))
        im.putpixel((1, 1), (0, 255, 0))                  # not uniform: not a blank render
        return im

    def render_many(self, prompt, seeds):
        return [self.render(prompt, s) for s in seeds]


class FakeClip:
    def __init__(self, *args, **kwargs):
        pass

    def embed(self, images):                             # the target is blue; a render's red channel is its cosine to it
        out = []
        for im in images:
            r, _, b = im.convert("RGB").getpixel((0, 0))
            out.append(np.eye(4)[0] if b == 255 else _vec(r / 255))
        return np.array(out)

    def embed_text(self, texts):
        return np.array([_vec(TEXT[t]) for t in texts])


class NoVLM:
    def __init__(self, *args, **kwargs):
        raise AssertionError("a race must not load the VLM")


def _config():
    cfg = rt.load_config(JMORE)
    cfg = copy.deepcopy(cfg)
    cfg["proposers"] = {"zero_shot": cfg["proposers"]["zero_shot"]}
    cfg["pools"] = {}
    cfg["search_budget"] = BUDGET
    cfg["searches"] = {"race_a": {"kind": "race", "target": "wild", "proposer": "zero_shot", "n_candidates": 3,
                                  "rule": {"name": "ucb", "bonus": 0}, "mean_pick_min_renders": 2},
                       "pm_done": {"target": "wild", "start": "blip"}}       # a PromptMiner search whose files are there
    cfg["finals"] = {"traces": [{"path": "joined_more/search/race_a", "target": "wild"}], "top": 1, "recheck_seeds": 0,
                     "eval_seeds": 3, "batch": 2, "compare": []}
    cfg["report"] = {"budgets": [1, 2, 4, 6], "compare_at": [1, 4], "promptminer": {}, "family": {}, "pairs": [],
                     "traces": ["recreate_more/search/pm_blip", "joined_more/search/race_a"]}
    cfg["predictions"] = [
        {"name": "race_beats_pm_at_6", "text": "t", "a": {"trace": "joined_more/search/race_a"}, "b": {"trace": "recreate_more/search/pm_blip"},
         "n": 6, "mean_above": 0.0},
        {"name": "mean_pick_beats_returned", "text": "t", "a": {"final": "joined_more/search/race_a", "stat": "fresh_mean_pick"},
         "b": {"final": "joined_more/search/race_a", "stat": "fresh"}, "mean_above": 0.0}]
    rt.check_settings(cfg)
    return cfg


@pytest.fixture
def run(tmp_path, monkeypatch):
    import promptrec.eval.metrics as metrics
    import promptrec.experiments.pm_test as pm_test
    import promptrec.gen.pipelines as pipelines
    cfg, seed_cfg = _config(), load_seed_config()
    sib = tmp_path / "recreate_more"
    (sib / "images").mkdir(parents=True)
    (sib / "images.json").write_text(json.dumps([{"image_id": i, "prompt": "true"} for i in IDS]))
    for i in IDS:
        Image.new("RGB", (2, 2), (0, 0, 255)).save(sib / "images" / f"{i}.png")
        f = tmp_path / "recreate_more" / "candidates" / "zero_shot" / "wild" / f"{i}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"candidates": [{"idx": k, "text": t} for k, t in enumerate(STORED + ["cand D"])]}))
        for path in ("joined_more/search/pm_done", "recreate_more/search/pm_blip"):
            (tmp_path / path).mkdir(parents=True, exist_ok=True)
            (tmp_path / path / f"{i}.json").write_text(json.dumps({"image_id": i, "render_seed": 1, "seconds": 9.0, "parsed_share": 1.0,
                                                                   "records": [{"prompt": f"p{q}", "score": 0.5} for q in range(BUDGET)]}))
    FakeGen.made, FakeGen.calls = 0, []
    FakeGen.seed_index = {derive_seed(seed_cfg, "search", i, j): j for i in IDS for j in range(BUDGET)}
    monkeypatch.setattr(pipelines, "Generator", FakeGen)
    monkeypatch.setattr(pipelines, "load_generator_config", lambda path=None: {"sdxl_turbo": {}})
    monkeypatch.setattr(metrics, "ClipImageScorer", FakeClip)
    monkeypatch.setattr(metrics, "DinoImageScorer", FakeClip)
    monkeypatch.setattr(pm_test, "Qwen2VLMutator", NoVLM)
    monkeypatch.setattr(rt, "_device_name", lambda: "cpu")
    monkeypatch.setattr(rt, "_boot", lambda: {"n_resamples": 200, "confidence": 0.95, "seed": 0})
    return cfg, argparse.Namespace(root=str(tmp_path), device="cpu", shard=0, n_shards=1), seed_cfg


def test_race_search_writes_the_trace_and_skips_finished_images(run):
    cfg, args, seed_cfg = run
    rt.cmd_search(cfg, args)
    assert FakeGen.made == 1 and len(FakeGen.calls) == BUDGET * len(IDS)
    work = __import__("pathlib").Path(args.root) / "joined_more"
    for n, i in enumerate(IDS):
        d = json.loads((work / "search" / "race_a" / f"{i}.json").read_text())
        assert d["candidates"] == ["cand A", "cand B", "cand C"] and d["n_candidates"] == 3        # the first 3 stored, CLIP-text order
        assert d["kind"] == "race" and d["start"] == "race" and d["rule"] == {"name": "ucb", "bonus": 0} and d["seconds"] >= 0
        pairs = [(r["candidate"], r["seed_index"]) for r in d["records"]]
        assert pairs == [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (1, 2)]      # greedy: A, then B once A's mean fell
        for r in d["records"]:
            assert r["prompt"] == d["candidates"][r["candidate"]]
            assert r["seed"] == derive_seed(seed_cfg, "search", i, r["seed_index"]) == rt.render_seeds(seed_cfg, cfg, i, 3)[r["seed_index"]]
            assert r["score"] == pytest.approx(_q(TABLE[(r["prompt"], r["seed_index"])]))
        assert FakeGen.calls[n * BUDGET:(n + 1) * BUDGET] == [(r["prompt"], r["seed"]) for r in d["records"]]
        assert d["returned"] == {"prompt": "cand A", "candidate": 0, "seed_index": 0, "seed": d["records"][0]["seed"], "score": d["records"][0]["score"]}
        assert d["mean_pick"]["prompt"] == "cand B" and d["mean_pick"]["candidate"] == 1 and d["mean_pick"]["renders"] == 3
        assert d["mean_pick"]["mean"] == pytest.approx(np.mean([_q(0.7), _q(0.72), _q(0.7)]))
        # the trace readers work on it as they are
        assert rt.trace_scores(d) == [r["score"] for r in d["records"]] and rt.trace_prompts(d) == [r["prompt"] for r in d["records"]]
        assert rt.best_at(d, 6) == ("cand A", d["records"][0]["score"]) and rt.trace_best(rt.trace_scores(d), 3) == d["records"][0]["score"]
        top = rt.top_prompts(d, 10)
        assert [p for p, _ in top] == ["cand A", "cand B", "cand C"]                                 # each distinct prompt once ...
        assert dict(top) == {p: max(r["score"] for r in d["records"] if r["prompt"] == p) for p in d["candidates"]}   # ... with its best score
    timing = json.loads((work / "timing" / "search_race_a_shard0.json").read_text())
    assert timing[-1]["images"] == 2 and not (work / "timing" / "search_pm_done_shard0.json").exists()
    stamp = {p: p.stat().st_mtime_ns for p in (work / "search").rglob("*.json")}
    rt.cmd_search(cfg, args)                                                   # finished images are skipped: nothing is loaded
    assert FakeGen.made == 1 and len(FakeGen.calls) == BUDGET * len(IDS)
    assert {p: p.stat().st_mtime_ns for p in (work / "search").rglob("*.json")} == stamp


def test_only_selects_one_search(run):
    cfg, args, _ = run
    with pytest.raises(SystemExit, match="no search of that name"):
        rt.cmd_search(cfg, argparse.Namespace(**vars(args), only="nope"))
    rt.cmd_search(cfg, argparse.Namespace(**vars(args), only="race_a"))
    assert FakeGen.made == 1
    with pytest.raises(SystemExit, match="finals.traces has no"):
        rt.cmd_final(cfg, argparse.Namespace(**vars(args), only="pm_done"))
    rt.cmd_final(cfg, argparse.Namespace(**vars(args), only="race_a"))
    assert (__import__("pathlib").Path(args.root) / "joined_more" / "final" / "joined_more__search__race_a" / "img0.npz").exists()
    with pytest.raises(SystemExit):
        rt.main(["report", "--root", args.root, "--only", "race_a", "--config", JMORE])                # search and final only


def test_a_race_without_candidates_stops(run):
    cfg, args, _ = run
    f = __import__("pathlib").Path(args.root) / "recreate_more" / "candidates" / "zero_shot" / "wild" / "img1.json"
    f.write_text(json.dumps({"candidates": []}))
    with pytest.raises(SystemExit, match="race race_a img1: proposer zero_shot has no candidate"):
        rt.cmd_search(cfg, args)


def test_final_check_and_report_of_a_race(run, capsys):
    cfg, args, seed_cfg = run
    work = __import__("pathlib").Path(args.root) / "joined_more"
    rt.cmd_search(cfg, args)
    rt.cmd_final(cfg, args)
    for i in IDS:
        plan = json.loads((work / "final" / "joined_more__search__race_a" / f"{i}.json").read_text())
        assert plan["prompts"] == ["cand A", "cand B"] and plan["mean_pick"] == 1 and plan["text_pick"] is None    # top 1 + the mean pick
        assert plan["search_scores"] == [pytest.approx(_q(0.9)), pytest.approx(_q(0.72))]                         # the mean pick's best score
        assert plan["recheck_seeds"] == [] and plan["eval_seeds"] == [derive_seed(seed_cfg, "eval", i, k) for k in range(3)]
        with np.load(work / "final" / "joined_more__search__race_a" / f"{i}.npz") as z:
            assert z["clip"].shape[:2] == (2, 3)
            s = rt._sims({k: z[k] for k in z.files}, "clip")
        assert s[0] == pytest.approx(_q(LEVEL["cand A"])) and s[1] == pytest.approx(_q(LEVEL["cand B"]))
        row = rt.label_row(plan, s, 0)                                      # labels work without a re-check seed
        assert row["target"] == "cand A" and row["mean_pick"] == "cand B" and row["mean_pick_fresh"] == pytest.approx(_q(0.7))
    n_calls = len(FakeGen.calls)
    rt.cmd_final(cfg, args)                                                   # finished: nothing rendered again
    assert len(FakeGen.calls) == n_calls

    rt.cmd_check(cfg, args)
    out = capsys.readouterr().out
    assert "pilot check passed" in out and "race race_a img0: first" in out and f"mean pick {_q(0.7):.4f} on fresh seeds" in out

    rt.cmd_report(cfg, args)
    out = capsys.readouterr().out
    rep = json.loads((work / "report.json").read_text())
    assert set(rep["traces"]) == {"recreate_more/search/pm_blip", "joined_more/search/race_a"}
    assert rep["traces"]["joined_more/search/race_a"]["kind"] == "race" and "kind" not in rep["traces"]["recreate_more/search/pm_blip"]
    assert rep["traces"]["joined_more/search/race_a"]["curve"]["6"]["mean"] == pytest.approx(_q(0.9))
    assert "race, joined_more/search/race_a |" in out and "PromptMiner, recreate_more/search/pm_blip |" in out
    f = rep["finals"]["joined_more/search/race_a"]
    assert f["fresh"]["mean"] == pytest.approx(_q(0.4)) and f["fresh_mean_pick"]["mean"] == pytest.approx(_q(0.7))
    assert f["mean_pick_minus_returned"]["mean"] == pytest.approx(_q(0.7) - _q(0.4)) and "mean pick - returned" in out
    assert [p["held"] for p in rep["predictions"]] == [True, True] and "SKIPPED" not in out


def test_report_keeps_the_closest_render_of_a_shorter_trace(run, capsys):
    """A search that made fewer renders than the others (fewer first renders) is not dropped at the larger budgets."""
    cfg, args, _ = run
    root = __import__("pathlib").Path(args.root)
    rt.cmd_search(cfg, args)
    rt.cmd_final(cfg, args)
    f = root / "recreate_more" / "search" / "pm_blip" / "img1.json"
    d = json.loads(f.read_text())
    d["records"] = d["records"][:BUDGET - 2]
    d["records"][1]["score"] = 0.6                                        # its closest render, kept for the budgets it did not reach
    f.write_text(json.dumps(d))
    rt.cmd_report(cfg, args)
    out = capsys.readouterr().out
    rep = json.loads((root / "joined_more" / "report.json").read_text())
    curve = rep["traces"]["recreate_more/search/pm_blip"]["curve"]
    assert curve[str(BUDGET)]["mean"] == pytest.approx((0.5 + 0.6) / 2) and curve["1"]["mean"] == pytest.approx(0.5)
    assert f"1 of 2 images made fewer than {BUDGET} renders" in out and "SKIPPED" not in out
    assert rep["predictions"][0]["held"] is True                         # the prediction at the full budget is evaluated


def test_final_stops_when_a_search_seed_is_an_evaluation_seed(run):
    cfg, args, seed_cfg = run
    work = __import__("pathlib").Path(args.root) / "joined_more"
    rt.cmd_search(cfg, args)
    f = work / "search" / "race_a" / "img1.json"
    d = json.loads(f.read_text())
    d["records"][-1]["seed"] = derive_seed(seed_cfg, "eval", "img1", 0)
    f.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="img1: an evaluation seed is a seed its search rendered on"):
        rt.cmd_final(cfg, args)


@pytest.mark.parametrize("corrupt, msg", [
    (lambda d: d["records"][3].update(seed=d["records"][3]["seed"] + 1), "render 3: seed"),
    (lambda d: d["records"][4].update(seed_index=2), "render 4: candidate 1 on seed index 2, expected 1"),
    (lambda d: d["records"].pop(), "5 renders instead of 6"),
    (lambda d: d["returned"].update(candidate=1), "`returned`"),
    (lambda d: d["mean_pick"].update(renders=2), "`mean_pick`"),
    (lambda d: d["records"].insert(0, d["records"].pop(1)), "the first 3 renders are not"),
])
def test_check_fails_on_a_corrupted_race_trace(run, corrupt, msg):
    cfg, args, _ = run
    work = __import__("pathlib").Path(args.root) / "joined_more"
    rt.cmd_search(cfg, args)
    rt.cmd_final(cfg, args)
    p = work / "search" / "race_a" / "img1.json"
    d = json.loads(p.read_text())
    corrupt(d)
    p.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match=f"race race_a img1: .*{__import__('re').escape(msg)}"):
        rt.cmd_check(cfg, args)


def test_race_settings_are_checked():
    cfg = _config()
    for change, msg in (({"rule": {"name": "softmax"}}, "unknown race rule"), ({"rule": {"name": "ucb"}}, "bonus"),
                        ({"n_candidates": 0}, "n_candidates"), ({"mean_pick_min_renders": 0}, "mean_pick_min_renders"),
                        ({"proposer": "nobody"}, "not a proposer"), ({"pool": "x"}, "needs exactly the keys"),
                        ({"kind": "beam"}, "unknown kind")):
        bad = copy.deepcopy(cfg)
        bad["searches"]["race_a"].update(change)
        with pytest.raises(ValueError, match=msg):
            rt.check_settings(bad)
    bad = copy.deepcopy(cfg)
    bad["report"]["traces"] = "x/search"
    with pytest.raises(ValueError, match="report.traces"):
        rt.check_settings(bad)
    assert rt.search_seed_count(cfg) == BUDGET - 3 + 1 and rt.targets_of(cfg) == ["wild"]


def test_mean_pick_joins_the_checked_prompts():
    search = {"records": [{"prompt": "a", "score": 0.9}, {"prompt": "b", "score": 0.7}, {"prompt": "b", "score": 0.72}],
              "mean_pick": {"prompt": "b", "candidate": 1, "mean": 0.71, "renders": 2}}
    prompts, scores, _ = rt.checked_prompts(search, 1, False)
    assert rt.with_mean_pick(search, prompts, scores) == (["a", "b"], [0.9, 0.72], 1)
    assert (prompts, scores) == (["a"], [0.9])                               # the inputs are not changed
    assert rt.with_mean_pick(search, *rt.checked_prompts(search, 2, False)[:2]) == (["a", "b"], [0.9, 0.72], 1)   # already there
    assert rt.with_mean_pick({"records": search["records"]}, ["a"], [0.9]) == (["a"], [0.9], None)
    plan = {"records": search["records"], "render_seed": 5}
    assert rt.shot_plan(plan, [2], [7])[0]["seed"] == 5                      # PromptMiner: its one search seed
    raced = {"records": [{**r, "seed": 10 + k} for k, r in enumerate(search["records"])]}
    assert [x["seed"] for x in rt.shot_plan(raced, [1, 3], [7])] == [10, 10, 7]   # a race: the closest render's own seed
