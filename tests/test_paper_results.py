"""The paper's numbers (promptrec.experiments.paper_results): padding, bootstrap, rounding once, macro and table writers,
a run on a tiny synthetic mirror of the results repo (--local), and the failure messages."""
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from promptrec.experiments import paper_results as pr

BCFG = {"resamples": 10000, "seed": 0, "quantiles": [0.025, 0.975]}
FCFG = yaml.safe_load(Path("configs/paper_results.yaml").read_text())["format"]


# ---------------------------------------------------------------- statistics

def test_padding_keeps_the_closest_render():
    p = pr.padded([0.5, 0.7, 0.6], 6)
    assert p.tolist() == [0.5, 0.7, 0.7, 0.7, 0.7, 0.7]
    assert pr.padded([0.1] * 4, 4).tolist() == [0.1] * 4
    with pytest.raises(ValueError, match="5 renders"):
        pr.padded([0.1] * 5, 4)
    with pytest.raises(ValueError):
        pr.padded([], 4)


def test_bootstrap_is_deterministic_and_as_the_reference_scripts():
    v = np.random.default_rng(3).normal(size=37)
    a, b = pr.boot(v, BCFG), pr.boot(v, BCFG)
    assert a == b
    m = v[np.random.default_rng(0).integers(0, len(v), (10000, len(v)))].mean(1)   # g17_gate.py's `boot`
    assert (a["mean"], a["lo"], a["hi"], a["n"]) == (float(v.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975)), 37)
    assert pr.boot(v[::-1], BCFG)["lo"] != a["lo"]           # the order of the images matters (hence a config entry)
    with pytest.raises(ValueError):
        pr.boot([np.nan, 1.0], BCFG)


def test_band_is_the_bootstrap_at_every_point():
    c = np.random.default_rng(1).uniform(size=(9, 4))
    mean, lo, hi = pr.band(c, BCFG)
    for j in range(4):
        b = pr.boot(c[:, j], BCFG)
        assert (mean[j], lo[j], hi[j]) == (b["mean"], b["lo"], b["hi"])


def test_reach_and_its_intervals():
    assert pr.reach([0.1, 0.5, 0.9], 0.5) == 2 and pr.reach([0.1], 0.5) is None
    rng = np.random.default_rng(2)
    curves = {"a": np.maximum.accumulate(rng.uniform(size=(6, 10)), axis=1), "b": np.maximum.accumulate(rng.uniform(size=(6, 10)), axis=1)}
    levels = {k: v[:, -1] for k, v in curves.items()}
    rc = {"resamples": 50, "seed": 0, "not_reached": 11, "quantiles": [0.025, 0.975], "method": "inverted_cdf"}
    shared = pr.reach_intervals(curves, levels, [("a", "b"), ("b", "a")], rc, "shared")
    seq = pr.reach_intervals(curves, levels, [("a", "b"), ("b", "a")], rc, "sequential")
    assert shared[("a", "b")] == seq[("a", "b")]             # the first pair sees the same draws either way
    assert all(1 <= x <= 11 and x == int(x) for v in shared.values() for x in v)      # whole renders: no value between two
    with pytest.raises(ValueError):
        pr.reach_intervals(curves, levels, [("a", "b")], rc, "other")


def test_spread_and_fixed_order():
    S = np.zeros((2, 3, 4))
    S[:, 0] += 0.1                                           # prompts differ, seeds do not
    sp = pr.spread(S)
    assert sp["sd_seeds"] == 0 and sp["sd_prompts"] > 0 and sp["prompt_share"] == 1
    S = np.arange(2 * 3 * 2, dtype=float).reshape(2, 3, 2)
    order = np.array([[2, 0, 1], [1, 2, 0]])
    cv = pr.fixed_order(S, order, 2, 2)
    assert cv.shape == (2, 4)
    assert cv[0].tolist() == [S[0, 2, 0], S[0, 2, 0], S[0, 2, 1], S[0, 2, 1]]


def test_rules_run_on_the_stored_scores():
    D = np.random.default_rng(4).uniform(size=(3, 4, 5))
    curves, capped = pr.rule_curves(D, {"name": "grid"}, [4, 8, 25])
    assert np.isnan(curves[:, 2]).all()                      # 4 x 5 renders only
    assert np.allclose(curves[:, 0], D[:, :, 0].max(1)) and np.allclose(curves[:, 1], D[:, :, :2].max((1, 2)))
    assert capped.tolist() == [0, 0, 0]
    got = pr.rule_prompt_alone(D[:, :, :4], {"name": "ucb", "bonus": 0.03}, 4, 2, 2)
    assert got is not None and got[0].shape == (3,)
    assert pr.rule_prompt_alone(D[:, :, :4], {"name": "grid"}, 9, 2, 2) is None


# ---------------------------------------------------------------- names and rounding

def test_macro_names_are_letters_only_and_distinct():
    assert pr.number_word("100") == "OneHundred" and pr.number_word("48") == "FortyEight" and pr.number_word("03") == "ZeroThree"
    assert pr.number_word("0") == "Zero" and pr.number_word("128") == "OneHundredTwentyEight" and pr.number_word("200") == "TwoHundred"
    names = {pr.macro_name("pr", k) for k in ("conf.race_minus_blip.at_100", "conf.race_minus_blip.at_10", "t.racing_b03.at_8",
                                              "t.racing_b3.at_8", "orig50.plus.at_1")}
    assert len(names) == 5 and all(re.fullmatch(r"[A-Za-z]+", n) for n in names)
    assert pr.macro_name("pr", "conf.race_minus_blip.at_100") == "prConfRaceMinusBlipAtOneHundred"


def test_rounding_happens_once_from_the_raw_value():
    e = {"kind": "diff", "mean": -0.03289, "lo": -0.05349, "hi": 0.00949, "n": 50}
    assert pr.fmt_entry(e, FCFG) == "-0.033 [-0.053, +0.009]"     # not -0.054 / +0.010 (rounding a 4-decimal print again)
    assert pr.fmt_entry(e, FCFG, latex=True) == "\\ensuremath{-}0.033 [\\ensuremath{-}0.053, +0.009]"
    assert pr.fmt_entry({"kind": "share", "value": 0.7733}, FCFG) == "77%"
    assert pr.fmt_entry({"kind": "share", "value": 0.7733}, FCFG, latex=True) == "77\\%"
    assert pr.fmt_entry({"kind": "reach", "point": 52, "lo": 42.975, "hi": 71.0}, FCFG) == "52 (42 to 71)"
    assert pr.fmt_entry({"kind": "flag", "value": False}, FCFG) == "failed"


def test_numbers_tex_and_tables():
    values = {"s.a.at_8": {"kind": "score", "value": 0.81949}, "s.a_minus_b.at_8": {"kind": "diff", "mean": 0.0125, "lo": -0.0004, "hi": 0.02, "n": 3},
              "s.a.curve": {"kind": "curve", "mean": [0.1]}, "s.r": {"kind": "reach", "point": None, "lo": 3.0, "hi": 101.0}}
    tex = pr.numbers_tex(values, FCFG, "pr")
    assert "\\newcommand{\\prSAAtEight}{0.819}" in tex
    assert "\\newcommand{\\prSAMinusBAtEight}{+0.013}" in tex and "\\newcommand{\\prSAMinusBAtEightLow}{\\ensuremath{-}0.000}" in tex
    assert "\\newcommand{\\prSAMinusBAtEightWithInterval}{+0.013 [\\ensuremath{-}0.000, +0.020]}" in tex
    assert "\\newcommand{\\prSR}{-}" in tex and "Curve" not in tex
    for line in tex.splitlines()[1:]:
        assert re.fullmatch(r"\\newcommand\{\\[A-Za-z]+\}\{.*\}", line)
    t = {"title": "T", "columns": [{"head": "$N{=}8$", "key": "at_8"}, {"head": "x", "key": "missing"}],
         "rows": [{"label": "A", "prefix": "s.a"}, {"label": "A - B", "prefix": "s.a_minus_b"}]}
    body = pr.table_tex(values, t, FCFG)
    assert body.splitlines()[1] == "\\begin{tabular}{lrr}" and "\\toprule" in body and "\\bottomrule" in body
    assert "A & 0.819 &  \\\\" in body and "A - B & +0.013 &  \\\\" in body
    assert "0.819" in pr.table_txt(values, t, FCFG)
    with pytest.raises(ValueError, match="twice"):
        pr.macros({"a.b_c": {"kind": "score", "value": 1.0}, "a_b.c": {"kind": "score", "value": 1.0}}, FCFG, "pr")


def test_check_lists_mismatches():
    values = {"s.x": {"kind": "score", "value": 0.8125}, "s.d": {"kind": "diff", "mean": 0.01, "lo": 0.0, "hi": 0.02, "n": 4}}
    assert pr.check_results(values, {"s.x": "0.812", "s.d": "+0.010 [+0.000, +0.020]"}, FCFG) == []
    bad = pr.check_results(values, {"s.x": "0.813", "s.gone": "1"}, FCFG)
    assert len(bad) == 2 and "s.gone" in bad[1]


# ---------------------------------------------------------------- the real config

def test_config_is_consistent():
    cfg = pr.load_config()
    f = cfg["figure"]
    assert {line["color"].upper() for line in f["lines"]} == {"#257DE0", "#00B894", "#00806A", "#5B2FB8", "#F47230"}
    assert len({json.dumps(line["style"]) for line in f["lines"]}) == len(f["lines"])          # readable in grey
    assert f["width_in"] == 3.5 and cfg["sets"][f["set"]]["band"]
    assert f["xscale"] in ("linear", "log") and cfg["reach_bootstrap"]["method"] == "inverted_cdf"
    assert cfg["bootstrap"] == {"resamples": 10000, "seed": 0, "quantiles": [0.025, 0.975]}
    assert cfg["sets"]["conf"]["images"] == {"sorted_ids_of": "pm_150"} and cfg["tuning"]["images_json"] == "sibling_test/images.json"
    for key in cfg["check"]:
        assert key.split(".")[0] in [*cfg["sets"], "tune"]
    for t in cfg["tables"].values():
        for r in t["rows"]:
            assert r["prefix"].split(".")[0] in list(cfg["sets"]) + ["tune"]
    assert cfg["out_dir"].startswith("outputs/") and cfg["local_dir"].startswith("work/")       # both git-ignored
    gi = Path(".gitignore").read_text().splitlines()
    assert "/outputs/" in gi and "/work/" in gi


def test_fetch_selects_only_what_is_read():
    from huggingface_hub.utils import filter_repo_objects
    cfg = pr.load_config()
    files = ["race_more/search/race_joined/a.json", "race_more/final/race_more__search__race_joined/a.npz",
             "race_more/final/race_more__search__race_joined/a.json", "recreate_more/search/pm_blip/a.json",
             "sample_grid/emb/grid_joined_deep__joined/a.npz", "sample_grid/plan/grid_joined_deep__joined/a.json",
             "sibling_test/images.json", "demo_set/images.json", "paper_results/text_order.json", "joined_test/report.json",
             "joined_more/candidates/turbo_t05/wild/a.json", "joined_more/emb/wild_turbo_16__joined/a.npz",
             # not read:
             "race_more/renders/x.png", "recreate_more/images/a.png", "sample_grid/renders/u/a.png", "race_more/report.json",
             "recreate_more/candidates/zero_shot/wild/a.json", "demo_set/targets/sdxl_lightning/a.png"]
    got = set(filter_repo_objects(files, allow_patterns=pr.fetch_patterns(cfg)))
    assert got == set(files[:12])


# ---------------------------------------------------------------- a tiny mirror of the results repo (--local)

IDS = ["img_b", "img_a", "img_c"]
DIM = 4


def _emb(rng, n_prompts, n_seeds):
    return rng.normal(size=(n_prompts, n_seeds, DIM)).astype(np.float32)


def _write_trace(root: Path, search: str, work: str, ids, rng, n_renders=5, race=False, n_eval=8):
    fd = root / work / "final" / search.replace("/", "__")
    (root / search).mkdir(parents=True, exist_ok=True)
    fd.mkdir(parents=True, exist_ok=True)
    for i in ids:
        scores = [float(x) for x in rng.uniform(0.5, 0.9, n_renders)]
        recs = [{"prompt": f"{i} p{j % 3}", "score": s, "candidate": j % 3, "seed_index": j // 3, "seed": 100 + j // 3}
                for j, s in enumerate(scores)]
        d = {"records": recs, "seconds": 10.0 + rng.uniform()}
        if race:
            d.update(kind="race", n_candidates=3)
        else:
            d["render_seed"] = 100
        (root / search / f"{i}.json").write_text(json.dumps(d))
        best = max(recs, key=lambda r: r["score"])
        plan = {"blank": 0, "recheck_seeds": [], "eval_seeds": list(range(n_eval)), "prompts": [best["prompt"], f"{i} p9"],
                "search_scores": [best["score"], 0.5], "mean_pick": 1 if race else None}
        (fd / f"{i}.json").write_text(json.dumps(plan))
        np.savez(fd / f"{i}.npz", clip=_emb(rng, 2, n_eval), dino=_emb(rng, 2, n_eval), target_clip=rng.normal(size=DIM),
                 target_dino=rng.normal(size=DIM))


def _mirror(tmp_path: Path):
    root = tmp_path / "mirror"
    rng = np.random.default_rng(0)
    _write_trace(root, "x/search/pm", "x", IDS, rng, n_renders=6)
    _write_trace(root, "x/search/ours", "x", IDS[:2], rng, n_renders=4)          # one part of a trace with two parts
    _write_trace(root, "y/search/ours", "y", IDS[2:], rng, n_renders=6)
    _write_trace(root, "y/search/race", "y", IDS, rng, n_renders=6, race=True)
    (root / "y" / "report.json").write_text(json.dumps({"predictions": [{"name": "p1", "observed": {"mean": 0.0125, "low": 0.0095, "high": 0.02, "n": 3}}]}))
    cfg = {
        "hub_repo": "results", "local_dir": "unused", "out_dir": "unused", "hub_prefix": "paper_results", "budget": 6, "eval_seeds": 8,
        "bootstrap": BCFG, "reach_bootstrap": {"resamples": 20, "seed": 0, "not_reached": 7, "quantiles": [0.025, 0.975], "method": "inverted_cdf"},
        "traces": {"pm": [{"search": "x/search/pm", "work": "x"}],
                   "ours": [{"search": "x/search/ours", "work": "x"}, {"search": "y/search/ours", "work": "y"}],
                   "race": [{"search": "y/search/race", "work": "y"}]},
        "sets": {"s": {"title": "tiny", "images": {"sorted_ids_of": "pm"}, "traces": {"blip": "pm", "joined": "ours", "race": "race"},
                       "labels": {"blip": "B", "joined": "J", "race": "R"}, "budgets": [1, 4, 6], "returned_is_first_checked": True,
                       "pairs": [["race", "blip"], ["joined", "blip"]], "cross": [{"a": "race", "at_a": 4, "b": "joined", "at_b": 6}],
                       "inflation": ["blip", "race"], "reach": {"draws": "sequential", "pairs": [["race", "blip"]]}, "band": True,
                       "own_score_within": {"reference": "blip", "budgets": [1, 6]}}},
        "reported": {"tiny": {"report": "y/report.json", "prediction": "p1"}},
        "format": FCFG, "macro_prefix": "pr",
        "figure": {**yaml.safe_load(Path("configs/paper_results.yaml").read_text())["figure"], "set": "s",
                   "lines": [{"trace": "race", "label": "R", "color": "#00B894", "style": "solid"},
                             {"trace": "blip", "label": "B", "color": "#257DE0", "style": [0, [1, 1.5]]}]},
        "tables": {"main": {"title": "tiny", "columns": [{"head": "1", "key": "at_1"}, {"head": "6", "key": "at_6"}],
                            "rows": [{"label": "B", "prefix": "s.blip"}, {"label": "R", "prefix": "s.race"}]}},
        "check": {"s.images": "3"},
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return root, path, cfg


def test_tables_on_a_local_mirror(tmp_path):
    root, path, _ = _mirror(tmp_path)
    out = tmp_path / "out"
    pr.main(["all", "--config", str(path), "--local", str(root), "--out", str(out)])
    res = json.loads((out / "results.json").read_text())
    v = res["values"]
    assert v["s.images"]["value"] == 3
    # the images in sorted order, the two parts of `ours` joined, the 4-render part padded to the budget of 6
    ids = sorted(IDS)
    traces = {i: json.loads((root / ("x/search/ours" if i in IDS[:2] else "y/search/ours") / f"{i}.json").read_text()) for i in ids}
    curves = np.stack([pr.padded([r["score"] for r in traces[i]["records"]], 6) for i in ids])
    assert v["s.joined.at_6"]["value"] == pytest.approx(curves[:, 5].mean(), abs=0)
    assert v["s.joined.short_traces"]["value"] == 2
    assert v["s.joined.curve"]["mean"] == pytest.approx(curves.mean(0).tolist(), abs=0)
    pm = np.stack([pr.padded([r["score"] for r in json.loads((root / "x/search/pm" / f"{i}.json").read_text())["records"]], 6) for i in ids])
    want = pr.boot(curves[:, 5] - pm[:, 5], BCFG)
    assert {k: v["s.joined_minus_blip.at_6"][k] for k in ("mean", "lo", "hi", "n")} == want
    assert v["s.race.meanpick_is_returned"]["value"] == 0.0 and "s.race_minus_blip.prompt_vs_returned" in v
    assert v["trained.tiny"]["lo"] == 0.0095
    tex = (out / "numbers.tex").read_text()
    assert "\\newcommand{\\prTrainedTinyLow}{+0.009}" in tex           # one rounding of the stored 0.0095
    assert (out / "table_main.tex").read_text().count("\\\\") == 3
    assert "tiny" in (out / "tables.txt").read_text()
    assert (out / "curves.pdf").stat().st_size > 0 and (out / "curves.png").stat().st_size > 0
    pr.main(["check", "--config", str(path), "--out", str(out)])


def test_check_fails_on_a_mismatch(tmp_path):
    root, path, cfg = _mirror(tmp_path)
    out = tmp_path / "out"
    pr.main(["tables", "--config", str(path), "--local", str(root), "--out", str(out)])
    cfg["check"] = {"s.images": "4"}
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit) as e:
        pr.main(["check", "--config", str(path), "--out", str(out)])
    assert e.value.code == 1


def test_missing_files_and_different_image_sets(tmp_path):
    root, path, _ = _mirror(tmp_path)
    out = str(tmp_path / "out")
    (root / "y/final/y__search__race/img_c.npz").unlink()               # one image without its fresh-seed check
    with pytest.raises(SystemExit, match="trace race: 1 of 3 images .* the image sets of the traces differ"):
        pr.main(["tables", "--config", str(path), "--local", str(root), "--out", out])
    root, path, _ = _mirror(tmp_path / "b")
    (root / "y/search/ours/img_c.json").unlink()                         # an image missing from a trace
    with pytest.raises(SystemExit, match="trace joined|trace ours|image sets"):
        pr.main(["tables", "--config", str(path), "--local", str(root), "--out", out])
    root, path, _ = _mirror(tmp_path / "c")
    (root / "x/final/x__search__pm/img_a.json").unlink()                 # the plan of a fresh-seed check
    with pytest.raises(SystemExit, match="img_a.json is missing: a fresh-seed check"):
        pr.main(["tables", "--config", str(path), "--local", str(root), "--out", out])
    with pytest.raises(SystemExit, match="no search files of pm"):
        pr.main(["tables", "--config", str(path), "--local", str(tmp_path / "empty"), "--out", out])
    with pytest.raises(SystemExit, match="run `tables` first"):
        pr.main(["check", "--config", str(path), "--out", str(tmp_path / "nothing")])


def test_checks_of_the_stored_files(tmp_path):
    root, path, _ = _mirror(tmp_path)
    p = root / "x/final/x__search__pm/img_b.json"
    plan = json.loads(p.read_text())
    p.write_text(json.dumps({**plan, "prompts": ["another prompt", *plan["prompts"][1:]]}))
    with pytest.raises(SystemExit, match="not the search's returned prompt"):
        pr.main(["tables", "--config", str(path), "--local", str(root), "--out", str(tmp_path / "o")])
    p.write_text(json.dumps({**plan, "eval_seeds": list(range(10, 18))}))
    with pytest.raises(SystemExit, match="different evaluation seeds"):
        pr.main(["tables", "--config", str(path), "--local", str(root), "--out", str(tmp_path / "o")])
    p.write_text(json.dumps(plan))
    np.savez(root / "x/final/x__search__pm/img_b.npz", clip=_emb(np.random.default_rng(1), 2, 7), dino=_emb(np.random.default_rng(1), 2, 7),
             target_clip=np.ones(DIM), target_dino=np.ones(DIM))
    with pytest.raises(SystemExit, match="7 evaluation seeds"):
        pr.main(["tables", "--config", str(path), "--local", str(root), "--out", str(tmp_path / "o")])


def test_two_parts_may_not_hold_one_image(tmp_path):
    root, path, _ = _mirror(tmp_path)
    _write_trace(root, "y/search/ours", "y", IDS[:1], np.random.default_rng(5))
    with pytest.raises(SystemExit, match="in two parts"):
        pr.main(["tables", "--config", str(path), "--local", str(root), "--out", str(tmp_path / "o")])


def test_push_uploads_the_output_folder(tmp_path, monkeypatch):
    from promptrec import hub
    calls = []
    monkeypatch.setattr(hub, "upload_folder_retrying", lambda cfg, **kw: calls.append(kw))
    root, path, _ = _mirror(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="run `all` first"):
        pr.main(["push", "--config", str(path), "--out", str(out)])
    pr.main(["tables", "--config", str(path), "--local", str(root), "--out", str(out)])
    pr.main(["push", "--config", str(path), "--out", str(out), "--message", "m"])
    (kw,) = calls
    assert kw["folder_path"] == str(out) and kw["path_in_repo"] == "paper_results" and kw["repo_type"] == "dataset"
    assert kw["repo_id"] == hub.repo_id(hub.load_hub_config(), "results") and kw["commit_message"] == "paper_results: m"


def test_notebook_runs_fetch_all_check_and_push():
    nb = json.loads(Path("notebooks/24_paper_results_v1.0.0.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    steps = [m.group(1) for m in re.finditer(r'run\("(\w+)"', code)]
    assert steps == ["fetch", "orders", "all", "check", "push"]
    assert "promptrec.experiments.paper_results" in code and "cuda" not in code.lower()
