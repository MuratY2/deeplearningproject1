import numpy as np
import pandas as pd
import pytest

from promptrec.experiments.seed_analysis import (curse_per_image, expected_max_of_subset, load_config,
                                                 placebo_per_image, promptminer_section, recipe_section,
                                                 reliability, variance_components)

BOOT = {"n_resamples": 200, "confidence": 0.95, "seed": 0}


def _matrix(rng, n_c, n_s, sd_prompt, sd_seed, sd_inter):
    return (0.75 + rng.normal(0, sd_prompt, (n_c, 1)) + rng.normal(0, sd_seed, (1, n_s))
            + rng.normal(0, sd_inter, (n_c, n_s)))


def test_config_names_the_stored_columns():
    cfg = load_config()
    assert cfg["rank_test"]["seed_columns"] == ["clip_search0", "clip_eval0", "clip_eval1"]
    assert cfg["pm_test"]["final"] == f"pm_q{max(cfg['pm_test']['budgets'])}"


def test_variance_components_recover_known_variances():
    rng = np.random.default_rng(0)
    comps = [variance_components(_matrix(rng, 40, 6, 0.03, 0.02, 0.04)) for _ in range(300)]
    mean = {k: np.mean([c[k] for c in comps]) for k in ("prompt", "seed", "inter")}
    assert mean["prompt"] == pytest.approx(0.03 ** 2, rel=0.1)
    assert mean["seed"] == pytest.approx(0.02 ** 2, rel=0.15)
    assert mean["inter"] == pytest.approx(0.04 ** 2, rel=0.05)
    assert reliability(mean["prompt"], mean["inter"]) == pytest.approx(0.36, abs=0.03)
    assert reliability(-1e-4, 1e-3) == 0.0
    with pytest.raises(ValueError):
        variance_components(np.zeros((1, 3)))


def test_expected_max_of_subset_is_exact():
    v = [0.1, 0.5, 0.2, 0.9]
    assert expected_max_of_subset(v, 1) == pytest.approx(np.mean(v))
    assert expected_max_of_subset(v, 4) == pytest.approx(0.9)
    # pairs: max is 0.9 for 3 of the 6 pairs, 0.5 for 2, 0.2 for 1
    assert expected_max_of_subset(v, 2) == pytest.approx((3 * 0.9 + 2 * 0.5 + 0.2) / 6)
    with pytest.raises(ValueError):
        expected_max_of_subset(v, 5)


def test_curse_real_share_matches_the_reliability():
    rng = np.random.default_rng(1)
    rep, real = [], []
    for _ in range(200):                       # reliability 0.03^2 / (0.03^2 + 0.04^2) = 0.36
        c = curse_per_image(_matrix(rng, 32, 3, 0.03, 0.02, 0.04), 8, 20, rng)
        rep.append(c["reported"] - c["base_reported"])
        real.append(c["fresh"] - c["base_fresh"])
    assert np.mean(real) / np.mean(rep) == pytest.approx(0.36, abs=0.04)
    assert np.mean(rep) > np.mean(real) > 0


def test_placebo_equals_prompt_search_when_prompts_do_not_differ():
    rng = np.random.default_rng(2)
    same = [placebo_per_image(_matrix(rng, 30, 3, 0.0, 0.0, 0.03), 50, rng) for _ in range(200)]
    ratio = np.mean([p["seed_reroll"] for p in same]) / np.mean([p["prompt_search"] for p in same])
    assert ratio == pytest.approx(1.0, abs=0.05)
    diff = [placebo_per_image(_matrix(rng, 30, 3, 0.06, 0.0, 0.03), 50, rng) for _ in range(200)]
    assert np.mean([p["seed_reroll"] for p in diff]) < 0.6 * np.mean([p["prompt_search"] for p in diff])


def test_recipe_section_compares_spread_over_seeds():
    cols = ["s0", "s1", "s2"]
    ref = pd.DataFrame({"image_id": ["a", "b"], "s0": [0.5, 0.6], "s1": [0.9, 0.8], "s2": [0.7, 0.7]})
    cand = pd.DataFrame({"image_id": ["a", "a", "b", "b"], "s0": [0.7] * 4, "s1": [0.7] * 4, "s2": [0.7] * 4})
    r = recipe_section(ref, cand, cols, BOOT)
    assert r["mean"]["diff"]["mean"] == pytest.approx(0.0)
    assert r["seed_sd"]["vlm"] == pytest.approx(0.0) and r["seed_sd"]["true_prompt"] > 0.1
    assert r["best_seed"]["diff"]["mean"] == pytest.approx(0.15)


def test_promptminer_section_splits_the_reported_advantage():
    pc = {"search_generator": "g1", "other_generator": "g2", "budgets": [100], "final": "pm_q100", "start": "pm_q1",
          "baselines": ["qwen_cliptext_pick", "true_prompt"], "n_eval_seeds": 2}
    rows = []
    for i in range(6):
        # item -> (search-seed score, fresh g1, fresh g2)
        table = {"pm_q1": (0.60, 0.60, 0.60), "pm_q100": (0.80, 0.76, 0.70),
                 "qwen_cliptext_pick": (0.75, 0.75, 0.75), "true_prompt": (0.72, 0.72, 0.76)}
        for item, (s, f1, f2) in table.items():
            for gen, fr in (("g1", f1), ("g2", f2)):
                rows.append({"image_id": f"i{i}", "item": item, "generator": gen, "clip_search0": s if gen == "g1" else fr,
                             "clip_eval0": fr, "clip_eval1": fr, "fresh": fr})
    out = promptminer_section(pd.DataFrame(rows), pc, BOOT)
    v = out["versus"]["qwen_cliptext_pick"]
    assert v["reported"]["mean"] == pytest.approx(0.05)
    assert v["fresh_search_generator"]["mean"] == pytest.approx(0.01)
    assert v["fresh_other_generator"]["mean"] == pytest.approx(-0.05)
    assert v["generator_interaction"]["mean"] == pytest.approx(0.06)
    assert out["generator_gap"]["true_prompt"]["mean"] == pytest.approx(0.04)
    assert out["generator_gap"]["pm_q100"]["mean"] == pytest.approx(-0.06)
    assert out["real_share"][100]["search_generator"]["mean"] == pytest.approx(0.8)
    assert out["real_share"][100]["other_generator"]["mean"] == pytest.approx(0.5)


def test_config_has_the_sibling_settings():
    sb = load_config()["siblings"]
    assert set(sb["tests"]) == {"style_test", "pm_test"}
    assert "true_prompt" in sb["style_test"]["arms"] and "true_prompt" in sb["pm_test"]["items"]


def test_sibling_table_gives_means_and_paired_differences():
    from promptrec.experiments.seed_analysis import SIBLING_FIELDS, sibling_table
    rows = []
    for i in range(5):
        for item, seen, sib in (("true_prompt", 0.76, 0.78), ("caption", 0.77, 0.71)):
            rows.append({"image_id": f"i{i}", "item": item, **{f: 0.0 for f in SIBLING_FIELDS},
                         "seen": seen + 0.01 * i, "sibling": sib + 0.01 * i})
    tab = sibling_table(pd.DataFrame(rows), "true_prompt", BOOT)
    assert "minus_reference" not in tab["true_prompt"]
    assert tab["caption"]["seen"]["mean"] == pytest.approx(0.79)
    d = tab["caption"]["minus_reference"]
    assert d["seen"]["mean"] == pytest.approx(0.01) and d["seen"]["low"] == pytest.approx(0.01)
    assert d["sibling"]["mean"] == pytest.approx(-0.07) and d["sibling"]["high"] == pytest.approx(-0.07)
