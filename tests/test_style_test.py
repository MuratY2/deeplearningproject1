import numpy as np
import pandas as pd
import pytest

from promptrec.experiments.style_test import (fewshot_instruction, knn_prompts, load_config, nearest, per_image,
                                              random_examples, verdict, vlm_seed)
from promptrec.gen.pipelines import load_generator_config
from promptrec.seeds import load_seed_config

BOOT = {"n_resamples": 200, "confidence": 0.95, "seed": 0}


def test_config_is_consistent_with_rank_test_images_and_generators():
    cfg = load_config()
    from promptrec.experiments.rank_test import load_config as rank_cfg
    assert cfg["images"] == rank_cfg()["images"]  # the same 50 images as test 2
    gens = load_generator_config()
    assert gens[cfg["family"]]["role"] == "family" and gens[cfg["standin"]]["role"] == "standin"
    assert set(cfg["vlm_arms"]) <= set(cfg["arms"]) and {"zeroshot", "fewshot_random"} <= set(cfg["arms"])
    assert "{examples}" in cfg["instruction_fewshot"]
    assert all(isinstance(a, str) for a in cfg["arms"])  # YAML reads a bare `true` as a boolean


def test_fewshot_instruction_lists_examples():
    s = fewshot_instruction("Examples:\n{examples}\nGo.", ["a cat, 4k", "a dog"])
    assert s == "Examples:\n- a cat, 4k\n- a dog\nGo."


def test_random_examples_deterministic_distinct_and_short():
    prompts = ["a", "A", "b", "x" * 400, "c", "d", "e"]
    one = random_examples(prompts, 4, seed=7, max_chars=300)
    assert one == random_examples(prompts, 4, seed=7, max_chars=300)
    assert len(one) == 4 and len({p.lower() for p in one}) == 4 and all(len(p) <= 300 for p in one)


def test_nearest_and_knn_prompts():
    idx = np.eye(4, dtype=np.float16)
    top, sims = nearest(np.array([0.1, 0.9, 0.0, 0.0]) / np.linalg.norm([0.1, 0.9]), idx, 2)
    assert list(top) == [1, 0] and sims[0] > sims[1]
    neigh = [{"prompt": "a  cat"}, {"prompt": "A cat"}, {"prompt": "x" * 400}, {"prompt": "a dog"}]
    assert knn_prompts(neigh, 2, 300) == ["a cat", "a dog"]


def test_vlm_seeds_differ_by_arm():
    s = load_seed_config()
    assert vlm_seed(s, "img", "zeroshot", 2000) != vlm_seed(s, "img", "fewshot_random", 2000)


def _toy(gap_zero, gap_few, q_few=0.0):
    rows = []
    rng = np.random.default_rng(0)
    for i in range(30):
        for arm, gap, dq in (("zeroshot", gap_zero, 0.0), ("fewshot_random", gap_few, q_few)):
            for j in range(4):
                base = 0.75 + rng.normal(0, 0.01)
                row = {"image_id": f"i{i}", "arm": arm, "idx": j, "clip_text": rng.normal()}
                for t in ("search0", "eval0", "eval1"):
                    row[f"sd15_{t}"] = base + dq
                    row[f"sdxl_turbo_{t}"] = base + dq - gap
                rows.append(row)
    return pd.DataFrame(rows)


def test_per_image_and_verdict():
    tags = ["search0", "eval0", "eval1"]
    pi = per_image(_toy(0.0, 0.03), "sd15", "sdxl_turbo", tags)
    assert pi[pi.arm == "fewshot_random"]["gap"].mean() == pytest.approx(0.03)
    assert verdict(pi, BOOT, -0.01)["go"]
    pi = per_image(_toy(0.0, 0.0), "sd15", "sdxl_turbo", tags)
    assert not verdict(pi, BOOT, -0.01)["go"]
    pi = per_image(_toy(0.0, 0.03, q_few=-0.05), "sd15", "sdxl_turbo", tags)
    assert not verdict(pi, BOOT, -0.01)["go"]  # gap up but reconstruction worse
