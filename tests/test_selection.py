import copy

import numpy as np
import pandas as pd
import pytest

from promptrec.data.diffusiondb import build_selection, normalize_prompt, user_bucket

CFG = {
    "source": {"repo_id": "x", "revision": "r", "n_parts": 40},
    "filter": {"max_prompt_nsfw": 0.2, "max_image_nsfw": 0.2, "min_prompt_chars": 1},
    "split": {
        "seed": 0, "n_user_buckets": 20, "val_buckets": [0], "test_buckets": [1],
        "own_test_buckets": [2], "n_train": 300, "n_val": 15, "n_test": 15,
        "n_own_test": 15, "n_own_train": 100,
    },
}


def fake_meta(n_parts=40, per_part=60, n_users=300, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(1, n_parts + 1):
        for i in range(per_part):
            k = int(rng.integers(0, 4000))  # repeated prompts across parts
            rows.append({
                "image_name": f"{p}-{i}.png", "prompt": f"A  Prompt {k}" if i % 7 else f"a prompt {k} ",
                "part_id": p, "seed": i, "step": 50, "cfg": 7.0, "sampler": 8,
                "width": 512, "height": 512, "user_name": f"user{int(rng.integers(0, n_users))}",
                "image_nsfw": float(rng.uniform(0, 0.3)), "prompt_nsfw": float(rng.uniform(0, 0.3)),
            })
    return pd.DataFrame(rows)


def test_normalize():
    assert normalize_prompt("  A  Cat\tby X ") == "a cat by x"
    assert normalize_prompt(None) == "" and normalize_prompt(float("nan")) == ""


def test_user_bucket_stable():
    assert user_bucket("abc", 20) == user_bucket("abc", 20)
    assert 0 <= user_bucket("abc", 20) < 20
    assert user_bucket(None, 20) == -1


def test_selection_guarantees():
    meta = fake_meta()
    public, own, summary = build_selection(meta, CFG)
    allrows = pd.concat([public, own])
    # quotas
    assert summary["counts"] == {"train": 300, "validation": 15, "test": 15, "own_train": 100, "own_test": 15}
    # prompt-disjoint (after normalization)
    assert not allrows["prompt_norm"].duplicated().any()
    # filters respected
    m = meta.set_index("image_name")
    assert (m.loc[public["image_name"], "image_nsfw"] < 0.2).all()
    # own prompts come only from parts that are not downloaded
    assert not set(own["part_id"]) & set(summary["parts_to_download"])
    # eval users disjoint from training users
    users = meta.set_index("image_name")["user_name"]
    tr = set(users[allrows.loc[allrows.split.isin(["train", "own_train"]), "image_name"]])
    for s in ("validation", "test", "own_test"):
        assert not set(users[allrows.loc[allrows.split == s, "image_name"]]) & tr
    # deterministic
    public2, own2, _ = build_selection(meta, CFG)
    pd.testing.assert_frame_equal(public, public2)
    pd.testing.assert_frame_equal(own, own2)


def test_not_enough_data_raises():
    cfg = copy.deepcopy(CFG)
    cfg["split"]["n_train"] = 10**6
    with pytest.raises(ValueError):
        build_selection(fake_meta(), cfg)
