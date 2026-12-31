import numpy as np
import pandas as pd
import pytest

from promptrec.experiments.rank_analysis import add_combo, noise_decomposition


def test_noise_decomposition_recovers_real_share():
    rng = np.random.default_rng(0)
    rows = []
    q = rng.normal(0, 0.02, 400)            # real differences, variance 4e-4
    n = rng.normal(0, 0.02, (400, 2))       # seed noise, variance 4e-4 per seed
    for i in range(400):
        rows.append({"image_id": "a", "is_true_prompt": False, "e0": q[i] + n[i, 0], "e1": q[i] + n[i, 1]})
    nd = noise_decomposition(pd.DataFrame(rows), "e0", "e1")
    # var(mean) = 4e-4 + 2e-4, real share = 4e-4 / 6e-4
    assert nd["real_share"].iloc[0] == pytest.approx(2 / 3, abs=0.1)


def test_add_combo_averages_ranks_and_skips_true_prompt():
    df = pd.DataFrame({"image_id": ["a"] * 4, "is_true_prompt": [False, False, False, True],
                       "x": [1.0, 2.0, 3.0, 9.0], "y": [3.0, 2.0, 1.0, 9.0]})
    out = add_combo(df, "x", "y", "c")
    assert list(out["c"][:3]) == [2.0, 2.0, 2.0] and np.isnan(out["c"].iloc[3])


def test_winners_curse_inflates_with_n_when_scores_are_noise():
    from promptrec.experiments.rank_analysis import winners_curse
    rng = np.random.default_rng(0)
    rows = []
    for i in range(20):
        for j in range(16):  # no real differences: every candidate has quality 0.75
            rows.append({"image_id": f"i{i}", "is_true_prompt": False, "clip_search0": 0.75 + rng.normal(0, 0.03),
                         "clip_eval0": 0.75 + rng.normal(0, 0.03), "clip_eval1": 0.75 + rng.normal(0, 0.03)})
    wc = winners_curse(pd.DataFrame(rows), [1, 4, 16], draws=50, seed=0).set_index("n")
    assert wc.loc[16, "inflation"] > wc.loc[4, "inflation"] > wc.loc[1, "inflation"]
    assert abs(wc.loc[16, "real_gain"]) < 0.01  # selecting on noise buys nothing real
