import numpy as np
import pytest

from promptrec.eval.stats import bootstrap_mean, bootstrap_ratio, paired_bootstrap_diff


def test_interval_contains_mean_and_is_deterministic():
    x = np.random.default_rng(0).normal(0.5, 0.1, 300)
    r1 = bootstrap_mean(x, 2000, 0.95, seed=1)
    r2 = bootstrap_mean(x, 2000, 0.95, seed=1)
    assert r1 == r2
    assert r1["low"] < r1["mean"] < r1["high"]
    # close to the normal-theory interval half-width 1.96 * sd / sqrt(n)
    half = (r1["high"] - r1["low"]) / 2
    assert abs(half - 1.96 * x.std() / np.sqrt(len(x))) < 0.003


def test_constant_values_give_zero_width():
    r = bootstrap_mean(np.full(10, 0.3), 500, 0.9, seed=0)
    assert r["low"] == pytest.approx(0.3) and r["high"] == pytest.approx(0.3)


def test_paired_difference_uses_pairs():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 200)          # large between-image spread
    a, b = base + 0.05, base              # constant per-image gain
    r = paired_bootstrap_diff(a, b, 1000, 0.95, seed=0)
    assert r["low"] == pytest.approx(0.05) and r["high"] == pytest.approx(0.05)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        bootstrap_mean([], 10, 0.95, 0)
    with pytest.raises(ValueError):
        bootstrap_mean([1.0, float("nan")], 10, 0.95, 0)
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1.0, 2.0], [1.0], 10, 0.95, 0)
    with pytest.raises(ValueError):
        bootstrap_mean([1.0, 2.0], 10, 1.5, 0)


def test_ratio_of_means():
    rng = np.random.default_rng(0)
    den = rng.normal(0.10, 0.03, 300)
    num = 0.4 * den                       # exactly 40% of every image's gain is real
    r = bootstrap_ratio(num, den, 1000, 0.95, seed=0)
    assert r["mean"] == pytest.approx(0.4) and r["low"] == pytest.approx(0.4) and r["high"] == pytest.approx(0.4)
    noisy = bootstrap_ratio(num + rng.normal(0, 0.02, 300), den, 1000, 0.95, seed=0)
    assert noisy["low"] < 0.4 < noisy["high"]
    with pytest.raises(ValueError):
        bootstrap_ratio([1.0, 2.0], [0.0, 0.0], 10, 0.95, 0)
