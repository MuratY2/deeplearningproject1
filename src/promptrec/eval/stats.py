"""Bootstrap intervals over test images (percentile method).

`paired_bootstrap_diff` resamples images, not methods: the same resampled
images are used for both methods, so the interval reflects the per-image
difference. `bootstrap_ratio` does the same for a ratio of two means (for
example the share of a reported gain that is real).
"""

from __future__ import annotations

import numpy as np

_CHUNK = 1000  # resamples drawn at once, to bound memory


def _check(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("expected a non-empty 1-D array of per-image values")
    if not np.all(np.isfinite(x)):
        raise ValueError("values contain NaN or inf")
    return x


def bootstrap_mean(values, n_resamples: int, confidence: float, seed: int) -> dict:
    x = _check(values)
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    rng = np.random.default_rng(seed)
    n = len(x)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, _CHUNK):
        k = min(_CHUNK, n_resamples - start)
        idx = rng.integers(0, n, size=(k, n))
        means[start:start + k] = x[idx].mean(axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return {"mean": float(x.mean()), "low": float(low), "high": float(high),
            "n": n, "n_resamples": n_resamples, "confidence": confidence}


def paired_bootstrap_diff(a, b, n_resamples: int, confidence: float, seed: int) -> dict:
    """Interval for mean(a - b), where a[i] and b[i] belong to the same test image."""
    a, b = _check(a), _check(b)
    if a.shape != b.shape:
        raise ValueError("a and b must have one value per image, in the same order")
    return bootstrap_mean(a - b, n_resamples, confidence, seed)


def bootstrap_ratio(num, den, n_resamples: int, confidence: float, seed: int) -> dict:
    """Interval for mean(num) / mean(den), where num[i] and den[i] belong to the same test image."""
    a, b = _check(num), _check(den)
    if a.shape != b.shape:
        raise ValueError("num and den must have one value per image, in the same order")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if b.mean() == 0:
        raise ValueError("the mean of den is zero")
    rng = np.random.default_rng(seed)
    n = len(a)
    ratios = np.empty(n_resamples)
    for start in range(0, n_resamples, _CHUNK):
        k = min(_CHUNK, n_resamples - start)
        idx = rng.integers(0, n, size=(k, n))
        ratios[start:start + k] = a[idx].mean(axis=1) / b[idx].mean(axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(ratios, [alpha, 1 - alpha])
    return {"mean": float(a.mean() / b.mean()), "low": float(low), "high": float(high),
            "n": n, "n_resamples": n_resamples, "confidence": confidence}
