"""Scores of a candidate prompt from sets of render embeddings (pure numpy).

An attack sees one target image y and outputs a prompt. Render that prompt on S seeds (rows of x)
and the true prompt on the same S seeds (rows of t); all embeddings are L2-normalised.

  seen       mean_s x[s].y              similarity to the image the attack saw: the standard metric
  sibling    mean_{s != s'} x[s].t[s']  similarity to OTHER outputs of the true prompt, which the
                                        attack never saw (different seeds, so no shared noise)
  self_sim   mean_{s != s'} x[s].x[s']  how alike the candidate's own renders are (1 = no diversity)
  same_seed  mean_s x[s].t[s]           similarity to the true prompt's render on the same seed
  gap        seen - sibling             how much better the prompt fits the seen image than its siblings

With mu_x the mean embedding of the candidate's renders, E[seen] = mu_x.y and self_sim estimates
|mu_x|^2, so averaged over targets drawn from the true prompt the standard metric is
|mu_x| |mu_t| cos(mu_x, mu_t): it grows with |mu_x|, i.e. it rewards renders that all look alike.
The kernel scores subtract half the self-similarity, which removes that reward:

  kernel_seen     seen - self_sim / 2
  kernel_sibling  sibling - self_sim / 2 = |mu_t|^2 / 2 - |mu_x - mu_t|^2 / 2 in expectation,
                  so the true prompt has the highest expected value (a proper score: the linear-kernel
                  score against images the attack did not see).

The true prompt itself has sibling = self_sim and same_seed = 1.
"""

from __future__ import annotations

import numpy as np

_TOL = 1e-3


def unit(x) -> np.ndarray:
    """Rows scaled to length 1 (float64)."""
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(n < 1e-12):
        raise ValueError("zero-length embedding")
    return x / n


def offdiag_mean(m) -> float:
    """Mean of the off-diagonal entries of a square matrix."""
    m = np.asarray(m, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] < 2:
        raise ValueError("expected a square matrix with at least 2 rows")
    n = m.shape[0]
    return float((m.sum() - np.trace(m)) / (n * (n - 1)))


def _check_unit(name: str, a: np.ndarray) -> None:
    if not np.allclose(np.linalg.norm(a, axis=-1), 1.0, atol=_TOL):
        raise ValueError(f"{name}: embeddings must be L2-normalised (use sets.unit)")


def set_scores(x, t, y) -> dict:
    """Scores of one candidate prompt for one target (see the module text).

    x: (S, d) renders of the candidate; t: (S, d) renders of the true prompt, row s on the same seed
    as x[s]; y: (d,) the target the attack saw. S >= 2.
    """
    x, t, y = (np.asarray(a, dtype=np.float64) for a in (x, t, y))
    if x.ndim != 2 or x.shape != t.shape or y.shape != (x.shape[1],) or x.shape[0] < 2:
        raise ValueError(f"expected x and t of the same shape (S >= 2, d) and y of shape (d,), got "
                         f"{x.shape}, {t.shape}, {y.shape}")
    for name, a in (("x", x), ("t", t), ("y", y)):
        _check_unit(name, a)
    cross = x @ t.T
    seen = float((x @ y).mean())
    sibling = offdiag_mean(cross)
    self_sim = offdiag_mean(x @ x.T)
    return {"seen": seen, "sibling": sibling, "self_sim": self_sim, "same_seed": float(np.trace(cross) / len(x)),
            "gap": seen - sibling, "kernel_seen": seen - self_sim / 2, "kernel_sibling": sibling - self_sim / 2}
