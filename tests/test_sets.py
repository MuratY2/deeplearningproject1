import numpy as np
import pytest

from promptrec.eval.sets import offdiag_mean, set_scores, unit


def _sample(rng, mean, spread, n):
    """n unit vectors scattered around the direction `mean`."""
    return unit(np.asarray(mean)[None, :] + spread * rng.normal(size=(n, len(mean))))


def test_offdiag_mean():
    assert offdiag_mean([[9.0, 1.0], [3.0, 9.0]]) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        offdiag_mean(np.zeros((1, 1)))
    with pytest.raises(ValueError):
        offdiag_mean(np.zeros((2, 3)))


def test_known_values():
    e = np.eye(3)
    x = np.stack([e[0], e[1]])
    t = np.stack([e[0], e[2]])
    s = set_scores(x, t, e[0])
    assert s["seen"] == pytest.approx(0.5)            # x0.y = 1, x1.y = 0
    assert s["same_seed"] == pytest.approx(0.5)       # x0.t0 = 1, x1.t1 = 0
    assert s["sibling"] == pytest.approx(0.0)         # x0.t1 = 0, x1.t0 = 0
    assert s["self_sim"] == pytest.approx(0.0)
    assert s["gap"] == pytest.approx(0.5)
    assert s["kernel_seen"] == pytest.approx(0.5) and s["kernel_sibling"] == pytest.approx(0.0)


def test_true_prompt_rows():
    rng = np.random.default_rng(0)
    t = _sample(rng, [1.0, 0, 0, 0], 0.3, 6)
    s = set_scores(t, t, t[0])
    assert s["sibling"] == pytest.approx(s["self_sim"])
    assert s["same_seed"] == pytest.approx(1.0)


def test_rejects_bad_input():
    e = np.eye(3)
    with pytest.raises(ValueError):
        set_scores(2 * e[:2], e[:2], e[0])            # not normalised
    with pytest.raises(ValueError):
        set_scores(e[:1], e[:1], e[0])                # one seed
    with pytest.raises(ValueError):
        set_scores(e[:2], e[:3], e[0])
    with pytest.raises(ValueError):
        unit(np.zeros((2, 3)))


def test_a_copy_of_the_seen_image_wins_only_on_the_seen_image():
    """A prompt that always re-creates the seen image beats the true prompt on that image, loses on its
    siblings, and has the lower kernel score on the siblings. Averaged over many targets."""
    rng = np.random.default_rng(1)
    d, n = 16, 8
    mean = np.zeros(d)
    mean[0] = 1.0
    out = {"true": [], "copy": []}
    for _ in range(300):
        y = _sample(rng, mean, 0.25, 1)[0]            # the target: one output of the true prompt
        t = _sample(rng, mean, 0.25, n)               # other outputs of the true prompt
        x = _sample(rng, y, 0.03, n)                  # renders that all look like the target
        out["true"].append(set_scores(t, t, y))
        out["copy"].append(set_scores(x, t, y))
    m = {k: {f: np.mean([s[f] for s in v]) for f in v[0]} for k, v in out.items()}
    assert m["copy"]["seen"] > m["true"]["seen"] + 0.1
    assert m["copy"]["sibling"] < m["copy"]["seen"] - 0.1
    assert abs(m["true"]["gap"]) < 0.02 and m["copy"]["gap"] > 0.1
    assert m["copy"]["self_sim"] > m["true"]["self_sim"] + 0.1
    assert m["copy"]["kernel_sibling"] < m["true"]["kernel_sibling"] - 0.05


def test_expected_seen_is_concentration_times_alignment():
    """mean over targets of `seen` = mu_x . mu_t, and self_sim estimates |mu_x|^2."""
    rng = np.random.default_rng(2)
    d = 12
    a, b = np.zeros(d), np.zeros(d)
    a[0], b[0], b[1] = 1.0, 0.8, 0.6
    t_all, x_all = _sample(rng, a, 0.3, 4000), _sample(rng, b, 0.1, 4000)
    mu_t, mu_x = t_all.mean(axis=0), x_all.mean(axis=0)
    seen = np.mean([(x_all[:50] @ y).mean() for y in t_all[:2000]])
    assert seen == pytest.approx(mu_x @ mu_t, abs=0.01)
    assert offdiag_mean(x_all[:400] @ x_all[:400].T) == pytest.approx(mu_x @ mu_x, abs=0.01)
