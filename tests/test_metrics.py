import os

import numpy as np
import pytest

from promptrec.eval.metrics import rowwise_cosine


def test_rowwise_cosine():
    a = np.array([[1.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    b = np.array([[1.0, 0.0], [-1.0, -1.0], [0.0, 3.0]])
    np.testing.assert_allclose(rowwise_cosine(a, b), [1.0, -1.0, 0.0], atol=1e-12)


def test_rowwise_cosine_rejects_bad_input():
    with pytest.raises(ValueError):
        rowwise_cosine(np.ones((2, 3)), np.ones((3, 3)))
    with pytest.raises(ValueError):
        rowwise_cosine(np.zeros((1, 3)), np.ones((1, 3)))


# Real models: downloads weights, so only runs with RUN_MODEL_TESTS=1.
needs_models = pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1")


@needs_models
def test_kaggle_scorer_real_model():
    from promptrec.eval.metrics import KaggleScorer
    import yaml
    cfg = yaml.safe_load(open("configs/eval.yaml"))["kaggle_score"]
    s = KaggleScorer(**cfg, device="cpu").score(["a red car", "a red car"], ["a red car", "a bowl of soup"])
    assert s[0] == pytest.approx(1.0, abs=1e-5) and s[1] < 0.5


@needs_models
def test_lpips_real_model():
    from PIL import Image
    from promptrec.eval.metrics import LpipsScorer
    import yaml
    cfg = yaml.safe_load(open("configs/eval.yaml"))["lpips"]
    rng = np.random.default_rng(0)
    a = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    b = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    d = LpipsScorer(**cfg, device="cpu").distance([a, a], [a, b])
    assert d[0] == pytest.approx(0.0, abs=1e-6) and d[1] > 0
