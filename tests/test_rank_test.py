import re

import numpy as np
import pandas as pd
import pytest

from promptrec.experiments.rank_test import (check_seeds, load_config, per_image_stats, render_seeds, shard,
                                             spearman, summarize)
from promptrec.gen.pipelines import load_generator_config
from promptrec.seeds import load_seed_config
from promptrec.vlm.propose import clean_candidate, distinct

BOOT = {"n_resamples": 200, "confidence": 0.95, "seed": 0}


def test_config_refers_to_known_generators_and_pins_models():
    cfg = load_config()
    gens = load_generator_config()
    assert gens[cfg["family"]]["role"] == "family" and gens[cfg["standin"]]["role"] == "standin"
    assert re.fullmatch(r"[0-9a-f]{40}", cfg["vlm"]["revision"])
    assert re.fullmatch(r"[0-9a-f]{40}", cfg["metrics"]["clip"]["revision"])
    assert cfg["vlm"]["n_sample"] >= cfg["vlm"]["n_candidates"]
    assert 0 <= cfg["dloss"]["t_min"] < cfg["dloss"]["t_max"] < 1000


def test_shard_splits_without_overlap():
    items = list(range(7))
    parts = [shard(items, i, 2) for i in range(2)]
    assert sorted(parts[0] + parts[1]) == items and not set(parts[0]) & set(parts[1])
    with pytest.raises(ValueError):
        shard(items, 2, 2)


def test_seeds_search_and_eval_are_disjoint_and_shared_by_candidates():
    cfg, seed_cfg = load_config(), load_seed_config()
    ids = [f"img{i}" for i in range(50)]
    check_seeds(seed_cfg, ids, cfg)
    s = render_seeds(seed_cfg, "img0", cfg["n_search_seeds"], cfg["n_truth_seeds"])
    assert sorted(s) == ["eval0", "eval1", "search0"]
    assert s == render_seeds(seed_cfg, "img0", cfg["n_search_seeds"], cfg["n_truth_seeds"])  # deterministic


def test_spearman():
    assert spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))
    assert spearman([1, 1, 2], [1, 2, 3]) == pytest.approx(np.corrcoef([1.5, 1.5, 3], [1, 2, 3])[0, 1])


def _toy_scores():
    rows = []
    rng = np.random.default_rng(0)
    for i in range(12):
        truth = rng.normal(size=6)
        for j in range(6):
            rows.append({"image_id": f"i{i}", "idx": j, "is_true_prompt": False, "truth": truth[j],
                         "good": truth[j], "bad": -truth[j], "noise": rng.normal()})
        rows.append({"image_id": f"i{i}", "idx": 6, "is_true_prompt": True, "truth": 9.0,
                     "good": -9.0, "bad": 9.0, "noise": 0.0})  # must be ignored
    return pd.DataFrame(rows)


def test_per_image_stats_ignores_the_true_prompt():
    st = per_image_stats(_toy_scores(), ["good", "bad"])
    good, bad = st[st.ranker == "good"], st[st.ranker == "bad"]
    assert np.allclose(good.spearman, 1.0) and np.allclose(bad.spearman, -1.0)
    assert np.allclose(good.top1_regret, 0.0) and (bad.top1_gain < 0).all()


def test_summarize_paired_difference():
    st = per_image_stats(_toy_scores(), ["good", "bad", "noise"])
    out = summarize(st, BOOT, reference=["noise"])
    assert out["good"]["spearman"]["mean"] == pytest.approx(1.0)
    d = out["good"]["spearman"]["minus_noise"]
    assert d["low"] > 0
    assert "minus_noise" not in out["noise"]["spearman"]


@pytest.mark.parametrize("raw,clean", [
    ("a castle on a hill, oil painting", "a castle on a hill, oil painting"),
    ('"a castle on a hill"', "a castle on a hill"),
    ("Prompt: a castle\nmore text", "a castle"),
    ("\n\n  `a castle`  \n", "a castle"),
    ("", ""),
])
def test_clean_candidate(raw, clean):
    assert clean_candidate(raw) == clean


def test_distinct_keeps_order_and_limit():
    assert distinct(["A cat", "a  cat", "", "a dog", "a bird"], 2) == ["A cat", "a dog"]


def test_sample_halves_the_batch_on_out_of_memory(monkeypatch):
    torch = pytest.importorskip("torch")
    from promptrec.vlm.propose import Proposer

    class FakeInputs(dict):
        def to(self, device):
            return self

    class FakeModel:
        calls = []

        def generate(self, input_ids, num_return_sequences, **kw):
            self.calls.append(num_return_sequences)
            if num_return_sequences > 2:
                raise torch.OutOfMemoryError("fake")
            n = len(self.calls)
            return torch.tensor([[0, 10 + n * 10 + i] for i in range(num_return_sequences)])

    class FakeTok:
        def batch_decode(self, ids, skip_special_tokens):
            return [f"prompt number {int(x[0])}" for x in ids]

    p = Proposer.__new__(Proposer)
    p.torch, p.device, p.stop_ids, p.pad_id = torch, "cpu", [1, 2], 0
    p.cfg = {"n_sample": 6, "n_candidates": 6, "sample_batch": 8, "temperature": 1.0, "top_p": 1.0, "top_k": 0,
             "max_new_tokens": 4}
    p.model = FakeModel()
    p.processor = type("P", (), {"tokenizer": FakeTok()})()
    monkeypatch.setattr(p, "_inputs", lambda image, instruction=None: FakeInputs(input_ids=torch.zeros((1, 1))))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    texts, st = p.sample(None, seed=0)
    assert FakeModel.calls[:3] == [6, 3, 1] or FakeModel.calls[:2] == [6, 3]
    assert st["oom_retries"] >= 2 and st["n_sampled"] == 6 and len(texts) == 6
