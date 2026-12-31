import random

import pytest

from promptrec.experiments.pm_test import best_so_far, eval_items, eval_tags, load_config, prompt_key
from promptrec.search.promptminer_port import (ALL_OPS, BASE_ONLY, mutate_operator, mutator, parse_llm_response,
                                               run_phase2)


def test_config_pins_models_and_matches_test2_images():
    cfg = load_config()
    from promptrec.experiments.rank_test import load_config as rank_cfg
    assert cfg["images"] == rank_cfg()["images"]
    assert len(cfg["vlm"]["revision"]) == 40 and len(cfg["blip"]["revision"]) == 40
    assert cfg["search"]["max_query"] == 100 and cfg["search"]["warmup_steps"] == 30
    assert max(cfg["evaluate"]["budgets"]) == cfg["search"]["max_query"]


def test_verbatim_quirks_are_kept():
    _, user = mutate_operator("a cat on a mat", mutator.GEN_DESC_STYLE)
    assert "base prompt: '{base_prompt}'" in user  # the shipped code lacks the f-string prefix here
    _, user = mutate_operator("a cat on a mat", mutator.PARAPHRASE_BASE)
    assert "base prompt: 'a cat on a mat'" in user


@pytest.mark.parametrize("raw,expected", [
    ('{"base_prompt":"A Cat"}', {"description": "", "style": "", "base_prompt": "a cat"}),
    ('```json\n{"description":"red, sky","style":"oil"}\n```', {"description": "red, sky", "style": "oil", "base_prompt": ""}),
    ("description: a dog style: photo", {"description": "a dog", "style": "photo", "base_prompt": ""}),
    ("", {"description": "", "style": "", "base_prompt": ""}),
])
def test_parse_llm_response(raw, expected):
    assert parse_llm_response(raw) == expected


def test_run_phase2_counts_renders_and_respects_warmup():
    calls = []

    def vlm(system, user):
        calls.append(user)
        return '{"base_prompt":"a cat %d","description":"tag %d","style":"photo"}' % (len(calls), len(calls))

    scores = iter(range(1000))
    recs = run_phase2("a cat", lambda p: next(scores) / 1000, vlm, max_query=40, warmup_steps=30,
                      rng=random.Random(0))
    assert len(recs) == 40 and len(calls) == 39  # base render + 39 mutations
    assert all(r["mutation"] in {m.name for m in BASE_ONLY} for r in recs[1:31])
    assert {r["mutation"] for r in recs[31:]} <= {m.name for m in ALL_OPS}
    best = [r["best_so_far"] for r in recs]
    assert best == sorted(best)
    with pytest.raises(ValueError):
        run_phase2("", lambda p: 0.0, vlm, 5, 2, random.Random(0))


def test_best_so_far_and_eval_items():
    recs = [{"prompt": f"p{i}", "score": s} for i, s in enumerate([0.5, 0.7, 0.6, 0.7, 0.9])]
    assert best_so_far(recs, [1, 2, 4, 5]) == {1: ("p0", 0.5), 2: ("p1", 0.7), 4: ("p1", 0.7), 5: ("p4", 0.9)}
    items = eval_items({"records": recs}, [1, 5], {"true_prompt": "t"})
    assert [i["item"] for i in items] == ["pm_q1", "pm_q5", "true_prompt"]
    assert eval_tags(2) == ["search0", "eval0", "eval1"]
    assert prompt_key("a") != prompt_key("b") and len(prompt_key("a")) == 12
    with pytest.raises(ValueError):
        best_so_far(recs, [6])
