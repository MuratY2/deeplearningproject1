import json
import sys

import numpy as np
import pytest
import yaml

from promptrec.analysis import word_match as wm

STOP = {"a", "of", "the"}


def test_match_counts_word_sets_without_stop_words():
    m = wm.match("A red Fox, red hat", "the fox of winter, red", STOP)            # {red, fox, hat} against {fox, winter, red}
    assert m == pytest.approx({"f1": 4 / 6, "found": 2 / 3, "right": 2 / 3})
    assert wm.match("the", "fox", STOP) == {"f1": 0.0, "found": 0.0, "right": 0.0}


def test_controls_keep_the_caption_and_change_only_the_front():
    sets = {"captions": [["one two three", "four five six"], ["seven eight nine", "ten eleven twelve"]], "trained": [["x y"], ["z"]]}
    c = yaml.safe_load(open(wm.CONFIG))["controls"]
    out = wm.add_controls(sets, c, ", ")
    assert out["other_picture"] == [["z, one two three", "z, four five six"], ["x y, seven eight nine", "x y, ten eleven twelve"]]
    assert out["second_caption"] == [["four five, one two three", "one two, four five six"], ["ten, seven eight nine", "seven, ten eleven twelve"]]
    with pytest.raises(ValueError):
        wm.add_controls(sets, {"x": {"front": "trained", "of": "?"}}, ", ")


def test_command_on_two_pictures(tmp_path, monkeypatch):
    from promptrec.eval import metrics

    class Scorer:
        def __init__(self, model, revision, batch_size):
            assert revision

        def embed(self, texts):
            return np.array([[1.0 + 3 * ("fox" in t), 1.0] for t in texts])
    monkeypatch.setattr(metrics, "KaggleScorer", Scorer)
    cfg = yaml.safe_load(open(wm.CONFIG))
    text = {"captions": {"a": ["animal in snow", "dog"], "b": ["ship", "boat"]}, "trained": {"a": ["fox, fox, fox"], "b": ["ship"]},
            "joined": {"a": ["fox, animal in snow", "fox, dog"], "b": ["ship, ship", "ship, boat"]}}
    f = tmp_path / cfg["images"]
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps([{"image_id": "a", "prompt": "fox in snow"}, {"image_id": "b", "prompt": "old ship"}]))
    for name, s in cfg["prompts"].items():
        (tmp_path / s["path"]).mkdir(parents=True)
        for i, t in text[name].items():
            (tmp_path / s["path"] / f"{i}.json").write_text(json.dumps({"candidates": [{"text": x} for x in t]}))
    monkeypatch.setattr(sys, "argv", ["word_match", "--root", str(tmp_path), "--out", str(tmp_path / "out")])
    wm.main()
    r = json.loads((tmp_path / "out" / "word_match.json").read_text())
    assert r["means"]["trained"]["words"] == 1.0                            # repeated items removed
    # only the true prompt with the fox points the same way as a text with a fox; the control puts the fox in front of the other picture's captions
    assert r["means"]["joined"]["minilm"] > r["means"]["captions"]["minilm"] and r["pairs"]["other_picture - captions"]["found"]["mean"] < 0.25
    assert r["means"]["other_picture"]["minilm"] < r["means"]["captions"]["minilm"]
    assert r["pairs"]["joined - captions"]["found"]["mean"] == pytest.approx(np.mean([(1.0 + 0.5) / 2 - 0.25, 0.5 - 0.25]))


def test_new_pictures_use_the_prompts_of_the_larger_test_and_the_same_measure(tmp_path):
    old, new, test = (yaml.safe_load(open(f"configs/{f}.yaml")) for f in ("word_match", "word_match_new", "writers"))
    assert {k: new[k] for k in ("n", "joiner", "score_config", "stop_words", "bootstrap")} == {k: old[k] for k in ("n", "joiner", "score_config", "stop_words", "bootstrap")}
    assert new["images"] == "writers/rows.json" and all(s["path"] == f"writers/prompts/{k}" and "sampling" in test["arms"][k] for k, s in new["prompts"].items())
    text = {"captions": ["animal in snow", "dog"], "trained": ["fox"], "whole": ["fox, animal", "fox"]}
    for name, s in new["prompts"].items():
        (tmp_path / s["path"]).mkdir(parents=True)
        (tmp_path / s["path"] / "a.json").write_text(json.dumps({"made_from": "x", "prompts": text[name]}))
    (tmp_path / new["images"]).write_text(json.dumps([{"image_id": "a", "prompt": "fox in snow"}]))
    _, sets = wm.load(new, tmp_path)
    out = wm.add_controls(sets, new["controls"], new["joiner"])
    assert sets == {k: [v] for k, v in text.items()}
    assert out["joined"] == [["fox, animal in snow", "fox, dog"]] and out["second_caption"] == [["dog, animal in snow", "animal, dog"]]
    assert {x for p in new["pairs"] for x in p} == set(out)
