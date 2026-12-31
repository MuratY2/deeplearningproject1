import json
from pathlib import Path

import pytest
import yaml

from promptrec.experiments import paper_numbers as p


def found(right, seconds, score):
    return {"right": right, "search_seconds": seconds, "top": [[1, score]] if score else []}


def test_blind_summary_counts_right_searches_and_takes_the_median_time():
    s = p.blind_summary({"a|made|network": found(True, 30, 40.0), "b|made|network": found(True, 50, 23.0), "a|damaged|network": found(False, 40, None),
                         "a|made|highpass": found(True, 150, 15.0)})
    assert s["network"]["made"] == {"n": 2, "right": 2, "seconds": 40.0, "lowest_right": 23.0}
    assert s["network"]["all"]["n"] == 3 and s["network"]["all"]["right"] == 2
    assert s["highpass"]["all"]["seconds"] == 150


def test_settings_summary():
    assert p.settings_summary([{"step": 50, "cfg": 7.0}, {"step": 50, "cfg": 12.0}, {"step": 85, "cfg": 7.0}]) == {"usual": 1, "other": 2}


def test_text_formats():
    assert p.text(0.258, "share") == "26"
    assert p.text(0.2585, "share1") in ("25.8", "25.9") and p.text(0.0848, "share1") == "8.5"
    assert p.text(0.2755, "fixed3") == "0.276"
    assert p.text(1234, "int") == "1{,}234"
    assert p.text({"mean": -0.0507, "low": -0.0867, "high": 0.0161}, "diff3") == "$-0.051$ $[-0.087, +0.016]$"
    assert p.text({"mean": 0.0532, "low": 0.0449, "high": 0.0618}, "points1") == "$+5.3$ points $[+4.5, +6.2]$"
    with pytest.raises(ValueError):
        p.text(1, "other")


def test_a_missing_file_gives_question_marks_and_a_wrong_key_is_an_error():
    cfg = {"macros": {"A": ["one", ["x", "y"], "int"], "B": ["two", ["z"], "int"]}}
    assert p.macros(cfg, {"one": {"x": {"y": 3}}, "two": None}) == ({"A": "3", "B": p.MISSING}, ["B"])
    with pytest.raises(KeyError):
        p.macros(cfg, {"one": {"x": {}}, "two": None})


TEXT = Path("docs/paper/words_and_seed.tex")


@pytest.mark.skipif(not TEXT.exists(), reason="the text of the paper is not part of the public copy")
def test_every_number_of_the_text_is_in_the_config_and_the_other_way_round():
    import re
    cfg = yaml.safe_load(open(p.CONFIG))
    used = set(re.findall(r"\\ws([A-Za-z]+)", TEXT.read_text()))
    assert used == set(cfg["macros"])
    assert all(n.isalpha() for n in cfg["macros"])
    assert {m[0] for m in cfg["macros"].values()} <= set(cfg["files"])


def test_load_reads_a_local_copy(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"k": 1}))
    (tmp_path / "c.jsonl").write_text("".join(json.dumps({"image_id": i, "found": f, "stored": 5}) + "\n" for i, f in (("x", 5), ("y", None), ("z", 5))))
    cfg = {"files": {"a": {"path": "a.json"}, "b": {"path": "b.json"}, "c": {"path": "c.jsonl", "summary": "found"}}, "macros": {}}
    assert p.load(cfg, tmp_path) == {"a": {"k": 1}, "b": None, "c": {"n": 3, "right": 2}}
