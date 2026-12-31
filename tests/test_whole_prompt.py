import json

import pytest
import yaml
from PIL import Image

from promptrec.train import lora
from promptrec.train import whole_prompt as W

CFG = yaml.safe_load(open(W.CONFIG))


def count(text):
    return len(text.replace(",", " , ").replace(".", " . ").split())


def test_cut_ends_at_a_clause_and_else_at_a_word():
    assert W.cut("a cat,  on a mat, at night.", 20, count) == "a cat, on a mat, at night"
    assert W.cut("a cat, on a mat, at night", 7, count) == "a cat, on a mat"
    assert W.cut("one two three four", 3, count) == "one two three"
    assert W.cut("f 1.8 lens, bokeh and more words", 6, count) == "f 1.8 lens"        # the point inside a number is no end
    assert W.cut("Paris, in an old photograph of many people", 6, count) == "Paris, in an old photograph"      # not "Paris": too little is left
    assert W.cut("a red fox in old snow, looking left, with a large, dark door", 13, count) == "a red fox in old snow, looking left"       # not "with a large"
    assert W.cut("supercalifragilistic", 0, count) == ""


def test_target_keeps_the_users_words_and_fills_up_with_the_caption():
    t = W.target("fox, by greg rutkowski", "A red fox in snow, looking left, soft light", 12, 6, ", ", count)
    assert t == "fox, by greg rutkowski, A red fox in snow"[:len(t)] and t.startswith("fox, by greg rutkowski") and count(t) <= 12
    long_user = ", ".join(["very detailed"] * 10)
    t = W.target(long_user, "A red fox in snow", 14, 6, ", ", count)
    assert t == "very detailed, very detailed, A red fox in snow"        # its share is 6 tokens
    assert W.target("fox", "one two three four", 3, 6, ", ", count) == "fox, one"
    assert W.target(" , ", "A red fox", 9, 6, ", ", count) == "A red fox"


def test_no_target_is_too_long_for_any_room():
    for longest in range(1, 30):
        t = W.target("fox, by greg rutkowski", "A red fox in snow, looking left, soft light", longest, min(6, longest), ", ", count)
        assert t and count(t) <= longest


def test_the_training_reads_the_targets_and_differs_from_the_methods_writer_only_in_the_data(tmp_path):
    work = tmp_path / CFG["hub_prefix"]
    (work / "labels").mkdir(parents=True)
    (work / "original" / "ab").mkdir(parents=True)
    Image.new("RGB", (8, 8), (10, 10, 10)).save(work / "original" / "ab" / "abc.webp")
    rows = [{"image_id": "abc", "part": p, "images": ["original"], "instruction": "write", "prompt": "fox, A red fox"} for p in ("train", "val")]
    (work / CFG["target"]["labels_file"]).write_text(json.dumps(rows))
    cfg, old = (lora.load_config(f"configs/train_{x}.yaml") for x in ("whole", "turbo"))
    row = lora.load_labels(cfg, "whole", tmp_path)[0]
    assert row["prompt"] == "fox, A red fox" and row["instruction"] == "write" and len(row["image"]) == 1
    assert cfg["optim"] == old["optim"] and cfg["lora"] == old["lora"] and cfg["vlm"] == old["vlm"]
    assert {k: v for k, v in cfg["data"].items() if k != "labels"} == {k: v for k, v in old["data"].items() if k != "labels"}
    assert CFG["target"]["user_share"] < CFG["target"]["longest"] == 77


def test_the_data_are_the_correctors_rows_and_more():
    old = yaml.safe_load(open("configs/corrector_pairs.yaml"))
    assert {k: v for k, v in CFG["source"].items() if k != "n_train"} == {k: v for k, v in old["source"].items() if k != "n_train"}
    assert CFG["images"] == old["images"] and CFG["nest"] == old["nest"] and CFG["source"]["n_train"] == 5000


def test_labels_need_every_caption(tmp_path):
    (tmp_path / "captions").mkdir()
    (tmp_path / "rows.json").write_text(json.dumps([{"image_id": "a", "part": "train", "prompt": "fox"}]))
    with pytest.raises(SystemExit):
        W.cmd_labels(CFG, tmp_path, "cpu")


def test_a_cut_text_does_not_end_open():
    count = lambda t: len(t.split())
    assert W.cut("a woman with a spear in her arms, standing outdoors in a very wide green field", 9, count) == "a woman with a spear in her arms"      # no other clause end
    assert W.cut("one red bird standing outdoors in a very wide green field", 7, count) == "one red bird standing outdoors"
    assert W.cut("of the a", 2, count) == ""


def test_two_processes_share_the_caption_calls(tmp_path, monkeypatch):
    from promptrec.vlm import propose
    rows = [{"image_id": f"{k:02d}x", "part": "train", "prompt": "p"} for k in range(10)]
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    for r in rows:
        f = W._path(tmp_path, CFG, "original", r["image_id"])
        f.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8)).save(f)
    made = []

    class Writer:
        def __init__(self, vlm, device):
            assert "adapter" not in vlm

        def sample_each(self, images, seed, temperature):
            made.append(len(images))
            return ["a cat"] * len(images)
    monkeypatch.setattr(propose, "Proposer", Writer)
    cfg = {**CFG, "caption": {**CFG["caption"], "batch": 4}}
    for shard in ("1/2", "2/2", "1/2"):
        W.cmd_captions(cfg, tmp_path, "cpu", shard)
    assert made == [4, 2, 4]                                     # calls 1 and 3, then call 2, then nothing is done twice
    texts = {k: v for p in (tmp_path / "captions").glob("*.json") for k, v in json.loads(p.read_text()).items()}
    assert set(texts) == {r["image_id"] for r in rows}
    with pytest.raises(SystemExit):
        W.cmd_captions(cfg, tmp_path, "cpu", "3/2")


def test_a_call_with_an_empty_caption_is_made_again(tmp_path, monkeypatch):
    from promptrec.vlm import propose
    (tmp_path / "rows.json").write_text(json.dumps([{"image_id": "00x", "part": "train", "prompt": "p"}]))
    f = W._path(tmp_path, CFG, "original", "00x")
    f.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(f)
    seen, answers = [], []

    class Writer:
        def __init__(self, vlm, device):
            pass

        def sample_each(self, images, seed, temperature):
            seen.append(seed)
            return [answers.pop(0)]
    monkeypatch.setattr(propose, "Proposer", Writer)
    answers[:] = [" "] * CFG["caption"]["tries"]
    with pytest.raises(SystemExit):
        W.cmd_captions(CFG, tmp_path, "cpu")
    assert not list((tmp_path / "captions").glob("*.json"))
    answers[:] = ["", "a cat"]
    W.cmd_captions(CFG, tmp_path, "cpu")
    assert json.loads((tmp_path / "captions/00x.json").read_text()) == {"00x": "a cat"}
    assert len(set(seen)) == CFG["caption"]["tries"] and seen[0] == seen[CFG["caption"]["tries"]]


def test_the_pilot_draws_as_the_larger_test_does():
    pilot, test = (yaml.safe_load(open(f"configs/writers{x}.yaml")) for x in ("42", ""))
    assert {k: pilot[k] for k in ("n", "choose", "vlm_config", "draw")} == {k: test[k] for k in ("n", "choose", "vlm_config", "draw")}
    assert pilot["arms"]["whole"]["seed_index"] not in {a.get("seed_index") for name, a in test["arms"].items() if name != "whole"}
