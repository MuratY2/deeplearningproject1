import json

import numpy as np
import pytest
import yaml
from PIL import Image

from promptrec.train import corrector_pairs as C
from promptrec.train import lora

CFG = yaml.safe_load(open(C.CONFIG))


def table(n):
    return {"image_name": [f"im{i}.png" for i in range(n)], "prompt": [f"p{i}" for i in range(n)], "step": [50] * n, "cfg": [7.0] * n}


def test_rows_are_skipped_filtered_and_kept_in_order():
    t = table(8)
    t["step"][5], t["prompt"][2] = 30, "  "
    order = [7, 0, 5, 2, 3, 1, 4, 6]
    assert C.pick_rows(t, order, 1, 3, {"step": 50, "cfg": 7.0}, {"im3"}) == [0, 1, 4]
    with pytest.raises(ValueError):
        C.pick_rows(t, order, 1, 6, {"step": 50, "cfg": 7.0}, {"im3"})


def test_views_differ_only_in_what_is_shown():
    rows = [{"image_id": "a", "part": "train", "prompt": "true", "seed": 1}, {"image_id": "b", "part": "val", "prompt": "t2", "seed": 2}]
    x = C.view_labels(rows, {"a": "ours", "b": "o"}, {"b"}, True, "fix {prompt} now")
    assert x == [{"image_id": "a", "part": "train", "prompt": "true", "images": ["original", "render"], "instruction": "fix ours now"}]
    assert C.view_labels(rows, {"a": "ours", "b": "o"}, set(), False, "{prompt}")[1]["images"] == ["original"]
    a, b = (yaml.safe_load(open(f"configs/train_corrector_{v}.yaml")) for v in CFG["views"])
    assert a["data"]["labels"].pop("file") == "labels/critic.json" and b["data"]["labels"].pop("file") == "labels/blind.json"
    assert list(a.pop("runs").values()) == list(b.pop("runs").values()) and a == b


def test_training_reads_both_pictures_and_the_row_instruction(tmp_path):
    (tmp_path / "corrector_pairs" / "labels").mkdir(parents=True)
    work = tmp_path / "corrector_pairs"
    for kind, v in (("original", 10), ("render", 200)):
        C._save(Image.new("RGB", (16, 16), (v, v, v)), C._path(work, CFG, kind, "abc"), CFG["images"])
    rows = [{"image_id": "abc", "part": "train", "prompt": "true", "images": ["original", "render"], "instruction": "fix it"}]
    (work / "labels" / "critic.json").write_text(json.dumps(rows))
    cfg = lora.load_config("configs/train_corrector_critic.yaml")
    r = lora.load_labels(cfg, "corrector_critic", tmp_path)[0]
    assert [int(np.asarray(im).mean()) for im in r["image"]] == [10, 200] and r["instruction"] == "fix it"
    other = [{**rows[0], "instruction": "something else"}]
    assert lora.labels_fingerprint(rows, "prompt", "part") != lora.labels_fingerprint(other, "prompt", "part")


def test_batcher_shows_the_pictures_in_order_with_the_row_instruction():
    torch = pytest.importorskip("torch")
    seen = []

    class Processor:
        class tokenizer:
            pad_token_id = 0

            def __new__(cls, text, **_):
                return {"input_ids": [5, 6]}

            @staticmethod
            def convert_tokens_to_ids(t):
                return 9

        @staticmethod
        def apply_chat_template(m, **_):
            seen.append(m[0]["content"])
            return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3)}
    b = lora.Batcher(Processor, {"instruction": "default"}, 10)
    im = [Image.new("RGB", (8, 8), (v, v, v)) for v in (1, 2)]
    out = b([{"image": im, "instruction": "row", "prompt": "x"}, {"image": im[0], "prompt": "y"}], "cpu")
    assert [c["image"].getpixel((0, 0))[0] for c in seen[0][:2]] == [1, 2] and seen[0][2]["text"] == "row"
    assert len(seen[1]) == 2 and seen[1][1]["text"] == "default"
    assert out["labels"].tolist()[0] == [-100, -100, -100, 5, 6, 9]
