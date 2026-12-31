"""The data step that renders training prompts with one generator (configs/turbo_pairs.yaml), and the test config
of the predictor trained on them (configs/turbo_eval.yaml). CPU only: a fake dataset and a fake generator."""
import json

import numpy as np
import pytest
import yaml

from promptrec.experiments import recreate_test as rt
from promptrec.seeds import derive_seed, load_seed_config
from promptrec.train import lora as L
from promptrec.train import render_pairs as R

CONFIG = "configs/turbo_pairs.yaml"


def test_config_is_consistent():
    cfg = R.load_config(CONFIG)
    from promptrec.gen.pipelines import load_generator_config
    gen = load_generator_config()[cfg["generator"]]
    assert cfg["generator"] == "sdxl_turbo" and [gen["width"], gen["height"]] == cfg["check"]["size"]
    sib = yaml.safe_load(open("configs/sibling_test.yaml"))["targets"]
    assert (cfg["seed_purpose"], cfg["seed_index"]) == (sib["seed_purpose"], sib["seed_index"])   # the own targets' rule
    tc = L.load_config(cfg["source"]["train_config"])
    assert isinstance(tc["runs"][cfg["source"]["run"]]["n_train"], int)
    assert cfg["nest"] >= 1 and cfg["block"] >= 1 and cfg["labels_file"].startswith("labels/")


def _fake_splits(monkeypatch, n_train=6000, n_val=300):
    import datasets
    splits = {"train": datasets.Dataset.from_dict({"image_name": [f"t{i:05d}abc.png" for i in range(n_train)],
                                                   "prompt": [f"train prompt {i}" for i in range(n_train)],
                                                   "seed": list(range(n_train))}),
              "validation": datasets.Dataset.from_dict({"image_name": [f"v{i:04d}xyz.webp" for i in range(n_val)],
                                                        "prompt": [f"val prompt {i}" for i in range(n_val)]})}
    calls = []

    def load(repo, split):
        calls.append(split)
        return splits[split]
    monkeypatch.setattr(datasets, "load_dataset", load)
    return splits, calls


def test_rows_are_the_training_rows_of_run_small_and_its_validation_rows(monkeypatch):
    cfg = R.load_config(CONFIG)
    splits, calls = _fake_splits(monkeypatch)
    rows = R.source_rows(cfg)
    tc = L.load_config("configs/train.yaml")
    d = tc["data"]
    assert sorted(set(calls)) == sorted({d["split"], d["val_split"]})
    idx = L.subset(6000, tc["runs"]["small"]["n_train"], d["order_seed"])        # what the first predictor trained on, in order
    vidx = L.val_indices(300, d["n_val"], d["val_seed"])                          # and validated on
    train = [r for r in rows if r["part"] == "train"]
    val = [r for r in rows if r["part"] == "val"]
    assert rows == train + val and len(train) == 5000 and len(val) == 200
    assert [r["prompt"] for r in train] == [f"train prompt {i}" for i in idx]
    assert [r["image_id"] for r in train] == [f"t{i:05d}abc" for i in idx]
    assert [r["image_id"] for r in val] == [f"v{i:04d}xyz" for i in vidx]
    seed_cfg = load_seed_config()
    assert all(r["seed"] == derive_seed(seed_cfg, "input", r["image_id"], 0) for r in rows)


def test_build_rows_stops_on_shared_ids():
    s = load_seed_config()
    rows = R.build_rows([("a.png", "p1"), ("b.png", "p2")], [("c.png", "p3")], s, "input", 0)
    assert [(r["image_id"], r["part"]) for r in rows] == [("a", "train"), ("b", "train"), ("c", "val")]
    with pytest.raises(ValueError, match="both training and validation"):
        R.build_rows([("a.png", "p1")], [("a.png", "p1")], s, "input", 0)
    with pytest.raises(ValueError, match="twice"):
        R.build_rows([("a.png", "p1"), ("a.jpg", "p2")], [], s, "input", 0)
    with pytest.raises(ValueError, match="empty"):
        R.build_rows([("a.png", " ")], [], s, "input", 0)


def test_label_rows_with_blanks_and_partial():
    rows = [{"image_id": f"i{k}", "prompt": f"p{k}", "part": "val" if k >= 8 else "train", "seed": k} for k in range(10)]
    have = {f"i{k}" for k in range(10)} - {"i2"}
    labels, n = R.label_rows(rows, lambda i: i in have, {"i2"}, False, 0.2)
    assert [r["image_id"] for r in labels] == [f"i{k}" for k in range(10) if k != 2]
    assert labels[0] == {"image_id": "i0", "prompt": "p0", "part": "train"}
    assert n == {"train": 7, "val": 2, "blank": 1, "missing": 0, "rows": 10}
    assert R.label_rows(rows, lambda i: i in have, {"i2"}, False, 0.1)[1] == n          # 1 of 10 is not above 10%
    with pytest.raises(ValueError, match="above the limit"):
        R.label_rows(rows, lambda i: i in have, {"i2"}, False, 0.05)
    assert R.label_rows(rows, lambda i: i in have, {"i2"}, True, 0.05)[1] == n           # the pilot only counts them
    have.discard("i5")
    with pytest.raises(ValueError, match="no image yet"):
        R.label_rows(rows, lambda i: i in have, {"i2"}, False, 0.5)
    labels, n = R.label_rows(rows, lambda i: i in have, {"i2"}, True, 0.5)
    assert n["missing"] == 1 and "i5" not in [r["image_id"] for r in labels]
    with pytest.raises(ValueError, match="image and a blank"):
        R.label_rows(rows, lambda i: True, {"i2"}, False, 0.5)


class FakeGen:
    calls: list = []

    def __init__(self, name, spec, device="cuda"):
        self.name = name

    def render(self, prompt, seed):
        from PIL import Image
        FakeGen.calls.append(prompt)
        if "blank" in prompt:
            return Image.new("RGB", (16, 16))
        return Image.fromarray(np.random.default_rng(seed % 2**32).integers(0, 255, (16, 16, 3), dtype=np.uint8))


def _setup(tmp_path, monkeypatch, n=12, blank=(3,)):
    import promptrec.gen.pipelines as pipelines
    raw = yaml.safe_load(open(CONFIG))
    raw["check"]["size"] = [16, 16]
    raw["max_blank_share"] = 0.1
    path = tmp_path / "pairs.yaml"
    path.write_text(yaml.safe_dump(raw))
    s = load_seed_config()
    train = [(f"{k:02d}id{k}.png", "blank prompt" if k in blank else f"prompt {k}") for k in range(n - 2)]
    rows = R.build_rows(train, [(f"{k:02d}id{k}.png", f"prompt {k}") for k in range(n - 2, n)], s, "input", 0)
    monkeypatch.setattr(R, "source_rows", lambda cfg: rows)
    monkeypatch.setattr(pipelines, "Generator", FakeGen)
    monkeypatch.setattr(pipelines, "load_generator_config", lambda path=None: {"sdxl_turbo": {}})
    FakeGen.calls = []
    root = tmp_path / "root"
    main = lambda *a: R.main([*a, "--config", str(path), "--root", str(root), "--device", "cpu"])
    return raw, rows, root / raw["hub_prefix"], main


def test_rows_render_resume_labels_and_check(tmp_path, monkeypatch, capsys):
    raw, rows, work, main = _setup(tmp_path, monkeypatch)
    main("rows")
    assert json.loads((work / "rows.json").read_text()) == rows
    main("rows")                                                           # unchanged: nothing to do
    # pilot: the first 2 rows of each of 2 shards (shard 1 holds rows 1, 3, ...; row 3 is blank)
    main("render", "--shard", "0", "--n-shards", "2", "--limit", "2")
    main("render", "--shard", "1", "--n-shards", "2", "--limit", "2")
    assert len(FakeGen.calls) == 4
    for r in (rows[0], rows[2], rows[1]):
        assert L.image_path(work / "images", r["image_id"], raw["nest"]).exists()
        assert (work / "images" / r["image_id"][:2] / f"{r['image_id']}.png").exists()
    assert not L.image_path(work / "images", rows[3]["image_id"], raw["nest"]).exists()
    assert [b["image_id"] for b in json.loads((work / "blank" / "shard1of2.json").read_text())] == [rows[3]["image_id"]]
    with pytest.raises(SystemExit, match="no image yet"):
        main("labels")
    main("labels", "--allow-partial")                                     # 1 blank of 4 rendered: only counted here
    assert len(json.loads((work / raw["labels_file"]).read_text())) == 3
    capsys.readouterr()
    with pytest.raises(SystemExit, match="1 of 4 renders are blank"):     # ... the pilot check stops on it (25% > 10%)
        main("check", "--limit", "2", "--n-shards", "2")
    # resume: the full run renders only what is left, never the blank row again
    FakeGen.calls = []
    main("render", "--shard", "0", "--n-shards", "2")
    main("render", "--shard", "1", "--n-shards", "2")
    assert len(FakeGen.calls) == len(rows) - 4 and "blank prompt" not in FakeGen.calls
    FakeGen.calls = []
    main("render", "--shard", "0", "--n-shards", "2")
    assert FakeGen.calls == []
    main("labels")
    labels = json.loads((work / raw["labels_file"]).read_text())
    assert [r["image_id"] for r in labels] == [r["image_id"] for r in rows if r["image_id"] != rows[3]["image_id"]]
    assert {r["part"] for r in labels[-2:]} == {"val"}
    out = capsys.readouterr().out
    assert "9 training and 2 validation pairs, 1 blank" in out
    main("check", "--n-shards", "2")                                       # 1 of 12 blank < 10%
    assert "pilot check passed" in capsys.readouterr().out
    timing = json.loads((work / "timing" / "render_shard0of2.json").read_text())
    assert [t["renders"] for t in timing] == [2, len(rows[0::2]) - 2]


def test_rows_stop_if_the_settings_changed(tmp_path, monkeypatch):
    raw, rows, work, main = _setup(tmp_path, monkeypatch)
    main("rows")
    changed = [dict(r) for r in rows]
    changed[0]["prompt"] = "another prompt"
    monkeypatch.setattr(R, "source_rows", lambda cfg: changed)
    with pytest.raises(SystemExit, match="settings changed"):
        main("rows")


def test_check_finds_a_wrong_size(tmp_path, monkeypatch, capsys):
    from PIL import Image
    raw, rows, work, main = _setup(tmp_path, monkeypatch, blank=())
    main("rows")
    main("render", "--limit", "3")
    Image.new("RGB", (8, 8), (1, 2, 3)).save(L.image_path(work / "images", rows[1]["image_id"], raw["nest"]))
    with pytest.raises(SystemExit, match="8x8 RGB, expected 16x16"):
        main("check", "--limit", "3")


# --------------------------------------------------------------------------
# configs/turbo_eval.yaml (the recreation test's code)

def test_turbo_eval_config_is_consistent():
    import glob
    cfg = rt.load_config("configs/turbo_eval.yaml")
    from promptrec.experiments.sibling_test import load_parts
    vlm, _ = load_parts(cfg["sib"])
    props = cfg["proposers"]
    assert props["zero_shot"]["kind"] == "stored"
    paths = {n: p["path"] for n, p in props.items() if p["kind"] == "adapter"}
    assert paths == {"small_t0": "predictor/small", "small_t05": "predictor/small",
                     "turbo_t0": "predictor/turbo_small", "turbo_t05": "predictor/turbo_small"}
    assert "small" in L.load_config()["runs"] and "turbo_small" in L.load_config("configs/train_turbo.yaml")["runs"]
    seeds = [p["seed_index"] for p in props.values() if p["kind"] in ("adapter", "model")]
    used = {vlm["seed_index"]}
    for path in glob.glob("configs/*.yaml"):
        if path.endswith("turbo_eval.yaml"):
            continue
        used |= {int(x) for x in __import__("re").findall(r"seed_index:\s*(\d+)", open(path).read())}
    assert len(seeds) == len(set(seeds)) and not set(seeds) & used          # no sampling seed is shared with another config
    for p in props.values():
        if p["kind"] in ("adapter", "model"):
            s = rt.sampling_of(vlm, p)
            assert 1 <= s["n_candidates"] <= s["n_sample"] and (s["temperature"] > 0 or s["n_sample"] == 1)
    decode = rt.load_config("configs/decode_test.yaml")
    for name, parts in (("both_small_t0", ["small_t0", "zero_shot_t0"]), ("both_small_t05", ["small_t05", "zero_shot_t05"]),
                        ("both_turbo_t0", ["turbo_t0", "zero_shot_t0"]), ("both_turbo_t05", ["turbo_t05", "zero_shot_t05"])):
        assert props[name] == {"kind": "concat", "parts": parts, "joiner": decode["proposers"]["both_t0"]["joiner"]}
    assert props["zero_shot_t0"]["sampling"] == decode["proposers"]["zero_shot_t0"]["sampling"]
    assert props["turbo_t05"]["sampling"] == props["small_t05"]["sampling"] == decode["proposers"]["trained_t05"]["sampling"]
    assert cfg["pools"] == {"turbo_turbo": {"target": "sdxl_turbo", "render": "sdxl_turbo", "n_candidates": 8, "n_seeds": 2},
                            "wild_turbo": {"target": "wild", "render": "sdxl_turbo", "n_candidates": 8, "n_seeds": 2}}
    assert all(a in props and b in props for a, b in cfg["report"]["pairs"])
    assert [p["name"] for p in cfg["predictions"]] == ["in_family_beats_cross_family_one_step", "in_family_beats_zero_shot_one_step",
                                                       "joined_in_family_beats_zero_shot_at_8",
                                                       "joined_in_family_beats_joined_cross_family_at_8", "no_transfer_to_other_family_images"]
    for p in cfg["predictions"]:
        for side in (p["a"], p["b"]):
            pc = cfg["pools"][side["pool"]]
            cap = min(rt.max_candidates(cfg, side["proposer"]) or pc["n_candidates"], pc["n_candidates"])
            assert side["proposer"] in props and p["n"] <= cap * pc["n_seeds"]
        assert sum(k in p for k in ("mean_above", "mean_below", "low_above", "high_below", "low_below")) == 1
