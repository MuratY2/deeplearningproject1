import os

import numpy as np
import pytest

from promptrec.train import lora as L


def _optim(**kw):
    return {"batch": 2, "accum": 4, "warmup_steps": 5, "lr": 1e-4, **kw}


def test_config_is_consistent():
    cfg = L.load_config()
    assert cfg["vlm"]["model"] == "Qwen/Qwen3-VL-4B-Instruct" and cfg["vlm"]["instruction"]
    assert {"main", "small", "pilot"} <= set(cfg["runs"])
    for run in cfg["runs"].values():
        assert L.n_updates(run, cfg["optim"]) >= 10
    assert cfg["runs"]["small"]["n_train"] < cfg["runs"]["main"]["n_train"] <= 50000
    assert L.n_updates(cfg["runs"]["pilot"], cfg["optim"]) < cfg["save_every"]      # the pilot saves at its end
    assert cfg["show"]["n_images"] <= cfg["data"]["n_val"]
    assert L.config_hash(cfg, "main") != L.config_hash(cfg, "small")


def test_a_smaller_run_is_part_of_a_larger_one():
    big, small = L.subset(1000, 400, 0), L.subset(1000, 100, 0)
    assert len(set(big.tolist())) == 400 and small.tolist() == big[:100].tolist()
    assert L.subset(1000, 100, 1).tolist() != small.tolist()
    with pytest.raises(ValueError):
        L.subset(10, 11, 0)


def test_every_row_is_used_once_per_epoch():
    rows, o = L.subset(500, 80, 0), _optim()
    per_epoch = 80 // 8
    for epoch in range(2):
        used = [i for u in range(epoch * per_epoch, (epoch + 1) * per_epoch) for b in L.update_rows(rows, u, o, 0) for i in b]
        assert sorted(used) == sorted(rows.tolist())
    first = L.update_rows(rows, 0, o, 0)
    assert len(first) == 4 and all(len(b) == 2 for b in first)
    assert first == L.update_rows(rows, 0, o, 0) != L.update_rows(rows, per_epoch, o, 0)   # same on resume, reshuffled per epoch
    with pytest.raises(ValueError):
        L.update_rows(rows[:5], 0, o, 0)


def test_learning_rate_schedule():
    o = _optim()
    lrs = [L.lr_at(u, 100, o) for u in range(100)]
    assert lrs[0] == pytest.approx(2e-5) and lrs[4] == pytest.approx(1e-4) == max(lrs)
    assert all(a >= b for a, b in zip(lrs[4:], lrs[5:])) and 0 < lrs[-1] < 1e-6
    assert L.lr_at(2, 3, o) == pytest.approx(1e-4)       # fewer updates than warm-up steps


def test_labels_cover_only_the_answer():
    ids, mask, labels = L.pad_examples([([1, 2, 3], [7, 8]), ([1, 2], [9])], pad_id=0)
    assert ids.tolist() == [[1, 2, 3, 7, 8], [1, 2, 9, 0, 0]]
    assert mask.tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]
    assert labels.tolist() == [[L.IGNORE] * 3 + [7, 8], [L.IGNORE] * 2 + [9] + [L.IGNORE] * 2]


@pytest.mark.skipif(not os.environ.get("PROMPTREC_NET_TESTS"), reason="downloads a tiny model; set PROMPTREC_NET_TESTS=1")
def test_training_loss_equals_the_proposer_log_probability():
    """The loss of a padded batch of two images of different sizes equals the log-probabilities that the
    (separately tested) Proposer gives for each image alone: labels, shift and padding are right."""
    import torch
    from PIL import Image
    from promptrec.vlm.propose import Proposer
    vlm = dict(L.load_config()["vlm"], model="tiny-random/qwen3-vl", revision="main", dtype="float32")
    prop = Proposer(vlm, device="cpu")
    rng = np.random.default_rng(0)
    rows = [{"image": Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)), "prompt": p}
            for (h, w), p in (((64, 96), "a castle on a hill, oil painting"), ((128, 64), "portrait of a cat"))]
    batcher = L.Batcher(prop.processor, vlm, max_answer_tokens=128)
    with torch.no_grad():
        nll, n = L.answer_nll(prop.model, batcher(rows, "cpu"), amp=False)
    ref = [prop.logprobs(r["image"], [r["prompt"]])[0] for r in rows]
    assert n == sum(x["n_tokens"] for x in ref)
    assert float(nll) == pytest.approx(-sum(x["logprob_sum"] for x in ref), rel=1e-4)


@pytest.mark.skipif(not os.environ.get("PROMPTREC_NET_TESTS"), reason="downloads a tiny model; set PROMPTREC_NET_TESTS=1")
def test_row_by_row_gives_the_gradient_of_the_batch():
    """The out-of-memory fallback (one row at a time, each divided by the batch's token count) must give the
    same gradient as the whole batch."""
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    cfg = L.load_config()
    vlm = dict(cfg["vlm"], model="tiny-random/qwen3-vl", revision="main", dtype="float32")
    processor, base = L.load_base(vlm, "cpu")
    lc = cfg["lora"]
    model = get_peft_model(base, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=0.0, target_modules=lc["target_modules"]))
    for n, p in model.named_parameters():       # lora_B starts at zero: give it values so that lora_A gets gradients too
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.05)
    rng = np.random.default_rng(0)
    rows = [{"image": Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)), "prompt": t}
            for (h, w), t in (((64, 96), "a castle on a hill, oil painting"), ((128, 64), "portrait of a cat"))]
    batcher = L.Batcher(processor, vlm, max_answer_tokens=128)
    n = sum(batcher.n_answer_tokens(r) for r in rows)
    params = [p for p in model.parameters() if p.requires_grad]

    def grads(parts):
        model.zero_grad()
        total = 0
        for part in parts:
            nll, k = L.answer_nll(model, batcher(part, "cpu"), amp=False)
            (nll / n).backward()
            total += k
        assert total == n
        return torch.cat([p.grad.flatten() for p in params]).clone()

    whole, single = grads([rows]), grads([[r] for r in rows])
    assert whole.abs().max() > 0
    assert torch.allclose(whole, single, rtol=1e-3, atol=1e-7)


# --------------------------------------------------------------------------
# training on the labels of a data step (configs/train_search.yaml)

SEARCH = "configs/train_search.yaml"


def _label_root(tmp_path, n=70):
    import json
    from PIL import Image
    import yaml
    cfg = L.load_config(SEARCH)
    prefix = yaml.safe_load(open(cfg["data"]["labels"]["config"]))["hub_prefix"]
    work = tmp_path / prefix
    (work / "images").mkdir(parents=True)
    rows = [{"image_id": f"im{i:03d}", "target": f"searched prompt {i}", "text_pick": f"caption {i}", "returned": f"r{i}"} for i in range(n)]
    for r in rows:
        Image.new("RGB", (8, 8)).save(work / "images" / f"{r['image_id']}.png")
    path = work / cfg["data"]["labels"]["file"]
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(rows))
    return cfg, rows, path


def test_search_config_is_consistent():
    import yaml
    cfg, base = L.load_config(SEARCH), L.load_config()
    assert cfg["vlm"] == base["vlm"] and cfg["lora"] == base["lora"]            # only the targets differ from the first predictor
    data = yaml.safe_load(open(cfg["data"]["labels"]["config"]))
    (trace,) = data["finals"]["traces"]
    assert cfg["data"]["labels"]["file"] == f"labels/{trace['path'].replace('/', '__')}.json"
    assert {"search", "control", "search_pilot"} <= set(cfg["runs"]) and not set(cfg["runs"]) & set(base["runs"])
    assert L.label_field(cfg, "search") == "target" and L.label_field(cfg, "control") == "text_pick"
    assert cfg["runs"]["search"]["epochs"] == cfg["runs"]["control"]["epochs"]
    assert cfg["data"]["n_val"] % cfg["val_batch"] == 0


def test_label_split_and_fingerprint():
    train, val = L.label_split(100, 20, "all", 0)
    assert len(train) == 80 and len(val) == 20 and not set(train.tolist()) & set(val.tolist())
    part, val2 = L.label_split(100, 20, 32, 0)
    assert part.tolist() == train[:32].tolist() and val2.tolist() == val.tolist()
    assert L.label_split(100, 20, "all", 1)[1].tolist() != val.tolist()
    with pytest.raises(ValueError):
        L.label_split(100, 20, 81, 0)
    with pytest.raises(ValueError):
        L.label_split(20, 20, "all", 0)
    rows = [{"image_id": "a", "target": "x", "text_pick": "c"}, {"image_id": "b", "target": "y", "text_pick": "d"}]
    f = L.labels_fingerprint(rows, "target")
    assert f == L.labels_fingerprint([dict(r) for r in rows], "target") != L.labels_fingerprint(rows, "text_pick")
    assert f != L.labels_fingerprint([rows[0], {**rows[1], "target": "z"}], "target")


def test_label_pairs_runs_and_hash(tmp_path):
    import json
    cfg, rows, path = _label_root(tmp_path)
    ds, train, vds, vidx = L.load_pairs(cfg, "search", tmp_path)
    assert len(ds) == 70 and len(train) == 70 - cfg["data"]["n_val"] and len(vidx) == cfg["data"]["n_val"]
    assert not set(train.tolist()) & set(vidx)
    row = ds[int(train[0])]
    assert row["prompt"] == rows[int(train[0])]["target"] and row["image"].size == (8, 8)
    cds, ctrain, _, cvidx = L.load_pairs(cfg, "control", tmp_path)
    assert ctrain.tolist() == train.tolist() and cvidx == vidx                    # the same images, another target
    assert cds[int(train[0])]["prompt"] == rows[int(train[0])]["text_pick"]
    assert L.resolved_run(cfg, "search", tmp_path)["n_train"] == 22 and L.n_updates(L.resolved_run(cfg, "search", tmp_path), cfg["optim"]) == 3
    with pytest.raises(ValueError, match="exceeds"):
        L.resolved_run(cfg, "search_pilot", tmp_path)                             # the pilot wants more rows than these 22
    h = L.config_hash(cfg, "search")
    assert h != L.config_hash(cfg, "control")
    rows[5]["target"] = "another prompt"
    path.write_text(json.dumps(rows))
    L.load_pairs(cfg, "search", tmp_path)
    assert L.config_hash(cfg, "search") != h                                      # other labels: an old checkpoint is not resumed
    rows[3]["target"] = " "
    path.write_text(json.dumps(rows))
    with pytest.raises(SystemExit, match="no `target`"):
        L.load_pairs(cfg, "search", tmp_path)
    with pytest.raises(SystemExit, match="is missing"):
        L.load_pairs(cfg, "search", tmp_path / "elsewhere")


# --------------------------------------------------------------------------
# training on own renders with the split given by the label rows (configs/train_turbo.yaml)

TURBO = "configs/train_turbo.yaml"


def test_existing_runs_keep_their_config_hash():
    """Values computed with the code before `part_field` and `nest` were added (2026-12-18): a checkpoint of an
    earlier run must still be resumed (and not refused as one of other settings)."""
    expected = {"configs/train.yaml": {"main": "2f3862fa73c9e366", "small": "6470dab4c9245bd0", "pilot": "e5bde617d21c986f"},
                SEARCH: {"search": "bcc7dbbc70bd39c1", "control": "3639e7900a2d6cea", "search_pilot": "12be14befa4fad7b"}}
    for path, runs in expected.items():
        cfg = L.load_config(path)
        assert {r: L.config_hash(cfg, r) for r in runs} == runs
    cfg = L.load_config(SEARCH)
    cfg["labels_fingerprint"] = {"search": "0123456789abcdef"}
    assert L.config_hash(cfg, "search") == "f5459f98561149ed"
    rows = [{"image_id": "a", "target": "x", "text_pick": "c"}, {"image_id": "b", "target": "y", "text_pick": "d"}]
    assert L.labels_fingerprint(rows, "target") == "3c0b5eee5bd3bce6"
    assert L.val_indices(1000, 200, 0)[:5] == [2, 4, 7, 13, 14] and L.val_indices(10, 200, 0) == list(range(10))


def test_turbo_config_is_the_recipe_of_run_small():
    import yaml
    cfg, base = L.load_config(TURBO), L.load_config()
    assert cfg["vlm"] == base["vlm"] and cfg["lora"] == base["lora"] and cfg["optim"] == base["optim"]
    for k in ("log_every", "eval_every", "save_every", "val_batch", "hub_prefix"):
        assert cfg[k] == base[k], k
    assert cfg["data"]["max_answer_tokens"] == base["data"]["max_answer_tokens"]
    assert cfg["data"]["order_seed"] == base["data"]["order_seed"] and "n_val" not in cfg["data"]
    assert cfg["runs"]["turbo_small"]["epochs"] == base["runs"]["small"]["epochs"]
    assert cfg["runs"]["turbo_pilot"] == base["runs"]["pilot"]
    assert not set(cfg["runs"]) & (set(base["runs"]) | set(L.load_config(SEARCH)["runs"]))      # its own checkpoint folders
    lc = cfg["data"]["labels"]
    data = yaml.safe_load(open(lc["config"]))
    assert lc["file"] == data["labels_file"] and lc["nest"] == data["nest"] and lc["field"] == "prompt"
    assert data["source"] == {"train_config": "configs/train.yaml", "run": "small"}


def test_part_field_config_must_not_name_n_val(tmp_path):
    import yaml
    raw = yaml.safe_load(open(TURBO))
    raw["data"]["n_val"] = 48
    path = tmp_path / "t.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="n_val"):
        L.load_config(path)


def test_image_path_nests_by_the_first_characters(tmp_path):
    assert L.image_path(tmp_path, "abcdef") == tmp_path / "abcdef.png"
    assert L.image_path(tmp_path, "abcdef", 2) == tmp_path / "ab" / "abcdef.png"
    with pytest.raises(ValueError):
        L.image_path(tmp_path, "ab", 2)


def test_part_split():
    rows = [{"image_id": f"i{k}", "part": p} for k, p in enumerate(["train", "train", "val", "train", "val", "train"])]
    train, val = L.part_split(rows, "part", "all")
    assert train.tolist() == [0, 1, 3, 5] and val == [2, 4]
    assert L.part_split(rows, "part", 3)[0].tolist() == [0, 1, 3] and L.part_split(rows, "part", 3)[1] == [2, 4]
    with pytest.raises(ValueError, match="exceeds"):
        L.part_split(rows, "part", 5)
    with pytest.raises(ValueError, match="no `part`"):
        L.part_split(rows[:2] + [{"image_id": "x"}], "part", "all")
    with pytest.raises(ValueError, match="no `part`"):
        L.part_split(rows + [{"image_id": "x", "part": "test"}], "part", "all")
    with pytest.raises(ValueError, match="val"):
        L.part_split(rows[:2], "part", "all")


def _turbo_root(tmp_path, parts):
    import json
    from PIL import Image
    import yaml
    cfg = L.load_config(TURBO)
    lc = cfg["data"]["labels"]
    work = tmp_path / yaml.safe_load(open(lc["config"]))["hub_prefix"]
    rows = [{"image_id": f"{k:02d}x{k}", "prompt": f"prompt {k}", "part": p} for k, p in enumerate(parts)]
    for r in rows:
        p = L.image_path(work / "images", r["image_id"], lc["nest"])
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (int(r["image_id"][:2]), 0, 0)).save(p)
    path = work / lc["file"]
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(rows))
    return cfg, rows, path


def test_turbo_pairs_split_by_part_and_hash(tmp_path):
    import json
    parts = ["train"] * 40 + ["val"] * 4
    cfg, rows, path = _turbo_root(tmp_path, parts)
    ds, train, vds, vidx = L.load_pairs(cfg, "turbo_small", tmp_path)
    assert train.tolist() == list(range(40)) and vidx == [40, 41, 42, 43] and ds is vds
    row = ds[7]
    assert row["prompt"] == "prompt 7" and row["image_name"] == rows[7]["image_id"] and row["image"].getpixel((0, 0)) == (7, 0, 0)
    assert L.resolved_run(cfg, "turbo_small", tmp_path)["n_train"] == 40
    with pytest.raises(ValueError, match="exceeds"):
        L.resolved_run(cfg, "turbo_pilot", tmp_path)                    # 160 wanted, 40 there
    h = L.config_hash(cfg, "turbo_small")
    rows[3]["part"] = "val"
    path.write_text(json.dumps(rows))
    _, train2, _, vidx2 = L.load_pairs(cfg, "turbo_small", tmp_path)
    assert 3 not in train2.tolist() and 3 in vidx2
    assert L.config_hash(cfg, "turbo_small") != h                       # another split: an old checkpoint is not resumed


def test_turbo_order_of_updates_is_that_of_run_small():
    """lora.update_rows permutes the run's row numbers with one seeded generator. `small` holds dataset rows
    subset(...); turbo_small holds label positions 0..n-1 whose rows are subset(...) in that order. The same
    permutation of either gives the same dataset rows per update."""
    o = {"batch": 1, "accum": 16}
    small_rows = L.subset(50000, 5000, 0)                 # first predictor: dataset rows of run small
    turbo_rows = np.arange(5000)                           # label positions; label k = dataset row small_rows[k]
    for u in (0, 1, 150, 311):
        a = L.update_rows(small_rows, u, o, 0)
        b = L.update_rows(turbo_rows, u, o, 0)
        assert [[int(small_rows[i]) for i in batch] for batch in b] == a


def test_longest_rows_come_first():
    rows = [{"instruction": "x" * a, "prompt": "y" * b} for a, b in ((1, 1), (9, 1), (2, 5), (1, 9), (50, 50))]
    assert L.longest_rows(rows, np.array([0, 1, 2, 3]), "prompt", 3).tolist() == [1, 3, 2]


@pytest.mark.skipif(not os.environ.get("PROMPTREC_NET_TESTS"), reason="downloads a tiny model; set PROMPTREC_NET_TESTS=1")
def test_checkpointing_keeps_the_gradient_and_the_seed_fixes_the_start():
    torch = pytest.importorskip("torch")
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    cfg = L.load_config("configs/train_corrector_critic.yaml")
    vlm = dict(cfg["vlm"], model="tiny-random/qwen3-vl", revision="main", dtype="float32")
    row = {"image": [Image.new("RGB", (64, 64), c) for c in ("red", "blue")], "instruction": "fix it", "prompt": "a red cat"}

    def grads(checkpointing):
        processor, base = L.load_base(vlm, "cpu")
        if checkpointing:
            L.enable_checkpointing(base)
        torch.manual_seed(0)
        lc = cfg["lora"]
        model = get_peft_model(base, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], target_modules=lc["target_modules"]))
        model.train()
        torch.manual_seed(1)
        nll, _ = L.answer_nll(model, L.Batcher(processor, vlm, 20)([row], "cpu"), False)
        nll.backward()
        return [p.grad.clone() for p in model.parameters() if p.requires_grad]
    a, b = grads(False), grads(True)
    assert len(a) == len(b) > 0 and any(g.abs().sum() > 0 for g in a)
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(a, b))
