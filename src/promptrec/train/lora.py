"""Predictor training: one LoRA adapter on Qwen3-VL (settings: configs/train.yaml).

Image + the zero-shot instruction in, the target prompt out; loss on the answer tokens only. The targets are the
users' prompts of a dataset split (configs/train.yaml) or the labels of a data step (`data.labels`, e.g.
configs/train_search.yaml: prompts our search found to recreate the image; configs/train_turbo.yaml: our own
SDXL-Turbo renders of training prompts, with the train / validation split given by a field of the label rows).

Commands (work files under <root>/train/<run>/, uploaded to the checkpoints repo as <hub_prefix>/<run>/):
  train   trains run <run>; resumable (continues from the last checkpoint, local or on the Hub);
          --max-updates N stops after update N (used by the pilot to test resuming); --fresh starts over
  show    one sampled prompt per validation image from the trained adapter and from the zero-shot
          model, with the MiniLM similarity to the true prompt (show.csv, show.json)
  check   pilot check: reads the pilot run, estimates the time of every run, stops on a problem

Pure helpers (order of the training pairs, learning rate, padding) are tested on CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import yaml

from promptrec.hub import load_hub_config, repo_id
from promptrec.seeds import derive_seed, load_seed_config

log = logging.getLogger("promptrec.train")
CONFIG = "configs/train.yaml"
IGNORE = -100


# --------------------------------------------------------------------------
# pure helpers (tested on CPU)

def load_config(path: str | Path = CONFIG) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    with open(cfg["base"]["config"]) as f:
        cfg["vlm"] = yaml.safe_load(f)["vlm"]
    lc = cfg["data"].get("labels")
    if lc and lc.get("part_field") and "n_val" in cfg["data"]:
        raise ValueError(f"{path}: data.labels.part_field `{lc['part_field']}` gives the validation rows; "
                         f"data.n_val is not used and must be removed")
    return cfg


def subset(n_total: int, n_train: int, seed: int) -> np.ndarray:
    """The first n_train rows of one fixed shuffle of all rows: a smaller run is a part of a larger one."""
    if n_train > n_total:
        raise ValueError(f"n_train {n_train} exceeds the {n_total} rows of the split")
    return np.random.default_rng(seed).permutation(n_total)[:n_train]


def n_updates(run: dict, optim: dict) -> int:
    return run["n_train"] // (optim["batch"] * optim["accum"]) * run["epochs"]


def label_split(n_labels: int, n_val: int, n_train, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(training rows, validation rows) of a label file: one fixed shuffle, the first n_val rows are held out, the
    next n_train ("all" = every other row) are trained on. More labels later change the shuffle (and the hash)."""
    if n_val >= n_labels:
        raise ValueError(f"n_val {n_val} leaves no training row among {n_labels} labels")
    order = np.random.default_rng(seed).permutation(n_labels)
    pool = order[n_val:]
    if n_train != "all" and n_train > len(pool):
        raise ValueError(f"n_train {n_train} exceeds the {len(pool)} labels left after {n_val} validation rows")
    return (pool if n_train == "all" else pool[:n_train]), order[:n_val]


def part_split(rows: list[dict], part_field: str, n_train) -> tuple[np.ndarray, list[int]]:
    """(training rows, validation rows) of a label file whose rows name their part: the rows with value `train` in
    file order (the first n_train of them, "all" = every one) and the rows with value `val`."""
    parts = [r.get(part_field) for r in rows]
    bad = [(r.get("image_id"), p) for r, p in zip(rows, parts) if p not in ("train", "val")]
    if bad:
        raise ValueError(f"{len(bad)} label rows have no `{part_field}` of train or val (first: {bad[0]})")
    train = [i for i, p in enumerate(parts) if p == "train"]
    val = [i for i, p in enumerate(parts) if p == "val"]
    if not val:
        raise ValueError(f"no label row has `{part_field}` val: the validation loss needs some")
    if n_train != "all" and n_train > len(train):
        raise ValueError(f"n_train {n_train} exceeds the {len(train)} label rows with `{part_field}` train")
    return np.asarray(train if n_train == "all" else train[:n_train], dtype=np.int64), val


def labels_fingerprint(rows: list[dict], field: str, part_field: str | None = None) -> str:
    """Changes when a label's image or text changes (and its part, if the rows name it)."""
    key = [[r["image_id"], r[field]] + ([r.get(part_field)] if part_field else [])
           + ([r["images"], r["instruction"]] if "images" in r else [])        # rows of the corrector
           + ([r["pictures"], r["instruction"]] if "pictures" in r else []) for r in rows]        # rows of the edit reader
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]


def update_rows(rows: np.ndarray, update: int, optim: dict, seed: int) -> list[list[int]]:
    """The `accum` batches of `batch` rows of one update. Every epoch reshuffles the run's rows; rows
    that do not fill a whole update at the end of an epoch are left out."""
    per = optim["batch"] * optim["accum"]
    per_epoch = len(rows) // per
    if per_epoch < 1:
        raise ValueError("the run has fewer rows than one update needs")
    epoch, k = divmod(update, per_epoch)
    order = np.random.default_rng([seed, epoch + 1]).permutation(rows)[k * per:(k + 1) * per]
    return [order[i:i + optim["batch"]].tolist() for i in range(0, per, optim["batch"])]


def lr_at(update: int, total: int, optim: dict) -> float:
    """Linear warm-up over warmup_steps updates, then cosine to 0 at the last update."""
    w = min(optim["warmup_steps"], total)
    if update < w:
        return optim["lr"] * (update + 1) / w
    if total == w:
        return optim["lr"]
    return optim["lr"] * 0.5 * (1 + math.cos(math.pi * (update - w) / (total - w)))


def pad_examples(examples: list[tuple[list[int], list[int]]], pad_id: int):
    """examples: (prompt ids, answer ids) per row -> input ids, attention mask and labels, right-padded.
    Labels are the answer tokens; prompt and padding positions are IGNORE."""
    length = max(len(p) + len(a) for p, a in examples)
    ids = np.full((len(examples), length), pad_id, dtype=np.int64)
    mask = np.zeros((len(examples), length), dtype=np.int64)
    labels = np.full((len(examples), length), IGNORE, dtype=np.int64)
    for i, (p, a) in enumerate(examples):
        n = len(p) + len(a)
        ids[i, :n] = p + a
        mask[i, :n] = 1
        labels[i, len(p):n] = a
    return ids, mask, labels


def config_hash(cfg: dict, run: str) -> str:
    """Changes when anything that defines the trained adapter changes (a checkpoint of another setting
    must not be resumed)."""
    v, d = cfg["vlm"], cfg["data"]
    data = {k: d[k] for k in ("split", "order_seed", "max_answer_tokens") if k in d}
    if "labels" in d:           # label data: the file's content (set by load_labels) is part of what defines the adapter
        data.update(labels=d["labels"], fingerprint=cfg.get("labels_fingerprint", {}).get(run))
        if not d["labels"].get("part_field"):       # the split by a shuffle (label_split) depends on n_val
            data["n_val"] = d["n_val"]
    key = {"model": [v["model"], v["revision"], v["image_max_pixels"], v["instruction"]], "data": data,
           "lora": cfg["lora"], "optim": cfg["optim"], "run": cfg["runs"][run]}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------
# model and data

def _dtype(vlm: dict, device: str) -> str:
    return vlm["dtype"] if str(device).startswith("cuda") else "float32"   # fp16 only on a GPU


def load_base(vlm: dict, device: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from promptrec.vlm.propose import set_max_pixels
    processor = AutoProcessor.from_pretrained(vlm["model"], revision=vlm["revision"])
    set_max_pixels(processor, vlm["image_max_pixels"])
    model = AutoModelForImageTextToText.from_pretrained(
        vlm["model"], revision=vlm["revision"], dtype=getattr(torch, _dtype(vlm, device))).to(device)
    return processor, model


def image_path(image_dir: str | Path, image_id: str, nest: int = 0, ext: str = "png") -> Path:
    """Where a data step stores the image of `image_id`: <image_dir>/<id>.png, or with nest n > 0
    <image_dir>/<first n characters of the id>/<id>.png (keeps a folder under the Hub's 10,000 files)."""
    if nest < 0 or (nest and len(image_id) <= nest):
        raise ValueError(f"cannot nest image id {image_id!r} by {nest} characters")
    sub = Path(image_dir) / image_id[:nest] if nest else Path(image_dir)
    return sub / f"{image_id}.{ext}"


class LabelSet:
    """The pairs of a data step read like dataset rows: row i = the image file and the label text. A row with `images`
    (folder names beside each other, promptrec.train.corrector_pairs) or `pictures` (files below the label step's folder,
    promptrec.data.same_seed) shows several pictures and has its own instruction."""

    def __init__(self, rows: list[dict], image_dir: Path, field: str, nest: int = 0, ext: str = "png"):
        self.rows, self.image_dir, self.field, self.nest, self.ext = rows, Path(image_dir), field, nest, ext

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        from PIL import Image
        r = self.rows[int(i)]
        if "images" in r:
            return {"image": [Image.open(image_path(self.image_dir.parent / d, r["image_id"], self.nest, self.ext)).convert("RGB") for d in r["images"]],
                    "instruction": r["instruction"], "prompt": r[self.field], "image_name": r["image_id"]}
        if "pictures" in r:
            return {"image": [Image.open(self.image_dir.parent / f).convert("RGB") for f in r["pictures"]],
                    "instruction": r["instruction"], "prompt": r[self.field], "image_name": r["image_id"]}
        return {"image": Image.open(image_path(self.image_dir, r["image_id"], self.nest)).convert("RGB"),
                "prompt": r[self.field], "image_name": r["image_id"]}


def label_field(cfg: dict, run: str) -> str:
    return cfg["runs"][run].get("field", cfg["data"]["labels"]["field"])


def load_labels(cfg: dict, run: str, root: str | Path) -> LabelSet:
    """The label file of the data step (`labels` command of its config) under <root>, as pairs for run `run`.
    Also records the file's fingerprint for the run's config hash."""
    lc = cfg["data"]["labels"]
    with open(lc["config"]) as f:
        prefix = yaml.safe_load(f)["hub_prefix"]
    path = Path(root) / prefix / lc["file"]
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `pull` and `labels` of {lc['config']} first")
    rows, field = json.loads(path.read_text()), label_field(cfg, run)
    bad = [r["image_id"] for r in rows if not str(r.get(field, "")).strip()]
    if bad:
        raise SystemExit(f"{len(bad)} labels have no `{field}` (first: {bad[0]})")
    cfg.setdefault("labels_fingerprint", {})[run] = labels_fingerprint(rows, field, lc.get("part_field"))
    return LabelSet(rows, Path(root) / prefix / "images", field, lc.get("nest", 0), lc.get("ext", "png"))


def longest_rows(rows: list[dict], train: np.ndarray, field: str, n: int) -> np.ndarray:
    """The n training rows with the most text (instruction and answer), longest first: a pilot on them meets the peak memory."""
    return np.asarray(sorted(train.tolist(), key=lambda i: (-len(rows[i].get("instruction", "")) - len(rows[i][field]), i))[:n], dtype=np.int64)


def enable_checkpointing(model) -> None:
    """Recompute the layers in the backward pass instead of keeping them: less memory, more time, the same gradient."""
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False


def split_labels(cfg: dict, run: str, ls: LabelSet) -> tuple[np.ndarray, list[int]]:
    """(training rows, sorted validation rows) of a label file: by the rows' part field if the config names one,
    else by one fixed shuffle (label_split)."""
    d = cfg["data"]
    if d["labels"].get("part_field"):
        r = cfg["runs"][run]
        train, val = part_split(ls.rows, d["labels"]["part_field"], "all" if r.get("longest") else r["n_train"])
        return (longest_rows(ls.rows, train, ls.field, r["n_train"]) if r.get("longest") else train), val
    train, val = label_split(len(ls), d["n_val"], cfg["runs"][run]["n_train"], d["order_seed"])
    return train, sorted(val.tolist())


def resolved_run(cfg: dict, run: str, root: str | Path) -> dict:
    """The run's settings with n_train as a number ("all" needs the label file)."""
    r = dict(cfg["runs"][run])
    if "labels" in cfg["data"]:
        train, _ = split_labels(cfg, run, load_labels(cfg, run, root))
        r["n_train"] = len(train)
    return r


def load_pairs(cfg: dict, run: str, root: str | Path):
    """(training rows' source, their indices, validation source, validation indices)."""
    d = cfg["data"]
    if "labels" in d:
        ls = load_labels(cfg, run, root)
        train, val = split_labels(cfg, run, ls)
        return ls, train, ls, val
    from datasets import load_dataset
    ds = load_dataset(repo_id(load_hub_config(), "dataset"), split=d["split"])
    vds, vidx = _val_rows(cfg)
    return ds, subset(len(ds), cfg["runs"][run]["n_train"], d["order_seed"]), vds, vidx


class Batcher:
    """Turns dataset rows into model inputs with labels."""

    def __init__(self, processor, vlm: dict, max_answer_tokens: int):
        self.processor, self.instruction, self.max_answer = processor, vlm["instruction"], max_answer_tokens
        tok = processor.tokenizer
        self.im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")

    def answer_ids(self, row: dict) -> list[int]:
        return self.processor.tokenizer(row["prompt"], add_special_tokens=False)["input_ids"][:self.max_answer] + [self.im_end]

    def n_answer_tokens(self, row: dict) -> int:
        return len(self.answer_ids(row))

    def __call__(self, rows: list[dict], device: str) -> dict:
        import torch
        examples, extra = [], {}
        for r in rows:
            images = r["image"] if isinstance(r["image"], list) else [r["image"]]
            messages = [{"role": "user", "content": [*({"type": "image", "image": im.convert("RGB")} for im in images),
                                                     {"type": "text", "text": r.get("instruction", self.instruction)}]}]
            inp = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                     return_dict=True, return_tensors="pt")
            examples.append((inp["input_ids"][0].tolist(), self.answer_ids(r)))
            for k, v in inp.items():
                if k not in ("input_ids", "attention_mask"):
                    extra.setdefault(k, []).append(v)
        ids, mask, labels = pad_examples(examples, self.pad_id)
        batch = {"input_ids": torch.from_numpy(ids), "attention_mask": torch.from_numpy(mask)}
        for k, vs in extra.items():
            if k in ("pixel_values", "image_grid_thw"):   # one block of patches / one grid row per image
                batch[k] = torch.cat(vs)
            elif k == "mm_token_type_ids":                # zeros for the answer and padding positions
                t = torch.zeros(ids.shape, dtype=vs[0].dtype)
                for i, v in enumerate(vs):
                    t[i, :v.shape[1]] = v[0]
                batch[k] = t
            else:
                raise KeyError(f"unexpected processor output {k!r}; extend Batcher")
        batch = {k: v.to(device) for k, v in batch.items()}
        batch["labels"] = torch.from_numpy(labels).to(device)
        return batch


def answer_nll(model, batch: dict, amp: bool):
    """(sum of the answer tokens' negative log-likelihood as a float32 tensor, number of answer tokens).

    The vocabulary logits are computed only at the answer positions: for the whole sequence they take about
    0.3 GiB per row pair in fp16, and as much again for their gradient, which a T4 does not have to spare."""
    import torch
    labels = batch["labels"]
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    core = model.get_base_model() if hasattr(model, "get_base_model") else model   # the adapter sits inside its layers
    keep = labels[:, 1:] != IGNORE                 # the state at position p predicts token p + 1
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        hidden = core.model(**inputs).last_hidden_state
        picked = core.lm_head(hidden[:, :-1][keep])
    nll = torch.nn.functional.cross_entropy(picked.float(), labels[:, 1:][keep], reduction="sum")
    return nll, int(keep.sum())


# --------------------------------------------------------------------------
# files and the Hub

def _run_dir(args) -> Path:
    return Path(args.root) / "train" / args.run


def _hub_path(cfg: dict, run: str) -> str:
    return f"{cfg['hub_prefix']}/{run}"


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _upload(cfg: dict, run: str, folder: Path, message: str) -> None:
    from huggingface_hub import HfApi
    from promptrec.hub import upload_folder_retrying
    hub = load_hub_config()
    repo = repo_id(hub, "checkpoints")
    HfApi().create_repo(repo, repo_type="model", private=hub.get("private", True), exist_ok=True)
    upload_folder_retrying(hub, folder_path=str(folder), path_in_repo=_hub_path(cfg, run), repo_id=repo, repo_type="model",
                           ignore_patterns=["*.tmp", "new/*"], commit_message=f"{_hub_path(cfg, run)}: {message}")


def _restore(cfg: dict, run: str, folder: Path) -> None:
    """Fetches the run's last upload if there is no local checkpoint."""
    if (folder / "state.json").exists():
        return
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError
    try:
        snapshot_download(repo_id(load_hub_config(), "checkpoints"), repo_type="model",
                          allow_patterns=[f"{_hub_path(cfg, run)}/*", f"{_hub_path(cfg, run)}/adapter/*"],
                          local_dir=folder.parent / "_hub")
    except RepositoryNotFoundError:
        return
    src = folder.parent / "_hub" / _hub_path(cfg, run)
    if (src / "state.json").exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, folder, dirs_exist_ok=True)
        log.info("restored the last upload of run %s from the Hub", run)


def _save(folder: Path, model, opt, scaler, state: dict, records: list[dict]) -> None:
    """Writes the checkpoint into a new folder first, then swaps it in, so a stop never leaves half a checkpoint."""
    import torch
    new = folder / "new"
    shutil.rmtree(new, ignore_errors=True)
    model.save_pretrained(str(new / "adapter"))
    torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict()}, new / "opt.pt")
    (new / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (new / "state.json").write_text(json.dumps(state, indent=1))
    for name in ("state.json", "adapter", "opt.pt", "log.jsonl"):    # state.json first: without it nothing resumes
        old = folder / name
        if old.is_dir():
            shutil.rmtree(old)
        elif old.exists():
            old.unlink()
    for name in ("adapter", "opt.pt", "log.jsonl", "state.json"):    # ... and last: it marks a complete checkpoint
        os.replace(new / name, folder / name)
    new.rmdir()


# --------------------------------------------------------------------------
# commands

def val_indices(n_rows: int, n_val: int, seed: int) -> list[int]:
    """The validation-loss rows of a dataset split (first predictor): n_val rows drawn with `seed`, sorted."""
    return sorted(np.random.default_rng(seed).choice(n_rows, size=min(n_val, n_rows), replace=False).tolist())


def _val_rows(cfg: dict):
    from datasets import load_dataset
    d = cfg["data"]
    ds = load_dataset(repo_id(load_hub_config(), "dataset"), split=d["val_split"])
    return ds, val_indices(len(ds), d["n_val"], d["val_seed"])


def _val_loss(model, batcher, ds, idx: list[int], cfg: dict, device: str, amp: bool) -> float:
    import torch
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(idx), cfg["val_batch"]):
            nll, n = answer_nll(model, batcher([ds[j] for j in idx[i:i + cfg["val_batch"]]], device), amp)
            total, count = total + float(nll), count + n
    model.train()
    if not math.isfinite(total):
        raise FloatingPointError("non-finite validation loss")
    return total / count


def cmd_train(cfg: dict, args) -> None:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    folder, o, device = _run_dir(args), cfg["optim"], args.device
    total = n_updates(resolved_run(cfg, args.run, args.root), o)      # also reads a label file's fingerprint for the hash
    if total < 1:
        raise SystemExit(f"run {args.run} has fewer rows than one update needs")
    h = config_hash(cfg, args.run)
    if args.fresh:              # start this run over: ignore and later overwrite its earlier checkpoint
        shutil.rmtree(folder, ignore_errors=True)
    elif not args.no_upload:    # --no-upload keeps everything local: nothing is fetched from the Hub either
        _restore(cfg, args.run, folder)
    state = json.loads((folder / "state.json").read_text()) if (folder / "state.json").exists() else None
    if state and state["config_hash"] != h:
        raise SystemExit(f"{folder} holds a checkpoint of other settings: move it away or use another run name")
    if state and state["update"] >= total:
        log.info("run %s is finished (%d updates)", args.run, total)
        if not args.no_upload:      # the last upload may have failed after the last update; files the Hub has already are not sent again
            _upload(cfg, args.run, folder, f"update {state['update']}, finished")
        return
    amp = str(device).startswith("cuda") and cfg["vlm"]["dtype"] == "float16"
    processor, base = load_base(cfg["vlm"], device)
    if o.get("gradient_checkpointing"):
        enable_checkpointing(base)
    if state:
        model = PeftModel.from_pretrained(base, str(folder / "adapter"), is_trainable=True)
    else:
        lc = cfg["lora"]
        torch.manual_seed(o["seed"])        # the adapter's random start (runs before 2026-12-23 did not seed it)
        model = get_peft_model(base, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                                target_modules=lc["target_modules"], bias="none"))
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any(p.dtype != torch.float32 for p in params):
        raise SystemExit("the adapter weights must be float32")
    log.info("trainable parameters: %d in %d tensors", sum(p.numel() for p in params), len(params))
    opt = torch.optim.AdamW(params, lr=o["lr"], betas=tuple(o["betas"]), weight_decay=o["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=o["init_scale"], enabled=amp)
    records, start = [], 0
    if state:
        saved = torch.load(folder / "opt.pt", map_location=device)
        opt.load_state_dict(saved["opt"])
        scaler.load_state_dict(saved["scaler"])
        records = [json.loads(x) for x in (folder / "log.jsonl").read_text().splitlines()]
        start = state["update"]
        log.info("resuming run %s at update %d of %d", args.run, start, total)

    d = cfg["data"]
    ds, rows, vds, vidx = load_pairs(cfg, args.run, args.root)
    log.info("run %s: %d training rows, %d validation rows", args.run, len(rows), len(vidx))
    batcher = Batcher(processor, cfg["vlm"], d["max_answer_tokens"])
    model.train()
    stop = min(total, args.max_updates) if args.max_updates else total
    seconds = state["seconds"] if state else 0.0
    if start == 0:
        records.append({"update": 0, "val_loss": _val_loss(model, batcher, vds, vidx, cfg, device, amp)})
        log.info("validation loss before training: %.4f", records[-1]["val_loss"])

    def checkpoint(update: int, message: str) -> None:
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        _save(folder, model, opt, scaler, {"update": update, "total": total, "config_hash": h, "run": args.run,
                                           "seconds": seconds, "peak_gib": peak, "done": update >= total,
                                           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
              records)
        if not args.no_upload:
            _upload(cfg, args.run, folder, message)

    for u in range(start, stop):
        t0 = time.perf_counter()
        for g in opt.param_groups:
            g["lr"] = lr_at(u, total, o)
        batches = update_rows(rows, u, o, d["order_seed"])
        repeats, oom, single = 0, False, False
        while True:
            torch.manual_seed(o["seed"] + u + 1_000_003 * repeats)    # dropout
            opt.zero_grad(set_to_none=True)
            nll_sum, n_tok = 0.0, 0
            for b in batches:
                items = [ds[int(i)] for i in b]
                n = sum(batcher.n_answer_tokens(r) for r in items)       # answer tokens of the batch
                parts = [items] if not single else [[r] for r in items]
                try:
                    for part in parts:      # row by row gives the same gradient: every part is divided by the batch's token count
                        nll, _ = answer_nll(model, batcher(part, device), amp)
                        if not torch.isfinite(nll):
                            raise FloatingPointError(f"update {u}: non-finite loss (not a gradient overflow)")
                        scaler.scale(nll / n / o["accum"]).backward()
                        nll_sum += float(nll.detach())
                except torch.OutOfMemoryError:
                    if single:
                        raise
                    oom = True
                    break
                n_tok += n
            if oom:        # out of memory: free it outside the except block, then repeat this update one row at a time
                oom, single, nll = False, True, None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                log.warning("update %d: out of memory, repeating it one row at a time", u)
                continue
            scaler.unscale_(opt)
            norm = float(torch.nn.utils.clip_grad_norm_(params, o["max_grad_norm"]))
            scale = scaler.get_scale()
            scaler.step(opt)       # skipped by the scaler if a gradient is not finite
            scaler.update()        # ... and then the scale drops
            if math.isfinite(norm):
                break
            repeats += 1
            log.warning("update %d: finite loss, non-finite gradient at scale %.0f: repeating (%d)", u, scale, repeats)
            if repeats > o["max_repeats"]:
                raise FloatingPointError(f"update {u}: gradients still not finite after {repeats} repeats")
        seconds += time.perf_counter() - t0
        rec = {"update": u + 1, "loss": nll_sum / n_tok, "lr": lr_at(u, total, o), "grad_norm": norm, "scale": scale,
               "repeats": repeats, "row_by_row": single, "seconds": seconds}
        done = u + 1
        if done % cfg["eval_every"] == 0 or done == total:
            rec["val_loss"] = _val_loss(model, batcher, vds, vidx, cfg, device, amp)
        records.append(rec)
        if done % cfg["log_every"] == 0 or "val_loss" in rec or done == stop:
            log.info("update %d/%d loss %.4f%s lr %.2e grad %.2f, %.1f s/update", done, total, rec["loss"],
                     f" val {rec['val_loss']:.4f}" if "val_loss" in rec else "", rec["lr"], norm, seconds / done)
        if done % cfg["save_every"] == 0 or done == stop:
            checkpoint(done, f"update {done} of {total}")
    log.info("run %s: stopped at update %d of %d", args.run, stop, total)


def cmd_show(cfg: dict, args) -> None:
    import pandas as pd
    import torch
    from promptrec.eval.metrics import KaggleScorer
    from promptrec.eval.stats import bootstrap_mean, paired_bootstrap_diff
    from promptrec.vlm.propose import Proposer
    if "labels" in cfg["data"]:
        raise SystemExit("`show` compares with the users' prompts; a label-trained run is tested by the recreation test's code")
    folder, sc, seed_cfg = _run_dir(args), cfg["show"], load_seed_config()
    if not args.no_upload:      # --no-upload keeps everything local: nothing is fetched from the Hub either
        _restore(cfg, args.run, folder)
    state = json.loads((folder / "state.json").read_text()) if (folder / "state.json").exists() else None
    if not state:
        raise SystemExit(f"run {args.run} has no checkpoint: run `train` first")
    ds, idx = _val_rows(cfg)
    idx = idx[:args.limit or sc["n_images"]]
    rows = [ds[i] for i in idx]
    out = {"image_name": [r["image_name"] for r in rows], "true_prompt": [r["prompt"] for r in rows]}
    vlm = {**cfg["vlm"], **sc["sampling"]}
    for name, adapter in (("zero_shot", None), ("trained", str(folder / "adapter"))):
        prop = Proposer({**vlm, "adapter": {"dir": adapter}} if adapter else vlm, device=args.device)
        texts = []
        for r in rows:
            kept, _ = prop.sample(r["image"], derive_seed(seed_cfg, "search", r["image_name"], sc["seed_index"]))
            texts.append(kept[0] if kept else "")
        out[name] = texts
        del prop
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    with open("configs/eval.yaml") as f:
        ev = yaml.safe_load(f)
    k, b = ev["kaggle_score"], ev["bootstrap"]
    boot = {"n_resamples": b["n_resamples"], "confidence": b["confidence"], "seed": b["seed"]}
    scorer = KaggleScorer(k["model"], k["revision"], k["batch_size"], device=args.device)
    df = pd.DataFrame(out)
    for name in ("zero_shot", "trained"):
        df[f"minilm_{name}"] = scorer.score([t or " " for t in df[name]], df["true_prompt"].tolist())
    rep = {"run": args.run, "update": state["update"], "total": state["total"], "images": len(df),
           "minilm": {n: bootstrap_mean(df[f"minilm_{n}"].to_numpy(), **boot) for n in ("zero_shot", "trained")},
           "minilm_trained_minus_zero_shot": paired_bootstrap_diff(df["minilm_trained"].to_numpy(),
                                                                   df["minilm_zero_shot"].to_numpy(), **boot),
           "words": {n: float(np.mean([len(t.split()) for t in df[n]])) for n in ("true_prompt", "zero_shot", "trained")},
           "empty": {n: int(sum(not t for t in df[n])) for n in ("zero_shot", "trained")}}
    df.to_csv(folder / "show.csv", index=False)
    _write_json(folder / "show.json", rep)
    if not args.no_upload:
        _upload(cfg, args.run, folder, "show")
    for i in range(min(sc["n_print"], len(df))):
        print(f"\n[{df['image_name'][i]}]\n  true      : {df['true_prompt'][i]}\n  zero-shot : {df['zero_shot'][i]}\n"
              f"  trained   : {df['trained'][i]}")
    d = rep["minilm_trained_minus_zero_shot"]
    print(f"\nrun {args.run} after update {state['update']} of {state['total']}, {len(df)} validation images, one sample each")
    print(f"MiniLM similarity to the true prompt: zero-shot {rep['minilm']['zero_shot']['mean']:.3f}, trained "
          f"{rep['minilm']['trained']['mean']:.3f}, difference {d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]")
    print("words per prompt: " + ", ".join(f"{k} {v:.0f}" for k, v in rep["words"].items()))


def cmd_check(cfg: dict, args) -> None:
    folder, ck = _run_dir(args), cfg["check"]
    if not (folder / "state.json").exists():
        raise SystemExit(f"{folder} has no checkpoint")
    state = json.loads((folder / "state.json").read_text())
    records = [json.loads(x) for x in (folder / "log.jsonl").read_text().splitlines()]
    steps = [r for r in records if "loss" in r]
    vals = [r for r in records if "val_loss" in r]
    problems = []
    if not state["done"]:
        problems.append(f"the run stopped at update {state['update']} of {state['total']}")
    if [r["update"] for r in steps] != list(range(1, len(steps) + 1)):
        problems.append("the log does not hold every update exactly once (resuming is broken)")
    if not all(math.isfinite(r["loss"]) for r in steps) or not all(math.isfinite(r["val_loss"]) for r in vals):
        problems.append("non-finite loss")
    if state["peak_gib"] > ck["max_peak_gib"]:
        problems.append(f"peak memory {state['peak_gib']:.1f} GiB is above {ck['max_peak_gib']} GiB")
    per = state["seconds"] / max(1, state["update"])
    print(f"run {args.run} on {state['device']}: {state['update']} updates, {per:.1f} s per update, "
          f"peak {state['peak_gib']:.1f} GiB, repeated updates {sum(r['repeats'] for r in steps)}")
    print("training loss per update: " + " ".join(f"{r['loss']:.3f}" for r in steps))
    print("validation loss: " + ", ".join(f"after update {r['update']}: {r['val_loss']:.4f}" for r in vals))
    for name in cfg["runs"]:
        run = resolved_run(cfg, name, args.root)
        hours = n_updates(run, cfg["optim"]) * per / 3600
        print(f"estimated training time of run {name}: {n_updates(run, cfg['optim'])} updates, {hours:.1f} h on one GPU "
              f"(validation and loading come on top)")
        if hours > ck["max_hours"]:
            problems.append(f"run {name} would take {hours:.1f} h (limit {ck['max_hours']} h): lower n_train")
    if problems:
        raise SystemExit("FAILED pilot check:\n" + "\n".join(problems))
    print("pilot check passed")


def main(argv=None) -> None:
    commands = {"train": cmd_train, "show": cmd_show, "check": cmd_check}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(commands))
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-updates", type=int, default=None, help="stop after this update (the run stays resumable)")
    ap.add_argument("--fresh", action="store_true", help="train: start the run over instead of resuming (used by the pilot)")
    ap.add_argument("--limit", type=int, default=None, help="show: use only the first N images")
    ap.add_argument("--no-upload", action="store_true", help="keep everything local: no upload, no restore from the Hub (CPU checks)")
    args = ap.parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    if args.run not in cfg["runs"]:
        raise SystemExit(f"unknown run {args.run!r}; {args.config} has {list(cfg['runs'])}")
    commands[args.command](cfg, args)


if __name__ == "__main__":
    main()
