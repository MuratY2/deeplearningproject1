"""Training pairs rendered by one generator: the prompts of a predictor run's training rows (and of its
validation rows) rendered with a fixed generator, stored as (image, prompt) pairs. Settings: configs/turbo_pairs.yaml.

The label file of this step is read by promptrec.train.lora (configs/train_turbo.yaml): the same prompts as the
first predictor's run, in the same order, with images made by the generator we recreate with.

Commands (work files under <root>/<hub_prefix>/; `render` takes --shard i --n-shards n and --limit N, and is resumable):
  pull     this step's earlier files from the results repo (finished images are then skipped)
  rows     the rows to render (rows.json): the run's training rows in its order, then the validation rows, each with
           its image id, prompt, part and seed; stops if rows.json exists with other content (settings changed)
  render   every row's prompt on its seed (images/<id[:nest]>/<id>.png); a blank render is recorded in
           blank/shard<i>of<n>.json instead; --limit N renders only the first N rows of the shard (pilot)
  labels   the label file (labels/<name>.json): every row with an image, in the rows' order; stops if a row has
           neither an image nor a blank record or if too many renders were blank (--allow-partial: neither, for the pilot)
  check    pilot check of the rows a `render --limit N` run covered, with a time estimate for all rows
  push     the work folder to the results repo
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import yaml

from promptrec.experiments.rank_test import _append_timing, _atomic_save_png, _atomic_write_json, _device_name, shard
from promptrec.gen.pipelines import is_blank
from promptrec.hub import load_hub_config, repo_id, upload_folder_retrying
from promptrec.seeds import assert_disjoint, derive_seed, load_seed_config
from promptrec.train import lora

log = logging.getLogger("promptrec.render_pairs")
CONFIG = "configs/turbo_pairs.yaml"


# --------------------------------------------------------------------------
# pure helpers (tested on CPU)

def load_config(path: str | Path = CONFIG) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if cfg["nest"] < 0 or not 0 <= cfg["max_blank_share"] < 1:
        raise ValueError(f"{path}: nest must be >= 0 and max_blank_share in [0, 1)")
    return cfg


def image_id_of(image_name: str) -> str:
    """The id of a dataset row's image, as the other steps name it (file name without its extension)."""
    return image_name.rsplit(".", 1)[0]


def build_rows(train: list[tuple[str, str]], val: list[tuple[str, str]], seed_cfg: dict, purpose: str,
               index: int) -> list[dict]:
    """train, val: (image name, prompt) in their order -> the rows to render: the training rows first, then the
    validation rows, each with its seed. Stops if two rows share an image id or a seed."""
    rows = [{"image_id": image_id_of(n), "prompt": p, "part": part, "seed": derive_seed(seed_cfg, purpose, image_id_of(n), index)}
            for part, pairs in (("train", train), ("val", val)) for n, p in pairs]
    ids = [r["image_id"] for r in rows]
    both = {r["image_id"] for r in rows if r["part"] == "train"} & {r["image_id"] for r in rows if r["part"] == "val"}
    if both:
        raise ValueError(f"{len(both)} image ids are both training and validation rows (first: {sorted(both)[0]})")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{len(ids) - len(set(ids))} image ids appear twice")
    seeds = [r["seed"] for r in rows]
    if len(set(seeds)) != len(seeds):
        raise ValueError("two rows share a seed")
    assert_disjoint(train=[r["seed"] for r in rows if r["part"] == "train"], val=[r["seed"] for r in rows if r["part"] == "val"])
    if any(not str(r["prompt"]).strip() for r in rows):
        raise ValueError("a row has an empty prompt")
    return rows


def label_rows(rows: list[dict], has_image, blank: set, allow_partial: bool, max_blank_share: float) -> tuple[list[dict], dict]:
    """(labels, counts): the rows with an image, in the rows' order, as {image_id, prompt, part}. Without allow_partial,
    a row with neither an image nor a blank record stops it, and so does a blank share of the rows above the limit
    (with allow_partial the share is only counted: the pilot's `check` judges a few rows)."""
    labels, missing, n_blank = [], [], 0
    for r in rows:
        image = has_image(r["image_id"])
        if image and r["image_id"] in blank:
            raise ValueError(f"{r['image_id']} has an image and a blank record")
        if image:
            labels.append({"image_id": r["image_id"], "prompt": r["prompt"], "part": r["part"]})
        elif r["image_id"] in blank:
            n_blank += 1
        else:
            missing.append(r["image_id"])
    if missing and not allow_partial:
        raise ValueError(f"{len(missing)} rows have no image yet (first: {missing[0]}): render them first")
    if not allow_partial and n_blank / len(rows) > max_blank_share:
        raise ValueError(f"{n_blank} of {len(rows)} renders are blank, above the limit of {max_blank_share:.1%}")
    counts = {"train": sum(r["part"] == "train" for r in labels), "val": sum(r["part"] == "val" for r in labels),
              "blank": n_blank, "missing": len(missing), "rows": len(rows)}
    return labels, counts


def covered(rows: list[dict], n_shards: int, limit: int | None) -> list[dict]:
    """The rows that `render --limit` on every one of n_shards shards rendered (all rows without a limit)."""
    return [r for i in range(n_shards) for r in shard(rows, i, n_shards)[:limit]]


# --------------------------------------------------------------------------
# files

def _work(args, cfg) -> Path:
    return Path(args.root) / cfg["hub_prefix"]


def _image(work: Path, cfg: dict, image_id: str) -> Path:
    return lora.image_path(work / "images", image_id, cfg["nest"])


def _rows(work: Path) -> list[dict]:
    path = work / "rows.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `rows` first")
    return json.loads(path.read_text())


def _blank_file(work: Path, i: int, n: int) -> Path:
    return work / "blank" / f"shard{i}of{n}.json"


def _blanks(work: Path) -> dict:
    """image id -> blank record, from every shard's file."""
    out = {}
    for p in sorted((work / "blank").glob("*.json")):
        out.update({b["image_id"]: b for b in json.loads(p.read_text())})
    return out


def render_rows(todo: list[dict], gen, work: Path, cfg: dict, blank_path: Path) -> dict:
    """Renders every row of `todo` with gen.render(prompt, seed): a PNG per row, or a record in blank_path.
    Returns the counts and seconds."""
    blanks = json.loads(blank_path.read_text()) if blank_path.exists() else []
    secs, n_blank, t_all = [], 0, time.perf_counter()
    for n, r in enumerate(todo):
        t0 = time.perf_counter()
        img = gen.render(r["prompt"], r["seed"])
        secs.append(time.perf_counter() - t0)
        if is_blank(img):
            n_blank += 1
            blanks.append({"image_id": r["image_id"], "seed": r["seed"], "part": r["part"]})
            _atomic_write_json(blank_path, blanks)
            log.warning("%s: blank render, recorded and left out", r["image_id"])
        else:
            _atomic_save_png(img, _image(work, cfg, r["image_id"]))
        if (n + 1) % cfg["log_every"] == 0 or n == len(todo) - 1:
            log.info("render %d/%d, %.2f s per render", n + 1, len(todo), float(np.mean(secs)))
    return {"renders": len(todo), "blank": n_blank, "seconds_per_render": float(np.mean(secs)) if secs else 0.0,
            "seconds_render": float(np.sum(secs)), "seconds_wall": time.perf_counter() - t_all}


# --------------------------------------------------------------------------
# commands

def source_rows(cfg: dict) -> list[dict]:
    """The rows of configs/<train config>: run `run`'s training rows (lora.subset, its order) and the first
    predictor's validation-loss rows (lora._val_rows), with their seeds."""
    from datasets import load_dataset
    src = cfg["source"]
    tc = lora.load_config(src["train_config"])
    d, run = tc["data"], tc["runs"][src["run"]]
    ds = load_dataset(repo_id(load_hub_config(), "dataset"), split=d["split"]).select_columns(["image_name", "prompt"])
    idx = lora.subset(len(ds), run["n_train"], d["order_seed"])
    names, prompts = ds["image_name"], ds["prompt"]
    train = [(names[int(i)], prompts[int(i)]) for i in idx]
    vds, vidx = lora._val_rows(tc)
    vds = vds.select_columns(["image_name", "prompt"])
    vnames, vprompts = vds["image_name"], vds["prompt"]
    val = [(vnames[i], vprompts[i]) for i in vidx]
    return build_rows(train, val, load_seed_config(), cfg["seed_purpose"], cfg["seed_index"])


def cmd_rows(cfg: dict, args) -> None:
    work = _work(args, cfg)
    rows = source_rows(cfg)
    path = work / "rows.json"
    if path.exists():
        if json.loads(path.read_text()) != rows:
            raise SystemExit(f"{path} differs from the rows these settings give: the settings changed; "
                             f"move the work folder away (and its copy on the Hub) or use another hub_prefix")
        log.info("rows: rows.json is already there and unchanged (%d rows)", len(rows))
        return
    _atomic_write_json(path, rows)
    print(f"rows: {sum(r['part'] == 'train' for r in rows)} training and {sum(r['part'] == 'val' for r in rows)} "
          f"validation rows -> {path}")


def cmd_render(cfg: dict, args) -> None:
    from promptrec.gen.pipelines import Generator, load_generator_config
    work = _work(args, cfg)
    blanks = _blanks(work)
    mine = shard(_rows(work), args.shard, args.n_shards)[:args.limit]
    todo = [r for r in mine if r["image_id"] not in blanks and not _image(work, cfg, r["image_id"]).exists()]
    log.info("render shard %d of %d: %d of %d rows to do", args.shard, args.n_shards, len(todo), len(mine))
    if not todo:
        return
    spec = load_generator_config()[cfg["generator"]]
    gen = Generator(cfg["generator"], spec, device=args.device)
    res = render_rows(todo, gen, work, cfg, _blank_file(work, args.shard, args.n_shards))
    _append_timing(work, f"render_shard{args.shard}of{args.n_shards}", {**res, "generator": cfg["generator"], "model": spec.get("model"),
                                                                        "revision": spec.get("revision"), "device": _device_name()})
    log.info("render shard %d: %d renders, %d blank, %.2f s per render", args.shard, res["renders"], res["blank"], res["seconds_per_render"])


def cmd_labels(cfg: dict, args) -> None:
    work = _work(args, cfg)
    rows = _rows(work)
    try:
        labels, n = label_rows(rows, lambda i: _image(work, cfg, i).exists(), set(_blanks(work)), args.allow_partial,
                               cfg["max_blank_share"])
    except ValueError as e:
        raise SystemExit(f"labels: {e}")
    _atomic_write_json(work / cfg["labels_file"], labels)
    print(f"labels: {n['train']} training and {n['val']} validation pairs, {n['blank']} blank renders left out, "
          f"{n['missing']} of {n['rows']} rows not rendered yet -> {work / cfg['labels_file']}")


def cmd_check(cfg: dict, args) -> None:
    from PIL import Image
    work, ck = _work(args, cfg), cfg["check"]
    rows = _rows(work)
    want, blanks, problems = covered(rows, args.n_shards, args.limit), _blanks(work), []
    n_img = 0
    for r in want:
        p = _image(work, cfg, r["image_id"])
        if r["image_id"] in blanks:
            continue
        if not p.exists():
            problems.append(f"{r['image_id']}: no image")
            continue
        n_img += 1
        with Image.open(p) as im:
            if im.size != tuple(ck["size"]) or im.mode != "RGB":
                problems.append(f"{r['image_id']}: {im.size[0]}x{im.size[1]} {im.mode}, expected {ck['size'][0]}x{ck['size'][1]} RGB")
            elif is_blank(im):
                problems.append(f"{r['image_id']}: blank image stored")
    n_blank = sum(r["image_id"] in blanks for r in want)
    if want and n_blank / len(want) > cfg["max_blank_share"]:
        problems.append(f"{n_blank} of {len(want)} renders are blank (limit {cfg['max_blank_share']:.1%})")
    timing = [json.loads(p.read_text())[-1] for p in sorted((work / "timing").glob(f"render_shard*of{args.n_shards}.json"))]
    if not timing:
        problems.append(f"no timing of a render run on {args.n_shards} shards")
    else:
        per = sum(t["seconds_render"] for t in timing) / sum(t["renders"] for t in timing)
        hours = len(rows) * per / args.n_shards / 3600
        print(f"{n_img} images checked, {n_blank} blank renders; {per:.2f} s per render on "
              f"{', '.join(sorted({t['device'] for t in timing}))}")
        print(f"estimated time for all {len(rows)} rows on {args.n_shards} GPUs: {hours:.2f} h (model loading and uploads come on top)")
        if per > ck["max_seconds_per_render"]:
            problems.append(f"{per:.2f} s per render is above {ck['max_seconds_per_render']} s")
        if hours > ck["max_hours"]:
            problems.append(f"all rows would take {hours:.1f} h on {args.n_shards} GPUs (limit {ck['max_hours']} h)")
    if problems:
        raise SystemExit("FAILED pilot check:\n" + "\n".join(problems))
    print("pilot check passed")


def cmd_pull(cfg: dict, args) -> None:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError
    try:
        snapshot_download(repo_id(load_hub_config(), "results"), repo_type="dataset",
                          allow_patterns=[f"{cfg['hub_prefix']}/**"], local_dir=args.root)
        log.info("pulled %s into %s", cfg["hub_prefix"], args.root)
    except RepositoryNotFoundError:
        log.info("results repo does not exist yet: nothing to pull")


def cmd_push(cfg: dict, args) -> None:
    hub = load_hub_config()
    repo = repo_id(hub, "results")
    upload_folder_retrying(hub, folder_path=str(_work(args, cfg)), path_in_repo=cfg["hub_prefix"], repo_id=repo, repo_type="dataset",
                           ignore_patterns=["*.tmp", "*.tmp.png"], commit_message=f"{cfg['hub_prefix']}: {args.message}")
    log.info("pushed %s to %s/%s", _work(args, cfg), repo, cfg["hub_prefix"])


def main(argv=None) -> None:
    commands = {"pull": cmd_pull, "rows": cmd_rows, "render": cmd_render, "labels": cmd_labels, "check": cmd_check,
                "push": cmd_push}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(commands))
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", required=True, help="parent folder of the work folder")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1, help="render: shards in all; check: the shards (one per GPU) of the pilot")
    ap.add_argument("--limit", type=int, default=None, help="render / check: only the first N rows of every shard (pilot)")
    ap.add_argument("--allow-partial", action="store_true", help="labels: rows without an image yet are left out (pilot)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--message", default="update")
    args = ap.parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if not 0 <= args.shard < args.n_shards:
        raise SystemExit(f"shard {args.shard} out of range for {args.n_shards} shards")
    commands[args.command](load_config(args.config), args)


if __name__ == "__main__":
    main()
