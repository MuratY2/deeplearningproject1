"""DiffusionDB subset for prompt recovery.

The full DiffusionDB 2M set is 1.6 TB, so nothing is downloaded in bulk.
The pipeline has four commands:

  select       Read only metadata.parquet (~195 MB) and fix every split:
               public train / validation / test (images needed) and the
               text-only prompt lists for our own rendered sets.
               Output is small and committed to git (data/selection/).
  fetch        Pull the needed image parts one zip at a time (~630 MB each),
               keep only the selected images, shrink and re-encode them,
               write one small parquet file per part, delete the zip.
               Resumable: parts already written are skipped.
  consolidate  Merge the per-part files into split shards plus a dataset card.
  upload       Push the consolidated dataset to the private Hugging Face repo
               named in configs/hub.yaml (repos.dataset).

Usage:
  python -m promptrec.data.diffusiondb select      --config configs/data.yaml
  python -m promptrec.data.diffusiondb fetch       --config configs/data.yaml --work-dir DIR
  python -m promptrec.data.diffusiondb consolidate --config configs/data.yaml --work-dir DIR [--out-dir DIR]
  python -m promptrec.data.diffusiondb upload      --config configs/data.yaml --work-dir DIR [--out-dir DIR] [--hub-config configs/hub.yaml]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger("promptrec.diffusiondb")

META_COLS = [
    "image_name", "prompt", "part_id", "seed", "step", "cfg", "sampler",
    "width", "height", "user_name", "image_nsfw", "prompt_nsfw",
]
# Columns kept in the committed selection files (user IDs are only used to
# build the splits and are not saved).
PUBLIC_COLS = [
    "split", "image_name", "part_id", "prompt", "prompt_norm",
    "seed", "step", "cfg", "sampler", "width", "height",
]
OWN_COLS = ["split", "prompt", "prompt_norm", "image_name", "part_id"]
PUBLIC_SPLITS = ("train", "validation", "test")
OWN_SPLITS = ("own_train", "own_test")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def normalize_prompt(prompt) -> str:
    """Lowercase and collapse whitespace; used for de-duplication only."""
    if prompt is None or (isinstance(prompt, float) and np.isnan(prompt)):
        return ""
    return " ".join(str(prompt).lower().split())


def user_bucket(user_name, n_buckets: int) -> int:
    """Stable bucket in [0, n_buckets) from the user ID; -1 if missing."""
    if user_name is None or (isinstance(user_name, float) and np.isnan(user_name)):
        return -1
    return int(hashlib.sha256(str(user_name).encode()).hexdigest()[:8], 16) % n_buckets


def _role_table(users: pd.Series, split_cfg: dict) -> pd.Series:
    """Map each user to a role: validation / test / own_test / train.

    Users with a missing ID can only be in the train role, so they never
    end up in an evaluation split.
    """
    n = split_cfg["n_user_buckets"]
    roles = {}
    for u in users.unique():
        b = user_bucket(u, n)
        if b in split_cfg["val_buckets"]:
            roles[u] = "validation"
        elif b in split_cfg["test_buckets"]:
            roles[u] = "test"
        elif b in split_cfg["own_test_buckets"]:
            roles[u] = "own_test"
        else:
            roles[u] = "train"
    return users.map(roles).fillna("train")


# --------------------------------------------------------------------------
# select
# --------------------------------------------------------------------------

def build_selection(meta: pd.DataFrame, cfg: dict):
    """Pure function: metadata -> (public_df, own_df, summary).

    Guarantees, all checked before returning:
      * every normalized prompt appears at most once across all splits;
      * users of validation / test / own_test never appear in train or own_train;
      * split sizes equal the configured quotas.
    """
    fcfg, scfg = cfg["filter"], cfg["split"]
    seed = scfg["seed"]

    m = meta.copy()
    m["prompt_norm"] = m["prompt"].map(normalize_prompt)
    keep = (
        (m["prompt_nsfw"] < fcfg["max_prompt_nsfw"])
        & (m["image_nsfw"] < fcfg["max_image_nsfw"])
        & (m["prompt_norm"].str.len() >= fcfg["min_prompt_chars"])
    )
    n_before = len(m)
    m = m[keep]

    # Random but fixed part order. De-duplicate prompts so that each prompt is
    # kept in the earliest part of that order: taking parts in this order then
    # never loses a prompt to a part we do not download.
    part_order = np.random.default_rng(seed).permutation(
        np.arange(1, cfg["source"]["n_parts"] + 1)
    )
    rank = pd.Series(np.arange(len(part_order)), index=part_order)
    m["part_rank"] = m["part_id"].map(rank).astype(int)
    m = m.sort_values(["part_rank", "image_name"]).drop_duplicates("prompt_norm", keep="first")
    m["role"] = _role_table(m["user_name"], scfg)

    quotas = {"train": scfg["n_train"], "validation": scfg["n_val"], "test": scfg["n_test"]}
    cum = (
        m.groupby(["part_rank", "role"]).size().unstack(fill_value=0)
        .reindex(columns=list(quotas) + ["own_test"], fill_value=0)
        .sort_index().cumsum()
    )
    enough = np.logical_and.reduce([cum[r] >= q for r, q in quotas.items()])
    if not enough.any():
        raise ValueError("Not enough data in the whole metadata for the requested quotas.")
    last_rank = int(cum.index[np.argmax(enough)])

    pub_pool = m[m["part_rank"] <= last_rank]
    own_pool = m[m["part_rank"] > last_rank]

    parts = []
    for split, q in quotas.items():
        parts.append(pub_pool[pub_pool["role"] == split].sample(n=q, random_state=seed).assign(split=split))
    public = pd.concat(parts, ignore_index=True)

    own_quotas = {"own_test": ("own_test", scfg["n_own_test"]), "own_train": ("train", scfg["n_own_train"])}
    parts = []
    for split, (role, q) in own_quotas.items():
        pool = own_pool[own_pool["role"] == role]
        if len(pool) < q:
            raise ValueError(f"Only {len(pool)} prompts available for {split}, need {q}.")
        parts.append(pool.sample(n=q, random_state=seed).assign(split=split))
    own = pd.concat(parts, ignore_index=True)

    # ---- checks -----------------------------------------------------------
    allrows = pd.concat([public, own], ignore_index=True)
    assert not allrows["prompt_norm"].duplicated().any(), "a prompt appears twice"
    train_users = set(allrows.loc[allrows["split"].isin(["train", "own_train"]), "user_name"].dropna())
    for s in ("validation", "test", "own_test"):
        eval_users = set(allrows.loc[allrows["split"] == s, "user_name"].dropna())
        assert not (eval_users & train_users), f"{s} shares users with training data"
    for s, q in quotas.items():
        assert (public["split"] == s).sum() == q
    for s, (_, q) in own_quotas.items():
        assert (own["split"] == s).sum() == q
    assert public["part_rank"].max() <= last_rank < own["part_rank"].min()

    downloaded_parts = sorted(int(p) for p in public["part_id"].unique())
    summary = {
        "source_repo": cfg["source"]["repo_id"],
        "source_revision": cfg["source"]["revision"],
        "rows_in_metadata": int(n_before),
        "rows_after_filter_and_dedup": int(len(m)),
        "parts_scanned_for_public": int(last_rank + 1),
        "parts_to_download": downloaded_parts,
        "n_parts_to_download": len(downloaded_parts),
        "counts": {s: int((allrows["split"] == s).sum()) for s in PUBLIC_SPLITS + OWN_SPLITS},
        "checks": ["prompt-disjoint across all splits", "eval users disjoint from training users"],
        "config": {"filter": fcfg, "split": scfg},
    }
    public = public.sort_values(["split", "part_id", "image_name"])[PUBLIC_COLS].reset_index(drop=True)
    own = own.sort_values(["split", "part_id", "image_name"])[OWN_COLS].reset_index(drop=True)
    return public, own, summary


def cmd_select(cfg: dict, args) -> None:
    from huggingface_hub import hf_hub_download

    src = cfg["source"]
    with tempfile.TemporaryDirectory() as td:
        path = hf_hub_download(src["repo_id"], "metadata.parquet", repo_type="dataset",
                               revision=src["revision"], local_dir=args.meta_dir or td)
        meta = pd.read_parquet(path, columns=META_COLS)
    public, own, summary = build_selection(meta, cfg)

    out = Path(cfg["paths"]["selection_dir"])
    out.mkdir(parents=True, exist_ok=True)
    public.to_parquet(out / "public.parquet", index=False)
    own.to_parquet(out / "own_prompts.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("selection written to %s: %s", out, summary["counts"])
    log.info("parts to download: %d", summary["n_parts_to_download"])


# --------------------------------------------------------------------------
# fetch
# --------------------------------------------------------------------------

def _features():
    from datasets import Features, Image, Value
    return Features({
        "image": Image(),
        "prompt": Value("string"),
        "split": Value("string"),
        "image_name": Value("string"),
        "part_id": Value("int32"),
        "seed": Value("int64"),
        "step": Value("int32"),
        "cfg": Value("float32"),
        "sampler": Value("int32"),
        "width": Value("int32"),
        "height": Value("int32"),
    })


def _process_part(part_id: int, rows: list[dict], src: dict, img_cfg: dict,
                  out_path: str, tmp_dir: str | None) -> tuple[int, int]:
    from datasets import Dataset, disable_progress_bars
    from huggingface_hub import hf_hub_download
    from PIL import Image

    logging.getLogger("httpx").setLevel(logging.WARNING)
    disable_progress_bars()
    max_side, quality = img_cfg["max_side"], img_cfg["jpeg_quality"]
    records = []
    with tempfile.TemporaryDirectory(dir=tmp_dir) as td:
        zpath = hf_hub_download(src["repo_id"], f"images/part-{part_id:06d}.zip", repo_type="dataset",
                                revision=src["revision"], local_dir=td)
        with zipfile.ZipFile(zpath) as zf:
            for r in rows:
                im = Image.open(io.BytesIO(zf.read(r["image_name"]))).convert("RGB")
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=quality)
                rec = {k: r[k] for k in ("prompt", "split", "image_name", "part_id", "seed",
                                         "step", "cfg", "sampler", "width", "height")}
                rec["image"] = {"bytes": buf.getvalue(), "path": None}
                records.append(rec)
    ds = Dataset.from_list(records, features=_features())
    tmp = out_path + ".tmp"
    ds.to_parquet(tmp)
    os.replace(tmp, out_path)  # atomic: a crashed part never looks finished
    return part_id, len(records)


def cmd_fetch(cfg: dict, args) -> None:
    sel = pd.read_parquet(Path(cfg["paths"]["selection_dir"]) / "public.parquet")
    parts_dir = Path(args.work_dir) / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for part_id, g in sel.groupby("part_id"):
        out_path = parts_dir / f"part-{int(part_id):06d}.parquet"
        if not out_path.exists():
            todo.append((int(part_id), g.to_dict("records"), str(out_path)))
    total = sel["part_id"].nunique()
    log.info("%d of %d parts left to fetch", len(todo), total)
    if args.limit_parts is not None:  # 0 is valid: only report what is left
        todo = todo[: args.limit_parts]
        log.info("fetching %d of them now (--limit-parts)", len(todo))

    workers = args.workers or max(1, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_part, p, rows, cfg["source"], cfg["images"], out, args.tmp_dir)
                for p, rows, out in todo]
        for i, f in enumerate(as_completed(futs), 1):
            part_id, n = f.result()
            log.info("[%d/%d] part %d: %d images", i, len(todo), part_id, n)


# --------------------------------------------------------------------------
# consolidate
# --------------------------------------------------------------------------

DATASET_CARD = """---
license: cc0-1.0
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*.parquet
  - split: validation
    path: data/validation-*.parquet
  - split: test
    path: data/test-*.parquet
---

Subset of DiffusionDB 2M (poloclub/diffusiondb, revision {revision}) for the
prompt-recovery project. Images are re-encoded as JPEG (quality {quality},
longest side at most {max_side} px). Splits are prompt-disjoint and
user-disjoint. Selection details: data/selection/summary.json in the project
repository.
"""


def cmd_consolidate(cfg: dict, args) -> None:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    sel = pd.read_parquet(Path(cfg["paths"]["selection_dir"]) / "public.parquet")
    parts_dir = Path(args.work_dir) / "parts"
    out_dir = Path(args.out_dir or Path(args.work_dir) / "hf")
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(parts_dir.glob("part-*.parquet"))
    expected = {f"part-{int(p):06d}.parquet" for p in sel["part_id"].unique()}
    missing = expected - {f.name for f in files}
    if missing and not args.allow_incomplete:
        raise SystemExit(f"{len(missing)} parts not fetched yet; run fetch first.")
    if not files:
        raise SystemExit("no part files found")

    schema = pq.read_schema(files[0])
    shard_rows = cfg["images"]["shard_rows"]
    writers, counts, shard_idx, seen = {}, {}, {}, {}

    def open_writer(split):
        i = shard_idx.get(split, 0)
        shard_idx[split] = i + 1
        path = data_dir / f"{split}-{i:05d}.parquet"
        writers[split] = (pq.ParquetWriter(path, schema), 0)

    for f in files:
        table = pq.read_table(f)
        for split in PUBLIC_SPLITS:
            sub = table.filter(pc.equal(table["split"], split))
            if sub.num_rows == 0:
                continue
            seen.setdefault(split, []).extend(sub.column("image_name").to_pylist())
            if split not in writers:
                open_writer(split)
            w, n = writers[split]
            w.write_table(sub)
            n += sub.num_rows
            counts[split] = counts.get(split, 0) + sub.num_rows
            if n >= shard_rows:
                w.close()
                del writers[split]
            else:
                writers[split] = (w, n)
    for w, _ in writers.values():
        w.close()

    if not missing:
        for split in PUBLIC_SPLITS:
            want = set(sel.loc[sel["split"] == split, "image_name"])
            got = seen.get(split, [])
            assert len(got) == len(set(got)) == len(want) and set(got) == want, f"{split}: rows do not match selection"
    (out_dir / "README.md").write_text(DATASET_CARD.format(
        revision=cfg["source"]["revision"], quality=cfg["images"]["jpeg_quality"],
        max_side=cfg["images"]["max_side"]))
    log.info("consolidated into %s: %s", out_dir, counts)


# --------------------------------------------------------------------------
# upload
# --------------------------------------------------------------------------

def cmd_upload(cfg: dict, args) -> None:
    from huggingface_hub import HfApi

    from promptrec.hub import load_hub_config, repo_id

    hub = load_hub_config(args.hub_config)
    target = repo_id(hub, "dataset")
    out_dir = Path(args.out_dir or Path(args.work_dir) / "hf")
    if not (out_dir / "README.md").exists():
        raise SystemExit(f"{out_dir} has no README.md; run consolidate first.")
    api = HfApi()
    api.create_repo(target, repo_type="dataset", private=hub["private"], exist_ok=True)
    api.upload_folder(folder_path=str(out_dir), repo_id=target, repo_type="dataset",
                      commit_message="DiffusionDB subset for prompt recovery")
    log.info("uploaded to https://huggingface.co/datasets/%s", target)


# --------------------------------------------------------------------------

def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["select", "fetch", "consolidate", "upload"])
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--work-dir", help="where per-part files go (fetch/consolidate/upload)")
    p.add_argument("--out-dir", help="consolidated dataset folder (default: WORK_DIR/hf)")
    p.add_argument("--tmp-dir", help="where zips are downloaded temporarily (default: system temp)")
    p.add_argument("--meta-dir", help="keep metadata.parquet here instead of a temp folder (select)")
    p.add_argument("--workers", type=int, help="parallel parts for fetch (default: CPU count)")
    p.add_argument("--limit-parts", type=int, help="fetch at most N parts (for testing)")
    p.add_argument("--allow-incomplete", action="store_true", help="consolidate even if parts are missing (testing)")
    p.add_argument("--hub-config", default="configs/hub.yaml", help="Hugging Face repo names (upload)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per HTTP request otherwise

    cfg = load_config(args.config)
    if args.command in ("fetch", "consolidate", "upload") and not args.work_dir:
        p.error("--work-dir is required for this command")
    {"select": cmd_select, "fetch": cmd_fetch, "consolidate": cmd_consolidate, "upload": cmd_upload}[args.command](cfg, args)


if __name__ == "__main__":
    main()
