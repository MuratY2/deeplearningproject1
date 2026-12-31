"""Natural edits at one start noise.

Many DiffusionDB users kept the seed and the settings and changed the words. The start noise of such pictures is the same, so every
difference between two of them comes from the prompts. This module lists these pictures and reads only them out of the 1.6 TB set.

  select   metadata.parquet -> pictures.parquet (one row per picture, group = user and seed)
  fetch    the needed files of every zip by HTTP ranges, as JPEG, one parquet per part; finished parts are skipped
  push     the list and the pictures, merged into one file per split, to the results repo
  unpack   the pictures of the train and validation splits as files (on the training machine, from the pushed files in DIR/hub)
  labels   one label file per view for promptrec.train.lora (settings: `labels` of the config)

python -m promptrec.data.same_seed {select,fetch,push,unpack,labels} --config configs/same_seed.yaml --work DIR [--parts N]
"""
import argparse
import io
import json
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .diffusiondb import META_COLS, _role_table, normalize_prompt

COLS = ["split", "group", "image_name", "part_id", "prompt", "prompt_norm", "seed", "timestamp"]


def select(meta: pd.DataFrame, cfg: dict, data_cfg: dict) -> pd.DataFrame:
    """Pictures with the wanted settings whose user drew at least one other prompt from the same seed."""
    f, n = cfg["filter"], data_cfg["filter"]
    m = meta[(meta.width == f["width"]) & (meta.height == f["height"]) & (meta.step == f["step"]) & (meta.cfg == f["cfg"])
             & (meta.sampler == f["sampler"]) & (meta.prompt_nsfw < n["max_prompt_nsfw"]) & (meta.image_nsfw < n["max_image_nsfw"])
             & meta.user_name.notna()].copy()
    m["prompt_norm"] = m.prompt.map(normalize_prompt)
    m = m[m.prompt_norm.str.len() >= n["min_prompt_chars"]].sort_values("image_name")
    m = m.drop_duplicates(["user_name", "seed", "prompt_norm"])
    m = m[m.groupby(["user_name", "seed"]).image_name.transform("size") > 1]
    order = pd.Series(np.random.default_rng(cfg["seed"]).permutation(len(m)), index=m.index)
    m = m[order.groupby([m.user_name, m.seed]).rank() <= f["max_per_group"]]
    m["split"] = _role_table(m.user_name, data_cfg["split"])
    m["group"] = m.groupby(["user_name", "seed"]).ngroup()          # no user ids in the output
    return m.sort_values(["group", "timestamp", "image_name"])[COLS].reset_index(drop=True)


def members(directory: bytes) -> dict:
    """name -> (offset of the local header, compressed size, method) from a zip's central directory."""
    out, k = {}, 0
    while directory[k:k + 4] == b"PK\x01\x02":
        method, size = struct.unpack("<H", directory[k + 10:k + 12])[0], struct.unpack("<I", directory[k + 20:k + 24])[0]
        n, e, c = struct.unpack("<HHH", directory[k + 28:k + 34])
        out[directory[k + 46:k + 46 + n].decode()] = (struct.unpack("<I", directory[k + 42:k + 46])[0], size, method)
        k += 46 + n + e + c
    return out


class Zip:
    """Reads single files of a remote zip by byte ranges."""

    def __init__(self, get):
        self.get = get                                              # get(first, last) -> bytes; get(-n, None) -> the last n bytes
        end = get(-65557, None)
        k = end.rfind(b"PK\x05\x06")
        size, start = struct.unpack("<II", end[k + 12:k + 20])
        self.files = members(get(start, start + size - 1))

    def read(self, name: str) -> bytes:
        start, size, method = self.files[name]
        block = self.get(start, start + 30 + 1024 + size - 1)         # local header, its name and extra field, the data
        n, e = struct.unpack("<HH", block[26:30])
        data = block[30 + n + e:30 + n + e + size]
        if len(data) != size:
            data = self.get(start + 30 + n + e, start + 30 + n + e + size - 1)
        return data if method == 0 else zlib.decompress(data, -15)


def _getter(repo: str, revision: str, part: int, cfg: dict):
    """Byte ranges of one zip. The Hub is asked once per zip where the file lies (it limits these requests); every further range goes to
    that direct address. Waits as long as the Hub asks for when it answers 429."""
    import requests
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    s, url, direct = requests.Session(), hf_hub_url(repo, f"images/part-{part:06d}.zip", repo_type="dataset", revision=revision), [None]

    def get(a, b):
        for k in range(cfg["tries"]):
            wait = 2 ** k
            try:
                head = {"Range": f"bytes={a}" if b is None else f"bytes={a}-{b}"}
                r = s.get(direct[0] or url, headers=head if direct[0] else {**build_hf_headers(), **head}, timeout=cfg["timeout"])
                if r.status_code == 429:
                    wait = float(r.headers.get("Retry-After") or cfg["wait_429"])
                r.raise_for_status()
                direct[0] = r.url
                return r.content
            except Exception:
                direct[0] = None                                    # the direct address may have expired: ask again
                if k + 1 == cfg["tries"]:
                    raise
                time.sleep(wait)
    return get


def fetch(rows: pd.DataFrame, cfg: dict, data_cfg: dict, out: Path, parts: int | None = None) -> None:
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    source, todo = data_cfg["source"], [p for p in sorted(rows.part_id.unique()) if not (out / f"part-{p:06d}.parquet").exists()][:parts]
    begin, done = time.time(), [0, 0]

    def one(part):
        x = rows[rows.part_id == part]
        z, jpg = Zip(_getter(source["repo_id"], source["revision"], int(part), cfg["fetch"])), []
        for name in x.image_name:
            im = Image.open(io.BytesIO(z.read(name))).convert("RGB")
            assert im.size == (cfg["filter"]["width"], cfg["filter"]["height"]), (name, im.size)
            b = io.BytesIO()
            im.save(b, "JPEG", quality=cfg["images"]["jpeg_quality"])
            jpg.append(b.getvalue())
        f = out / f"part-{part:06d}.parquet"
        pd.DataFrame({"image_name": x.image_name.values, "jpeg": jpg}).to_parquet(f.with_suffix(".tmp"))
        f.with_suffix(".tmp").replace(f)
        done[0] += 1
        done[1] += len(x)
        if done[0] % 50 == 0 or done[0] == len(todo):
            print(f"{done[0]} of {len(todo)} parts, {done[1]} pictures, {time.time() - begin:.0f} s", flush=True)

    with ThreadPoolExecutor(cfg["fetch"]["workers"]) as pool:
        list(pool.map(one, todo))


def push(rows: pd.DataFrame, cfg: dict, work: Path) -> None:
    from huggingface_hub import HfApi

    from ..hub import load_hub_config, repo_id
    have = pd.concat([pd.read_parquet(f) for f in sorted((work / "parts").glob("part-*.parquet"))])
    x = rows.merge(have, on="image_name", validate="one_to_one")
    assert len(x) == len(rows), f"{len(rows) - len(x)} pictures are missing"
    folder = work / "hub"
    folder.mkdir(exist_ok=True)
    rows.to_parquet(folder / "pictures.parquet")
    for split, y in x.groupby("split"):
        y[["image_name", "jpeg"]].to_parquet(folder / f"jpeg_{split}.parquet", row_group_size=500)
    HfApi().upload_folder(repo_id=repo_id(load_hub_config(), "results"), repo_type="dataset", folder_path=folder, path_in_repo=cfg["hub_folder"])


def picture_file(image_name: str) -> str:
    stem = Path(image_name).stem
    return f"pictures/{stem[:2]}/{stem}.jpg"


def unpack(rows: pd.DataFrame, work: Path, splits=("train", "validation")) -> None:
    for split in splits:
        for r in pd.read_parquet(work / "hub" / f"jpeg_{split}.parquet").itertuples():
            f = work / picture_file(r.image_name)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(r.jpeg)


def pairs(rows: pd.DataFrame, per_target: int, seed: int) -> list[tuple[int, int]]:
    """(target, reference) row numbers: every picture once as target with up to `per_target` other pictures of its group."""
    rng, out = np.random.default_rng(seed), []
    for _, g in rows.groupby("group", sort=True):
        k = g.index.to_numpy()
        for t in k:
            others = k[k != t]
            out += [(int(t), int(r)) for r in rng.permutation(others)[:per_target]]
    return out


def label_rows(rows: pd.DataFrame, cfg: dict, view: str) -> list[dict]:
    c, v, out = cfg["labels"], cfg["labels"]["views"][view], []
    for split, part in (("train", "train"), ("validation", "val")):
        x = rows[rows.split == split].reset_index(drop=True)
        p = pairs(x, c["per_target"], cfg["seed"])
        if part == "val":
            p = [p[k] for k in sorted(np.random.default_rng(cfg["seed"]).permutation(len(p))[:c["n_val"]])]
        for t, r in p:
            a, b = x.loc[r], x.loc[t]
            out.append({"image_id": f"{Path(b.image_name).stem}_{Path(a.image_name).stem}", "part": part, "prompt": b.prompt.strip(),
                        "pictures": [picture_file(q.image_name) for q in ((a, b) if v["see_reference"] else (b,))],
                        "instruction": v["instruction"].format(prompt=a.prompt.strip())})
    return out


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=["select", "fetch", "push", "unpack", "labels"])
    a.add_argument("--config", default="configs/same_seed.yaml")
    a.add_argument("--data-config", default="configs/data.yaml")
    a.add_argument("--work", required=True, type=Path)
    a.add_argument("--parts", type=int, help="fetch only this many parts (a trial)")
    a = a.parse_args()
    cfg, data_cfg = yaml.safe_load(open(a.config)), yaml.safe_load(open(a.data_config))
    f = a.work / "pictures.parquet"
    if a.step == "select":
        from huggingface_hub import hf_hub_download
        s = data_cfg["source"]
        meta = pd.read_parquet(hf_hub_download(s["repo_id"], "metadata.parquet", repo_type="dataset", revision=s["revision"]), columns=[*META_COLS, "timestamp"])
        a.work.mkdir(parents=True, exist_ok=True)
        rows = select(meta, cfg, data_cfg)
        rows.to_parquet(f)
        n = rows.groupby("split").agg(pictures=("image_name", "size"), groups=("group", "nunique"))
        print(n.to_string(), f"\n{rows.part_id.nunique()} parts")
    elif a.step == "fetch":
        fetch(pd.read_parquet(f), cfg, data_cfg, a.work / "parts", a.parts)
    elif a.step == "push":
        push(pd.read_parquet(f), cfg, a.work)
    elif a.step == "unpack":
        unpack(pd.read_parquet(f), a.work)
    else:
        (a.work / "labels").mkdir(exist_ok=True)
        for view in cfg["labels"]["views"]:
            x = label_rows(pd.read_parquet(f), cfg, view)
            (a.work / "labels" / f"{view}.json").write_text(json.dumps(x))
            print(view, {p: sum(r["part"] == p for r in x) for p in ("train", "val")})


if __name__ == "__main__":
    main()
