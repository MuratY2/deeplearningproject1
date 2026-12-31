"""Training pairs for the prompt corrector: (original, our render from the original's seed, our prompt) -> the true prompt.
Settings: configs/corrector_pairs.yaml. Work files under <root>/<hub_prefix>/; every step skips what is finished.

  rows      which pictures (rows.json) and the pictures themselves (original/), from the dataset on the Hub
  prompts   our joined prompt for every picture (prompts/<first image id of the batch>.json)
  render    that prompt from the picture's own seed (render/); blank renders are recorded and left out
  labels    one label file per view: `critic` sees both pictures, `blind` (the control) only the original.
            Read by promptrec.train.lora (configs/train_corrector.yaml)
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import yaml

from promptrec.experiments.rank_test import _atomic_write_json
from promptrec.hub import load_hub_config, repo_id
from promptrec.seeds import derive_seed, load_seed_config
from promptrec.train.lora import image_path
from promptrec.train.render_pairs import image_id_of

log = logging.getLogger("promptrec.corrector_pairs")
CONFIG = "configs/corrector_pairs.yaml"


def pick_rows(table: dict[str, list], order, skip: int, n: int, settings: dict, exclude: set[str]) -> list[int]:
    """The first n rows of `order` after its first `skip` that have exactly these settings, a prompt, and no excluded id."""
    out = []
    for i in order[skip:]:
        i = int(i)
        if (all(table[k][i] == v for k, v in settings.items()) and str(table["prompt"][i]).strip()
                and image_id_of(table["image_name"][i]) not in exclude):
            out.append(i)
            if len(out) == n:
                return out
    raise ValueError(f"only {len(out)} of {n} rows fit")


def view_labels(rows: list[dict], prompts: dict[str, str], blank: set[str], see_render: bool, instruction: str) -> list[dict]:
    """Label rows for promptrec.train.lora: the pictures shown, the instruction with our prompt in it, the true prompt."""
    return [{"image_id": r["image_id"], "part": r["part"], "prompt": r["prompt"],
             "images": ["original", "render"] if see_render else ["original"],
             "instruction": instruction.format(prompt=prompts[r["image_id"]])}
            for r in rows if r["image_id"] not in blank]


def _save(image, path: Path, fmt: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    image.convert("RGB").save(tmp, fmt["format"], quality=fmt["quality"])
    tmp.replace(path)


def _path(work: Path, cfg: dict, kind: str, image_id: str) -> Path:
    return image_path(work / kind, image_id, cfg["nest"], cfg["images"]["format"].lower())


def _prompts(work: Path) -> dict[str, str]:
    out = {}
    for p in sorted((work / "prompts").glob("*.json")):
        out.update({r["image_id"]: r["joined"] for r in json.loads(p.read_text())})
    return out


def cmd_rows(cfg: dict, work: Path, device: str) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download
    from PIL import Image
    import io
    s, hub = cfg["source"], load_hub_config()
    seed = yaml.safe_load(Path(s["order_config"]).read_text())["data"]["order_seed"]
    exclude = {r["image_id"] for f in s["exclude"]
               for r in json.loads(Path(hf_hub_download(repo_id(hub, "results"), f, repo_type="dataset")).read_text())}
    fs, repo, rows, places = HfFileSystem(), repo_id(hub, "dataset"), [], {}
    names = ["image_name", "prompt", "seed", *s["settings"]]
    for part, split, n in (("train", s["split"], s["n_train"]), ("val", s["val_split"], s["n_val"])):
        table, where = {k: [] for k in names}, []
        for f in sorted(fs.glob(f"datasets/{repo}/data/{split}-*.parquet")):      # the order datasets.load_dataset gives
            with fs.open(f) as h:
                q = pq.ParquetFile(h)
                for g in range(q.num_row_groups):
                    d = q.read_row_group(g, columns=names).to_pydict()
                    where += [(f, g, k) for k in range(len(d["prompt"]))]
                    for k in names:
                        table[k] += d[k]
        order = np.random.default_rng(seed if part == "train" else s["val_seed"]).permutation(len(where))
        for i in pick_rows(table, order, s["skip"] if part == "train" else 0, n, s["settings"], exclude):
            rows.append({"image_id": image_id_of(table["image_name"][i]), "prompt": table["prompt"][i], "seed": int(table["seed"][i]), "part": part})
            places[rows[-1]["image_id"]] = where[i]
    if len(places) != len(rows):
        raise SystemExit("an image id appears twice")
    if (work / "rows.json").exists() and json.loads((work / "rows.json").read_text()) != rows:
        raise SystemExit(f"{work / 'rows.json'} differs from the rows these settings give: use another folder")
    _atomic_write_json(work / "rows.json", rows)
    todo = {}
    for i, (f, g, k) in places.items():
        if not _path(work, cfg, "original", i).exists():
            todo.setdefault((f, g), []).append((k, i))
    for n, ((f, g), items) in enumerate(sorted(todo.items())):
        with fs.open(f) as h:
            col = pq.ParquetFile(h).read_row_group(g, columns=["image"]).column("image")
        for k, i in items:
            _save(Image.open(io.BytesIO(col[k].as_py()["bytes"])), _path(work, cfg, "original", i), cfg["images"])
        log.info("pictures: block %d of %d", n + 1, len(todo))
    print(f"rows: {sum(r['part'] == 'train' for r in rows)} training, {sum(r['part'] == 'val' for r in rows)} validation")


def cmd_prompts(cfg: dict, work: Path, device: str) -> None:
    from PIL import Image
    from promptrec.experiments.recreate_test import concat_candidates, dedup_items
    from promptrec.vlm.propose import Proposer
    c, seed_cfg = cfg["prompts"], load_seed_config()
    p = yaml.safe_load(Path(c["config"]).read_text())["proposers"][c["trained"]]
    vlm = yaml.safe_load(Path(c["vlm_config"]).read_text())["vlm"]
    rows = json.loads((work / "rows.json").read_text())
    batches = [rows[i:i + c["batch"]] for i in range(0, len(rows), c["batch"])]
    todo = [b for b in batches if not (work / "prompts" / f"{b[0]['image_id']}.json").exists()]
    if not todo:
        return
    adapter = {"dir": str(work / "adapter")}        # the trained predictor's adapter, put there beforehand (no Hub access on Colab)
    prop = Proposer({**vlm, "adapter": adapter, "merge_adapter": False}, device=device)
    t0 = time.time()
    for n, b in enumerate(todo):
        images = [Image.open(_path(work, cfg, "original", r["image_id"])).convert("RGB") for r in b]
        seeds = [derive_seed(seed_cfg, "search", b[0]["image_id"], c["seed_index"] + k) for k in (0, 1)]
        ours = [dedup_items(t) for t in prop.sample_each(images, seeds[0], p["sampling"]["temperature"])]
        with prop.adapter_off():
            captions = prop.sample_each(images, seeds[1], vlm["temperature"])
        joined = [concat_candidates([[o] if o else [], [x]], c["joiner"], reuse=True)[0] for o, x in zip(ours, captions)]
        if not all(x.strip() for x in joined):
            raise SystemExit(f"empty prompt in the batch of {b[0]['image_id']}")
        _atomic_write_json(work / "prompts" / f"{b[0]['image_id']}.json",
                           [{"image_id": r["image_id"], "trained": o, "caption": x, "joined": j} for r, o, x, j in zip(b, ours, captions, joined)])
        if (n + 1) % 10 == 0 or n + 1 == len(todo):
            print(f"prompts {n + 1}/{len(todo)} batches, {(time.time() - t0) / (n + 1):.1f} s each", flush=True)


def cmd_render(cfg: dict, work: Path, device: str) -> None:
    from promptrec.gen.pipelines import Generator, is_blank, load_generator_config
    rows, prompts, f = json.loads((work / "rows.json").read_text()), _prompts(work), work / "blank.json"
    blank = json.loads(f.read_text()) if f.exists() else []
    todo = [r for r in rows if r["image_id"] in prompts and r["image_id"] not in blank and not _path(work, cfg, "render", r["image_id"]).exists()]
    if not todo:
        return
    gen, t0 = Generator(cfg["generator"], load_generator_config()[cfg["generator"]], device=device), time.time()
    for n, r in enumerate(todo):
        image = gen.render(prompts[r["image_id"]], r["seed"])
        if is_blank(image):
            blank.append(r["image_id"])
            _atomic_write_json(f, blank)
        else:
            _save(image, _path(work, cfg, "render", r["image_id"]), cfg["images"])
        if (n + 1) % cfg["log_every"] == 0 or n + 1 == len(todo):
            print(f"render {n + 1}/{len(todo)}, {(time.time() - t0) / (n + 1):.2f} s each, {len(blank)} blank", flush=True)


def cmd_labels(cfg: dict, work: Path, device: str) -> None:
    rows, prompts = json.loads((work / "rows.json").read_text()), _prompts(work)
    blank = set(json.loads((work / "blank.json").read_text())) if (work / "blank.json").exists() else set()
    missing = [r["image_id"] for r in rows if r["image_id"] not in blank
               and not (r["image_id"] in prompts and _path(work, cfg, "render", r["image_id"]).exists())]
    if missing:
        raise SystemExit(f"{len(missing)} pictures have no prompt or render yet (first: {missing[0]})")
    if len(blank) > cfg["max_blank_share"] * len(rows):
        raise SystemExit(f"{len(blank)} blank renders are too many")
    for view, v in cfg["views"].items():
        arm = yaml.safe_load(Path(v["config"]).read_text())["refine"]["arms"][v["arm"]]
        labels = view_labels(rows, prompts, blank, arm["see_render"], arm["instruction"])
        _atomic_write_json(work / cfg["labels_file"].format(view=view), labels)
        print(f"labels {view}: {len(labels)}")


def main() -> None:
    commands = {"rows": cmd_rows, "prompts": cmd_prompts, "render": cmd_render, "labels": cmd_labels}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(commands))
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = yaml.safe_load(Path(a.config).read_text())
    commands[a.command](cfg, a.root / cfg["hub_prefix"], a.device)


if __name__ == "__main__":
    main()
