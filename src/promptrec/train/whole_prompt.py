"""Training targets for one model that writes the whole prompt: the words a user really wrote, then a caption of the untrained model, cut to
what the generator reads. Settings: configs/whole_prompt.yaml. Work files under <root>/<hub_prefix>/; finished work is skipped.

  rows      which pictures (rows.json) and the pictures themselves (original/), from the dataset on the Hub (promptrec.train.corrector_pairs)
  pull      both from the archive made once from `rows`, and earlier captions, from the results repo
  captions  one sampled caption for every picture (captions/<first image id of the call>.json); --shard i/n: this process's calls
  labels    the targets, read by promptrec.train.lora (configs/train_whole.yaml)
  push      captions and targets to the results repo
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path

import yaml

from promptrec.experiments.rank_test import _atomic_write_json
from promptrec.seeds import derive_seed, load_seed_config
from promptrec.train.corrector_pairs import _path, cmd_rows

CONFIG = "configs/whole_prompt.yaml"
OPEN = re.compile(r"\b(a|an|the|its|his|her|their|with|of|in|on|and)( \w+)?$", re.I)       # "with a large" of "with a large, dark door"


def cut(text: str, longest: int, count) -> str:
    """The longest beginning of `text` with at most `longest` tokens that ends before a comma, semicolon or full stop and keeps
    at least half of what fits. One that may end between two adjectives (OPEN) is taken only if there is no other. If there is none at all: the
    longest one that ends before a space, without the open words at its end ("standing outdoors in a" -> "standing outdoors")."""
    text = " ".join(text.split()).strip(" ,;.")
    if count(text) <= longest:
        return text
    def heads(ends: str) -> list[str]:
        found = (text[:m.start()].strip(" ,;.") for m in reversed(list(re.finditer(ends, text))))
        return [h for h in found if h and count(h) <= longest]
    clauses = [h for h in heads(r"[,;.](?= )") if count(h) >= longest / 2]
    for head in [h for h in clauses if not OPEN.search(h)] + clauses:
        return head
    for head in heads(" "):
        while OPEN.search(head):
            head = OPEN.sub("", head).strip(" ,;.")
        if head:
            return head
    return ""


def target(user: str, caption: str, longest: int, user_share: int, joiner: str, count) -> str:
    """The user's words (at most `user_share` tokens), then as much of the caption as fits into `longest` tokens together with them.
    `count` counts without the start and end marks."""
    front = cut(user, user_share, count)
    for room in range(longest - count(front), 0, -1):          # joined texts can count a token more or less than their parts
        rest = cut(caption, room, count)
        whole = f"{front}{joiner}{rest}" if front and rest else front or rest
        if count(whole) <= longest:
            return whole
    return front


def cmd_pull(cfg: dict, work: Path, device: str) -> None:
    import tarfile
    from huggingface_hub import snapshot_download
    from promptrec.hub import load_hub_config, repo_id
    root = snapshot_download(repo_id(load_hub_config(), "results"), repo_type="dataset", local_dir=work.parent,
                             allow_patterns=[cfg["inputs"], f"{cfg['hub_prefix']}/captions/*"])
    with tarfile.open(Path(root) / cfg["inputs"]) as f:
        f.extractall(work.parent, filter="data")
    rows = json.loads((work / "rows.json").read_text())
    missing = [r["image_id"] for r in rows if not _path(work, cfg, "original", r["image_id"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} pictures are missing (first: {missing[0]})")
    print(f"{len(rows)} pictures below {work}, {len(list((work / 'captions').glob('*.json')))} finished caption calls", flush=True)


def cmd_push(cfg: dict, work: Path, device: str) -> None:
    from promptrec.hub import load_hub_config, repo_id, upload_folder_retrying
    hub = load_hub_config()
    upload_folder_retrying(hub, repo_id=repo_id(hub, "results"), repo_type="dataset", folder_path=str(work), path_in_repo=cfg["hub_prefix"],
                           allow_patterns=["captions/*.json", "labels/*.json"], commit_message=f"{cfg['hub_prefix']}: captions and targets")


def cmd_captions(cfg: dict, work: Path, device: str, shard: str = "1/1") -> None:
    from PIL import Image
    from promptrec.vlm.propose import Proposer
    c, seeds, rows = cfg["caption"], load_seed_config(), json.loads((work / "rows.json").read_text())
    vlm = yaml.safe_load(Path(c["vlm_config"]).read_text())["vlm"]
    calls = [rows[i:i + c["batch"]] for i in range(0, len(rows), c["batch"])]
    i, n = map(int, shard.split("/"))
    if not 1 <= i <= n:
        raise SystemExit(f"shard {shard}: i/n with 1 <= i <= n")
    todo = [b for b in calls[i - 1::n] if not (work / "captions" / f"{b[0]['image_id']}.json").exists()]
    if not todo:
        return
    writer, t0 = Proposer(vlm, device=device), time.time()
    for n, b in enumerate(todo):
        first = b[0]["image_id"]
        images = [Image.open(_path(work, cfg, "original", r["image_id"])).convert("RGB") for r in b]
        for again in range(c["tries"]):                     # an empty caption: the whole call once more, from another seed
            texts = writer.sample_each(images, derive_seed(seeds, "search", f"{first}|{again}" if again else first, c["seed_index"]), vlm["temperature"])
            if all(t.strip() for t in texts):
                break
        else:
            raise SystemExit(f"empty caption in the call of {first}, {c['tries']} times")
        _atomic_write_json(work / "captions" / f"{first}.json", {r["image_id"]: t for r, t in zip(b, texts, strict=True)})
        if (n + 1) % 10 == 0 or n + 1 == len(todo):
            print(f"captions {n + 1}/{len(todo)} calls, {(time.time() - t0) / (n + 1):.1f} s each", flush=True)


def cmd_labels(cfg: dict, work: Path, device: str) -> None:
    import numpy as np
    from transformers import CLIPTokenizer
    from promptrec.gen.pipelines import load_generator_config
    t, rows, captions = cfg["target"], json.loads((work / "rows.json").read_text()), {}
    for p in sorted((work / "captions").glob("*.json")):
        captions.update(json.loads(p.read_text()))
    missing = [r["image_id"] for r in rows if r["image_id"] not in captions]
    if missing:
        raise SystemExit(f"{len(missing)} pictures have no caption yet (first: {missing[0]})")
    spec = load_generator_config()[t["generator"]]
    tok = CLIPTokenizer.from_pretrained(spec["model"], revision=spec["revision"], subfolder="tokenizer")

    def count(text: str) -> int:
        return len(tok(text, truncation=False)["input_ids"]) - 2
    instruction = yaml.safe_load(Path(cfg["caption"]["vlm_config"]).read_text())["vlm"]["instruction"]
    out = [{"image_id": r["image_id"], "part": r["part"], "images": ["original"], "instruction": instruction,
            "prompt": target(r["prompt"], captions[r["image_id"]], t["longest"] - 2, t["user_share"], t["joiner"], count)} for r in rows]
    n = np.array([count(x["prompt"]) + 2 for x in out])
    if n.max() > t["longest"] or not all(x["prompt"] for x in out):
        raise SystemExit("a target is empty or longer than the generator reads")
    _atomic_write_json(work / t["labels_file"], out)
    print(f"labels: {len(out)}, tokens a target: median {np.median(n):.0f}, from {n.min()} to {n.max()}")


def main() -> None:
    commands = {"rows": cmd_rows, "pull": cmd_pull, "captions": cmd_captions, "labels": cmd_labels, "push": cmd_push}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(commands))
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard", default="1/1", help="captions, i/n: this process's part of the calls")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = yaml.safe_load(Path(a.config).read_text())
    commands[a.command](cfg, a.root / cfg["hub_prefix"], a.device, *([a.shard] if a.command == "captions" else []))


if __name__ == "__main__":
    main()
