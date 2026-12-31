"""Closeness in words to the prompt the user typed: each writer's stored prompts, and controls of the same length.

    python -m promptrec.analysis.word_match --out out/word_match

Reads the stored prompts from the results repo, draws nothing. Per picture every measure is averaged over the picture's
prompts: MiniLM cosine to the true prompt, F1 of the word sets, the share of the true words found and the share of the
prompt's words that are right. Differences come with bootstrap intervals over pictures.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml

CONFIG = "configs/word_match.yaml"


def words(text: str, stop: set[str]) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in stop}


def match(prompt: str, true: str, stop: set[str]) -> dict[str, float]:
    a, b = words(prompt, stop), words(true, stop)
    hit = len(a & b)
    return {"f1": 2 * hit / max(1, len(a) + len(b)), "found": hit / max(1, len(b)), "right": hit / max(1, len(a))}


def add_controls(sets: dict[str, list[list[str]]], controls: dict, joiner: str) -> dict[str, list[list[str]]]:
    """The captions with another text in front: the picture's own prompts, the next picture's, or the start of the picture's next caption."""
    out, caps = dict(sets), sets["captions"]
    for name, c in controls.items():
        front = sets[c["front"]]
        if c["of"] in ("same picture", "next picture"):
            step = int(c["of"] == "next picture")
            rows = [[front[j - step][k % len(front[j - step])] for k in range(len(caps[j]))] for j in range(len(caps))]
        elif c["of"] == "next caption":
            size = sets[c["as_long_as"]]
            rows = [[" ".join(front[j][(k + 1) % len(front[j])].split()[:max(1, len(size[j][k % len(size[j])].split()))])
                     for k in range(len(caps[j]))] for j in range(len(caps))]
        else:
            raise ValueError(f"control {name}: unknown `of` {c['of']!r}")
        out[name] = [[f + joiner + t for f, t in zip(fs, ts)] for fs, ts in zip(rows, caps)]
    return out


def scores(sets: dict[str, list[list[str]]], true: list[str], embed, stop: set[str]) -> dict[str, dict[str, np.ndarray]]:
    """set -> measure -> one value per picture (the mean over its prompts). `embed` gives one unit vector per text."""
    t, out = embed(true), {}
    for name, rows in sets.items():
        e, ends = embed([x for r in rows for x in r]), np.cumsum([0] + [len(r) for r in rows])
        m = [[match(x, true[j], stop) for x in r] for j, r in enumerate(rows)]
        out[name] = {"minilm": np.array([(e[ends[j]:ends[j + 1]] @ t[j]).mean() for j in range(len(rows))]),
                     **{k: np.array([np.mean([x[k] for x in r]) for r in m]) for k in ("f1", "found", "right")},
                     "words": np.array([np.mean([len(x.split()) for x in r]) for r in rows])}
    return out


def load(cfg: dict, root: Path) -> tuple[list[dict], dict[str, list[list[str]]]]:
    from promptrec.experiments.recreate_test import dedup_items
    rows, sets = json.loads((root / cfg["images"]).read_text()), {}
    for name, s in cfg["prompts"].items():
        sets[name] = []
        for r in rows:
            d = json.loads((root / s["path"] / f"{r['image_id']}.json").read_text())
            c = (d["prompts"] if "prompts" in d else [x["text"] for x in d["candidates"]])[:cfg["n"]]       # promptrec.experiments.writers, or older tests
            sets[name].append([dedup_items(x) for x in c] if s.get("dedup") else c)
    return rows, sets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", type=Path, help="local copy of the results repo (default: downloaded)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    from promptrec.eval.metrics import KaggleScorer
    from promptrec.eval.stats import paired_bootstrap_diff
    if a.root is None:
        from huggingface_hub import snapshot_download
        from promptrec.hub import load_hub_config, repo_id
        a.root = Path(snapshot_download(repo_id(load_hub_config(), "results"), repo_type="dataset",
                                        allow_patterns=[cfg["images"], *(f"{s['path']}/*.json" for s in cfg["prompts"].values())]))
    rows, sets = load(cfg, a.root)
    scorer = KaggleScorer(**yaml.safe_load(Path(cfg["score_config"]).read_text())["kaggle_score"])

    def embed(texts):
        e = scorer.embed(texts)
        return e / np.linalg.norm(e, axis=1, keepdims=True)
    v = scores(add_controls(sets, cfg["controls"], cfg["joiner"]), [r["prompt"] for r in rows], embed, set(cfg["stop_words"]))
    print(f"{len(rows)} pictures")
    for k, x in v.items():
        print(f"{k:15}" + " ".join(f"{m} {y.mean():.3f}" for m, y in x.items()))
    pairs = {}
    for p, q in cfg["pairs"]:
        for m in ("minilm", "f1", "found", "right"):
            d = pairs.setdefault(f"{p} - {q}", {})[m] = paired_bootstrap_diff(v[p][m], v[q][m], **cfg["bootstrap"])
            print(f"  {p} - {q}: {m} {d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "word_match.json").write_text(json.dumps({"n": len(rows), "means": {k: {m: float(y.mean()) for m, y in x.items()} for k, x in v.items()}, "pairs": pairs}, indent=1))


if __name__ == "__main__":
    main()
