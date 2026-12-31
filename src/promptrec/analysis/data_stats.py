"""Statistics of the committed selection (for the paper's Data section).

Reads only data/selection/*.parquet and writes one JSON file. Token counts use
the CLIP tokenizer (77-token limit of CLIP text encoders, including start and
end tokens) and the all-MiniLM-L6-v2 tokenizer (the competition score's model).

Usage:
  python -m promptrec.analysis.data_stats --out outputs/data_stats.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger("promptrec.data_stats")


def _describe(x) -> dict:
    x = np.asarray(x, dtype=float)
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"mean": float(x.mean()), "p05": q[0], "p25": q[1], "median": q[2], "p75": q[3],
            "p95": q[4], "max": float(x.max())}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-config", default="configs/data.yaml")
    p.add_argument("--stats-config", default="configs/analysis.yaml")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from transformers import AutoTokenizer

    sel = Path(yaml.safe_load(open(args.data_config))["paths"]["selection_dir"])
    cfg = yaml.safe_load(open(args.stats_config))["data_stats"]
    public = pd.read_parquet(sel / "public.parquet")
    own = pd.read_parquet(sel / "own_prompts.parquet")
    rows = pd.concat([public[["split", "prompt"]], own[["split", "prompt"]]], ignore_index=True)

    clip_tok = AutoTokenizer.from_pretrained(cfg["clip_tokenizer"], revision=cfg["clip_tokenizer_revision"])
    st_tok = AutoTokenizer.from_pretrained(cfg["minilm_tokenizer"], revision=cfg["minilm_tokenizer_revision"])
    prompts = rows["prompt"].tolist()
    rows["clip_tokens"] = [len(t) for t in clip_tok(prompts, add_special_tokens=True)["input_ids"]]
    rows["minilm_tokens"] = [len(t) for t in st_tok(prompts, add_special_tokens=True)["input_ids"]]
    rows["words"] = rows["prompt"].str.split().str.len()
    rows["chars"] = rows["prompt"].str.len()

    limit, st_limit = cfg["clip_max_tokens"], cfg["minilm_max_tokens"]
    out = {"per_split": {}}
    for split, g in rows.groupby("split"):
        out["per_split"][split] = {
            "n": int(len(g)),
            "words": _describe(g["words"]), "chars": _describe(g["chars"]),
            "clip_tokens": _describe(g["clip_tokens"]),
            "frac_over_clip_limit": float((g["clip_tokens"] > limit).mean()),
            "minilm_tokens": _describe(g["minilm_tokens"]),
            "frac_over_minilm_limit": float((g["minilm_tokens"] > st_limit).mean()),
        }
    out["clip_max_tokens"], out["minilm_max_tokens"] = limit, st_limit
    gen = public[public["split"] == "train"]
    out["public_train_generation"] = {
        "resolution_top": {f"{w}x{h}": int(n) for (w, h), n in gen[["width", "height"]].value_counts().head(8).items()},
        "frac_512x512": float(((gen["width"] == 512) & (gen["height"] == 512)).mean()),
        "steps": _describe(gen["step"]), "cfg": _describe(gen["cfg"]),
        "sampler_counts": {int(k): int(v) for k, v in gen["sampler"].value_counts().items()},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    log.info("written %s", args.out)


if __name__ == "__main__":
    main()
