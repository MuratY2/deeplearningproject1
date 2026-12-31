"""Text-only reference scores for the competition metric (no image used).

  constant  the single training prompt with the highest mean score against all
            training prompts, predicted for every test image. Any real method
            must beat this floor.

Reports the mean competition score on each evaluation split with a bootstrap
interval. Usage:
  python -m promptrec.analysis.text_baselines --out outputs/text_baselines.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from promptrec.eval.metrics import KaggleScorer
from promptrec.eval.stats import bootstrap_mean

log = logging.getLogger("promptrec.text_baselines")


def best_constant(train_emb: np.ndarray) -> int:
    """Index of the row with the highest mean cosine to all rows (rows are L2-normalised)."""
    m = train_emb.mean(axis=0)
    return int(np.argmax(train_emb @ m))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-config", default="configs/data.yaml")
    p.add_argument("--eval-config", default="configs/eval.yaml")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    sel = Path(yaml.safe_load(open(args.data_config))["paths"]["selection_dir"])
    ecfg = yaml.safe_load(open(args.eval_config))
    public = pd.read_parquet(sel / "public.parquet")
    own = pd.read_parquet(sel / "own_prompts.parquet")
    scorer = KaggleScorer(**ecfg["kaggle_score"], device=args.device)

    train = public.loc[public["split"] == "train", "prompt"].tolist()
    train_emb = scorer.embed(train)
    train_emb /= np.linalg.norm(train_emb, axis=1, keepdims=True)
    const = train[best_constant(train_emb)]
    log.info("best constant prompt: %r", const)

    out = {"constant_prompt": const, "scores": {}}
    evals = {"validation": public, "test": public, "own_test": own}
    for split, df in evals.items():
        ref = df.loc[df["split"] == split, "prompt"].tolist()
        s = scorer.score([const] * len(ref), ref)
        out["scores"][split] = bootstrap_mean(s, **ecfg["bootstrap"])
        log.info("%s: %.4f", split, out["scores"][split]["mean"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
