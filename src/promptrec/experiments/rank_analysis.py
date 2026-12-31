"""Follow-up analysis of test 2 (CPU only; reads the rank_test work folder).

Everything here is EXPLORATORY: the pre-registered rule of test 2 is decided
by `rank_test report`. This module asks three questions the first report
raised:

  1. text   Does a ranker pick candidates whose WORDING is closer to the true
            prompt? Target: all-MiniLM-L6-v2 cosine to the true prompt (the
            Kaggle score). The denoising loss ranked the true prompt above
            ~87% of candidates, while the render truth ranked it at ~53%.
  2. noise  How much of the render truth's spread between candidates is real
            and how much is seed noise (variance decomposition with the two
            eval seeds), and how similar the candidates are to each other.
  3. combo  Does the average of the CLIP-text and denoising-loss ranks beat
            each alone (a free + a cheap signal)?

  python -m promptrec.experiments.rank_analysis --root /kaggle/working
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from promptrec.eval.stats import bootstrap_mean, paired_bootstrap_diff
from promptrec.experiments.rank_test import load_config, per_image_stats

log = logging.getLogger("promptrec.rank_analysis")

RANKERS = ("random", "vlm_logprob", "clip_text", "dloss", "turbo_render", "sd15_render")


def add_combo(df: pd.DataFrame, a: str, b: str, name: str) -> pd.DataFrame:
    """Mean of the per-image ranks of a and b (VLM candidates only; the true prompt gets NaN)."""
    df = df.copy()
    df[name] = np.nan
    m = ~df["is_true_prompt"]
    ranks = df[m].groupby("image_id")[[a, b]].rank()
    df.loc[m, name] = ranks.mean(axis=1)
    return df


def noise_decomposition(df: pd.DataFrame, e0: str, e1: str) -> dict:
    """Per image: variance of the candidates' true quality vs the seed noise in the 2-seed truth.

    With x_k = q + n_k (k = 0, 1, independent noise), var_seed = mean (x0 - x1)^2 / 2 per candidate,
    and var(q) = var(mean of x) - var_seed / 2.
    """
    rows = []
    for iid, g in df[~df["is_true_prompt"]].groupby("image_id"):
        x0, x1 = g[e0].to_numpy(), g[e1].to_numpy()
        var_seed = float(np.mean((x0 - x1) ** 2) / 2)
        var_mean = float(np.var((x0 + x1) / 2, ddof=1))
        var_q = var_mean - var_seed / 2
        rows.append({"image_id": iid, "var_seed": var_seed, "var_truth": var_mean, "var_quality": var_q,
                     "real_share": var_q / var_mean if var_mean > 0 else np.nan})
    return pd.DataFrame(rows)


def winners_curse(df: pd.DataFrame, ns: list[int], draws: int, seed: int) -> pd.DataFrame:
    """Best-of-N selection by ONE render on the search seed, as fixed-seed prompt search does.

    For each image and N, draws N candidates `draws` times, picks the best by `clip_search0`, and
    records the score on the search seed (what such a method reports) and on the eval seeds (the
    real, fresh-seed quality). Returns one row per N with the means and the gain over a random pick.
    """
    rng = np.random.default_rng(seed)
    v = df[~df["is_true_prompt"]].copy()
    v["fresh"] = (v["clip_eval0"] + v["clip_eval1"]) / 2
    rows = []
    for n in ns:
        rep, fr, base = [], [], []
        for _, g in v.groupby("image_id"):
            s0, f = g["clip_search0"].to_numpy(), g["fresh"].to_numpy()
            for _ in range(draws):
                idx = rng.choice(len(g), size=n, replace=False)
                j = idx[np.argmax(s0[idx])]
                rep.append(s0[j]); fr.append(f[j]); base.append(f.mean())
        rows.append({"n": n, "reported": float(np.mean(rep)), "fresh": float(np.mean(fr)),
                     "inflation": float(np.mean(rep) - np.mean(fr)), "real_gain": float(np.mean(fr) - np.mean(base))})
    return pd.DataFrame(rows)


def text_scores(df: pd.DataFrame, cands: dict, images: list[dict], scorer) -> pd.DataFrame:
    """Adds `text_sim` (MiniLM cosine of each candidate to the true prompt) and per-image diversity."""
    true = {r["image_id"]: r["prompt"] for r in images}
    df = df.copy()
    df["text_sim"] = np.nan
    div = {}
    for iid, cs in cands.items():
        texts = [c["text"] for c in cs]
        emb = scorer.embed(texts + [true[iid]])
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        sims = emb[:-1] @ emb[-1]
        for c, s in zip(cs, sims):
            df.loc[(df["image_id"] == iid) & (df["idx"] == c["idx"]), "text_sim"] = float(s)
        vlm = np.array([i for i, c in enumerate(cs) if not c["is_true_prompt"]])
        e = emb[vlm]
        pair = e @ e.T
        div[iid] = float(pair[np.triu_indices(len(vlm), 1)].mean())
    df["candidate_pairwise_sim"] = df["image_id"].map(div)
    return df


def _fmt(d: dict, f: str) -> str:
    return f"{d['mean']:{f}} [{d['low']:{f}}, {d['high']:{f}}]"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/rank_test.yaml")
    ap.add_argument("--root", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    work = Path(args.root) / cfg["hub_prefix"]
    with open("configs/eval.yaml") as f:
        ev = yaml.safe_load(f)
    boot = {k: ev["bootstrap"][k] for k in ("n_resamples", "confidence", "seed")}
    df = pd.read_csv(work / "scores.csv")
    images = json.loads((work / "images.json").read_text())
    cands = {r["image_id"]: json.loads((work / "candidates" / f"{r['image_id']}.json").read_text())["candidates"]
             for r in images}

    from promptrec.eval.metrics import KaggleScorer
    ks = ev["kaggle_score"]
    scorer = KaggleScorer(ks["model"], ks["revision"], ks["batch_size"], device=args.device)
    df = text_scores(df, cands, images, scorer)
    df = add_combo(df, "clip_text", "dloss", "combo_cliptext_dloss")
    df.to_csv(work / "analysis_scores.csv", index=False)

    lines = ["EXPLORATORY (not pre-registered)", ""]
    # 1. text
    rankers = list(RANKERS) + ["combo_cliptext_dloss"]
    st = per_image_stats(df.assign(truth=df["text_sim"]), rankers)
    lines.append("1. target = MiniLM cosine to the true prompt (wording)")
    lines.append("ranker | spearman [95% CI] | top-1 text gain [95% CI]")
    wide = st.pivot(index="image_id", columns="ranker", values="spearman")
    for r in rankers:
        s = bootstrap_mean(st[st.ranker == r]["spearman"].dropna().to_numpy(), **boot)
        g = bootstrap_mean(st[st.ranker == r]["top1_gain"].to_numpy(), **boot)
        lines.append(f"{r} | {_fmt(s, '+.3f')} | {_fmt(g, '+.4f')}")
    both = wide[["dloss", "clip_text"]].dropna()
    lines.append("dloss - clip_text (spearman, text target) | "
                 + _fmt(paired_bootstrap_diff(both["dloss"].to_numpy(), both["clip_text"].to_numpy(), **boot), "+.3f"))
    vlm = df[~df["is_true_prompt"]]
    lines.append(f"mean MiniLM similarity of the VLM candidates to the true prompt: {vlm['text_sim'].mean():.3f}")
    lines.append("")
    # 2. noise
    nd = noise_decomposition(df, "clip_eval0", "clip_eval1")
    lines.append("2. render truth: real differences between candidates vs seed noise (per image, then mean)")
    lines.append(f"seed noise sd {np.sqrt(nd['var_seed']).mean():.4f} | sd of the 2-seed truth across candidates "
                 f"{np.sqrt(nd['var_truth']).mean():.4f} | share of that variance that is real "
                 f"{nd['real_share'].clip(lower=0).mean():.0%} (median {nd['real_share'].clip(lower=0).median():.0%})")
    lines.append(f"candidates' mean pairwise MiniLM similarity: {vlm.groupby('image_id')['candidate_pairwise_sim'].first().mean():.3f}")
    lines.append("")
    # 3. combo on the render truth
    st2 = per_image_stats(df, ["clip_text", "dloss", "combo_cliptext_dloss", "sd15_render"])
    w2 = {m: st2.pivot(index="image_id", columns="ranker", values=m) for m in ("spearman", "top1_gain")}
    lines.append("3. combo = mean rank of clip_text and dloss, target = render truth")
    for m, f in (("spearman", "+.3f"), ("top1_gain", "+.4f")):
        w = w2[m]
        lines.append(f"{m}: combo {_fmt(bootstrap_mean(w['combo_cliptext_dloss'].dropna().to_numpy(), **boot), f)}")
        for ref in ("clip_text", "dloss", "sd15_render"):
            b = w[["combo_cliptext_dloss", ref]].dropna()
            lines.append(f"  combo - {ref}: "
                         + _fmt(paired_bootstrap_diff(b.iloc[:, 0].to_numpy(), b.iloc[:, 1].to_numpy(), **boot), f))
    # 4. winner's curse of fixed-seed search
    wc = winners_curse(df, [1, 2, 4, 8, 16, 32], draws=200, seed=0)
    lines += ["", "4. best of N candidates picked by one render on the search seed (fixed-seed search)",
              "N | reported (search seed) | real (fresh seeds) | inflation | real gain over a random pick"]
    lines += [f"{r.n} | {r.reported:.4f} | {r.fresh:.4f} | {r.inflation:+.4f} | {r.real_gain:+.4f}" for r in wc.itertuples()]
    text = "\n".join(lines)
    (work / "analysis.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
