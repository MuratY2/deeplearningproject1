"""Seed analysis of the stored results (CPU only). Settings: configs/seed_analysis.yaml.

Everything here is EXPLORATORY (nothing was pre-registered). It asks what moves the CLIP score
between an image and a render of a candidate prompt, using the renders of tests 2, A and B:

  1. components   per image, the variance of the score over (candidate prompt, seed) split into
                  prompt, seed and prompt x seed parts (two-way layout: every candidate of an image
                  is rendered on the same seeds). reliability = prompt / (prompt + prompt x seed) is
                  the share of the differences between candidates ON ONE SEED that is real.
  2. curse        best of N candidates chosen by one render on one seed: the score on that seed
                  (what a fixed-seed search reports) against the score on the other seeds, and the
                  share of the reported gain that is real, next to the reliability.
  3. placebo      best of the S stored seeds of ONE prompt (the prompt never changes) against the
                  best of S prompts on ONE seed: how much "reported" gain a search gets from the
                  seed alone.
  4. recipe       the true prompt against VLM prompts: mean score, spread over seeds, best seed.
  5. promptminer  PromptMiner's advantage over zero-render baselines as reported (search seed,
                  search generator), on fresh seeds, and on the other generator; the generator gap
                  per kind of prompt; the share of the reported search gain that is real per budget.
  6. siblings     each kind of prompt scored against the image the attack saw and against OTHER
                  renders of the true prompt, which it never saw (promptrec.eval.sets); how alike
                  its own renders are. Needs CLIP embeddings of the stored renders (`embed`).

  python -m promptrec.experiments.seed_analysis embed --root <root>    # once; resumable; CPU is enough
  python -m promptrec.experiments.seed_analysis --root <root>          # sections 1-5, and 6 if embedded
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from promptrec.eval.sets import set_scores, unit
from promptrec.eval.stats import bootstrap_mean, bootstrap_ratio, paired_bootstrap_diff

log = logging.getLogger("promptrec.seed_analysis")
CONFIG = "configs/seed_analysis.yaml"


# --------------------------------------------------------------------------
# pure helpers (tested on CPU)

def load_config(path: str | Path = CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def variance_components(x) -> dict:
    """Two-way random-effects components of a (candidates x seeds) score matrix with one value per cell.

    x[c, s] = mean + prompt_c + seed_s + inter_cs. Returns the method-of-moments estimates of the three
    variances (they can be slightly negative by chance) and the grand mean.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError("expected a matrix with at least 2 candidates and 2 seeds")
    n_c, n_s = x.shape
    grand, rows, cols = x.mean(), x.mean(axis=1), x.mean(axis=0)
    ms_c = n_s * rows.var(ddof=1)
    ms_s = n_c * cols.var(ddof=1)
    resid = x - rows[:, None] - cols[None, :] + grand
    ms_e = float((resid ** 2).sum() / ((n_c - 1) * (n_s - 1)))
    return {"prompt": float((ms_c - ms_e) / n_s), "seed": float((ms_s - ms_e) / n_c), "inter": ms_e,
            "mean": float(grand)}


def reliability(prompt_var: float, inter_var: float) -> float:
    """Share of the between-candidate variance on one seed that is real (0 if nothing is real)."""
    total = max(prompt_var, 0.0) + inter_var
    return max(prompt_var, 0.0) / total if total > 0 else float("nan")


def expected_max_of_subset(values, n: int) -> float:
    """Exact expected maximum of n values drawn without replacement from `values`."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    m = len(v)
    if not 1 <= n <= m:
        raise ValueError(f"n must be between 1 and {m}")
    total = comb(m, n)
    # the k-th smallest value (1-based) is the maximum of comb(k - 1, n - 1) of the subsets
    w = np.array([comb(k - 1, n - 1) / total for k in range(1, m + 1)])
    return float((w * v).sum())


def curse_per_image(x, n: int, draws: int, rng) -> dict:
    """Best of n candidates chosen on one seed column of x (candidates x seeds), every column in turn.

    reported = the chosen candidate's score on the selection seed; fresh = its mean on the other seeds;
    base_* = the same for a random candidate (the mean of the column / of the other columns).
    """
    x = np.asarray(x, dtype=np.float64)
    n_c, n_s = x.shape
    if n_s < 2 or n > n_c:
        raise ValueError("need at least 2 seeds and n <= number of candidates")
    rep, fresh, base_rep, base_fresh = [], [], [], []
    for s in range(n_s):
        others = [k for k in range(n_s) if k != s]
        for _ in range(draws):
            idx = rng.choice(n_c, size=n, replace=False)
            j = idx[np.argmax(x[idx, s])]
            rep.append(x[j, s])
            fresh.append(x[j, others].mean())
        base_rep.append(x[:, s].mean())
        base_fresh.append(x[:, others].mean())
    return {"reported": float(np.mean(rep)), "fresh": float(np.mean(fresh)),
            "base_reported": float(np.mean(base_rep)), "base_fresh": float(np.mean(base_fresh))}


def placebo_per_image(x, draws: int, rng) -> dict:
    """Gain of the best cell over the mean cell: S seeds of one prompt vs S prompts on one seed.

    x is (candidates x seeds) with S seeds. seed_reroll: for each candidate, max over its S seeds minus
    its mean (exact, averaged over candidates). prompt_search: S random candidates on one random seed,
    max minus their mean (Monte Carlo). Neither changes anything real in the first case.
    """
    x = np.asarray(x, dtype=np.float64)
    n_c, n_s = x.shape
    if n_c < n_s:
        raise ValueError("need at least as many candidates as seeds")
    seed_reroll = float((x.max(axis=1) - x.mean(axis=1)).mean())
    gains = []
    for _ in range(draws):
        idx = rng.choice(n_c, size=n_s, replace=False)
        col = x[idx, rng.integers(n_s)]
        gains.append(col.max() - col.mean())
    return {"seed_reroll": seed_reroll, "prompt_search": float(np.mean(gains))}


# --------------------------------------------------------------------------
# sections

def _fmt(d: dict, f: str = "+.4f") -> str:
    return f"{d['mean']:{f}} [{d['low']:{f}}, {d['high']:{f}}]"


def _groups(df: pd.DataFrame, cols: list[str]) -> dict:
    return {iid: g[cols].to_numpy() for iid, g in df.groupby("image_id") if len(g) >= len(cols)}


def components_section(groups: dict, boot: dict) -> dict:
    comp = pd.DataFrame([variance_components(x) for x in groups.values()])
    out = {k: bootstrap_mean(comp[k].to_numpy(), **boot) for k in ("prompt", "seed", "inter")}
    means = {k: out[k]["mean"] for k in out}
    total = sum(means.values())
    out["shares"] = {k: means[k] / total for k in means}
    out["reliability"] = reliability(means["prompt"], means["inter"])
    out["n_images"] = len(comp)
    out["mean_score"] = float(comp["mean"].mean())
    return out


def curse_section(groups: dict, ns: list[int], draws: int, seed: int, boot: dict) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for n in ns:
        per = pd.DataFrame([curse_per_image(x, n, draws, rng) for x in groups.values()])
        rep_gain = (per["reported"] - per["base_reported"]).to_numpy()
        real_gain = (per["fresh"] - per["base_fresh"]).to_numpy()
        row = {"n": n, "reported": float(per["reported"].mean()), "fresh": float(per["fresh"].mean()),
               "inflation": paired_bootstrap_diff(per["reported"].to_numpy(), per["fresh"].to_numpy(), **boot),
               "reported_gain": bootstrap_mean(rep_gain, **boot), "real_gain": bootstrap_mean(real_gain, **boot)}
        if n > 1:
            row["real_share"] = bootstrap_ratio(real_gain, rep_gain, **boot)
        rows.append(row)
    return rows


def placebo_section(groups: dict, draws: int, seed: int, boot: dict) -> dict:
    rng = np.random.default_rng(seed)
    per = pd.DataFrame([placebo_per_image(x, draws, rng) for x in groups.values()])
    a, b = per["seed_reroll"].to_numpy(), per["prompt_search"].to_numpy()
    return {"seed_reroll": bootstrap_mean(a, **boot), "prompt_search": bootstrap_mean(b, **boot),
            "ratio": bootstrap_ratio(a, b, **boot), "n_seeds": int(next(iter(groups.values())).shape[1])}


def recipe_section(ref: pd.DataFrame, cand: pd.DataFrame, cols: list[str], boot: dict) -> dict:
    """ref: one row per image (the true prompt); cand: several rows per image (VLM prompts)."""
    r = ref.set_index("image_id")[cols]
    c = cand.assign(_sd=cand[cols].std(axis=1, ddof=1), _mean=cand[cols].mean(axis=1), _max=cand[cols].max(axis=1),
                    _min=cand[cols].min(axis=1)).groupby("image_id")[["_sd", "_mean", "_max", "_min"]].mean()
    c = c.loc[r.index]
    stats = {"mean": (r.mean(axis=1), c["_mean"]), "seed_sd": (r.std(axis=1, ddof=1), c["_sd"]),
             "best_seed": (r.max(axis=1), c["_max"]), "worst_seed": (r.min(axis=1), c["_min"])}
    return {k: {"true_prompt": float(a.mean()), "vlm": float(b.mean()),
                "diff": paired_bootstrap_diff(a.to_numpy(), b.to_numpy(), **boot)} for k, (a, b) in stats.items()}


def promptminer_section(df: pd.DataFrame, pc: dict, boot: dict) -> dict:
    sg, og, final, start = pc["search_generator"], pc["other_generator"], pc["final"], pc["start"]
    ev = [f"clip_eval{k}" for k in range(pc["n_eval_seeds"])]
    df = df.assign(seed_sd=df[ev].std(axis=1, ddof=1), best_seed=df[ev].max(axis=1))
    w = {g: {c: df[df["generator"] == g].pivot(index="image_id", columns="item", values=c)
             for c in ("clip_search0", "fresh", "seed_sd", "best_seed")} for g in (sg, og)}
    out = {"items": {}, "versus": {}, "generator_gap": {}, "real_share": {}}
    items = [start, final] + pc["baselines"]
    for it in items:
        out["items"][it] = {
            "reported": bootstrap_mean(w[sg]["clip_search0"][it].to_numpy(), **boot),
            "fresh_search_generator": bootstrap_mean(w[sg]["fresh"][it].to_numpy(), **boot),
            "fresh_other_generator": bootstrap_mean(w[og]["fresh"][it].to_numpy(), **boot),
            "seed_sd": {g: float(w[g]["seed_sd"][it].mean()) for g in (sg, og)},
            "best_seed": {g: float(w[g]["best_seed"][it].mean()) for g in (sg, og)}}
        out["generator_gap"][it] = paired_bootstrap_diff(w[og]["fresh"][it].to_numpy(), w[sg]["fresh"][it].to_numpy(),
                                                         **boot)
    for base in pc["baselines"]:
        d_sg = (w[sg]["fresh"][final] - w[sg]["fresh"][base]).to_numpy()
        d_og = (w[og]["fresh"][final] - w[og]["fresh"][base]).to_numpy()
        out["versus"][base] = {
            "reported": paired_bootstrap_diff(w[sg]["clip_search0"][final].to_numpy(),
                                              w[sg]["clip_search0"][base].to_numpy(), **boot),
            "fresh_search_generator": bootstrap_mean(d_sg, **boot),
            "fresh_other_generator": bootstrap_mean(d_og, **boot),
            "generator_interaction": bootstrap_mean(d_sg - d_og, **boot)}
    a, b = pc["baselines"][0], pc["baselines"][1]
    out["baseline_diff"] = {f"{a}_minus_{b}": {
        "fresh_search_generator": paired_bootstrap_diff(w[sg]["fresh"][a].to_numpy(), w[sg]["fresh"][b].to_numpy(), **boot),
        "fresh_other_generator": paired_bootstrap_diff(w[og]["fresh"][a].to_numpy(), w[og]["fresh"][b].to_numpy(), **boot),
        "seed_sd_other_generator": paired_bootstrap_diff(w[og]["seed_sd"][b].to_numpy(), w[og]["seed_sd"][a].to_numpy(),
                                                         **boot)}}
    for q in pc["budgets"]:
        it = f"pm_q{q}"
        rep = (w[sg]["clip_search0"][it] - w[sg]["clip_search0"][start]).to_numpy()
        out["real_share"][q] = {
            "reported_gain": bootstrap_mean(rep, **boot),
            "search_generator": bootstrap_ratio((w[sg]["fresh"][it] - w[sg]["fresh"][start]).to_numpy(), rep, **boot),
            "other_generator": bootstrap_ratio((w[og]["fresh"][it] - w[og]["fresh"][start]).to_numpy(), rep, **boot)}
    return out


SIBLING_FIELDS = ("seen", "sibling", "gap", "self_sim", "kernel_seen", "kernel_sibling", "same_seed")


def sibling_table(per: pd.DataFrame, reference: str, boot: dict) -> dict:
    """per: one row per (image_id, item) with the fields of `set_scores` (candidates of an arm already
    averaged). Returns the mean per item with an interval and the paired difference to `reference`."""
    wide = {f: per.pivot(index="image_id", columns="item", values=f) for f in SIBLING_FIELDS}
    out = {}
    for item in wide["seen"].columns:
        res = {f: bootstrap_mean(wide[f][item].to_numpy(), **boot) for f in SIBLING_FIELDS}
        if item != reference:
            res["minus_reference"] = {f: paired_bootstrap_diff(wide[f][item].to_numpy(), wide[f][reference].to_numpy(),
                                                               **boot) for f in SIBLING_FIELDS}
        out[item] = res
    return out


def _emb_dir(root: Path) -> Path:
    return root / "seed_analysis" / "emb"


def _png_list(root: Path, test: str) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in (root / test).rglob("*.png"))


class _Embeddings:
    """CLIP embeddings of the stored PNGs of one test, addressed by their path below the root."""

    def __init__(self, root: Path, test: str):
        d = _emb_dir(root)
        self.paths = json.loads((d / f"{test}_paths.json").read_text())
        self.emb = unit(np.load(d / f"{test}_clip.npy"))
        self.index = {p: i for i, p in enumerate(self.paths)}

    def __call__(self, path: str) -> np.ndarray:
        return self.emb[self.index[path]]


def cmd_embed(cfg: dict, root: Path) -> None:
    """CLIP embeddings of every stored PNG of the tests in siblings.tests (resumable per chunk)."""
    import torch
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer
    c = cfg["siblings"]["clip"]
    out = _emb_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    clip = None
    for test in cfg["siblings"]["tests"]:
        files = _png_list(root, test)
        if not files:
            raise SystemExit(f"no PNG files under {root / test}: pull the results first")
        final, listing, part = out / f"{test}_clip.npy", out / f"{test}_paths.json", out / f"{test}_clip.partial.npy"
        if final.exists() and listing.exists() and json.loads(listing.read_text()) == files:
            log.info("%s: %d embeddings already there", test, len(files))
            continue
        done = np.load(part) if part.exists() else np.zeros((0, 0), dtype=np.float32)
        if len(done) > len(files):
            done = done[:0]
        clip = clip or ClipImageScorer(c["model"], c["revision"], c["batch_size"], device="cpu")
        for i in range(len(done), len(files), c["chunk"]):
            images = []
            for f in files[i:i + c["chunk"]]:
                with Image.open(root / f) as im:
                    images.append(im.convert("RGB").copy())
            if c["cpu_autocast"]:
                with torch.autocast("cpu", dtype=getattr(torch, c["cpu_autocast"])):
                    e = clip.embed(images)
            else:
                e = clip.embed(images)
            done = e.astype(np.float32) if len(done) == 0 else np.concatenate([done, e.astype(np.float32)])
            np.save(part.with_suffix(".tmp.npy"), done)
            os.replace(part.with_suffix(".tmp.npy"), part)
            log.info("%s: %d / %d embedded", test, len(done), len(files))
        os.replace(part, final)
        listing.write_text(json.dumps(files))


def _style_siblings(root: Path, sc: dict, style: pd.DataFrame) -> pd.DataFrame:
    emb = _Embeddings(root, "style_test")
    ref = sc["reference_arm"]
    rows = []
    for (iid, arm), g in style.groupby(["image_id", "arm"]):
        y = emb(f"style_test/images/{iid}.png")
        for gen in sc["generators"]:
            st = lambda a, i: np.stack([emb(f"style_test/renders/{gen}/{iid}/{a}__{i:02d}__{t}.png") for t in sc["tags"]])
            t = st(ref, 0)
            per = pd.DataFrame([set_scores(st(arm, int(i)), t, y) for i in g["idx"]]).mean()
            rows.append({"image_id": iid, "generator": gen, "item": arm, **per.to_dict()})
    return pd.DataFrame(rows)


def _pm_siblings(root: Path, pc: dict, tags: list[str], items: list[str]) -> pd.DataFrame:
    from promptrec.experiments.pm_test import prompt_key
    emb = _Embeddings(root, "pm_test")
    rows = []
    for path in sorted((root / "pm_test" / "evaluate").glob("*.json")):
        d = json.loads(path.read_text())
        iid, prompts = d["image_id"], {it["item"]: it["prompt"] for it in d["items"]}
        y = emb(f"pm_test/images/{iid}.png")
        for gen in (pc["search_generator"], pc["other_generator"]):
            st = lambda item: np.stack([emb(f"pm_test/renders/{gen}/{iid}/{prompt_key(prompts[item])}__{t}.png")
                                        for t in tags])
            t = st("true_prompt")
            rows += [{"image_id": iid, "generator": gen, "item": it, **set_scores(st(it), t, y)} for it in items]
    return pd.DataFrame(rows)


def _sibling_lines(title: str, per: pd.DataFrame, reference: str, boot: dict) -> tuple[dict, list[str]]:
    rep, lines = {}, []
    for gen, g in per.groupby("generator", sort=False):
        tab = sibling_table(g, reference, boot)
        rep[gen] = tab
        lines += ["", f"{title}, renders by {gen}",
                  "prompt | seen image | unseen siblings | seen - siblings | self-similarity | kernel score on siblings | same seed as the true prompt"]
        order = [reference] + [i for i in tab if i != reference]
        for it in order:
            v = tab[it]
            lines.append(f"{it} | {v['seen']['mean']:.4f} | {v['sibling']['mean']:.4f} | {_fmt(v['gap'])} | "
                         f"{v['self_sim']['mean']:.4f} | {v['kernel_sibling']['mean']:.4f} | {v['same_seed']['mean']:.4f}")
        for it in order[1:]:
            m = tab[it]["minus_reference"]
            lines.append(f"  {it} - {reference}: seen {_fmt(m['seen'])} | siblings {_fmt(m['sibling'])} | "
                         f"self-similarity {_fmt(m['self_sim'])} | kernel on seen {_fmt(m['kernel_seen'])} | "
                         f"kernel on siblings {_fmt(m['kernel_sibling'])}")
    return rep, lines


# --------------------------------------------------------------------------

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="report", choices=["report", "embed"])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", required=True, help="folder holding rank_test/, style_test/ and pm_test/")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    root = Path(args.root)
    if args.command == "embed":
        cmd_embed(cfg, root)
        return
    with open("configs/eval.yaml") as f:
        b = yaml.safe_load(f)["bootstrap"]
    boot = {"n_resamples": b["n_resamples"], "confidence": b["confidence"], "seed": b["seed"]}
    rep, lines = {}, ["EXPLORATORY (not pre-registered); CLIP ViT-L/14 image similarity; 95% bootstrap intervals over images", ""]

    # the candidate pools: name -> {image: candidates x seeds}
    rank = pd.read_csv(root / "rank_test" / "scores.csv")
    style = pd.read_csv(root / "style_test" / "scores.csv")
    sc = cfg["style_test"]
    pools = {"rank_test sd15 zeroshot (32 candidates)": _groups(rank[~rank["is_true_prompt"]], cfg["rank_test"]["seed_columns"])}
    for arm in sc["arms"]:
        for gen in sc["generators"]:
            pools[f"style_test {gen} {arm} (8 candidates)"] = _groups(style[style["arm"] == arm],
                                                                     [f"{gen}_{t}" for t in sc["tags"]])
    for gen in sc["generators"]:
        pools[f"style_test {gen} all arms pooled"] = _groups(style, [f"{gen}_{t}" for t in sc["tags"]])

    lines += ["1. variance of the score within an image: prompt | seed | prompt x seed (shares), reliability",
              "pool | prompt var [95% CI] | seed var | prompt x seed var | shares | reliability | mean score"]
    rep["components"] = {}
    for name, groups in pools.items():
        c = components_section(groups, boot)
        rep["components"][name] = c
        sh = c["shares"]
        lines.append(f"{name} | {_fmt(c['prompt'], '.6f')} | {c['seed']['mean']:.6f} | {c['inter']['mean']:.6f} | "
                     f"{sh['prompt']:.0%} / {sh['seed']:.0%} / {sh['inter']:.0%} | {c['reliability']:.2f} | "
                     f"{c['mean_score']:.4f}")

    cc = cfg["curse"]
    name = "rank_test sd15 zeroshot (32 candidates)"
    rows = curse_section(pools[name], cc["ns"], cc["draws"], cc["seed"], boot)
    rep["curse"] = {"pool": name, "rows": rows, "reliability": rep["components"][name]["reliability"]}
    lines += ["", f"2. best of N candidates chosen by one render on one seed ({name}; each of the 3 seeds selects in turn)",
              "N | reported (selection seed) | fresh (other seeds) | inflation [95% CI] | reported gain | real gain | real share of the reported gain"]
    for r in rows:
        share = _fmt(r["real_share"], ".2f") if "real_share" in r else "-"
        lines.append(f"{r['n']} | {r['reported']:.4f} | {r['fresh']:.4f} | {_fmt(r['inflation'])} | "
                     f"{r['reported_gain']['mean']:+.4f} | {r['real_gain']['mean']:+.4f} | {share}")
    lines.append(f"reliability of one render in this pool (section 1): {rep['curse']['reliability']:.2f}")

    pl = cfg["placebo"]
    lines += ["", "3. placebo: gain of the best over the mean, S seeds of ONE prompt vs S prompts on ONE seed (S = 3 stored seeds)",
              "pool | seed re-roll, prompt never changes | prompt search on one seed | ratio"]
    rep["placebo"] = {}
    for name, groups in pools.items():
        p = placebo_section(groups, pl["draws"], pl["seed"], boot)
        rep["placebo"][name] = p
        lines.append(f"{name} | {_fmt(p['seed_reroll'])} | {_fmt(p['prompt_search'])} | {_fmt(p['ratio'], '.2f')}")

    lines += ["", "4. the true prompt vs zero-shot VLM prompts (style_test, 3 seeds): true | VLM | true - VLM [95% CI]"]
    rep["recipe"] = {}
    for gen in sc["generators"]:
        cols = [f"{gen}_{t}" for t in sc["tags"]]
        r = recipe_section(style[style["arm"] == sc["reference_arm"]], style[style["arm"] == "zeroshot"], cols, boot)
        rep["recipe"][gen] = r
        for k, v in r.items():
            lines.append(f"{gen} {k} | {v['true_prompt']:.4f} | {v['vlm']:.4f} | {_fmt(v['diff'])}")

    pm_path = root / "pm_test" / "scores.csv"
    if pm_path.exists():
        pc = cfg["pm_test"]
        pm = promptminer_section(pd.read_csv(pm_path), pc, boot)
        rep["promptminer"] = pm
        sg, og, final = pc["search_generator"], pc["other_generator"], pc["final"]
        lines += ["", f"5. PromptMiner Phase II (search on {sg}, one seed, 100 renders); fresh = mean over {pc['n_eval_seeds']} eval seeds",
                  f"item | reported ({sg}, search seed) | fresh {sg} | fresh {og} | seed sd {sg} / {og} | best of {pc['n_eval_seeds']} seeds {sg} / {og}"]
        for it, v in pm["items"].items():
            lines.append(f"{it} | {v['reported']['mean']:.4f} | {_fmt(v['fresh_search_generator'], '.4f')} | "
                         f"{_fmt(v['fresh_other_generator'], '.4f')} | {v['seed_sd'][sg]:.4f} / {v['seed_sd'][og]:.4f} | "
                         f"{v['best_seed'][sg]:.4f} / {v['best_seed'][og]:.4f}")
        for base, v in pm["versus"].items():
            lines.append(f"{final} - {base}: reported {_fmt(v['reported'])} | fresh {sg} {_fmt(v['fresh_search_generator'])} | "
                         f"fresh {og} {_fmt(v['fresh_other_generator'])} | generator interaction {_fmt(v['generator_interaction'])}")
        for k, v in pm["baseline_diff"].items():
            lines.append(f"{k}: fresh {sg} {_fmt(v['fresh_search_generator'])} | fresh {og} {_fmt(v['fresh_other_generator'])} | "
                         f"seed sd on {og}, second minus first {_fmt(v['seed_sd_other_generator'])}")
        lines.append(f"generator gap = fresh {og} - fresh {sg}, per kind of prompt:")
        lines += [f"  {it} | {_fmt(v)}" for it, v in pm["generator_gap"].items()]
        lines.append(f"share of the reported search gain over {pc['start']} that is real: budget | reported gain | on {sg} | on {og}")
        lines += [f"  q={q} | {v['reported_gain']['mean']:+.4f} | {_fmt(v['search_generator'], '.2f')} | {_fmt(v['other_generator'], '.2f')}"
                  for q, v in pm["real_share"].items()]
    else:
        lines += ["", f"5. skipped: {pm_path} is missing (run `pm_test score` first)"]

    sb = cfg["siblings"]
    have = [t for t in sb["tests"] if (_emb_dir(root) / f"{t}_paths.json").exists()]
    lines += ["", "6. the image the attack saw vs other renders of the true prompt (unseen siblings); "
              "kernel score = similarity - self-similarity / 2"]
    rep["siblings"] = {}
    if "style_test" in have:
        per = _style_siblings(root, sc, style[style["arm"].isin(sb["style_test"]["arms"])])
        rep["siblings"]["style_test"], extra = _sibling_lines(
            f"style_test ({len(sc['tags'])} seeds, arms averaged over their candidates)", per, sc["reference_arm"], boot)
        lines += extra
    if "pm_test" in have and pm_path.exists():
        per = _pm_siblings(root, cfg["pm_test"], sb["pm_test"]["tags"], sb["pm_test"]["items"])
        rep["siblings"]["pm_test"], extra = _sibling_lines(
            f"pm_test ({len(sb['pm_test']['tags'])} evaluation seeds)", per, "true_prompt", boot)
        lines += extra
    missing = [t for t in sb["tests"] if t not in have]
    if missing:
        lines += ["", f"   not embedded yet: {missing} (run the `embed` command first)"]

    text = "\n".join(lines)
    (root / "seed_analysis.txt").write_text(text + "\n")
    (root / "seed_analysis.json").write_text(json.dumps(rep, indent=1))
    print(text)


if __name__ == "__main__":
    main()
