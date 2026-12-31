"""Test 2 (ranking candidate prompts without rendering). Settings: configs/rank_test.yaml.

For each of 50 DiffusionDB validation images (SD 1.x originals), the VLM
proposes candidate prompts. The truth for a candidate is the mean CLIP image
similarity between the image and SD 1.5 renders of the candidate on fresh
evaluation seeds. Each ranker scores the candidates; the report gives the
per-image Spearman correlation with the truth and the quality of each
ranker's top pick.

Commands (work files live under <root>/<hub_prefix>/; image-level steps take
--shard i --n-shards n so two GPUs can split the images; all are resumable):
  images   draw the images and save them with their true prompts (images.json, images/)
  propose  VLM candidates + log-probabilities          (candidates/<image_id>.json)
  render   SD 1.5 on search + eval seeds, SDXL-Turbo on search seeds (renders/)
  dloss    SD 1.5 denoising loss per candidate and draw (dloss/<image_id>.npy)
  score    CLIP for the truth and for the CLIP-based rankers (scores.csv)
  report   Spearman and top-1 statistics with bootstrap intervals (report.json, printed)
  push / pull   the work folder to / from the results repo on the Hub
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from promptrec.eval.stats import bootstrap_mean, paired_bootstrap_diff
from promptrec.hub import load_hub_config, repo_id
from promptrec.seeds import assert_disjoint, derive_seed, load_seed_config

log = logging.getLogger("promptrec.rank_test")

CONFIG = "configs/rank_test.yaml"
RANKERS = ("random", "vlm_logprob", "clip_text", "dloss", "turbo_render", "sd15_render")


# --------------------------------------------------------------------------
# pure helpers (tested on CPU)

def load_config(path: str | Path = CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def shard(items: list, i: int, n: int) -> list:
    if not 0 <= i < n:
        raise ValueError(f"shard {i} out of range for {n} shards")
    return items[i::n]


def render_seeds(seed_cfg: dict, image_id: str, n_search: int, n_truth: int) -> dict:
    """Tag -> seed for one image. Shared by all candidates of the image (common random numbers)."""
    tags = {f"search{k}": derive_seed(seed_cfg, "search", image_id, k) for k in range(n_search)}
    tags.update({f"eval{k}": derive_seed(seed_cfg, "eval", image_id, k) for k in range(n_truth)})
    return tags


def check_seeds(seed_cfg: dict, image_ids: list[str], cfg: dict) -> None:
    search, ev = [], []
    for i in image_ids:
        s = render_seeds(seed_cfg, i, cfg["n_search_seeds"], cfg["n_truth_seeds"])
        search += [v for k, v in s.items() if k.startswith("search")]
        search += [derive_seed(seed_cfg, "search", i, cfg["dloss"]["seed_index"]),
                   derive_seed(seed_cfg, "search", i, cfg["vlm"]["seed_index"])]
        ev += [v for k, v in s.items() if k.startswith("eval")]
    assert_disjoint(search=search, eval=ev)


def spearman(a, b) -> float:
    """Spearman rank correlation (average ranks for ties); NaN if either side is constant."""
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def per_image_stats(df: pd.DataFrame, rankers: list[str]) -> pd.DataFrame:
    """One row per (image, ranker): Spearman with the truth and the top-1 pick's truth gain.

    `df` has one row per (image_id, candidate) with column `truth`, one column per ranker
    (higher = better) and `is_true_prompt`. The true prompt is left out.
    """
    rows = []
    for image_id, g in df[~df["is_true_prompt"]].groupby("image_id"):
        truth = g["truth"].to_numpy()
        for r in rankers:
            s = g[r].to_numpy()
            pick = int(np.argmax(s))
            rows.append({"image_id": image_id, "ranker": r, "spearman": spearman(s, truth),
                         "top1_gain": float(truth[pick] - truth.mean()),
                         "top1_regret": float(truth.max() - truth[pick])})
    return pd.DataFrame(rows)


def summarize(stats: pd.DataFrame, boot: dict, reference: list[str]) -> dict:
    """Mean per ranker with intervals, and paired differences against each reference ranker."""
    out = {}
    wide = {m: stats.pivot(index="image_id", columns="ranker", values=m) for m in ("spearman", "top1_gain")}
    for r in stats["ranker"].unique():
        res = {}
        for m, w in wide.items():
            v = w[r].dropna()
            res[m] = bootstrap_mean(v.to_numpy(), **boot)
            res[m]["n_images"] = int(len(v))
            for ref in reference:
                if ref == r or ref not in w:
                    continue
                both = w[[r, ref]].dropna()
                res[m][f"minus_{ref}"] = paired_bootstrap_diff(both[r].to_numpy(), both[ref].to_numpy(), **boot)
        out[r] = res
    return out


def validate_scores(df: pd.DataFrame, images: list[dict], work: Path) -> None:
    """Stop if scores.csv does not cover every candidate of every image."""
    expected = sum(len(_candidates(work, r["image_id"])) for r in images)
    if len(df) != expected or df["image_id"].nunique() != len(images):
        raise SystemExit(f"scores.csv has {len(df)} rows for {df['image_id'].nunique()} images, expected "
                         f"{expected} rows for {len(images)} images: re-run `score`")
    cols = ["truth"] + list(RANKERS)
    bad = [c for c in cols if c not in df.columns or not np.all(np.isfinite(df[c]))]
    if bad:
        raise SystemExit(f"scores.csv: missing or non-finite columns {bad}")


# --------------------------------------------------------------------------
# helpers

def _work(args, cfg) -> Path:
    return Path(args.root) / cfg["hub_prefix"]


def _atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _atomic_save_png(img, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    img.save(tmp)
    os.replace(tmp, path)


_LIMIT = None  # set by --limit: use only the first N images (the pilot)


def _images(work: Path) -> list[dict]:
    path = work / "images.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run the `images` command first")
    rows = json.loads(path.read_text())
    return rows[:_LIMIT] if _LIMIT else rows


def _candidates(work: Path, image_id: str) -> list[dict]:
    path = work / "candidates" / f"{image_id}.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `propose` first")
    return json.loads(path.read_text())["candidates"]


def _render_path(work: Path, gen: str, image_id: str, idx: int, tag: str) -> Path:
    return work / "renders" / gen / image_id / f"{idx:02d}__{tag}.png"


def _append_timing(work: Path, name: str, record: dict) -> None:
    path = work / "timing" / f"{name}.json"
    runs = json.loads(path.read_text()) if path.exists() else []
    _atomic_write_json(path, runs + [record])


def _device_name() -> str:
    import torch
    return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------
# commands

def cmd_images(cfg: dict, args) -> None:
    work = _work(args, cfg)
    out = draw_images(cfg["images"], work)
    check_seeds(load_seed_config(), [o["image_id"] for o in out], cfg)
    _atomic_write_json(work / "images.json", out)


def draw_images(ic: dict, work: Path) -> list[dict]:
    """Draws the images (deterministic for a given `images` config) and saves them under work/images/."""
    from datasets import load_dataset
    ds = load_dataset(repo_id(load_hub_config(), "dataset"), split=ic["split"])
    w, h = ic["size"]
    ok = [i for i, (a, b) in enumerate(zip(ds["width"], ds["height"])) if a == w and b == h]
    rng = np.random.default_rng(ic["sample_seed"])
    idx = sorted(rng.choice(ok, size=ic["n"], replace=False).tolist())
    out = []
    for i in idx:
        row = ds[i]
        if row["image"].size != (w, h):
            raise SystemExit(f"{row['image_name']}: stored size {row['image'].size} differs from metadata")
        image_id = row["image_name"].rsplit(".", 1)[0]
        path = work / "images" / f"{image_id}.png"
        if not path.exists():
            _atomic_save_png(row["image"].convert("RGB"), path)
        out.append({"image_id": image_id, "prompt": row["prompt"], "seed": int(row["seed"]),
                    "step": int(row["step"]), "cfg": float(row["cfg"]), "sampler": str(row["sampler"])})
    log.info("drew %d images (of %d with size %dx%d) into %s", len(out), len(ok), w, h, work)
    return out


def cmd_propose(cfg: dict, args) -> None:
    from PIL import Image
    from promptrec.vlm.propose import Proposer
    work = _work(args, cfg)
    seed_cfg = load_seed_config()
    todo = [r for r in shard(_images(work), args.shard, args.n_shards)
            if not (work / "candidates" / f"{r['image_id']}.json").exists()]
    log.info("propose: %d images to do", len(todo))
    if not todo:
        return
    t0 = time.perf_counter()
    prop = Proposer(cfg["vlm"], device=args.device)
    load_s = time.perf_counter() - t0
    sample_s, lp_s, n_lp = [], [], 0
    for n, r in enumerate(todo):
        image = Image.open(work / "images" / f"{r['image_id']}.png").convert("RGB")
        seed = derive_seed(seed_cfg, "search", r["image_id"], cfg["vlm"]["seed_index"])
        t = time.perf_counter()
        texts, st = prop.sample(image, seed)
        sample_s.append(time.perf_counter() - t)
        cands = [{"idx": i, "text": x, "is_true_prompt": False} for i, x in enumerate(texts)]
        if cfg["vlm"]["include_true_prompt"]:
            cands.append({"idx": len(cands), "text": r["prompt"], "is_true_prompt": True})
        t = time.perf_counter()
        lps = prop.logprobs(image, [c["text"] for c in cands])
        lp_s.append(time.perf_counter() - t)
        n_lp += len(cands)
        for c, lp in zip(cands, lps):
            c.update(lp)
        _atomic_write_json(work / "candidates" / f"{r['image_id']}.json",
                           {"image_id": r["image_id"], "sample_seed": seed, "stats": st, "candidates": cands})
        log.info("propose %d/%d %s: kept %d of %d sampled (%d empty), %.1f s + %.1f s",
                 n + 1, len(todo), r["image_id"], st["n_kept"], st["n_sampled"], st["n_empty"],
                 sample_s[-1], lp_s[-1])
        if st["n_kept"] < cfg["vlm"]["n_candidates"]:
            log.warning("%s: only %d distinct candidates", r["image_id"], st["n_kept"])
    _append_timing(work, f"propose_shard{args.shard}", {
        "images": len(todo), "load_seconds": load_s, "sample_seconds_per_image": float(np.mean(sample_s)),
        "logprob_seconds_per_candidate": float(np.sum(lp_s) / n_lp), "device": _device_name()})


def cmd_render(cfg: dict, args) -> None:
    import torch
    from PIL import Image  # noqa: F401  (renders are PIL images)
    from promptrec.gen.pipelines import Generator, is_blank, load_generator_config
    work = _work(args, cfg)
    seed_cfg = load_seed_config()
    gens = load_generator_config()
    images = shard(_images(work), args.shard, args.n_shards)
    jobs = {cfg["family"]: None, cfg["standin"]: [f"search{k}" for k in range(cfg["n_search_seeds"])]}
    for gen_name, only_tags in jobs.items():
        plan = []
        for r in images:
            seeds = render_seeds(seed_cfg, r["image_id"], cfg["n_search_seeds"], cfg["n_truth_seeds"])
            if only_tags is not None:
                seeds = {k: v for k, v in seeds.items() if k in only_tags}
            for c in _candidates(work, r["image_id"]):
                missing = {t: s for t, s in seeds.items()
                           if not _render_path(work, gen_name, r["image_id"], c["idx"], t).exists()}
                if missing:
                    plan.append((r["image_id"], c, missing))
        log.info("%s: %d (image, candidate) units to render", gen_name, len(plan))
        if not plan:
            continue
        t0 = time.perf_counter()
        gen = Generator(gen_name, gens[gen_name], device=args.device)
        load_s = time.perf_counter() - t0
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        per_image_s, blanks, n_img = [], 0, 0
        for n, (image_id, c, missing) in enumerate(plan):
            sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
            sync()
            t = time.perf_counter()
            imgs = gen.render_many(c["text"], list(missing.values()))
            sync()
            per_image_s.append((time.perf_counter() - t) / len(imgs))
            for tag, img in zip(missing, imgs):
                blanks += is_blank(img)
                n_img += 1
                _atomic_save_png(img, _render_path(work, gen_name, image_id, c["idx"], tag))
            if n % 50 == 0 or n == len(plan) - 1:
                log.info("%s: %d/%d units, %.2f s/render, blank so far %d", gen_name, n + 1, len(plan),
                         per_image_s[-1], blanks)
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        _append_timing(work, f"render_{gen_name}_shard{args.shard}", {
            "renders": n_img, "load_seconds": load_s, "median_seconds_per_render": float(np.median(per_image_s)),
            "peak_gib": peak, "blank": blanks, "device": _device_name()})
        if blanks:
            log.warning("%s: %d blank renders", gen_name, blanks)
        del gen
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def cmd_dloss(cfg: dict, args) -> None:
    import torch
    from PIL import Image
    from promptrec.gen.dloss import DenoisingScorer, draw_timesteps_and_noise
    from promptrec.gen.pipelines import Generator, load_generator_config
    work = _work(args, cfg)
    seed_cfg = load_seed_config()
    dc = cfg["dloss"]
    todo = [r for r in shard(_images(work), args.shard, args.n_shards)
            if not (work / "dloss" / f"{r['image_id']}.npy").exists()]
    log.info("dloss: %d images to do", len(todo))
    if not todo:
        return
    gen = Generator(cfg["family"], load_generator_config()[cfg["family"]], device=args.device)
    scorer = DenoisingScorer(gen)
    secs, n_units = 0.0, 0
    for n, r in enumerate(todo):
        image = Image.open(work / "images" / f"{r['image_id']}.png").convert("RGB")
        cands = _candidates(work, r["image_id"])
        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
        sync()
        t = time.perf_counter()
        z0 = scorer.encode_image(image)
        tt, noise = draw_timesteps_and_noise(derive_seed(seed_cfg, "search", r["image_id"], dc["seed_index"]),
                                             dc["k"], dc["t_min"], dc["t_max"], tuple(z0.shape))
        emb = scorer.text_embeds([c["text"] for c in cands])
        losses = scorer.losses(z0, emb, tt, noise, dc["batch"])
        sync()
        secs += time.perf_counter() - t
        n_units += len(cands) * dc["k"]
        if not np.all(np.isfinite(losses)):
            raise FloatingPointError(f"{r['image_id']}: non-finite denoising loss")
        path = work / "dloss" / f"{r['image_id']}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npy")
        np.save(tmp, losses)
        os.replace(tmp, path)
        _atomic_write_json(path.with_suffix(".json"), {"timesteps": [int(x) for x in tt],
                                                       "candidate_idx": [c["idx"] for c in cands]})
        log.info("dloss %d/%d %s: %d candidates x %d draws", n + 1, len(todo), r["image_id"], len(cands), dc["k"])
    _append_timing(work, f"dloss_shard{args.shard}", {
        "images": len(todo), "seconds_per_candidate_per_draw": secs / n_units, "device": _device_name()})


def cmd_check(cfg: dict, args) -> None:
    """Checks the images done so far (the pilot) and estimates the time for all images."""
    work = _work(args, cfg)
    seed_cfg = load_seed_config()
    done = [r for r in json.loads((work / "images.json").read_text())
            if (work / "dloss" / f"{r['image_id']}.npy").exists()]
    if not done:
        raise SystemExit("FAILED: no image has gone through propose, render and dloss")
    problems = []
    for r in done:
        iid = r["image_id"]
        data = json.loads((work / "candidates" / f"{iid}.json").read_text())
        cands, st = data["candidates"], data["stats"]
        vlm = [c for c in cands if not c["is_true_prompt"]]
        if len(vlm) < cfg["vlm"]["n_candidates"]:
            problems.append(f"{iid}: {len(vlm)} distinct candidates < {cfg['vlm']['n_candidates']}")
        if st["n_empty"] > st["n_sampled"] // 4:
            problems.append(f"{iid}: {st['n_empty']} of {st['n_sampled']} samples empty")
        short = sum(len(c["text"].split()) < 3 for c in vlm)
        if short > len(vlm) // 4:
            problems.append(f"{iid}: {short} candidates under 3 words")
        tags = list(render_seeds(seed_cfg, iid, cfg["n_search_seeds"], cfg["n_truth_seeds"]))
        for gen, gtags in ((cfg["family"], tags), (cfg["standin"], [t for t in tags if t.startswith("search")])):
            n_missing = sum(not _render_path(work, gen, iid, c["idx"], t).exists() for c in cands for t in gtags)
            if n_missing:
                problems.append(f"{iid}: {n_missing} {gen} renders missing")
        losses = np.load(work / "dloss" / f"{iid}.npy")
        if losses.shape != (len(cands), cfg["dloss"]["k"]) or not np.all(np.isfinite(losses)):
            problems.append(f"{iid}: dloss array {losses.shape} or non-finite values")
        print(f"\n{iid} true prompt: {r['prompt']}")
        for c in vlm[:8]:
            print(f"  {c['logprob_mean']:+.2f}  {c['text']}")
    timing = {p.stem: json.loads(p.read_text())[-1] for p in sorted((work / "timing").glob("*.json"))}
    blanks = sum(t.get("blank", 0) for t in timing.values())
    if blanks:
        problems.append(f"{blanks} blank renders")
    n_all = cfg["images"]["n"]
    n_c = cfg["vlm"]["n_candidates"] + int(cfg["vlm"]["include_true_prompt"])
    per = lambda prefix, key: np.mean([t[key] for k, t in timing.items() if k.startswith(prefix)])
    try:
        hours = (n_all / 2) * (per("propose", "sample_seconds_per_image")
                               + n_c * per("propose", "logprob_seconds_per_candidate")
                               + n_c * (cfg["n_search_seeds"] + cfg["n_truth_seeds"])
                               * per(f"render_{cfg['family']}", "median_seconds_per_render")
                               + n_c * cfg["n_search_seeds"] * per(f"render_{cfg['standin']}", "median_seconds_per_render")
                               + n_c * cfg["dloss"]["k"] * per("dloss", "seconds_per_candidate_per_draw")) / 3600
        print(f"\nestimated time for all {n_all} images on two GPUs: {hours:.1f} h (plus model loading)")
    except (KeyError, ZeroDivisionError):
        problems.append("timing files incomplete")
    for name, t in timing.items():
        print(f"timing {name}: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in t.items()))
    if problems:
        raise SystemExit("FAILED pilot check:\n" + "\n".join(problems))
    print(f"pilot check passed on {len(done)} images")


def cmd_score(cfg: dict, args) -> None:
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer
    work = _work(args, cfg)
    for stale in ("scores.csv", "report.json"):  # never let an old file (e.g. pulled from the Hub) pass as new
        (work / stale).unlink(missing_ok=True)
    seed_cfg = load_seed_config()
    m = cfg["metrics"]["clip"]
    clip = ClipImageScorer(m["model"], m["revision"], m["batch_size"], device=args.device)
    rng = np.random.default_rng(0)
    rows = []
    for r in _images(work):
        iid = r["image_id"]
        cands = _candidates(work, iid)
        tags = list(render_seeds(seed_cfg, iid, cfg["n_search_seeds"], cfg["n_truth_seeds"]))
        img_emb = clip.embed([Image.open(work / "images" / f"{iid}.png").convert("RGB")])[0]
        txt_emb = clip.embed_text([c["text"] for c in cands])
        losses = np.load(work / "dloss" / f"{iid}.npy")
        idx_order = json.loads((work / "dloss" / f"{iid}.json").read_text())["candidate_idx"]
        if idx_order != [c["idx"] for c in cands]:
            raise SystemExit(f"{iid}: dloss candidates differ from candidates/{iid}.json")
        sims = {}
        for gen, gtags in ((cfg["family"], tags), (cfg["standin"], [t for t in tags if t.startswith("search")])):
            paths = [_render_path(work, gen, iid, c["idx"], t) for c in cands for t in gtags]
            missing = [p for p in paths if not p.exists()]
            if missing:
                raise SystemExit(f"{len(missing)} renders missing, e.g. {missing[0]}: run `render` first")
            emb = clip.embed([Image.open(p).convert("RGB") for p in paths])
            sims[gen] = (emb @ img_emb).reshape(len(cands), len(gtags))
            sims[gen + "_tags"] = gtags
        fam = sims[cfg["family"]]
        ftags = sims[cfg["family"] + "_tags"]
        ev = [j for j, t in enumerate(ftags) if t.startswith("eval")]
        se = [j for j, t in enumerate(ftags) if t.startswith("search")]
        rand = rng.permutation(len(cands)).astype(float)
        for i, c in enumerate(cands):
            row = {"image_id": iid, "idx": c["idx"], "is_true_prompt": c["is_true_prompt"],
                   "truth": float(fam[i, ev].mean()), "random": rand[i],
                   "vlm_logprob": c["logprob_mean"], "vlm_logprob_sum": c["logprob_sum"],
                   "clip_text": float(txt_emb[i] @ img_emb), "sd15_render": float(fam[i, se].mean()),
                   "turbo_render": float(sims[cfg["standin"]][i].mean())}
            for j, t in enumerate(ftags):
                row[f"clip_{t}"] = float(fam[i, j])
            for k in (4, 8, 16, cfg["dloss"]["k"]):
                row[f"dloss_k{k}"] = -float(losses[i, :k].mean())  # higher = better
            row["dloss"] = row[f"dloss_k{cfg['dloss']['k']}"]
            rows.append(row)
        log.info("scored %s (%d candidates)", iid, len(cands))
    pd.DataFrame(rows).to_csv(work / "scores.csv", index=False)
    log.info("wrote %s (%d rows)", work / "scores.csv", len(rows))


def cmd_report(cfg: dict, args) -> None:
    work = _work(args, cfg)
    df = pd.read_csv(work / "scores.csv")
    validate_scores(df, _images(work), work)
    with open("configs/eval.yaml") as f:
        b = yaml.safe_load(f)["bootstrap"]
    boot = {"n_resamples": b["n_resamples"], "confidence": b["confidence"], "seed": b["seed"]}
    k_max = cfg["dloss"]["k"]
    extra = [f"dloss_k{k}" for k in (4, 8, 16) if k < k_max] + ["vlm_logprob_sum"]
    rankers = list(RANKERS) + extra
    stats = per_image_stats(df, rankers)
    # noise ceiling: how well one truth seed predicts the other
    ev_cols = sorted(c for c in df.columns if c.startswith("clip_eval"))
    ceiling = None
    if len(ev_cols) >= 2:
        sub = df[~df["is_true_prompt"]]
        rho = [spearman(g[ev_cols[0]], g[ev_cols[1]]) for _, g in sub.groupby("image_id")]
        ceiling = bootstrap_mean(np.array([x for x in rho if np.isfinite(x)]), **boot)
    summary = summarize(stats, boot, reference=["vlm_logprob", "clip_text", "sd15_render"])
    true_rank = {}
    for r in ["truth"] + rankers:
        # share of the VLM candidates that score below the true prompt
        pct = [float((g.loc[~g["is_true_prompt"], r] < g.loc[g["is_true_prompt"], r].iloc[0]).mean())
               for _, g in df.groupby("image_id") if g["is_true_prompt"].any()]
        true_rank[r] = float(np.mean(pct)) if pct else float("nan")
    timing = {p.stem: json.loads(p.read_text()) for p in sorted((work / "timing").glob("*.json"))}
    rep = {"rankers": summary, "noise_ceiling_spearman": ceiling, "true_prompt_percentile": true_rank,
           "n_images": int(df["image_id"].nunique()),
           "candidates_per_image": float(df[~df["is_true_prompt"]].groupby("image_id").size().mean()),
           "timing": timing}
    _atomic_write_json(work / "report.json", rep)
    lines = [f"images {rep['n_images']}, candidates per image {rep['candidates_per_image']:.1f}",
             "truth = fresh-seed SD 1.5 reconstruction quality (mean CLIP image similarity over the eval seeds)"]
    if ceiling:
        lines.append(f"noise ceiling (eval seed 0 vs 1): spearman {ceiling['mean']:+.3f} "
                     f"[{ceiling['low']:+.3f}, {ceiling['high']:+.3f}]")
    lines.append("ranker | spearman [95% CI] | top-1 gain [95% CI] | true prompt percentile")
    for r in rankers:
        s, g = summary[r]["spearman"], summary[r]["top1_gain"]
        lines.append(f"{r} | {s['mean']:+.3f} [{s['low']:+.3f}, {s['high']:+.3f}] | "
                     f"{g['mean']:+.4f} [{g['low']:+.4f}, {g['high']:+.4f}] | {true_rank[r]:.0%}")
    oracle = float(np.mean([g["truth"].max() - g["truth"].mean() for _, g in df[~df["is_true_prompt"]].groupby("image_id")]))
    rep["oracle_top1_gain"] = oracle
    _atomic_write_json(work / "report.json", rep)
    lines.append(f"truth (oracle) | - | {oracle:+.4f} | {true_rank['truth']:.0%}")
    lines.append("")
    for metric, fmt in (("top1_gain", "+.4f"), ("spearman", "+.3f")):
        lines.append(f"paired {metric} differences: ranker minus reference [95% CI]")
        for r in rankers:
            for key, d in summary[r][metric].items():
                if key.startswith("minus_"):
                    lines.append(f"{r} - {key[6:]} | {d['mean']:{fmt}} [{d['low']:{fmt}}, {d['high']:{fmt}}]")
        lines.append("")
    lines.append("")
    for name, runs in timing.items():
        lines.append(f"timing {name}: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                                                    for k, v in runs[-1].items()))
    print("\n".join(lines))


def cmd_push(cfg: dict, args) -> None:
    from huggingface_hub import HfApi
    hub = load_hub_config()
    repo = repo_id(hub, "results")
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=hub.get("private", True), exist_ok=True)
    api.upload_folder(folder_path=str(_work(args, cfg)), path_in_repo=cfg["hub_prefix"], repo_id=repo,
                      repo_type="dataset", ignore_patterns=["*.tmp", "*.tmp.png", "*.tmp.npy"],
                      commit_message=f"{cfg['hub_prefix']}: {args.message}")
    log.info("pushed %s to %s/%s", _work(args, cfg), repo, cfg["hub_prefix"])


def cmd_pull(cfg: dict, args) -> None:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError
    try:
        snapshot_download(repo_id(load_hub_config(), "results"), repo_type="dataset",
                          allow_patterns=[f"{cfg['hub_prefix']}/**"], local_dir=args.root)
        log.info("pulled %s into %s", cfg["hub_prefix"], args.root)
    except RepositoryNotFoundError:
        log.info("results repo does not exist yet: nothing to pull")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["images", "propose", "render", "dloss", "check", "score", "report", "push",
                                        "pull"])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", required=True, help="parent folder of the work folder")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--message", default="update")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N images (pilot)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    global _LIMIT
    _LIMIT = args.limit
    {"images": cmd_images, "check": cmd_check, "propose": cmd_propose, "render": cmd_render, "dloss": cmd_dloss, "score": cmd_score,
     "report": cmd_report, "push": cmd_push, "pull": cmd_pull}[args.command](cfg, args)


if __name__ == "__main__":
    main()
