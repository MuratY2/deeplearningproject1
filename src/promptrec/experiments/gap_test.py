"""Test 1 (generator gap) and test 3 (seed noise). Settings: configs/gap_test.yaml.

For every sampled prompt and every target family F, the target image is
F(prompt, input seed). It is compared with:

  true      F(prompt, eval seed k)            same family, other seed
  standin   SDXL-Turbo(prompt, eval seed k)   what PromptMiner renders with
  wrong:G   G(prompt, eval seed k), G != F    another family

and, as the seed-noise floor, F(prompt, eval 0) is compared with
F(prompt, eval 1). The true prompt is used everywhere, so the true-vs-standin
gap is the most that choosing the right generator can buy.

Commands (work files live under <root>/<hub_prefix>/):
  prompts  sample the prompts from the public split (writes prompts.json)
  render   render with the given generators (resumable: existing files are kept)
  score    compute CLIP, DINOv2, DreamSim and LPIPS for every comparison (scores.csv)
  report   aggregate, with paired bootstrap intervals (report.json, printed table)
  push     upload the work folder to the results repo on the Hub
  pull     download it again (to resume in a new session)

  python -m promptrec.experiments.gap_test prompts --root /kaggle/working
  python -m promptrec.experiments.gap_test render  --root /kaggle/working --generators sd15 sdxl_turbo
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
from promptrec.gen.pipelines import is_blank, load_generator_config
from promptrec.hub import load_hub_config, repo_id
from promptrec.seeds import assert_disjoint, derive_seed, load_seed_config

log = logging.getLogger("promptrec.gap_test")

CONFIG = "configs/gap_test.yaml"
SIM_METRICS = ("clip", "dino")          # cosine similarity: higher = closer
DIST_METRICS = ("dreamsim", "lpips")    # distance: lower = closer


# --------------------------------------------------------------------------
# plan (pure functions, tested on CPU)

def load_config(path: str | Path = CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def render_plan(prompts: list[dict], gen_name: str, role: str, n_eval: int, seed_cfg: dict) -> list[dict]:
    """Every render one generator must make: a target render (families only) plus n_eval eval renders."""
    plan = []
    for p in prompts:
        tags = ([("target", derive_seed(seed_cfg, "input", p["image_id"], 0))] if role == "family" else [])
        tags += [(f"eval{k}", derive_seed(seed_cfg, "eval", p["image_id"], k)) for k in range(n_eval)]
        for tag, seed in tags:
            plan.append({"generator": gen_name, "image_id": p["image_id"], "prompt": p["prompt"],
                         "tag": tag, "seed": seed})
    return plan


def check_seeds(prompts: list[dict], n_eval: int, seed_cfg: dict) -> None:
    targets = [derive_seed(seed_cfg, "input", p["image_id"], 0) for p in prompts]
    evals = [derive_seed(seed_cfg, "eval", p["image_id"], k) for p in prompts for k in range(n_eval)]
    assert_disjoint(input=targets, eval=evals)


def comparisons(families: list[str], standin: str, n_eval: int) -> list[dict]:
    """(target family, comparison name, image A, image B) templates; image = (generator, tag)."""
    out = []
    for f in families:
        tgt = (f, "target")
        for k in range(n_eval):
            out.append({"target_family": f, "comparison": "true", "k": k, "a": tgt, "b": (f, f"eval{k}")})
            out.append({"target_family": f, "comparison": "standin", "k": k, "a": tgt, "b": (standin, f"eval{k}")})
            for g in families:
                if g != f:
                    out.append({"target_family": f, "comparison": f"wrong:{g}", "k": k,
                                "a": tgt, "b": (g, f"eval{k}")})
        if n_eval >= 2:
            out.append({"target_family": f, "comparison": "seed_noise", "k": 0,
                        "a": (f, "eval0"), "b": (f, "eval1")})
    return out


def render_path(work: Path, generator: str, image_id: str, tag: str) -> Path:
    return work / "renders" / generator / f"{image_id}__{tag}.png"


# --------------------------------------------------------------------------
# helpers

def _work(args, cfg) -> Path:
    return Path(args.root) / cfg["hub_prefix"]


def _atomic_write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _load_prompts(work: Path) -> list[dict]:
    path = work / "prompts.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run the `prompts` command first")
    return json.loads(path.read_text())


# --------------------------------------------------------------------------
# commands

def cmd_prompts(cfg: dict, args) -> None:
    from datasets import load_dataset
    work = _work(args, cfg)
    work.mkdir(parents=True, exist_ok=True)
    pc = cfg["prompts"]
    ds = load_dataset(repo_id(load_hub_config(), "dataset"), split=pc["split"])
    ds = ds.remove_columns([c for c in ds.column_names if c not in ("image_name", "prompt")])
    rng = np.random.default_rng(pc["sample_seed"])
    idx = sorted(rng.choice(len(ds), size=pc["n"], replace=False).tolist())
    prompts = [{"image_id": ds[i]["image_name"].rsplit(".", 1)[0], "prompt": ds[i]["prompt"]} for i in idx]
    check_seeds(prompts, cfg["n_eval_seeds"], load_seed_config())
    _atomic_write_json(work / "prompts.json", prompts)
    log.info("wrote %d prompts to %s", len(prompts), work / "prompts.json")


def cmd_render(cfg: dict, args) -> None:
    import torch
    from promptrec.gen.pipelines import Generator
    work = _work(args, cfg)
    prompts = _load_prompts(work)
    seed_cfg = load_seed_config()
    check_seeds(prompts, cfg["n_eval_seeds"], seed_cfg)
    gens = load_generator_config()
    for name in args.generators:
        spec = gens[name]
        plan = render_plan(prompts, name, spec["role"], cfg["n_eval_seeds"], seed_cfg)
        todo = [r for r in plan if not render_path(work, name, r["image_id"], r["tag"]).exists()]
        log.info("%s: %d renders planned, %d to do", name, len(plan), len(todo))
        if not todo:
            continue
        (work / "renders" / name).mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        gen = Generator(name, spec, device=args.device)
        load_s = time.perf_counter() - t0
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        times, blanks = [], 0
        for i, r in enumerate(todo):
            sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
            sync()
            s = time.perf_counter()
            img = gen.render(r["prompt"], r["seed"])
            sync()
            sec = time.perf_counter() - s
            times.append(sec)
            blank = is_blank(img)
            blanks += blank
            out = render_path(work, name, r["image_id"], r["tag"])
            tmp = out.with_name(out.stem + ".tmp.png")
            img.save(tmp)
            os.replace(tmp, out)
            _atomic_write_json(out.with_suffix(".json"), {**r, "seconds": sec, "blank": bool(blank),
                                                          "model": spec["model"], "revision": spec["revision"]})
            if i % 25 == 0 or i == len(todo) - 1:
                log.info("%s: %d/%d, last %.2f s, blank so far %d", name, i + 1, len(todo), sec, blanks)
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        run = {"generator": name, "renders": len(todo), "load_seconds": load_s,
               "median_seconds": float(np.median(times)), "mean_seconds_after_first": float(np.mean(times[1:]))
               if len(times) > 1 else float(times[0]), "peak_gib": peak, "blank": blanks,
               "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"}
        runs_path = work / "renders" / name / "_runs.json"
        runs = json.loads(runs_path.read_text()) if runs_path.exists() else []
        _atomic_write_json(runs_path, runs + [run])
        log.info("%s done: %s", name, run)
        if blanks:
            log.warning("%s: %d blank images (fp16 overflow or a safety checker?)", name, blanks)
        del gen
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def cmd_score(cfg: dict, args) -> None:
    from PIL import Image
    from promptrec.eval.metrics import (ClipImageScorer, DinoImageScorer, DreamSimScorer, LpipsScorer,
                                        rowwise_cosine)
    work = _work(args, cfg)
    for stale in ("scores.csv", "report.json"):  # never let an old file (e.g. pulled from the Hub) pass as new
        (work / stale).unlink(missing_ok=True)
    prompts = _load_prompts(work)
    comps = comparisons(cfg["families"], cfg["standin"], cfg["n_eval_seeds"])
    rows, missing = [], 0
    for p in prompts:
        for c in comps:
            (ga, ta), (gb, tb) = c["a"], c["b"]
            pa = render_path(work, ga, p["image_id"], ta)
            pb = render_path(work, gb, p["image_id"], tb)
            if pa.exists() and pb.exists():
                rows.append({"image_id": p["image_id"], "target_family": c["target_family"],
                             "comparison": c["comparison"], "k": c["k"], "path_a": str(pa), "path_b": str(pb)})
            else:
                missing += 1
    if missing:
        raise SystemExit(f"{missing} comparisons have missing renders: run `render` for every generator first")
    paths = sorted({r["path_a"] for r in rows} | {r["path_b"] for r in rows})
    index = {p: i for i, p in enumerate(paths)}
    images = [Image.open(p).convert("RGB") for p in paths]
    m = cfg["metrics"]
    ia = np.array([index[r["path_a"]] for r in rows])
    ib = np.array([index[r["path_b"]] for r in rows])
    df = pd.DataFrame(rows)
    failed = []

    for key, make in (("clip", lambda: ClipImageScorer(m["clip"]["model"], m["clip"]["revision"],
                                                        m["clip"]["batch_size"], device=args.device)),
                      ("dino", lambda: DinoImageScorer(m["dino"]["model"], m["dino"]["revision"],
                                                        m["dino"]["batch_size"], device=args.device)),
                      ("dreamsim", lambda: DreamSimScorer(m["dreamsim"]["type"], device=args.device))):
        if key not in m:  # metric not configured
            continue
        log.info("embedding %d images with %s", len(images), key)
        try:
            scorer = make()
        except Exception:  # e.g. DreamSim fetches DINO through torch.hub from GitHub; one metric must not kill the rest
            log.exception("ERROR: could not load the %s scorer; this metric is left out of scores.csv", key)
            failed.append(key)
            continue
        emb = scorer.embed(images)
        cos = rowwise_cosine(emb[ia], emb[ib])
        df[key] = 1.0 - cos if key == "dreamsim" else cos
        del scorer

    size = (m["lpips"]["size"], m["lpips"]["size"])
    small = [im.resize(size, Image.BICUBIC) for im in images]
    lp = LpipsScorer(m["lpips"]["net"], m["lpips"]["version"], device=args.device)
    log.info("LPIPS on %d pairs", len(df))
    df["lpips"] = lp.distance([small[i] for i in ia], [small[i] for i in ib])
    df.drop(columns=["path_a", "path_b"]).to_csv(work / "scores.csv", index=False)
    log.info("wrote %s (%d rows)", work / "scores.csv", len(df))
    if failed:
        raise SystemExit(f"FAILED: metrics {failed} could not be computed (scores.csv has the others)")


def seed_flip_fraction(sub: pd.DataFrame, comp: str, met: str, diff_sign: int) -> float:
    """Share of prompts where the sign of (true - comp) differs between eval seeds 0 and 1.

    Tells how often the seed alone reverses which side is closer. NaN with fewer than two seeds.
    """
    w = sub[sub["comparison"].isin(["true", comp])].pivot_table(index=["image_id", "k"], columns="comparison",
                                                                 values=met)
    if comp not in w or "true" not in w:
        return float("nan")
    d = (diff_sign * (w["true"] - w[comp])).unstack("k")
    if d.shape[1] < 2:
        return float("nan")
    d = d.dropna()
    return float(np.mean(np.sign(d[0]) != np.sign(d[1])))


def validate_scores(df: pd.DataFrame, cfg: dict, n_prompts: int) -> None:
    """Stop if scores.csv is incomplete: every comparison for every prompt, every configured metric."""
    expected = len(comparisons(cfg["families"], cfg["standin"], cfg["n_eval_seeds"])) * n_prompts
    if len(df) != expected:
        raise SystemExit(f"scores.csv has {len(df)} rows, expected {expected}: re-run `score`")
    want = [m for m in SIM_METRICS + DIST_METRICS if m in cfg["metrics"]]
    absent = [m for m in want if m not in df.columns or df[m].isna().any()]
    if absent:
        raise SystemExit(f"scores.csv lacks metrics {absent}: re-run `score` and check its errors")


def summarize(df: pd.DataFrame, boot: dict) -> dict:
    """Per target family and metric: mean per comparison, and paired gaps vs `true` (per-prompt means over k)."""
    out = {}
    metrics = [c for c in SIM_METRICS + DIST_METRICS if c in df.columns]
    for fam, sub in df.groupby("target_family"):
        per = sub.groupby(["comparison", "image_id"])[metrics].mean()
        fam_out = {"n_prompts": int(sub["image_id"].nunique()), "metrics": {}}
        for met in metrics:
            higher_better = met in SIM_METRICS
            res = {}
            for comp in per.index.get_level_values(0).unique():
                res[comp] = bootstrap_mean(per.loc[comp][met].values, **boot)
            true = per.loc["true"][met] if "true" in per.index.get_level_values(0) else None
            gaps = {}
            if true is not None:
                for comp in per.index.get_level_values(0).unique():
                    if comp in ("true", "seed_noise"):
                        continue
                    other = per.loc[comp][met].reindex(true.index)
                    ok = other.notna()
                    diff_sign = 1 if higher_better else -1   # positive gap = true family is closer
                    d = paired_bootstrap_diff(diff_sign * true[ok].values, diff_sign * other[ok].values, **boot)
                    d["true_closer_fraction"] = float(np.mean(diff_sign * (true[ok].values - other[ok].values) > 0))
                    d["seed_flip_fraction"] = seed_flip_fraction(sub, comp, met, diff_sign)
                    gaps[f"true_minus_{comp}"] = d
            fam_out["metrics"][met] = {"higher_is_closer": higher_better, "means": res, "gaps": gaps}
        out[fam] = fam_out
    return out


def table_lines(summary: dict) -> list[str]:
    """Two tables: the mean of every comparison, and every gap true-minus-X with its interval."""
    comps = sorted({c for fo in summary.values() for mo in fo["metrics"].values() for c in mo["means"]},
                   key=lambda c: (c != "true", c == "seed_noise", c))
    lines = ["means: target | metric | " + " | ".join(comps)]
    for fam, fo in summary.items():
        for met, mo in fo["metrics"].items():
            vals = [f"{mo['means'][c]['mean']:.4f}" if c in mo["means"] else "-" for c in comps]
            lines.append(f"{fam} | {met} | " + " | ".join(vals))
    lines.append("")
    lines.append("gaps: target | metric | true minus | gap [95% CI] | true closer | seed flips")
    for fam, fo in summary.items():
        for met, mo in fo["metrics"].items():
            for name, g in mo["gaps"].items():
                lines.append(f"{fam} | {met} | {name.removeprefix('true_minus_')} | "
                             f"{g['mean']:+.4f} [{g['low']:+.4f}, {g['high']:+.4f}] | {g['true_closer_fraction']:.0%} | "
                             f"{g.get('seed_flip_fraction', float('nan')):.0%}")
    lines.append("gap > 0 means the true family is closer to the target (for distances the sign is flipped); "
                 "seed flips = share of prompts where eval seeds 0 and 1 disagree on which side is closer")
    return lines


def cmd_report(cfg: dict, args) -> None:
    work = _work(args, cfg)
    df = pd.read_csv(work / "scores.csv")
    validate_scores(df, cfg, n_prompts=len(_load_prompts(work)))
    with open("configs/eval.yaml") as f:
        b = yaml.safe_load(f)["bootstrap"]
    boot = {"n_resamples": b["n_resamples"], "confidence": b["confidence"], "seed": b["seed"]}
    rep = {"summary": summarize(df, boot), "timing": {}}
    for d in sorted((work / "renders").glob("*/_runs.json")):
        rep["timing"][d.parent.name] = json.loads(d.read_text())
    _atomic_write_json(work / "report.json", rep)
    lines = table_lines(rep["summary"])
    for name, runs in rep["timing"].items():
        r = runs[-1]
        lines.append(f"timing {name}: median {r['median_seconds']:.2f} s/render, peak {r['peak_gib']:.1f} GiB, "
                     f"blank {r['blank']}, {r['device']}")
    print("\n".join(lines))


def cmd_push(cfg: dict, args) -> None:
    from huggingface_hub import HfApi
    hub = load_hub_config()
    repo = repo_id(hub, "results")
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=hub.get("private", True), exist_ok=True)
    api.upload_folder(folder_path=str(_work(args, cfg)), path_in_repo=cfg["hub_prefix"], repo_id=repo,
                      repo_type="dataset", ignore_patterns=["*.tmp", "*.tmp.png"],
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
    ap.add_argument("command", choices=["prompts", "render", "score", "report", "push", "pull"])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", required=True, help="parent folder of the work folder")
    ap.add_argument("--generators", nargs="+", default=[])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--message", default="update")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    {"prompts": cmd_prompts, "render": cmd_render, "score": cmd_score, "report": cmd_report,
     "push": cmd_push, "pull": cmd_pull}[args.command](cfg, args)


if __name__ == "__main__":
    main()
