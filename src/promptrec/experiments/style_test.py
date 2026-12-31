"""Step A (style test). Settings and the pre-registered rule: configs/style_test.yaml.

Does showing the VLM a few real Stable Diffusion prompts as style examples
bring back the SD 1.5 advantage over SDXL-Turbo that the true prompts have
(test 2: true prompt +0.032, zero-shot VLM prompts +0.003)?

Commands (work files under <root>/<hub_prefix>/; image-level steps take
--shard i --n-shards n and --limit N; all are resumable):
  images   the same 50 images as test 2 (images.json, images/)
  index    CLIP image embeddings of the training split, and each test image's
           nearest training images (index/)
  propose  candidates for every arm (candidates/<image_id>/<arm>.json)
  render   SD 1.5 and SDXL-Turbo, each candidate on the seeds in `tags` (renders/)
  check    pilot check of the images done so far, with a time estimate
  score    CLIP for every render and candidate text (scores.csv)
  report   family gap and quality per arm, paired differences, the rule's verdict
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
from promptrec.experiments.rank_test import (_append_timing, _atomic_save_png, _atomic_write_json, _device_name,
                                             draw_images, render_seeds, shard)
from promptrec.hub import load_hub_config, repo_id
from promptrec.seeds import assert_disjoint, derive_seed, load_seed_config

log = logging.getLogger("promptrec.style_test")
CONFIG = "configs/style_test.yaml"
_LIMIT = None


# --------------------------------------------------------------------------
# pure helpers (tested on CPU)

def load_config(path: str | Path = CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def fewshot_instruction(template: str, examples: list[str]) -> str:
    return template.format(examples="\n".join(f"- {e}" for e in examples))


def random_examples(prompts: list[str], k: int, seed: int, max_chars: int) -> list[str]:
    """k distinct prompts of at most max_chars characters, drawn deterministically from `prompts`."""
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    for i in rng.permutation(len(prompts)):
        p = " ".join(prompts[i].split())
        if p and len(p) <= max_chars and p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
            if len(out) == k:
                break
    return out


def nearest(query: np.ndarray, index: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices and cosine similarities of the k rows of `index` closest to `query` (both L2-normalised)."""
    sims = index.astype(np.float32) @ query.astype(np.float32)
    top = np.argsort(-sims, kind="stable")[:k]
    return top, sims[top]


def knn_prompts(neighbours: list[dict], k: int, max_chars: int) -> list[str]:
    """First k distinct neighbour prompts (nearest first) of at most max_chars characters."""
    out, seen = [], set()
    for n in neighbours:
        p = " ".join(n["prompt"].split())
        if p and len(p) <= max_chars and p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
            if len(out) == k:
                break
    return out


def vlm_seed(seed_cfg: dict, image_id: str, arm: str, index: int) -> int:
    return derive_seed(seed_cfg, "search", f"{image_id}|{arm}", index)


def per_image(df: pd.DataFrame, family: str, standin: str, tags: list[str]) -> pd.DataFrame:
    """One row per (arm, image): family gap and quality, over all candidates and for the CLIP-text pick."""
    ev = [t for t in tags if t.startswith("eval")]
    d = df.copy()
    d["gap"] = np.mean([d[f"{family}_{t}"] - d[f"{standin}_{t}"] for t in tags], axis=0)
    d["quality"] = d[[f"{family}_{t}" for t in ev]].mean(axis=1)
    rows = []
    for (arm, iid), g in d.groupby(["arm", "image_id"]):
        pick = g.loc[g["clip_text"].idxmax()]
        rows.append({"arm": arm, "image_id": iid, "gap": g["gap"].mean(), "quality": g["quality"].mean(),
                     "pick_gap": pick["gap"], "pick_quality": pick["quality"], "n": len(g)})
    return pd.DataFrame(rows)


def verdict(pi: pd.DataFrame, boot: dict, min_quality_diff: float) -> dict:
    """The pre-registered rule: fewshot_random vs zeroshot."""
    w = {m: pi.pivot(index="image_id", columns="arm", values=m) for m in ("gap", "quality")}
    both = w["gap"][["fewshot_random", "zeroshot"]].dropna()
    dg = paired_bootstrap_diff(both["fewshot_random"].to_numpy(), both["zeroshot"].to_numpy(), **boot)
    both = w["quality"][["fewshot_random", "zeroshot"]].dropna()
    dq = paired_bootstrap_diff(both["fewshot_random"].to_numpy(), both["zeroshot"].to_numpy(), **boot)
    ok = dg["low"] > 0 and dq["low"] > min_quality_diff
    return {"gap_diff": dg, "quality_diff": dq, "go": bool(ok)}


# --------------------------------------------------------------------------
# helpers

def _work(args, cfg) -> Path:
    return Path(args.root) / cfg["hub_prefix"]


def _images(work: Path) -> list[dict]:
    path = work / "images.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `images` first")
    rows = json.loads(path.read_text())
    return rows[:_LIMIT] if _LIMIT else rows


def _cand_path(work: Path, image_id: str, arm: str) -> Path:
    return work / "candidates" / image_id / f"{arm}.json"


def _render_path(work: Path, gen: str, image_id: str, arm: str, idx: int, tag: str) -> Path:
    return work / "renders" / gen / image_id / f"{arm}__{idx:02d}__{tag}.png"


def _seeds(seed_cfg: dict, image_id: str, tags: list[str]) -> dict:
    n_search = sum(t.startswith("search") for t in tags)
    n_eval = sum(t.startswith("eval") for t in tags)
    s = render_seeds(seed_cfg, image_id, n_search, n_eval)
    return {t: s[t] for t in tags}


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# --------------------------------------------------------------------------
# commands

def cmd_images(cfg: dict, args) -> None:
    work = _work(args, cfg)
    out = draw_images(cfg["images"], work)
    seed_cfg = load_seed_config()
    search, ev = [], []
    for r in out:
        s = _seeds(seed_cfg, r["image_id"], cfg["tags"])
        search += [v for t, v in s.items() if t.startswith("search")]
        ev += [v for t, v in s.items() if t.startswith("eval")]
        search += [vlm_seed(seed_cfg, r["image_id"], a, cfg["vlm"]["seed_index"]) for a in cfg["vlm_arms"]]
        search.append(derive_seed(seed_cfg, "search", r["image_id"], cfg["examples"]["seed_index"]))
    assert_disjoint(search=search, eval=ev)
    _atomic_write_json(work / "images.json", out)


def cmd_index(cfg: dict, args) -> None:
    import torch
    from datasets import load_dataset
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer
    work = _work(args, cfg)
    out = work / "index"
    if (out / "knn.json").exists():
        log.info("index exists: nothing to do")
        return
    m = cfg["metrics"]["clip"]
    clip = ClipImageScorer(m["model"], m["revision"], cfg["index"]["batch_size"], device=args.device,
                           dtype=cfg["index"]["dtype"] if torch.cuda.is_available() else "float32")
    ds = load_dataset(repo_id(load_hub_config(), "dataset"), split=cfg["examples"]["split"])
    n = len(ds) if not args.index_limit else min(args.index_limit, len(ds))
    t0 = time.perf_counter()
    emb = np.zeros((n, clip.model.config.projection_dim), dtype=np.float16)
    bs = cfg["index"]["batch_size"] * 8
    for s in range(0, n, bs):
        rows = ds[s:min(s + bs, n)]
        emb[s:s + len(rows["image"])] = clip.embed(rows["image"]).astype(np.float16)
        if (s // bs) % 10 == 0:
            log.info("index: %d/%d images", s + len(rows["image"]), n)
    cols = ds.select_columns(["image_name", "prompt"])[:n]
    meta = [{"image_name": a, "prompt": b} for a, b in zip(cols["image_name"], cols["prompt"])]
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "train_clip.tmp.npy"
    np.save(tmp, emb)
    os.replace(tmp, out / "train_clip.npy")
    _atomic_write_json(out / "train_meta.json", meta)
    images = json.loads((work / "images.json").read_text())
    q = clip.embed([Image.open(work / "images" / f"{r['image_id']}.png").convert("RGB") for r in images])
    knn = {}
    for r, v in zip(images, q):
        idx, sims = nearest(v, emb, 50)
        knn[r["image_id"]] = [{"train_idx": int(i), "sim": float(x), "prompt": meta[i]["prompt"]}
                              for i, x in zip(idx, sims)]
    _atomic_write_json(out / "knn.json", knn)
    secs = time.perf_counter() - t0
    _append_timing(work, "index", {"train_images": n, "seconds": secs, "device": _device_name()})
    log.info("index: %d training images in %.0f s; mean similarity of the nearest neighbour %.3f",
             n, secs, float(np.mean([v[0]["sim"] for v in knn.values()])))


def cmd_propose(cfg: dict, args) -> None:
    from PIL import Image
    work = _work(args, cfg)
    seed_cfg = load_seed_config()
    ec = cfg["examples"]
    arms = args.arms or cfg["arms"]
    todo = [(r, a) for r in shard(_images(work), args.shard, args.n_shards) for a in arms
            if not _cand_path(work, r["image_id"], a).exists()]
    log.info("propose: %d (image, arm) units to do", len(todo))
    if not todo:
        return
    meta = json.loads((work / "index" / "train_meta.json").read_text())
    knn = json.loads((work / "index" / "knn.json").read_text())
    train_prompts = [m["prompt"] for m in meta]
    prop = None
    secs = {}
    for n, (r, arm) in enumerate(todo):
        iid = r["image_id"]
        t = time.perf_counter()
        examples = None
        if arm == "true_prompt":
            texts, st = [r["prompt"]], {}
        elif arm == "knn_copy":
            texts, st = knn_prompts(knn[iid], cfg["vlm"]["n_candidates"], ec["max_chars"]), {}
        else:
            if arm == "zeroshot":
                instruction = cfg["instruction_zeroshot"]
            elif arm == "fewshot_random":
                examples = random_examples(train_prompts, ec["k"],
                                           derive_seed(seed_cfg, "search", iid, ec["seed_index"]), ec["max_chars"])
                instruction = fewshot_instruction(cfg["instruction_fewshot"], examples)
            elif arm == "fewshot_knn":
                examples = knn_prompts(knn[iid], ec["k"], ec["max_chars"])
                instruction = fewshot_instruction(cfg["instruction_fewshot"], examples)
            else:
                raise SystemExit(f"unknown arm {arm!r}")
            if prop is None:
                from promptrec.vlm.propose import Proposer
                t_load = time.perf_counter()
                prop = Proposer(cfg["vlm"], device=args.device)
                t += time.perf_counter() - t_load  # model loading is not part of the per-image time
            image = Image.open(work / "images" / f"{iid}.png").convert("RGB")
            texts, st = prop.sample(image, vlm_seed(seed_cfg, iid, arm, cfg["vlm"]["seed_index"]), instruction)
        secs.setdefault(arm, []).append(time.perf_counter() - t)
        _atomic_write_json(_cand_path(work, iid, arm), {
            "image_id": iid, "arm": arm, "examples": examples, "stats": st,
            "candidates": [{"idx": i, "text": x} for i, x in enumerate(texts)]})
        log.info("propose %d/%d %s %s: %d candidates %s", n + 1, len(todo), iid, arm, len(texts), st)
    _append_timing(work, f"propose_shard{args.shard}", {
        "seconds_per_image": {a: float(np.mean(v)) for a, v in secs.items()}, "device": _device_name()})


def cmd_render(cfg: dict, args) -> None:
    import torch
    from promptrec.gen.pipelines import Generator, is_blank, load_generator_config
    work = _work(args, cfg)
    seed_cfg = load_seed_config()
    gens = load_generator_config()
    images = shard(_images(work), args.shard, args.n_shards)
    for gen_name in (cfg["family"], cfg["standin"]):
        plan = []
        for r in images:
            seeds = _seeds(seed_cfg, r["image_id"], cfg["tags"])
            for arm in cfg["arms"]:
                path = _cand_path(work, r["image_id"], arm)
                if not path.exists():
                    raise SystemExit(f"{path} is missing: run `propose` first")
                for c in json.loads(path.read_text())["candidates"]:
                    missing = {t: s for t, s in seeds.items()
                               if not _render_path(work, gen_name, r["image_id"], arm, c["idx"], t).exists()}
                    if missing:
                        plan.append((r["image_id"], arm, c, missing))
        log.info("%s: %d (image, arm, candidate) units to render", gen_name, len(plan))
        if not plan:
            continue
        gen = Generator(gen_name, gens[gen_name], device=args.device)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        per, blanks, n_img = [], 0, 0
        for n, (iid, arm, c, missing) in enumerate(plan):
            _sync()
            t = time.perf_counter()
            imgs = gen.render_many(c["text"], list(missing.values()))
            _sync()
            per.append((time.perf_counter() - t) / len(imgs))
            for tag, img in zip(missing, imgs):
                blanks += is_blank(img)
                n_img += 1
                _atomic_save_png(img, _render_path(work, gen_name, iid, arm, c["idx"], tag))
            if n % 50 == 0 or n == len(plan) - 1:
                log.info("%s: %d/%d units, %.2f s/render, blank so far %d", gen_name, n + 1, len(plan), per[-1], blanks)
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        _append_timing(work, f"render_{gen_name}_shard{args.shard}", {
            "renders": n_img, "median_seconds_per_render": float(np.median(per)), "peak_gib": peak,
            "blank": blanks, "device": _device_name()})
        del gen
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _done(work: Path, cfg: dict, seed_cfg: dict) -> list[dict]:
    """Images whose every arm has candidates and every render."""
    out = []
    for r in json.loads((work / "images.json").read_text()):
        ok = True
        for arm in cfg["arms"]:
            p = _cand_path(work, r["image_id"], arm)
            if not p.exists():
                ok = False
                break
            for c in json.loads(p.read_text())["candidates"]:
                for gen in (cfg["family"], cfg["standin"]):
                    if not all(_render_path(work, gen, r["image_id"], arm, c["idx"], t).exists() for t in cfg["tags"]):
                        ok = False
        if ok:
            out.append(r)
    return out


def cmd_check(cfg: dict, args) -> None:
    work = _work(args, cfg)
    done = _done(work, cfg, load_seed_config())
    if not done:
        raise SystemExit("FAILED: no image has candidates and renders for every arm")
    problems = []
    for r in done:
        print(f"\n{r['image_id']} true prompt: {r['prompt']}")
        for arm in cfg["arms"]:
            data = json.loads(_cand_path(work, r["image_id"], arm).read_text())
            cands = data["candidates"]
            want = 1 if arm == "true_prompt" else cfg["vlm"]["n_candidates"]
            if len(cands) < want:
                problems.append(f"{r['image_id']} {arm}: {len(cands)} candidates < {want}")
            if arm in cfg["vlm_arms"] and sum(len(c["text"].split()) < 3 for c in cands) > len(cands) // 4:
                problems.append(f"{r['image_id']} {arm}: many candidates under 3 words")
            for c in cands[:2]:
                print(f"  {arm:15s} {c['text'][:160]}")
    timing = {p.stem: json.loads(p.read_text())[-1] for p in sorted((work / "timing").glob("*.json"))}
    if sum(t.get("blank", 0) for t in timing.values()):
        problems.append("blank renders")
    for name, t in timing.items():
        print(f"timing {name}: {t}")
    try:
        n_all = cfg["images"]["n"]
        n_c = 3 * cfg["vlm"]["n_candidates"] + cfg["vlm"]["n_candidates"] + 1  # 3 VLM arms + knn_copy + true_prompt
        prop = np.mean([sum(t["seconds_per_image"].get(a, 0) for a in cfg["vlm_arms"])
                        for k, t in timing.items() if k.startswith("propose")])
        r_fam = np.mean([t["median_seconds_per_render"] for k, t in timing.items() if k.startswith(f"render_{cfg['family']}")])
        r_std = np.mean([t["median_seconds_per_render"] for k, t in timing.items() if k.startswith(f"render_{cfg['standin']}")])
        hours = (n_all / 2) * (prop + n_c * len(cfg["tags"]) * (r_fam + r_std)) / 3600
        print(f"\nestimated time for all {n_all} images on two GPUs: {hours:.1f} h (plus model loading)")
    except (KeyError, ValueError, ZeroDivisionError):
        problems.append("timing files incomplete")
    if problems:
        raise SystemExit("FAILED pilot check:\n" + "\n".join(problems))
    print(f"pilot check passed on {len(done)} images")


def cmd_score(cfg: dict, args) -> None:
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer
    work = _work(args, cfg)
    for stale in ("scores.csv", "report.json"):
        (work / stale).unlink(missing_ok=True)
    m = cfg["metrics"]["clip"]
    clip = ClipImageScorer(m["model"], m["revision"], m["batch_size"], device=args.device)
    rows = []
    for r in _images(work):
        iid = r["image_id"]
        img = clip.embed([Image.open(work / "images" / f"{iid}.png").convert("RGB")])[0]
        for arm in cfg["arms"]:
            cands = json.loads(_cand_path(work, iid, arm).read_text())["candidates"]
            txt = clip.embed_text([c["text"] for c in cands])
            sims = {}
            for gen in (cfg["family"], cfg["standin"]):
                paths = [_render_path(work, gen, iid, arm, c["idx"], t) for c in cands for t in cfg["tags"]]
                missing = [p for p in paths if not p.exists()]
                if missing:
                    raise SystemExit(f"{len(missing)} renders missing, e.g. {missing[0]}: run `render` first")
                emb = clip.embed([Image.open(p).convert("RGB") for p in paths])
                sims[gen] = (emb @ img).reshape(len(cands), len(cfg["tags"]))
            for i, c in enumerate(cands):
                row = {"image_id": iid, "arm": arm, "idx": c["idx"], "text": c["text"],
                       "clip_text": float(txt[i] @ img)}
                for gen in (cfg["family"], cfg["standin"]):
                    for j, t in enumerate(cfg["tags"]):
                        row[f"{gen}_{t}"] = float(sims[gen][i, j])
                rows.append(row)
        log.info("scored %s", iid)
    pd.DataFrame(rows).to_csv(work / "scores.csv", index=False)
    log.info("wrote %s (%d rows)", work / "scores.csv", len(rows))


def cmd_report(cfg: dict, args) -> None:
    work = _work(args, cfg)
    df = pd.read_csv(work / "scores.csv")
    images = _images(work)
    if df["image_id"].nunique() != len(images) or set(df["arm"]) != set(cfg["arms"]):
        raise SystemExit("scores.csv does not cover every image and arm: re-run `score`")
    with open("configs/eval.yaml") as f:
        b = yaml.safe_load(f)["bootstrap"]
    boot = {"n_resamples": b["n_resamples"], "confidence": b["confidence"], "seed": b["seed"]}
    pi = per_image(df, cfg["family"], cfg["standin"], cfg["tags"])
    v = verdict(pi, boot, cfg["gate"]["min_quality_diff"])
    f = lambda d, s: f"{d['mean']:{s}} [{d['low']:{s}}, {d['high']:{s}}]"
    lines = [f"images {len(images)}; family = {cfg['family']}, stand-in = {cfg['standin']}; seeds {cfg['tags']}",
             "family_gap = CLIP(SD 1.5 render) - CLIP(Turbo render); quality = CLIP(SD 1.5 render) on eval seeds",
             "", "arm | family_gap | quality | pick family_gap | pick quality | words per candidate"]
    rep = {"arms": {}}
    words = df.assign(w=df["text"].str.split().str.len()).groupby("arm")["w"].mean()
    for arm in cfg["arms"]:
        g = pi[pi["arm"] == arm]
        res = {m: bootstrap_mean(g[m].to_numpy(), **boot) for m in ("gap", "quality", "pick_gap", "pick_quality")}
        rep["arms"][arm] = res
        lines.append(f"{arm} | {f(res['gap'], '+.4f')} | {f(res['quality'], '.4f')} | "
                     f"{f(res['pick_gap'], '+.4f')} | {f(res['pick_quality'], '.4f')} | {words[arm]:.1f}")
    lines += ["", "paired differences vs zeroshot [95% CI]"]
    for m in ("gap", "quality", "pick_gap", "pick_quality"):
        w = pi.pivot(index="image_id", columns="arm", values=m)
        for arm in cfg["arms"]:
            if arm == "zeroshot":
                continue
            d = paired_bootstrap_diff(w[arm].to_numpy(), w["zeroshot"].to_numpy(), **boot)
            rep["arms"][arm][f"{m}_minus_zeroshot"] = d
            lines.append(f"{m}: {arm} - zeroshot | {f(d, '+.4f')}")
    lines += ["", f"PRE-REGISTERED RULE: gap(fewshot_random) - gap(zeroshot) {f(v['gap_diff'], '+.4f')} (needs > 0); "
              f"quality diff {f(v['quality_diff'], '+.4f')} (lower bound needs > {cfg['gate']['min_quality_diff']})",
              f"VERDICT: {'GO' if v['go'] else 'NO-GO'} for family-style training"]
    rep["verdict"] = v
    rep["timing"] = {p.stem: json.loads(p.read_text()) for p in sorted((work / "timing").glob("*.json"))}
    _atomic_write_json(work / "report.json", rep)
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
    ap.add_argument("command", choices=["images", "index", "propose", "render", "check", "score", "report",
                                        "push", "pull"])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N images (pilot)")
    ap.add_argument("--index-limit", type=int, default=None, help="index only the first N training images (tests)")
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--message", default="update")
    args = ap.parse_args(argv)
    # fewer fragmentation OOMs; must be set before CUDA starts (torch is imported inside the commands)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    global _LIMIT
    _LIMIT = args.limit
    {"images": cmd_images, "index": cmd_index, "propose": cmd_propose, "render": cmd_render, "check": cmd_check,
     "score": cmd_score, "report": cmd_report, "push": cmd_push, "pull": cmd_pull}[args.command](cfg, args)


if __name__ == "__main__":
    main()
