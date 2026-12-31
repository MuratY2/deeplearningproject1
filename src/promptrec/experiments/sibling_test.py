"""Sibling test (controlled benchmark). Settings, parts and predictions: configs/sibling_test.yaml.

An attack sees one target image; its prompt is scored against that image (seen) and against other
renders of the true prompt that it never saw (siblings). Targets are our own renders of the true
prompts, so the siblings come from exactly the same generator and settings.

Commands (work files under <root>/<hub_prefix>/; image-level steps take --shard i --n-shards n and
--limit N; all are resumable):
  images    the same 50 images and true prompts as tests 2, A and B (images.json, images/)
  targets   own targets: the true prompt rendered on the input seed (targets/<generator>/<id>.png)
  propose   Qwen3-VL-4B zero-shot candidates for every own target (candidates/<generator>/<id>.json)
  pick      CLIP-text score of the candidates and the pick (added to the same files)
  base      a BLIP caption of every own target (base/<generator>/<id>.json)
  search    PromptMiner Phase II against the own targets of `promptminer.settings` (search/<setting>/<id>.json)
  render    every setting: its prompts on its seeds, embedded with CLIP and DINOv2
            (emb/<setting>/<id>.npz, plan/<setting>/<id>.json, some PNGs under renders/)
  check     pilot check of the units finished so far, with a time estimate
  pmcheck   PromptMiner's released example target re-rendered on seed 42 and on control seeds (pmcheck/)
  score     per (setting, image, prompt): seen, sibling, self-similarity, kernel scores, MiniLM (scores.csv)
  report    tables with bootstrap intervals, best-of-N-seeds curve, the predictions (report.json)
  push / pull   the work folder to / from the results repo on the Hub (pull also fetches the step-B
            prompts and scores used by the wild setting)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from promptrec.eval.sets import set_scores, unit
from promptrec.eval.stats import bootstrap_mean, paired_bootstrap_diff
from promptrec.experiments.pm_test import best_so_far
from promptrec.experiments.rank_test import (_append_timing, _atomic_save_png, _atomic_write_json, _device_name,
                                             draw_images, shard)
from promptrec.experiments.seed_analysis import expected_max_of_subset
from promptrec.hub import load_hub_config, repo_id
from promptrec.seeds import assert_disjoint, derive_seed, load_seed_config

log = logging.getLogger("promptrec.sibling_test")
CONFIG = "configs/sibling_test.yaml"
FIELDS = ("seen", "sibling", "gap", "self_sim", "kernel_seen", "kernel_sibling", "same_seed")
_LIMIT = None


# --------------------------------------------------------------------------
# pure helpers (tested on CPU)

def load_config(path: str | Path = CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_parts(cfg: dict) -> tuple[dict, dict]:
    """(proposer settings = block `vlm` of test 2, PromptMiner settings = the step-B config)."""
    with open(cfg["proposer"]["config"]) as f:
        vlm = yaml.safe_load(f)["vlm"]
    with open(cfg["promptminer"]["config"]) as f:
        pm = yaml.safe_load(f)
    return vlm, pm


def target_key(image_id: str, generator: str) -> str:
    """Names one own target in the derived seeds, so SD 1.5 and SDXL-Turbo targets get different draws."""
    return f"{image_id}@{generator}"


def tag_seeds(seed_cfg: dict, image_id: str, s_cfg: dict, t_cfg: dict) -> dict:
    """Tag -> render seed of one image in one setting: the extra tags first, then eval0..eval(n-1).
    The seeds depend only on the image and the tag, so every prompt of an image shares them."""
    out = {}
    for tag in s_cfg["extra_tags"]:
        if tag == "input":
            out[tag] = derive_seed(seed_cfg, t_cfg["seed_purpose"], image_id, t_cfg["seed_index"])
        elif tag.startswith("search") and tag[6:].isdigit():
            out[tag] = derive_seed(seed_cfg, "search", image_id, int(tag[6:]))
        else:
            raise ValueError(f"unknown tag {tag!r}")
    out.update({f"eval{k}": derive_seed(seed_cfg, "eval", image_id, k) for k in range(s_cfg["n_eval_seeds"])})
    return out


def check_seeds(seed_cfg: dict, image_ids: list[str], cfg: dict, vlm: dict, pm: dict) -> None:
    """Input, search and evaluation seeds must never coincide."""
    t = cfg["targets"]
    inp, search, ev = [], [], []
    n_eval = max(s["n_eval_seeds"] for s in cfg["settings"].values())
    for i in image_ids:
        inp.append(derive_seed(seed_cfg, t["seed_purpose"], i, t["seed_index"]))
        search.append(derive_seed(seed_cfg, "search", i, 0))
        ev += [derive_seed(seed_cfg, "eval", i, k) for k in range(n_eval)]
        for g in t["generators"]:
            key = target_key(i, g)
            search += [derive_seed(seed_cfg, "search", key, vlm["seed_index"]),
                       derive_seed(seed_cfg, "search", key, pm["blip"]["seed_index"]),
                       derive_seed(seed_cfg, "search", key, pm["search"]["op_seed_index"])]
            search += [derive_seed(seed_cfg, "search", f"{key}|{q}", pm["vlm"]["seed_index"])
                       for q in range(pm["search"]["max_query"])]
    assert_disjoint(input=inp, search=search, eval=ev)


def resolve_items(items: list[str], sources: dict) -> list[dict]:
    """[{item, prompt}] in the configured order; stops on a missing or empty prompt."""
    out = []
    for it in items:
        prompt = sources.get(it)
        if not prompt or not prompt.strip():
            raise ValueError(f"no prompt for item {it!r}")
        out.append({"item": it, "prompt": prompt})
    return out


def pick_index(scores) -> int:
    """Index of the highest CLIP-text score (the first of equal scores)."""
    return int(np.argmax(np.asarray(scores, dtype=np.float64)))


def chunks(seq: list, n: int) -> list[list]:
    if n < 1:
        raise ValueError("chunk size must be >= 1")
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def score_unit(items: list[str], tags: list[str], emb, target, reference: str) -> list[dict]:
    """Scores of every item of one (setting, image) unit.

    emb: (n_items, n_tags, d) render embeddings; target: (d,). The evaluation tags (eval*) give the
    set scores of promptrec.eval.sets with the reference item's renders as siblings; every other tag
    gives `seen_<tag>` (similarity to the target on that single seed).
    """
    emb, target = unit(emb), unit(target)
    if emb.shape[:2] != (len(items), len(tags)):
        raise ValueError(f"embeddings {emb.shape} do not match {len(items)} items x {len(tags)} tags")
    ev = [i for i, t in enumerate(tags) if t.startswith("eval")]
    ref = emb[items.index(reference)][ev]
    rows = []
    for k, item in enumerate(items):
        row = {"item": item, **set_scores(emb[k][ev], ref, target)}
        row.update({f"seen_{t}": float(emb[k][i] @ target) for i, t in enumerate(tags) if i not in ev})
        rows.append(row)
    return rows


def psnr_small(a, b, size: int) -> float:
    """PSNR (dB) between two PIL images after reducing both to size x size grey pixels: high only if
    the two share their layout, i.e. start from the same noise."""
    from PIL import Image
    x, y = (np.asarray(im.convert("L").resize((size, size), Image.BOX), dtype=np.float64) for im in (a, b))
    mse = float(((x - y) ** 2).mean())
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def pmcheck_verdict(rows: list[dict], test_seed: int, min_margin_db: float, min_psnr_db: float) -> dict:
    """rows: one per render with noise ("cuda"/"cpu"), seed and psnr. The released target counts as made
    with `test_seed` if that render's PSNR reaches min_psnr_db and beats every other render by the margin."""
    out = {}
    for noise in sorted({r["noise"] for r in rows}):
        test = [r["psnr"] for r in rows if r["noise"] == noise and r["seed"] == test_seed]
        others = [r["psnr"] for r in rows if not (r["noise"] == noise and r["seed"] == test_seed)]
        if not test or not others:
            continue
        margin = test[0] - max(others)
        out[noise] = {"psnr": test[0], "best_other": max(others), "margin": margin,
                      "match": bool(test[0] >= min_psnr_db and margin >= min_margin_db)}
    return out


def table(per: pd.DataFrame, fields: list[str], reference: str, boot: dict) -> dict:
    """per: one row per (image_id, item). Mean of every field per item with an interval, and the paired
    difference to the reference item."""
    wide = {f: per.pivot(index="image_id", columns="item", values=f) for f in fields}
    out = {}
    for item in wide[fields[0]].columns:
        res = {f: bootstrap_mean(wide[f][item].to_numpy(), **boot) for f in fields}
        if item != reference:
            res["minus_reference"] = {f: paired_bootstrap_diff(wide[f][item].to_numpy(), wide[f][reference].to_numpy(),
                                                               **boot) for f in fields}
        out[item] = res
    return out


def quantity(per: pd.DataFrame, pred: dict, boot: dict) -> dict:
    """The bootstrap summary a prediction is about: an item's field, minus another item's and/or minus
    another field of the same item. per: the rows of the prediction's setting."""
    w = lambda item, field: per[per["item"] == item].set_index("image_id")[field].sort_index()
    a = w(pred["item"], pred["field"])
    if "minus_field" in pred:
        a = a - w(pred["item"], pred["minus_field"])
    if "minus_item" in pred:
        b = w(pred["minus_item"], pred["field"])
        if "minus_field" in pred:
            b = b - w(pred["minus_item"], pred["minus_field"])
        a = a - b
    return bootstrap_mean(a.to_numpy(), **boot)


def judge(d: dict, pred: dict) -> bool:
    """True if the summary d (mean, low, high) meets every bound the prediction names."""
    tests = {"mean_above": lambda x: d["mean"] > x, "mean_below": lambda x: d["mean"] < x,
             "low_above": lambda x: d["low"] > x, "high_below": lambda x: d["high"] < x,
             "low_below": lambda x: d["low"] < x}
    used = [k for k in tests if k in pred]
    if not used:
        raise ValueError(f"prediction {pred.get('name')!r} names no bound")
    return all(tests[k](pred[k]) for k in used)


def best_of_n(values_per_image: dict, ns: list[int], boot: dict) -> dict:
    """{n: bootstrap summary over images of the expected best of n of an image's per-seed scores}."""
    return {n: bootstrap_mean(np.array([expected_max_of_subset(v, n) for v in values_per_image.values()]), **boot)
            for n in ns}


# --------------------------------------------------------------------------
# file helpers

def _work(args, cfg) -> Path:
    return Path(args.root) / cfg["hub_prefix"]


def _images(work: Path) -> list[dict]:
    path = work / "images.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `images` first")
    rows = json.loads(path.read_text())
    return rows[:_LIMIT] if _LIMIT else rows


def _target_path(work: Path, s_cfg: dict, image_id: str) -> Path:
    if s_cfg["target"] == "own":
        return work / "targets" / s_cfg["generator"] / f"{image_id}.png"
    if s_cfg["target"] == "wild":
        return work / "images" / f"{image_id}.png"
    raise ValueError(f"unknown target kind {s_cfg['target']!r}")


def _read(path: Path, what: str) -> dict:
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `{what}` first")
    return json.loads(path.read_text())


def _sources(work: Path, root: Path, name: str, s_cfg: dict, row: dict, budget: int) -> dict:
    """item -> prompt for one image in one setting, from the files of the earlier steps."""
    iid, gen = row["image_id"], s_cfg["generator"]
    if s_cfg["target"] == "wild":
        d = _read(root / "pm_test" / "evaluate" / f"{iid}.json", "pull (it fetches pm_test/evaluate)")
        src = {it["item"]: it["prompt"] for it in d["items"]}
        if src.get("true_prompt") != row["prompt"]:
            raise SystemExit(f"{iid}: the true prompt of pm_test differs from images.json")
        return src
    src = {"true_prompt": row["prompt"]}
    if "qwen_cliptext_pick" in s_cfg["items"]:
        c = _read(work / "candidates" / gen / f"{iid}.json", "propose")
        if "pick_idx" not in c:
            raise SystemExit(f"{iid} ({gen}): candidates have no pick yet: run `pick` first")
        src["qwen_cliptext_pick"] = c["candidates"][c["pick_idx"]]["text"]
    if "blip" in s_cfg["items"]:
        src["blip"] = _read(work / "base" / gen / f"{iid}.json", "base")["base_prompt"]
    pm_item = f"pm_q{budget}"
    if pm_item in s_cfg["items"]:
        rec = _read(work / "search" / name / f"{iid}.json", "search")
        src[pm_item] = best_so_far(rec["records"], [budget])[budget][0]
    return src


def _plan(work: Path, root: Path, name: str, cfg: dict, row: dict, seed_cfg: dict) -> dict:
    s_cfg = cfg["settings"][name]
    src = _sources(work, root, name, s_cfg, row, cfg["promptminer"]["budget"])
    return {"image_id": row["image_id"], "setting": name, "generator": s_cfg["generator"],
            "items": resolve_items(s_cfg["items"], src),
            "tags": tag_seeds(seed_cfg, row["image_id"], s_cfg, cfg["targets"])}


def _unit_done(work: Path, name: str, plan: dict) -> bool:
    p = work / "plan" / name / f"{plan['image_id']}.json"
    if not p.exists() or not (work / "emb" / name / f"{plan['image_id']}.npz").exists():
        return False
    old = json.loads(p.read_text())
    return all(old.get(k) == plan[k] for k in ("items", "tags", "generator"))


def _save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _empty_cache() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _minilm(texts: list[str], refs: list[str], device: str) -> np.ndarray:
    from promptrec.eval.metrics import KaggleScorer
    with open("configs/eval.yaml") as f:
        k = yaml.safe_load(f)["kaggle_score"]
    return KaggleScorer(k["model"], k["revision"], k["batch_size"], device=device).score(texts, refs)


def _boot() -> dict:
    with open("configs/eval.yaml") as f:
        b = yaml.safe_load(f)["bootstrap"]
    return {"n_resamples": b["n_resamples"], "confidence": b["confidence"], "seed": b["seed"]}


# --------------------------------------------------------------------------
# commands

def cmd_images(cfg: dict, args) -> None:
    work = _work(args, cfg)
    out = draw_images(cfg["images"], work)
    vlm, pm = load_parts(cfg)
    check_seeds(load_seed_config(), [r["image_id"] for r in out], cfg, vlm, pm)
    _atomic_write_json(work / "images.json", out)


def cmd_targets(cfg: dict, args) -> None:
    from promptrec.gen.pipelines import Generator, is_blank, load_generator_config
    work, seed_cfg, t = _work(args, cfg), load_seed_config(), cfg["targets"]
    gens = load_generator_config()
    for g in t["generators"]:
        todo = [r for r in shard(_images(work), args.shard, args.n_shards)
                if not (work / "targets" / g / f"{r['image_id']}.png").exists()]
        log.info("targets %s: %d to render", g, len(todo))
        if not todo:
            continue
        gen = Generator(g, gens[g], device=args.device)
        for r in todo:
            img = gen.render(r["prompt"], derive_seed(seed_cfg, t["seed_purpose"], r["image_id"], t["seed_index"]))
            if is_blank(img):
                raise SystemExit(f"{r['image_id']} ({g}): blank target render")
            _atomic_save_png(img, work / "targets" / g / f"{r['image_id']}.png")
        del gen
        _empty_cache()


def cmd_propose(cfg: dict, args) -> None:
    from PIL import Image
    from promptrec.vlm.propose import Proposer
    work, seed_cfg = _work(args, cfg), load_seed_config()
    vlm, _ = load_parts(cfg)
    todo = [(g, r) for g in cfg["targets"]["generators"] for r in shard(_images(work), args.shard, args.n_shards)
            if not (work / "candidates" / g / f"{r['image_id']}.json").exists()]
    log.info("propose: %d targets to do", len(todo))
    if not todo:
        return
    prop = Proposer(vlm, device=args.device)
    secs = []
    for n, (g, r) in enumerate(todo):
        image = Image.open(work / "targets" / g / f"{r['image_id']}.png").convert("RGB")
        seed = derive_seed(seed_cfg, "search", target_key(r["image_id"], g), vlm["seed_index"])
        t = time.perf_counter()
        texts, st = prop.sample(image, seed)
        secs.append(time.perf_counter() - t)
        if not texts:
            raise SystemExit(f"{r['image_id']} ({g}): the VLM returned no candidate")
        _atomic_write_json(work / "candidates" / g / f"{r['image_id']}.json", {
            "image_id": r["image_id"], "target_generator": g, "sample_seed": seed, "stats": st,
            "candidates": [{"idx": i, "text": x} for i, x in enumerate(texts)]})
        log.info("propose %d/%d %s (%s): kept %d of %d sampled, %.1f s", n + 1, len(todo), r["image_id"], g,
                 st["n_kept"], st["n_sampled"], secs[-1])
    _append_timing(work, f"propose_shard{args.shard}", {"targets": len(todo), "seconds_per_target": float(np.mean(secs)),
                                                         "device": _device_name()})


def cmd_pick(cfg: dict, args) -> None:
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer
    work = _work(args, cfg)
    todo = []
    for g in cfg["targets"]["generators"]:
        for r in shard(_images(work), args.shard, args.n_shards):
            p = work / "candidates" / g / f"{r['image_id']}.json"
            if "pick_idx" not in _read(p, "propose"):
                todo.append((g, r, p))
    log.info("pick: %d targets to do", len(todo))
    if not todo:
        return
    m = cfg["metrics"]["clip"]
    clip = ClipImageScorer(m["model"], m["revision"], m["batch_size"], device=args.device)
    for g, r, p in todo:
        d = json.loads(p.read_text())
        target = clip.embed([Image.open(work / "targets" / g / f"{r['image_id']}.png").convert("RGB")])[0]
        scores = clip.embed_text([c["text"] for c in d["candidates"]]) @ target
        for c, s in zip(d["candidates"], scores):
            c["clip_text"] = float(s)
        d["pick_idx"] = pick_index(scores)
        _atomic_write_json(p, d)


def cmd_base(cfg: dict, args) -> None:
    from PIL import Image
    from promptrec.experiments.pm_test import blip_caption, load_blip
    work, seed_cfg = _work(args, cfg), load_seed_config()
    _, pm = load_parts(cfg)
    b = pm["blip"]
    todo = [(g, r) for g in cfg["targets"]["generators"] for r in shard(_images(work), args.shard, args.n_shards)
            if not (work / "base" / g / f"{r['image_id']}.json").exists()]
    log.info("base: %d targets to do", len(todo))
    if not todo:
        return
    proc, model = load_blip(b, args.device)
    for g, r in todo:
        image = Image.open(work / "targets" / g / f"{r['image_id']}.png").convert("RGB")
        caption = blip_caption(proc, model, image,
                               derive_seed(seed_cfg, "search", target_key(r["image_id"], g), b["seed_index"]),
                               b, args.device)
        if not caption:
            raise SystemExit(f"{r['image_id']} ({g}): empty BLIP caption")
        _atomic_write_json(work / "base" / g / f"{r['image_id']}.json",
                           {"image_id": r["image_id"], "target_generator": g, "base_prompt": caption})


def cmd_search(cfg: dict, args) -> None:
    import torch
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer
    from promptrec.experiments.pm_test import Qwen2VLMutator, phase2_search
    from promptrec.gen.pipelines import Generator, load_generator_config
    work, seed_cfg = _work(args, cfg), load_seed_config()
    _, pm = load_parts(cfg)
    sc = pm["search"]
    for name in cfg["promptminer"]["settings"]:
        s_cfg = cfg["settings"][name]
        g = s_cfg["generator"]
        if s_cfg["target"] != "own" or g != sc["generator"]:
            raise SystemExit(f"{name}: PromptMiner searches with {sc['generator']} against own targets of that generator")
        todo = [r for r in shard(_images(work), args.shard, args.n_shards)
                if not (work / "search" / name / f"{r['image_id']}.json").exists()]
        log.info("search %s: %d images to do", name, len(todo))
        if not todo:
            continue
        gen = Generator(g, load_generator_config()[g], device=args.device)
        m = pm["metrics"]["clip"]
        clip = ClipImageScorer(m["model"], m["revision"], m["batch_size"], device=args.device,
                               dtype=m["search_dtype"] if torch.cuda.is_available() else "float32")
        vlm = Qwen2VLMutator(pm["vlm"], args.device)
        for n, r in enumerate(todo):
            iid = r["image_id"]
            image = Image.open(work / "targets" / g / f"{iid}.png").convert("RGB")
            base = _read(work / "base" / g / f"{iid}.json", "base")["base_prompt"]
            seed = derive_seed(seed_cfg, "search", iid, int(sc["seed_tag"][6:]))
            res = phase2_search(image, base, target_key(iid, g), seed, pm, seed_cfg, gen, clip, vlm, label=iid)
            _atomic_write_json(work / "search" / name / f"{iid}.json", {"image_id": iid, "setting": name, **res})
            log.info("search %d/%d %s: best %.4f, %.0f s", n + 1, len(todo), iid, res["records"][-1]["best_so_far"],
                     res["seconds"])
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        _append_timing(work, f"search_{name}_shard{args.shard}", {"images": len(todo), "peak_gib": peak,
                                                                 "device": _device_name()})
        del gen, clip, vlm
        _empty_cache()


def _render_tags(gen, prompt: str, tags: dict, batch: int) -> list:
    """One image per tag. The input tag is rendered alone, by the same call that made the target."""
    out = {}
    if "input" in tags:
        out["input"] = gen.render(prompt, tags["input"])
    rest = [t for t in tags if t != "input"]
    for part in chunks(rest, batch):
        for t, img in zip(part, gen.render_many(prompt, [tags[t] for t in part])):
            out[t] = img
    return [out[t] for t in tags]


def cmd_render(cfg: dict, args) -> None:
    import torch
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer, DinoImageScorer
    from promptrec.gen.pipelines import Generator, is_blank, load_generator_config
    work, root, seed_cfg = _work(args, cfg), Path(args.root), load_seed_config()
    gens, rc, mc = load_generator_config(), cfg["render"], cfg["metrics"]
    names = args.settings.split(",") if args.settings else list(cfg["settings"])
    clip = dino = None
    for name in names:
        s_cfg = cfg["settings"][name]
        g = s_cfg["generator"]
        todo = []
        for r in shard(_images(work), args.shard, args.n_shards):
            plan = _plan(work, root, name, cfg, r, seed_cfg)
            if not _unit_done(work, name, plan):
                todo.append(plan)
        log.info("render %s: %d images to do", name, len(todo))
        if not todo:
            continue
        gen = Generator(g, gens[g], device=args.device)
        clip = clip or ClipImageScorer(mc["clip"]["model"], mc["clip"]["revision"], mc["clip"]["batch_size"],
                                       device=args.device)
        dino = dino or DinoImageScorer(mc["dino"]["model"], mc["dino"]["revision"], mc["dino"]["batch_size"],
                                       device=args.device)
        keep = set(rc["keep_png_tags"]) if name in rc["keep_png_settings"] else set()
        secs, n_img = [], 0
        for n, plan in enumerate(todo):
            iid, tags = plan["image_id"], plan["tags"]
            target = Image.open(_target_path(work, s_cfg, iid)).convert("RGB")
            done, blank = {}, 0
            _sync()
            t0 = time.perf_counter()
            for it in plan["items"]:
                if it["prompt"] not in done:      # two items can share a prompt: render it once
                    imgs = _render_tags(gen, it["prompt"], tags, rc["batch"][g])
                    blank += sum(is_blank(im) for im in imgs)
                    done[it["prompt"]] = (clip.embed(imgs), dino.embed(imgs),
                                          {t: im for t, im in zip(tags, imgs) if t in keep})
                    n_img += len(imgs)
                for tag, im in done[it["prompt"]][2].items():
                    _atomic_save_png(im, work / "renders" / name / iid / f"{it['item']}__{tag}.png")
            _sync()
            secs.append(time.perf_counter() - t0)
            _save_npz(work / "emb" / name / f"{iid}.npz",
                      clip=np.stack([done[it["prompt"]][0] for it in plan["items"]]).astype(np.float32),
                      dino=np.stack([done[it["prompt"]][1] for it in plan["items"]]).astype(np.float32),
                      target_clip=clip.embed([target])[0].astype(np.float32),
                      target_dino=dino.embed([target])[0].astype(np.float32))
            _atomic_write_json(work / "plan" / name / f"{iid}.json", {**plan, "blank": int(blank), "seconds": secs[-1]})
            if n % 5 == 0 or n == len(todo) - 1:
                log.info("render %s: %d/%d images, %.0f s for the last one", name, n + 1, len(todo), secs[-1])
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        _append_timing(work, f"render_{name}_shard{args.shard}", {
            "images": len(todo), "renders": n_img, "seconds_per_image": float(np.mean(secs)),
            "seconds_per_render": float(np.sum(secs) / n_img), "peak_gib": peak, "device": _device_name()})
        del gen
        _empty_cache()


def _unit(work: Path, name: str, image_id: str) -> tuple[dict, dict]:
    plan = json.loads((work / "plan" / name / f"{image_id}.json").read_text())
    with np.load(work / "emb" / name / f"{image_id}.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return plan, arrays


def cmd_check(cfg: dict, args) -> None:
    work, ck = _work(args, cfg), cfg["check"]
    vlm, pm = load_parts(cfg)
    n_all = cfg["images"]["n"]
    problems, per_image_s = [], 0.0
    for g in cfg["targets"]["generators"]:
        files = sorted((work / "candidates" / g).glob("*.json"))
        if not files:
            problems.append(f"no candidates for {g} targets")
        for p in files:
            d = json.loads(p.read_text())
            if len(d["candidates"]) < ck["min_candidates"]:
                problems.append(f"{d['image_id']} ({g}): only {len(d['candidates'])} candidates")
            if "pick_idx" in d:
                print(f"{g} target {d['image_id']}: pick -> {d['candidates'][d['pick_idx']]['text'][:160]}")
    for name in cfg["promptminer"]["settings"]:
        files = sorted((work / "search" / name).glob("*.json"))
        if not files:
            problems.append(f"no PromptMiner search for {name}")
        for p in files:
            d = json.loads(p.read_text())
            if d["renders"] != pm["search"]["max_query"]:
                problems.append(f"{d['image_id']}: {d['renders']} search renders")
            if d["parsed_share"] < ck["min_parsed_share"]:
                problems.append(f"{d['image_id']}: only {d['parsed_share']:.0%} of the VLM replies parsed")
            print(f"{name} {d['image_id']}: base '{d['base_prompt']}' {d['records'][0]['score']:.4f} -> best "
                  f"{d['records'][-1]['best_so_far']:.4f} in {d['seconds']:.0f} s")
        if files:
            per_image_s += float(np.mean([json.loads(p.read_text())["seconds"] for p in files]))
    for name, s_cfg in cfg["settings"].items():
        plans = sorted((work / "plan" / name).glob("*.json"))
        if not plans:
            problems.append(f"no finished render unit for {name}")
            continue
        for p in plans:
            plan, z = _unit(work, name, p.stem)
            items, tags = [it["item"] for it in plan["items"]], list(plan["tags"])
            if plan["blank"]:
                problems.append(f"{name} {p.stem}: {plan['blank']} blank renders")
            if z["clip"].shape[:2] != (len(items), len(tags)) or not np.all(np.isfinite(z["clip"])):
                problems.append(f"{name} {p.stem}: bad embeddings {z['clip'].shape}")
                continue
            rows = {r["item"]: r for r in score_unit(items, tags, z["clip"], z["target_clip"], cfg["report"]["reference"])}
            line = ", ".join(f"{k} seen {v['seen']:.3f} sibling {v['sibling']:.3f}" for k, v in rows.items())
            print(f"{name} {p.stem}: {line}")
            if s_cfg["target"] == "own" and "input" in tags:
                match = rows[cfg["report"]["reference"]]["seen_input"]
                if match < ck["min_input_match"]:
                    problems.append(f"{name} {p.stem}: the true prompt on the target's seed gives {match:.3f}, "
                                    f"not the target (renders are not reproducible)")
        per_image_s += float(np.mean([json.loads(p.read_text())["seconds"] for p in plans]))
    propose_s = []
    for p in sorted((work / "timing").glob("*.json")):
        last = json.loads(p.read_text())[-1]
        print(f"timing {p.stem}: {last}")
        if p.stem.startswith("propose"):
            propose_s.append(last["seconds_per_target"])
    if propose_s:      # one timing file per shard: average them, one proposal per own target
        per_image_s += float(np.mean(propose_s)) * len(cfg["targets"]["generators"])
    print(f"\nestimated time for all {n_all} images on two GPUs: {n_all / 2 * per_image_s / 3600:.1f} h "
          f"(search, proposals and renders; model loading comes on top)")
    if problems:
        raise SystemExit("FAILED pilot check:\n" + "\n".join(problems))
    print("pilot check passed")


def cmd_pmcheck(cfg: dict, args) -> None:
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer
    from promptrec.gen.pipelines import Generator, load_generator_config
    work, pc = _work(args, cfg), cfg["pmcheck"]
    out = work / "pmcheck"
    out.mkdir(parents=True, exist_ok=True)
    for name, sha in pc["files"].items():
        path = out / name
        if not path.exists():
            with urllib.request.urlopen(f"{pc['base_url']}/{name}") as resp:
                data = resp.read()
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise SystemExit(f"{name}: sha256 differs from the pinned file")
    png = next(n for n in pc["files"] if n.endswith(".png"))
    target = Image.open(out / png).convert("RGB")
    prompt = json.loads((out / "prompts.json").read_text())[pc["key"]]
    spec = dict(load_generator_config()[pc["generator"]], width=pc["size"], height=pc["size"])
    gen = Generator(pc["generator"], spec, device=args.device)
    m = cfg["metrics"]["clip"]
    clip = ClipImageScorer(m["model"], m["revision"], m["batch_size"], device=args.device)
    t_emb = clip.embed([target])[0]
    rows = []
    for noise, seeds in (("cuda", pc["cuda_seeds"]), ("cpu", pc["cpu_seeds"])):
        if noise == "cuda" and not str(args.device).startswith("cuda"):
            log.warning("no CUDA device: the CUDA-noise renders are skipped")
            continue
        for seed in seeds:
            img = gen.render(prompt, seed, noise_device=args.device if noise == "cuda" else "cpu")
            _atomic_save_png(img, out / f"{noise}_{seed}.png")
            rows.append({"noise": noise, "seed": seed, "psnr": psnr_small(target, img, pc["small"]),
                         "clip": float(clip.embed([img])[0] @ t_emb)})
            print(f"{noise} noise, seed {seed}: PSNR {rows[-1]['psnr']:.1f} dB at {pc['small']} px, CLIP {rows[-1]['clip']:.4f}")
    test_seed = pc["test_seed"]
    verdict = pmcheck_verdict(rows, test_seed, pc["min_margin_db"], pc["min_psnr_db"])
    _atomic_write_json(out / "result.json", {"prompt": prompt, "target_size": list(target.size), "test_seed": test_seed,
                                             "rows": rows, "verdict": verdict, "device": _device_name()})
    for noise, v in verdict.items():
        print(f"released target made with seed {test_seed} ({noise} noise)? {'YES' if v['match'] else 'no'} "
              f"(PSNR {v['psnr']:.1f} dB, best other render {v['best_other']:.1f} dB)")


def cmd_score(cfg: dict, args) -> None:
    work = _work(args, cfg)
    for stale in ("scores.csv", "report.json"):
        (work / stale).unlink(missing_ok=True)
    images = _images(work)
    ref = cfg["report"]["reference"]
    rows = []
    for name, s_cfg in cfg["settings"].items():
        for r in images:
            if not (work / "plan" / name / f"{r['image_id']}.json").exists():
                raise SystemExit(f"{name} {r['image_id']}: not rendered yet: run `render` first")
            plan, z = _unit(work, name, r["image_id"])
            items, tags = [it["item"] for it in plan["items"]], list(plan["tags"])
            if plan["blank"]:
                raise SystemExit(f"{name} {r['image_id']}: {plan['blank']} blank renders")
            c = score_unit(items, tags, z["clip"], z["target_clip"], ref)
            d = score_unit(items, tags, z["dino"], z["target_dino"], ref)
            inloop = {}
            if name in cfg["promptminer"]["settings"]:
                q = cfg["promptminer"]["budget"]
                rec = _read(work / "search" / name / f"{r['image_id']}.json", "search")
                inloop[f"pm_q{q}"] = best_so_far(rec["records"], [q])[q][1]
            for it, cr, dr in zip(plan["items"], c, d):
                row = {"setting": name, "generator": s_cfg["generator"], "image_id": r["image_id"], "item": it["item"],
                       "prompt": it["prompt"], "true_prompt": r["prompt"], "words": len(it["prompt"].split()),
                       "inloop": inloop.get(it["item"], np.nan)}
                row.update({k: v for k, v in cr.items() if k != "item"})
                row.update({f"dino_{k}": v for k, v in dr.items() if k != "item"})
                rows.append(row)
    df = pd.DataFrame(rows)
    df["minilm"] = _minilm(df["prompt"].tolist(), df["true_prompt"].tolist(), args.device)
    df.drop(columns=["true_prompt"]).to_csv(work / "scores.csv", index=False)
    log.info("wrote %s (%d rows)", work / "scores.csv", len(df))


def _fmt(d: dict, f: str = "+.4f") -> str:
    return f"{d['mean']:{f}} [{d['low']:{f}}, {d['high']:{f}}]"


def cmd_report(cfg: dict, args) -> None:
    work, root, boot = _work(args, cfg), Path(args.root), _boot()
    df = pd.read_csv(work / "scores.csv")
    images, rc = _images(work), cfg["report"]
    ref = rc["reference"]
    want = sum(len(s["items"]) for s in cfg["settings"].values()) * len(images)
    if len(df) != want:
        raise SystemExit(f"scores.csv has {len(df)} rows, expected {want}: re-run `score`")
    rep = {"settings": {}, "predictions": []}
    lines = [f"images {len(images)}; seen = CLIP similarity of fresh-seed renders to the image the attack saw; "
             f"siblings = to other renders of the true prompt (never seen); 95% bootstrap intervals over images"]
    for name, s_cfg in cfg["settings"].items():
        per = df[df["setting"] == name]
        res = {"clip": table(per, list(FIELDS), ref, boot),
               "dino": table(per, [f"dino_{f}" for f in FIELDS], ref, boot),
               "minilm": {k: float(v) for k, v in per.groupby("item")["minilm"].mean().items()},
               "words": {k: float(v) for k, v in per.groupby("item")["words"].mean().items()}}
        order = [ref] + [i for i in s_cfg["items"] if i != ref]
        lines += ["", f"== {name}: {s_cfg['target']} targets, renders by {s_cfg['generator']}, {s_cfg['n_eval_seeds']} evaluation seeds",
                  "prompt | seen image | unseen siblings | seen - siblings | self-similarity | kernel score on siblings | MiniLM to the true prompt | words"]
        if s_cfg["target"] == "wild":
            lines.append("(the target was made by another generator, so `unseen siblings` here are this generator's "
                         "renders of the true prompt, not other outputs of the target's generator)")
        for it in order:
            v = res["clip"][it]
            lines.append(f"{it} | {_fmt(v['seen'], '.4f')} | {_fmt(v['sibling'], '.4f')} | {_fmt(v['gap'])} | "
                         f"{v['self_sim']['mean']:.4f} | {v['kernel_sibling']['mean']:.4f} | {res['minilm'][it]:.3f} | "
                         f"{res['words'][it]:.0f}")
        for it in order[1:]:
            m, dm = res["clip"][it]["minus_reference"], res["dino"][it]["minus_reference"]
            lines.append(f"  {it} - {ref}: seen {_fmt(m['seen'])} | siblings {_fmt(m['sibling'])} | self-similarity "
                         f"{_fmt(m['self_sim'])} | kernel on siblings {_fmt(m['kernel_sibling'])}")
            lines.append(f"    DINOv2: seen {_fmt(dm['dino_seen'])} | siblings {_fmt(dm['dino_sibling'])} | "
                         f"self-similarity {_fmt(dm['dino_self_sim'])}")
        for tag in s_cfg["extra_tags"]:
            col = f"seen_{tag}"
            res[col] = {it: bootstrap_mean(per[per["item"] == it][col].to_numpy(), **boot) for it in order}
            lines.append(f"  similarity to the target on the single seed `{tag}`: " +
                         ", ".join(f"{it} {res[col][it]['mean']:.4f}" for it in order))
        rep["settings"][name] = res

    q = cfg["promptminer"]["budget"]
    for name in cfg["promptminer"]["settings"]:
        per = df[df["setting"] == name]
        pm_item = f"pm_q{q}"
        w = lambda item, f: per[per["item"] == item].set_index("image_id")[f].sort_index()  # noqa: E731
        res = {"reported_inloop": bootstrap_mean(w(pm_item, "inloop").to_numpy(), **boot),
               "reported": bootstrap_mean(w(pm_item, "seen_search0").to_numpy(), **boot),
               "fresh": bootstrap_mean(w(pm_item, "seen").to_numpy(), **boot),
               "inflation": paired_bootstrap_diff(w(pm_item, "seen_search0").to_numpy(), w(pm_item, "seen").to_numpy(), **boot)}
        for other in [i for i in cfg["settings"][name]["items"] if i not in (pm_item, ref)]:
            res[f"minus_{other}"] = {f: paired_bootstrap_diff(w(pm_item, f).to_numpy(), w(other, f).to_numpy(), **boot)
                                     for f in ("seen", "sibling", "kernel_sibling")}
        rep["settings"][name]["promptminer"] = res
        lines += ["", f"== PromptMiner on {name} ({q} renders on one seed)",
                  f"reported (search seed): in the loop {_fmt(res['reported_inloop'], '.4f')}, re-rendered "
                  f"{_fmt(res['reported'], '.4f')} | fresh seeds {_fmt(res['fresh'], '.4f')} | inflation {_fmt(res['inflation'])}"]
        lines += [f"{pm_item} - {k[6:]}: seen {_fmt(v['seen'])} | siblings {_fmt(v['sibling'])} | kernel on siblings "
                  f"{_fmt(v['kernel_sibling'])}" for k, v in res.items() if k.startswith("minus_")]

    curves = {}
    for name, s_cfg in cfg["settings"].items():
        if s_cfg["target"] != "wild":
            continue
        ns = [n for n in rc["best_of_n"] if n <= s_cfg["n_eval_seeds"]]
        curves[name] = {}
        lines += ["", f"== {name}: best of N seeds of ONE prompt (the prompt never changes); the score a search "
                  f"over seeds would report", "prompt | " + " | ".join(f"N={n}" for n in ns)]
        for it in s_cfg["items"]:
            vals = {}
            for r in images:
                plan, z = _unit(work, name, r["image_id"])
                tags = list(plan["tags"])
                ev = [i for i, t in enumerate(tags) if t.startswith("eval")]
                k = [x["item"] for x in plan["items"]].index(it)
                vals[r["image_id"]] = unit(z["clip"][k][ev]) @ unit(z["target_clip"])
            curves[name][it] = best_of_n(vals, ns, boot)
            lines.append(f"{it} | " + " | ".join(f"{curves[name][it][n]['mean']:.4f}" for n in ns))
        pm_scores = root / "pm_test" / "scores.csv"
        if pm_scores.exists():
            ps = pd.read_csv(pm_scores)
            ps = ps[(ps["generator"] == s_cfg["generator"]) & (ps["image_id"].isin([r["image_id"] for r in images]))]
            top = ps[ps["item"] == f"pm_q{q}"]
            if len(top):       # step B stores this budget
                curves[name]["promptminer"] = {"reported": float(top["clip_search0"].mean()),
                                               "fresh": float(top["fresh"].mean())}
                lines.append(f"PromptMiner (step B, {q} renders, prompt changes): reported "
                             f"{top['clip_search0'].mean():.4f}, fresh seeds {top['fresh'].mean():.4f}")
            for it in s_cfg["items"]:
                old = ps[ps["item"] == it].set_index("image_id")["fresh"]
                new = df[(df["setting"] == name) & (df["item"] == it)].set_index("image_id")["seen"]
                if len(old) == len(new):
                    lines.append(f"  check: {it} fresh-seed mean here {new.mean():.4f} ({s_cfg['n_eval_seeds']} seeds), "
                                 f"in step B {old.mean():.4f} (4 seeds)")
    rep["best_of_n"] = curves

    lines += ["", "== predictions written before the run"]
    for pred in cfg["predictions"]:
        per = df[df["setting"] == pred["setting"]]
        if "best_of" in pred:
            d = curves[pred["setting"]][pred["item"]][pred["best_of"]]
        else:
            d = quantity(per, pred, boot)
        ok = judge(d, pred)
        rep["predictions"].append({**pred, "observed": d, "held": ok})
        lines.append(f"{'HELD  ' if ok else 'FAILED'} {pred['name']}: {pred['text']} -> {_fmt(d)}")

    pm_res = work / "pmcheck" / "result.json"
    if pm_res.exists():
        rep["pmcheck"] = json.loads(pm_res.read_text())
        lines += ["", "== PromptMiner's released example target"]
        lines += [f"{r['noise']} noise, seed {r['seed']}: PSNR {r['psnr']:.1f} dB, CLIP {r['clip']:.4f}"
                  for r in rep["pmcheck"]["rows"]]
        lines += [f"made with seed {rep['pmcheck']['test_seed']} ({k} noise): {'YES' if v['match'] else 'no'}"
                  for k, v in rep["pmcheck"]["verdict"].items()]
    _atomic_write_json(work / "report.json", rep)
    print("\n".join(lines))


def cmd_push(cfg: dict, args) -> None:
    from huggingface_hub import HfApi
    hub = load_hub_config()
    repo = repo_id(hub, "results")
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=hub.get("private", True), exist_ok=True)
    api.upload_folder(folder_path=str(_work(args, cfg)), path_in_repo=cfg["hub_prefix"], repo_id=repo,
                      repo_type="dataset", ignore_patterns=["*.tmp", "*.tmp.png", "*.tmp.npz"],
                      commit_message=f"{cfg['hub_prefix']}: {args.message}")
    log.info("pushed %s to %s/%s", _work(args, cfg), repo, cfg["hub_prefix"])


def cmd_pull(cfg: dict, args) -> None:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError
    try:
        snapshot_download(repo_id(load_hub_config(), "results"), repo_type="dataset", local_dir=args.root,
                          allow_patterns=[f"{cfg['hub_prefix']}/**", "pm_test/evaluate/*.json", "pm_test/scores.csv"])
        log.info("pulled %s and the step-B prompts into %s", cfg["hub_prefix"], args.root)
    except RepositoryNotFoundError:
        log.info("results repo does not exist yet: nothing to pull")


def main(argv=None) -> None:
    commands = {"images": cmd_images, "targets": cmd_targets, "propose": cmd_propose, "pick": cmd_pick,
                "base": cmd_base, "search": cmd_search, "render": cmd_render, "check": cmd_check,
                "pmcheck": cmd_pmcheck, "score": cmd_score, "report": cmd_report, "push": cmd_push, "pull": cmd_pull}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(commands))
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N images (pilot)")
    ap.add_argument("--settings", default=None, help="render only these settings (comma-separated)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--message", default="update")
    args = ap.parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    global _LIMIT
    _LIMIT = args.limit
    commands[args.command](cfg, args)


if __name__ == "__main__":
    main()
