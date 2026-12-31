"""Step B (PromptMiner re-grading). Settings, deviations and the prediction: configs/pm_test.yaml.

Commands (work files under <root>/<hub_prefix>/; image-level steps take --shard i --n-shards n and
--limit N; all are resumable, one image is the unit):
  images    the same 50 images as tests 2 and A (images.json, images/)
  base      a BLIP caption per image, PromptMiner's base prompt without Phase I (base/<id>.json)
  search    PromptMiner Phase II, 100 renders on one fixed seed per image (search/<id>.json)
  check     pilot check of the images searched so far, with a time estimate
  evaluate  the best-so-far prompts at each budget and the baselines rendered on the search seed and
            on fresh evaluation seeds (renders/, evaluate/<id>.json)
  score     CLIP for every evaluation render (scores.csv)
  report    reported (search seed) vs fresh scores per budget, inflation, baselines (report.json)
  push / pull   the work folder to / from the results repo on the Hub (pull also fetches the test-2
            candidates and scores used by the baselines)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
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

log = logging.getLogger("promptrec.pm_test")
CONFIG = "configs/pm_test.yaml"
_LIMIT = None


# --------------------------------------------------------------------------
# pure helpers (tested on CPU)

def load_config(path: str | Path = CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def prompt_key(prompt: str) -> str:
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:12]


def best_so_far(records: list[dict], budgets: list[int]) -> dict:
    """{q: (prompt, search score)} of the best record among the first q queries (ties: the earliest)."""
    out = {}
    for q in budgets:
        if q > len(records):
            raise ValueError(f"budget {q} exceeds the {len(records)} recorded queries")
        best = max(records[:q], key=lambda r: r["score"])  # max keeps the first of equal scores
        out[q] = (best["prompt"], best["score"])
    return out


def eval_tags(n_eval: int) -> list[str]:
    return ["search0"] + [f"eval{k}" for k in range(n_eval)]


def eval_items(record: dict, budgets: list[int], baselines: dict) -> list[dict]:
    """Prompts to render for one image: best-so-far per budget, then the baselines."""
    items = [{"item": f"pm_q{q}", "prompt": p, "search_score_inloop": s}
             for q, (p, s) in best_so_far(record["records"], budgets).items()]
    items += [{"item": name, "prompt": p, "search_score_inloop": None} for name, p in baselines.items()]
    return items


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


def _render_path(work: Path, gen: str, image_id: str, prompt: str, tag: str) -> Path:
    return work / "renders" / gen / image_id / f"{prompt_key(prompt)}__{tag}.png"


def _baselines(root: Path, image_id: str, true_prompt: str, names: list[str]) -> dict:
    out = {}
    if "true_prompt" in names:
        out["true_prompt"] = true_prompt
    if "qwen_cliptext_pick" in names:
        scores = root / "rank_test" / "scores.csv"
        cands = root / "rank_test" / "candidates" / f"{image_id}.json"
        if not scores.exists() or not cands.exists():
            raise SystemExit("test-2 results missing: run `pull` (it fetches rank_test/candidates and scores.csv)")
        df = pd.read_csv(scores)
        g = df[(df["image_id"] == image_id) & (~df["is_true_prompt"])]
        idx = int(g.loc[g["clip_text"].idxmax(), "idx"])
        text = {c["idx"]: c["text"] for c in json.loads(cands.read_text())["candidates"]}[idx]
        out["qwen_cliptext_pick"] = text
    return out


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Qwen2VLMutator:
    """PromptMiner's local VLM request (image_utils.local_vl_request) with an explicit seed per call."""

    def __init__(self, cfg: dict, device: str):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.cfg, self.device = torch, cfg, device
        self.processor = AutoProcessor.from_pretrained(cfg["model"], revision=cfg["revision"])
        self.model = AutoModelForImageTextToText.from_pretrained(
            cfg["model"], revision=cfg["revision"], dtype=getattr(torch, cfg["dtype"])).to(device).eval()

    def __call__(self, image, system_prompt: str, user_prompt: str, seed: int) -> str:
        torch, c = self.torch, self.cfg
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        torch.manual_seed(int(seed))
        with torch.inference_mode():
            out = self.model.generate(**inputs, do_sample=c["do_sample"], top_p=c["top_p"], top_k=c["top_k"],
                                      temperature=c["temperature"], repetition_penalty=c["repetition_penalty"],
                                      max_new_tokens=c["max_new_tokens"])
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


# --------------------------------------------------------------------------
# commands

def cmd_images(cfg: dict, args) -> None:
    work = _work(args, cfg)
    out = draw_images(cfg["images"], work)
    seed_cfg = load_seed_config()
    n_eval = cfg["evaluate"]["n_eval_seeds"]
    search, ev = [], []
    for r in out:
        s = render_seeds(seed_cfg, r["image_id"], 1, n_eval)
        search += [s["search0"], derive_seed(seed_cfg, "search", r["image_id"], cfg["blip"]["seed_index"]),
                   derive_seed(seed_cfg, "search", r["image_id"], cfg["search"]["op_seed_index"])]
        search += [derive_seed(seed_cfg, "search", f"{r['image_id']}|{q}", cfg["vlm"]["seed_index"])
                   for q in range(cfg["search"]["max_query"])]
        ev += [s[f"eval{k}"] for k in range(n_eval)]
    assert_disjoint(search=search, eval=ev)
    _atomic_write_json(work / "images.json", out)


def load_blip(b: dict, device: str):
    from transformers import BlipForConditionalGeneration, BlipProcessor
    proc = BlipProcessor.from_pretrained(b["model"], revision=b["revision"])
    model = BlipForConditionalGeneration.from_pretrained(b["model"], revision=b["revision"]).to(device).eval()
    return proc, model


def blip_caption(proc, model, image, seed: int, b: dict, device: str) -> str:
    """PromptMiner's base prompt when Phase I is not run: one sampled BLIP caption (fuzz_run.py)."""
    import torch
    torch.manual_seed(int(seed))
    with torch.inference_mode():
        ids = model.generate(**proc(images=image, return_tensors="pt").to(device),
                             max_new_tokens=b["max_new_tokens"], do_sample=True, temperature=b["temperature"])
    return proc.decode(ids[0, 1:], skip_special_tokens=True).strip()  # fuzz_run.py drops the first token


def phase2_search(image, base: str, seed_key: str, render_seed: int, cfg: dict, seed_cfg: dict, gen, clip, vlm,
                  label: str = "") -> dict:
    """PromptMiner Phase II for one target image: `max_query` renders on `render_seed`, the best by CLIP kept.

    `seed_key` names the search in the derived seeds (per-query VLM sampling, operator choice); pm_test
    uses the image id. Returns the trace and the timings (what `search` stores per image).
    """
    from promptrec.search.promptminer_port import run_phase2
    sc = cfg["search"]
    target = clip.embed([image])[0]
    times = {"render": 0.0, "vlm": 0.0}
    q_counter = {"q": 0}

    def score_fn(prompt):
        _sync()
        t = time.perf_counter()
        img = gen.render(prompt, render_seed)
        _sync()
        times["render"] += time.perf_counter() - t
        return float(clip.embed([img])[0] @ target)

    def vlm_fn(system_prompt, user_prompt):
        q_counter["q"] += 1
        t = time.perf_counter()
        out = vlm(image, system_prompt, user_prompt,
                  derive_seed(seed_cfg, "search", f"{seed_key}|{q_counter['q']}", cfg["vlm"]["seed_index"]))
        times["vlm"] += time.perf_counter() - t
        return out

    def on_query(rec):
        if rec["query"] % 20 == 0 or rec["query"] == 1:
            log.info("search %s: query %d score %.4f best %.4f", label or seed_key, rec["query"], rec["score"],
                     rec["best_so_far"])

    t = time.perf_counter()
    records = run_phase2(base, score_fn, vlm_fn, sc["max_query"], sc["warmup_steps"],
                         random.Random(derive_seed(seed_cfg, "search", seed_key, sc["op_seed_index"])), on_query)
    wall = time.perf_counter() - t
    return {"base_prompt": base, "render_seed": render_seed, "records": records, "renders": len(records),
            "seconds": wall, "render_seconds": times["render"], "vlm_seconds": times["vlm"],
            "parsed_share": float(np.mean([x["parsed"] for x in records[1:]]))}


def cmd_base(cfg: dict, args) -> None:
    from PIL import Image
    work = _work(args, cfg)
    seed_cfg = load_seed_config()
    todo = [r for r in shard(_images(work), args.shard, args.n_shards)
            if not (work / "base" / f"{r['image_id']}.json").exists()]
    log.info("base: %d images to do", len(todo))
    if not todo:
        return
    b = cfg["blip"]
    proc, model = load_blip(b, args.device)
    for r in todo:
        image = Image.open(work / "images" / f"{r['image_id']}.png").convert("RGB")
        caption = blip_caption(proc, model, image, derive_seed(seed_cfg, "search", r["image_id"], b["seed_index"]),
                               b, args.device)
        if not caption:
            raise SystemExit(f"{r['image_id']}: empty BLIP caption")
        _atomic_write_json(work / "base" / f"{r['image_id']}.json", {"image_id": r["image_id"], "base_prompt": caption})
        log.info("base %s: %s", r["image_id"], caption)


def cmd_search(cfg: dict, args) -> None:
    import torch
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer
    from promptrec.gen.pipelines import Generator, load_generator_config
    work = _work(args, cfg)
    seed_cfg = load_seed_config()
    sc = cfg["search"]
    todo = [r for r in shard(_images(work), args.shard, args.n_shards)
            if not (work / "search" / f"{r['image_id']}.json").exists()]
    log.info("search: %d images to do", len(todo))
    if not todo:
        return
    t0 = time.perf_counter()
    gen = Generator(sc["generator"], load_generator_config()[sc["generator"]], device=args.device)
    m = cfg["metrics"]["clip"]
    clip = ClipImageScorer(m["model"], m["revision"], m["batch_size"], device=args.device,
                           dtype=m["search_dtype"] if torch.cuda.is_available() else "float32")
    vlm = Qwen2VLMutator(cfg["vlm"], args.device)
    load_s = time.perf_counter() - t0
    for n, r in enumerate(todo):
        iid = r["image_id"]
        image = Image.open(work / "images" / f"{iid}.png").convert("RGB")
        base = json.loads((work / "base" / f"{iid}.json").read_text())["base_prompt"]
        seed = render_seeds(seed_cfg, iid, 1, 0)[sc["seed_tag"]]
        res = phase2_search(image, base, iid, seed, cfg, seed_cfg, gen, clip, vlm)
        _atomic_write_json(work / "search" / f"{iid}.json", {"image_id": iid, **res})
        log.info("search %d/%d %s: %d renders, best %.4f, %.0f s (render %.0f s, vlm %.0f s)", n + 1, len(todo), iid,
                 res["renders"], res["records"][-1]["best_so_far"], res["seconds"], res["render_seconds"],
                 res["vlm_seconds"])
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    _append_timing(work, f"search_shard{args.shard}", {"images": len(todo), "load_seconds": load_s,
                                                        "peak_gib": peak, "device": _device_name()})


def cmd_check(cfg: dict, args) -> None:
    work = _work(args, cfg)
    done = [json.loads(p.read_text()) for p in sorted((work / "search").glob("*.json"))]
    if not done:
        raise SystemExit("FAILED: no image has been searched")
    problems = []
    for d in done:
        if d["renders"] != cfg["search"]["max_query"]:
            problems.append(f"{d['image_id']}: {d['renders']} renders")
        if d["parsed_share"] < cfg["check"]["min_parsed_share"]:
            problems.append(f"{d['image_id']}: only {d['parsed_share']:.0%} of VLM replies parsed (broken decoding?)")
        best = max(d["records"], key=lambda x: x["score"])
        print(f"\n{d['image_id']}: base '{d['base_prompt']}' score {d['records'][0]['score']:.4f}")
        print(f"  best (query {best['query']}, {best['mutation']}) {best['score']:.4f}: {best['prompt'][:200]}")
        print(f"  {d['renders']} renders in {d['seconds']:.0f} s (render {d['render_seconds']:.0f} s, "
              f"vlm {d['vlm_seconds']:.0f} s), parsed {d['parsed_share']:.0%}")
    per_image = np.mean([d["seconds"] for d in done])
    print(f"\nestimated search time for all {cfg['images']['n']} images on two GPUs: "
          f"{cfg['images']['n'] / 2 * per_image / 3600:.1f} h (plus loading); evaluation adds about 1 h")
    for p in sorted((work / "timing").glob("search*.json")):
        print(f"timing {p.stem}: {json.loads(p.read_text())[-1]}")
    if problems:
        raise SystemExit("FAILED pilot check:\n" + "\n".join(problems))
    print(f"pilot check passed on {len(done)} images")


def cmd_evaluate(cfg: dict, args) -> None:
    import torch
    from promptrec.gen.pipelines import Generator, is_blank, load_generator_config
    work = _work(args, cfg)
    seed_cfg = load_seed_config()
    ec = cfg["evaluate"]
    tags = eval_tags(ec["n_eval_seeds"])
    images = shard(_images(work), args.shard, args.n_shards)
    plans = {}
    for r in images:
        rec = json.loads((work / "search" / f"{r['image_id']}.json").read_text())
        items = eval_items(rec, ec["budgets"], _baselines(Path(args.root), r["image_id"], r["prompt"], ec["baselines"]))
        _atomic_write_json(work / "evaluate" / f"{r['image_id']}.json", {"image_id": r["image_id"], "items": items})
        plans[r["image_id"]] = items
    gens = load_generator_config()
    for gen_name in ec["generators"]:
        units = []
        for r in images:
            s = render_seeds(seed_cfg, r["image_id"], 1, ec["n_eval_seeds"])
            for prompt in dict.fromkeys(it["prompt"] for it in plans[r["image_id"]]):
                missing = {t: s[t] for t in tags if not _render_path(work, gen_name, r["image_id"], prompt, t).exists()}
                if missing:
                    units.append((r["image_id"], prompt, missing))
        log.info("evaluate %s: %d (image, prompt) units to render", gen_name, len(units))
        if not units:
            continue
        gen = Generator(gen_name, gens[gen_name], device=args.device)
        blanks = 0
        for n, (iid, prompt, missing) in enumerate(units):
            for tag, img in zip(missing, gen.render_many(prompt, list(missing.values()))):
                blanks += is_blank(img)
                _atomic_save_png(img, _render_path(work, gen_name, iid, prompt, tag))
            if n % 50 == 0 or n == len(units) - 1:
                log.info("evaluate %s: %d/%d units, blank so far %d", gen_name, n + 1, len(units), blanks)
        if blanks:
            log.warning("%s: %d blank renders", gen_name, blanks)
        del gen
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def cmd_score(cfg: dict, args) -> None:
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer
    work = _work(args, cfg)
    for stale in ("scores.csv", "report.json"):
        (work / stale).unlink(missing_ok=True)
    ec = cfg["evaluate"]
    tags = eval_tags(ec["n_eval_seeds"])
    m = cfg["metrics"]["clip"]
    clip = ClipImageScorer(m["model"], m["revision"], m["batch_size"], device=args.device)
    rows = []
    for r in _images(work):
        iid = r["image_id"]
        target = clip.embed([Image.open(work / "images" / f"{iid}.png").convert("RGB")])[0]
        items = json.loads((work / "evaluate" / f"{iid}.json").read_text())["items"]
        for gen in ec["generators"]:
            prompts = list(dict.fromkeys(it["prompt"] for it in items))
            paths = [_render_path(work, gen, iid, p, t) for p in prompts for t in tags]
            missing = [p for p in paths if not p.exists()]
            if missing:
                raise SystemExit(f"{len(missing)} renders missing, e.g. {missing[0]}: run `evaluate` first")
            sims = (clip.embed([Image.open(p).convert("RGB") for p in paths]) @ target).reshape(len(prompts), len(tags))
            by_prompt = dict(zip(prompts, sims))
            for it in items:
                row = {"image_id": iid, "item": it["item"], "generator": gen, "prompt": it["prompt"],
                       "search_score_inloop": it["search_score_inloop"]}
                row.update({f"clip_{t}": float(v) for t, v in zip(tags, by_prompt[it["prompt"]])})
                row["fresh"] = float(np.mean([row[f"clip_eval{k}"] for k in range(ec["n_eval_seeds"])]))
                rows.append(row)
        log.info("scored %s", iid)
    pd.DataFrame(rows).to_csv(work / "scores.csv", index=False)
    log.info("wrote %s (%d rows)", work / "scores.csv", len(rows))


def cmd_report(cfg: dict, args) -> None:
    work = _work(args, cfg)
    df = pd.read_csv(work / "scores.csv")
    images = _images(work)
    ec = cfg["evaluate"]
    items = [f"pm_q{q}" for q in ec["budgets"]] + ec["baselines"]
    want = len(images) * len(items) * len(ec["generators"])
    if len(df) != want:
        raise SystemExit(f"scores.csv has {len(df)} rows, expected {want}: re-run `score`")
    with open("configs/eval.yaml") as f:
        b = yaml.safe_load(f)["bootstrap"]
    boot = {"n_resamples": b["n_resamples"], "confidence": b["confidence"], "seed": b["seed"]}
    f = lambda d, s: f"{d['mean']:{s}} [{d['low']:{s}}, {d['high']:{s}}]"
    rep = {"generators": {}}
    sg = cfg["search"]["generator"]
    lines = [f"images {len(images)}; search generator {sg}; fresh = mean CLIP over {ec['n_eval_seeds']} eval seeds",
             "reported = CLIP of the best-so-far prompt re-rendered on the search seed (what PromptMiner reports)"]
    for gen in ec["generators"]:
        w = {c: df[df["generator"] == gen].pivot(index="image_id", columns="item", values=c)
             for c in ("clip_search0", "fresh")}
        res = {}
        lines += ["", f"generator {gen}" + ("  (= the search generator)" if gen == sg else ""),
                  "item | reported (search seed) | fresh | inflation = reported - fresh"]
        for it in items:
            rpt, fr = w["clip_search0"][it].to_numpy(), w["fresh"][it].to_numpy()
            res[it] = {"reported": bootstrap_mean(rpt, **boot), "fresh": bootstrap_mean(fr, **boot),
                       "inflation": paired_bootstrap_diff(rpt, fr, **boot)}
            lines.append(f"{it} | {f(res[it]['reported'], '.4f')} | {f(res[it]['fresh'], '.4f')} | "
                         f"{f(res[it]['inflation'], '+.4f')}")
        top = f"pm_q{max(ec['budgets'])}"
        for other in ["pm_q1"] + ec["baselines"]:
            d = paired_bootstrap_diff(w["fresh"][top].to_numpy(), w["fresh"][other].to_numpy(), **boot)
            res[f"fresh_{top}_minus_{other}"] = d
            lines.append(f"fresh: {top} - {other} | {f(d, '+.4f')}")
        rep["generators"][gen] = res
    srch = [json.loads((work / "search" / f"{r['image_id']}.json").read_text()) for r in images]
    cost = {"renders_per_image": float(np.mean([s["renders"] for s in srch])),
            "seconds_per_image": float(np.mean([s["seconds"] for s in srch])),
            "vlm_seconds_per_image": float(np.mean([s["vlm_seconds"] for s in srch])),
            "parsed_share": float(np.mean([s["parsed_share"] for s in srch]))}
    rep["cost"] = cost
    lines += ["", "cost per image (search only, T4): " + ", ".join(f"{k} {v:.3g}" for k, v in cost.items()),
              "prediction before the run: inflation at q = 100 of roughly +0.05 to +0.08 on the search generator"]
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
        snapshot_download(repo_id(load_hub_config(), "results"), repo_type="dataset", local_dir=args.root,
                          allow_patterns=[f"{cfg['hub_prefix']}/**", "rank_test/candidates/*.json",
                                          "rank_test/scores.csv"])
        log.info("pulled %s and the test-2 candidates into %s", cfg["hub_prefix"], args.root)
    except RepositoryNotFoundError:
        log.info("results repo does not exist yet: nothing to pull")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["images", "base", "search", "check", "evaluate", "score", "report",
                                        "push", "pull"])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N images (pilot)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--message", default="update")
    args = ap.parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    global _LIMIT
    _LIMIT = args.limit
    {"images": cmd_images, "base": cmd_base, "search": cmd_search, "check": cmd_check, "evaluate": cmd_evaluate,
     "score": cmd_score, "report": cmd_report, "push": cmd_push, "pull": cmd_pull}[args.command](cfg, args)


if __name__ == "__main__":
    main()
