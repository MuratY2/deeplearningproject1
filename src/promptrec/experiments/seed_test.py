"""Recreate pictures from their own seed: the wording is left to find, and for some pictures the steps and guidance.

    python -m promptrec.experiments.seed_test captions --data in --out out
    python -m promptrec.experiments.seed_test refine --arm critic --data in --out out
    python -m promptrec.experiments.seed_test judge --data in --out out
    python -m promptrec.experiments.seed_test compare --data in --out out
    python -m promptrec.experiments.seed_test write --data in --out out
    python -m promptrec.experiments.seed_test words --data in --out out
    python -m promptrec.experiments.seed_test report --data in --out folder_of_the_runs
    python -m promptrec.experiments.seed_test sheets --data in --out folder_of_the_runs
    python -m promptrec.experiments.seed_test report_arms --data in --out out

`captions` renders every caption of every image once from the image's found seed, with each generator of the config, and
stores each picture and its closeness to the original (one JSON per image and generator).
`refine` rewrites the best caption in rounds with a vision-language model, rendering from the same seed.
`judge` renders the start and the best prompt of every arm with the originals' usual settings (50 steps,
guidance 7; true for 121 of the 150 confirmation images) and scores them with every metric.
`compare` is the comparison with PromptMiner's search from the same seed: for every image our prompts and its search are
rendered with the quick generator, each method's choice once with the final one, and everything is scored. Its inputs also
hold `sets` (name -> prompts) in the caption files and `pm_base/<id>.json` ({"base_prompt": text}).
`words` treats more prompt sets as `compare` treats ours, without the search; `write` makes one of them first. The caption files
also hold `again` (name -> a prompt that `compare` chose), drawn once more to check the machine. `sheets` puts the final
pictures of the arms side by side with their names hidden.
Finished files are skipped; one made from other inputs or settings stops the run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import yaml

CONFIG = "configs/seed_test.yaml"


def layout(a, b, size: int) -> float:
    """Correlation of two pictures shrunk to size x size, each colour channel centred; 0 when one is flat."""
    from PIL import Image

    def small(im):
        x = np.asarray(im.convert("RGB").resize((size, size), Image.BOX), dtype=np.float64)
        return x - x.mean(axis=(0, 1))
    x, y = small(a), small(b)
    n = np.linalg.norm(x) * np.linalg.norm(y)
    return float((x * y).sum() / n) if n > 1e-9 else 0.0


def psnr(a, b) -> float:
    d = np.asarray(a.convert("RGB"), dtype=np.float64) - np.asarray(b.convert("RGB"), dtype=np.float64)
    return float(10 * np.log10(255 ** 2 / max((d ** 2).mean(), 1e-10)))


class Closeness:
    """Every closeness score of a list of pictures to one original. Higher is closer, except dreamsim and lpips."""

    def __init__(self, cfg: dict, device: str):
        from promptrec.eval.metrics import ClipImageScorer, DinoImageScorer, DreamSimScorer, LpipsScorer
        m = cfg["metrics"]
        self.size = cfg["layout_size"]
        self.clip = ClipImageScorer(**m["clip"], device=device)
        self.dino = DinoImageScorer(**m["dino"], device=device)
        self.dream = DreamSimScorer(**m["dreamsim"], device=device) if m.get("dreamsim") else None
        self.lpips = LpipsScorer(**m["lpips"], device=device) if m.get("lpips") else None

    def __call__(self, original, pictures: list) -> dict[str, list[float]]:
        out = {}
        for name, s in (("clip", self.clip), ("dino", self.dino), ("dreamsim", self.dream)):
            if s is not None:
                e = s.embed([original, *pictures])
                sim = e[1:] @ e[0]
                out[name] = [float(v) for v in (1 - sim if name == "dreamsim" else sim)]
        if self.lpips is not None:
            out["lpips"] = [float(v) for v in self.lpips.distance([original] * len(pictures), pictures)]
        out["layout"] = [layout(original, p, self.size) for p in pictures]
        out["psnr"] = [psnr(original, p) for p in pictures]
        return out


def render_prompts(gen, prompts: list[str], seed: int, batch: int) -> list:
    """One picture per prompt, all from the start noise of the same seed."""
    s, out = gen.spec, []
    for i in range(0, len(prompts), batch):
        part = prompts[i:i + batch]
        g = [gen.torch.Generator(device=gen.device).manual_seed(int(seed)) for _ in part]
        out += gen.pipe(prompt=part, num_inference_steps=s["steps"], guidance_scale=s["guidance"], width=s["width"],
                        height=s["height"], generator=g).images
    return out


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def fingerprint(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def finished(path: Path, made_from: str) -> bool:
    """True if `path` exists and was made from these inputs and settings; stops the run if it was made from others."""
    if not path.exists():
        return False
    if json.loads(path.read_text()).get("made_from") != made_from:
        raise SystemExit(f"{path} was made from other inputs or settings: use another --out")
    return True


def load_inputs(data: Path) -> tuple[list[dict], dict[str, list[str]]]:
    """Images and their captions, all checked before any model is loaded."""
    rows, texts = json.loads((data / "images.json").read_text()), {}
    for r in rows:
        iid = r["image_id"]
        texts[iid] = json.loads((data / "captions" / f"{iid}.json").read_text())["candidates"]
        if not texts[iid] or not all(isinstance(t, str) and t.strip() for t in texts[iid]):
            raise ValueError(f"{iid}: captions must be a list of texts")
        if not isinstance(r["seed"], int) or not (data / "images" / f"{iid}.png").exists():
            raise ValueError(f"{iid}: needs a whole-number seed and a picture")
    return rows, texts


def cmd_captions(cfg: dict, data: Path, out: Path, device: str) -> None:
    from PIL import Image
    from promptrec.gen.pipelines import Generator, is_blank, load_generator_config
    (rows, texts_of), specs = load_inputs(data), load_generator_config()
    keys = {(g, r["image_id"]): fingerprint(specs[g], texts_of[r["image_id"]], r["seed"], cfg["metrics"], cfg["layout_size"], cfg["pictures"])
            for g in cfg["captions"]["generators"] for r in rows}
    todo = {g: [r for r in rows if not finished(out / "captions" / g / f"{r['image_id']}.json", keys[g, r["image_id"]])]
            for g in cfg["captions"]["generators"]}
    if not any(todo.values()):
        return
    close = Closeness(cfg, device)
    for g, mine in todo.items():
        if not mine:
            continue
        gen, pic = Generator(g, specs[g], device=device), cfg["pictures"]
        for n, r in enumerate(mine):
            iid, t = r["image_id"], time.time()
            texts = texts_of[iid]
            images = render_prompts(gen, texts, r["seed"], cfg["captions"]["batch"][g])
            seconds = time.time() - t
            d = out / "pictures" / g / iid
            d.mkdir(parents=True, exist_ok=True)
            for k, im in enumerate(images):
                im.save(d / f"{k:02d}.{pic['format'].lower()}", pic["format"], quality=pic["quality"])
            write_json(out / "captions" / g / f"{iid}.json", {
                "image_id": iid, "made_from": keys[g, iid], "seed": int(r["seed"]), "generator": g, "spec": specs[g], "candidates": texts,
                "seconds": seconds, "blank": [is_blank(im) for im in images],
                "scores": close(Image.open(data / "images" / f"{iid}.png").convert("RGB"), images)})
            print(f"captions {g} {n + 1}/{len(mine)} {iid}: {seconds:.0f} s", flush=True)
        del gen


def total(scores: dict[str, list[float]], choose: list[str]) -> np.ndarray:
    return np.sum([scores[m] for m in choose], axis=0)


def refine_one(start: str, start_score: float, propose, score, rounds: int) -> dict:
    """Greedy rounds: `propose(round, prompt, picture)` gives new prompts, `score(prompts)` their (scores, pictures).
    A round's best replaces the current prompt only if it scores higher. The start is rendered again to have its picture."""
    _, pics = score([start])
    best, records = {"prompt": start, "score": start_score, "picture": pics[0]}, []
    for r in range(rounds):
        texts = propose(r, best["prompt"], best["picture"])
        if not texts:
            continue
        values, pics = score(texts)
        records += [{"round": r, "prompt": t, "score": float(v), "from": best["prompt"]} for t, v in zip(texts, values)]
        k = int(np.argmax(values))
        if values[k] > best["score"]:
            best = {"prompt": texts[k], "score": float(values[k]), "picture": pics[k]}
    return {"start": start, "start_score": start_score, "best": best["prompt"], "best_score": best["score"], "records": records}


def arm_settings(arms: dict, arm: str) -> dict:
    """An arm's settings; `like` takes over those of another arm."""
    a = arms[arm]
    return {**arms[a["like"]], **{k: v for k, v in a.items() if k != "like"}} if "like" in a else a


def cmd_refine(cfg: dict, data: Path, out: Path, device: str, arm: str) -> None:
    from PIL import Image
    from promptrec.gen.pipelines import Generator, load_generator_config
    from promptrec.seeds import derive_seed, load_seed_config
    from promptrec.vlm.propose import Proposer
    rc, (rows, _) = cfg["refine"], load_inputs(data)
    a, g, seed_cfg = arm_settings(rc["arms"], arm), rc["generator"], load_seed_config()
    vlm_cfg, weights = dict(rc["vlm"]), ""
    if a.get("adapter"):
        vlm_cfg["adapter"] = {"dir": str(data / a["adapter"])}
        weights = hashlib.sha256((data / a["adapter"] / "adapter_model.safetensors").read_bytes()).hexdigest()[:16]
    extra = {}
    if a.get("extra"):
        n_new = rc["rounds"] * rc["per_round"]
        extra = {r["image_id"]: json.loads((data / "captions" / f"{r['image_id']}.json").read_text())["extra"][:n_new] for r in rows}
        if any(len(x) != n_new for x in extra.values()):
            raise ValueError(f"arm {arm} needs {n_new} extra prompts per image")
    stored = {r["image_id"]: json.loads((out / rc["start"] / g / f"{r['image_id']}.json").read_text()) for r in rows}
    spec = load_generator_config()[g]
    keys = {i: fingerprint(spec, d["candidates"], d["scores"], d["seed"], a, rc["vlm"], rc["rounds"], rc["seed_index"], cfg["choose"],
                           *([weights] if weights else []), *([extra[i]] if extra else []))
            for i, d in stored.items()}
    todo = [r for r in rows if not finished(out / "refine" / arm / f"{r['image_id']}.json", keys[r["image_id"]])]
    if not todo:
        return
    close = Closeness({**cfg, "metrics": {m: v for m, v in cfg["metrics"].items() if m in ("clip", "dino")}}, device)
    gen, vlm = Generator(g, spec, device=device), None if extra else Proposer(vlm_cfg, device=device)
    for n, r in enumerate(todo):
        iid, t = r["image_id"], time.time()
        original = Image.open(data / "images" / f"{iid}.png").convert("RGB")
        values = total(stored[iid]["scores"], cfg["choose"])

        def propose(k, prompt, picture):
            if extra:
                return extra[iid][k * rc["per_round"]:(k + 1) * rc["per_round"]]
            seed = derive_seed(seed_cfg, "search", f"{iid}|{arm}|{k}", rc["seed_index"])
            return vlm.sample([original, picture] if a["see_render"] else original, seed, a["instruction"].format(prompt=prompt))[0]

        def score(prompts):
            pics = render_prompts(gen, prompts, r["seed"], 1)
            return total(close(original, pics), cfg["choose"]), pics
        k = int(np.argmax(values))
        res = refine_one(stored[iid]["candidates"][k], float(values[k]), propose, score, rc["rounds"])
        write_json(out / "refine" / arm / f"{iid}.json", {"image_id": iid, "made_from": keys[iid], "arm": arm, "seed": int(r["seed"]), "seconds": time.time() - t, **res})
        print(f"refine {arm} {n + 1}/{len(todo)} {iid}: {res['start_score']:.3f} -> {res['best_score']:.3f}, {time.time() - t:.0f} s | {res['best'][:150]}", flush=True)


def cmd_judge(cfg: dict, data: Path, out: Path, device: str) -> None:
    from PIL import Image
    from promptrec.gen.pipelines import Generator, load_generator_config
    rows, _ = load_inputs(data)
    traces = {p.parent.name: p.parent for p in sorted((out / "refine").glob("*/*.json"))}
    g, pic, jobs, keys = cfg["judge"]["generator"], cfg["pictures"], {}, {}
    spec = load_generator_config()[g]
    for arm, d in traces.items():
        for r in rows:
            f = d / f"{r['image_id']}.json"
            if f.exists():
                d_ = json.loads(f.read_text())
                key = fingerprint(spec, d_["start"], d_["best"], r["seed"], cfg["metrics"], cfg["layout_size"], pic)
                if not finished(out / "judge" / arm / f.name, key):
                    jobs[arm, r["image_id"]], keys[arm, r["image_id"]] = (r, d_), key
    if not jobs:
        return
    gen, close = Generator(g, spec, device=device), Closeness(cfg, device)
    for (arm, iid), (r, d) in jobs.items():
        images = render_prompts(gen, [d["start"], d["best"]], r["seed"], 1)
        p = out / "pictures" / "judge" / arm
        p.mkdir(parents=True, exist_ok=True)
        images[1].save(p / f"{iid}.{pic['format'].lower()}", pic["format"], quality=pic["quality"])
        s = close(Image.open(data / "images" / f"{iid}.png").convert("RGB"), images)
        write_json(out / "judge" / arm / f"{iid}.json", {"image_id": iid, "made_from": keys[arm, iid], "arm": arm, "generator": g, "prompts": [d["start"], d["best"]], "scores": s})
        print(f"judge {arm} {iid}: dreamsim {s['dreamsim'][0]:.3f} -> {s['dreamsim'][1]:.3f}", flush=True)


def own_picks(ours: dict[str, dict], choose: list[str]) -> dict[str, tuple[str, int]]:
    """Which render every way of choosing returns for our prompt sets: name -> (list, index)."""
    out = {}
    for name, s in ours.items():
        out |= {f"{name}": (name, int(np.argmax(total(s, choose)))), f"{name}_clip": (name, int(np.argmax(s["clip"]))), f"{name}_first": (name, 0)}
    return out


def picks(ours: dict[str, dict], pm: dict, pm_clip: list[float], choose: list[str], short: int) -> dict[str, tuple[str, int]]:
    """The same with PromptMiner's search; `pm_clip` are the scores its own search used."""
    t = total(pm, choose)
    return own_picks(ours, choose) | {"pm": ("pm", int(np.argmax(pm_clip))), "pm_our_choice": ("pm", int(np.argmax(t))),
                                      "pm_short": ("pm", int(np.argmax(pm_clip[:short]))), "pm_short_our_choice": ("pm", int(np.argmax(t[:short])))}


def finish(out: Path, pic: dict, final, close, original, iid: str, seed: int, prompts: dict, pictures: dict, chosen: dict) -> tuple[dict, dict]:
    """Every chosen prompt drawn once with the final settings and scored, all pictures saved: (blank or not, scores by way of choosing)."""
    from promptrec.gen.pipelines import is_blank
    shown = sorted(set(chosen.values()))
    ends = render_prompts(final, [prompts[k][i] for k, i in shown], seed, 1)
    end_scores = close(original, ends)
    for where, items in (("search", [(k, i, im) for k, v in pictures.items() for i, im in enumerate(v)]),
                         ("final", [(k, i, im) for (k, i), im in zip(shown, ends)])):
        for k, i, im in items:
            d = out / "pictures" / where / iid / k
            d.mkdir(parents=True, exist_ok=True)
            im.save(d / f"{i:03d}.{pic['format'].lower()}", pic["format"], quality=pic["quality"])
    return ({f"{k}/{i}": is_blank(im) for (k, i), im in zip(shown, ends)},
            {name: {m: end_scores[m][shown.index(p)] for m in end_scores} for name, p in chosen.items()})


def cmd_compare(cfg: dict, data: Path, out: Path, device: str) -> None:
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer
    from promptrec.experiments.pm_test import Qwen2VLMutator, phase2_search
    from promptrec.gen.pipelines import Generator, load_generator_config
    from promptrec.seeds import load_seed_config
    c, (rows, _), specs, seed_cfg = cfg["compare"], load_inputs(data), load_generator_config(), load_seed_config()
    pm_cfg, pic = yaml.safe_load(Path(c["promptminer"]).read_text()), cfg["pictures"]
    inputs, keys = {}, {}
    for r in rows:
        iid = r["image_id"]
        sets = json.loads((data / "captions" / f"{iid}.json").read_text())["sets"]
        sets = {k: sets[k] for k in c["sets"]}
        base = json.loads((data / "pm_base" / f"{iid}.json").read_text())["base_prompt"]
        inputs[iid] = (sets, base)
        keys[iid] = fingerprint(sets, base, r["seed"], c, cfg["choose"], cfg["metrics"], cfg["layout_size"], specs[c["generator"]], specs[c["final"]],
                                pm_cfg["vlm"], pm_cfg["search"], pm_cfg["metrics"], seed_cfg)
    todo = [r for r in rows if not finished(out / "compare" / f"{r['image_id']}.json", keys[r["image_id"]])]
    if not todo:
        return
    gen, close = Generator(c["generator"], specs[c["generator"]], device=device), Closeness(cfg, device)
    final = Generator(c["final"], specs[c["final"]], device=device, share=gen)
    m, vlm = pm_cfg["metrics"]["clip"], Qwen2VLMutator(pm_cfg["vlm"], device)
    clip = ClipImageScorer(m["model"], m["revision"], m["batch_size"], device=device, dtype=m["search_dtype"])

    class Keep:
        """PromptMiner's generator: renders as ours do and keeps the pictures."""
        def __init__(self):
            self.pictures = []

        def render(self, prompt, seed):
            self.pictures += render_prompts(gen, [prompt], seed, 1)
            return self.pictures[-1]
    for n, r in enumerate(todo):
        iid, t0 = r["image_id"], time.time()
        original = Image.open(data / "images" / f"{iid}.png").convert("RGB")
        (sets, base), pictures, prompts, seconds = inputs[iid], {}, dict(inputs[iid][0]), {}
        for name, texts in sets.items():
            t = time.time()
            pictures[name] = render_prompts(gen, texts, r["seed"], 1)
            seconds[name] = time.time() - t
        keep = Keep()
        trace = phase2_search(original, base, iid, int(r["seed"]), pm_cfg, seed_cfg, keep, clip, vlm)
        pictures["pm"], prompts["pm"], seconds["pm"] = keep.pictures, [x["prompt"] for x in trace["records"]], trace["seconds"]
        scores = {k: close(original, v) for k, v in pictures.items()}
        chosen = picks({k: scores[k] for k in sets}, scores["pm"], [x["score"] for x in trace["records"]], cfg["choose"], c["short_budget"])
        blank, ends = finish(out, pic, final, close, original, iid, r["seed"], prompts, pictures, chosen)
        write_json(out / "compare" / f"{iid}.json", {
            "image_id": iid, "made_from": keys[iid], "seed": int(r["seed"]), "seconds": seconds, "total_seconds": time.time() - t0,
            "prompts": prompts, "search_scores": scores, "pm_trace": trace, "picks": chosen, "blank": blank, "final": ends})
        f = [ends[k]["dreamsim"] for k in (c["sets"][0], "pm", "pm_our_choice")]
        print(f"compare {n + 1}/{len(todo)} {iid}: {time.time() - t0:.0f} s, dreamsim ours {f[0]:.3f} pm {f[1]:.3f} pm with our choice {f[2]:.3f}", flush=True)


def fitting(texts: list[str], tokenizer, longest: int) -> list[str]:
    """The texts the generator's text encoder reads to the end (`longest` counts its start and end marks)."""
    return [t for t in texts if len(tokenizer(t, truncation=False).input_ids) <= longest]


def cmd_write(cfg: dict, data: Path, out: Path, device: str) -> None:
    """The written prompt set of `words`: the untrained model with this set's own instruction, only prompts that are read to the end."""
    from PIL import Image
    from transformers import CLIPTokenizer
    from promptrec.gen.pipelines import load_generator_config
    from promptrec.seeds import derive_seed, load_seed_config
    from promptrec.vlm.propose import Proposer, distinct
    c, seed_cfg = cfg["words"], load_seed_config()
    w, spec, rows = c["write"], load_generator_config()[c["generator"]], json.loads((data / "images.json").read_text())
    vlm = {**yaml.safe_load(Path(w["writer"]).read_text())["vlm"], **w["sampling"], "instruction": w["instruction"]}
    key = fingerprint(vlm, w["set"], w["n"], w["longest"], w["rounds"], w["seed_index"], spec["model"], spec["revision"], seed_cfg)
    todo = [r for r in rows if not finished(out / "written" / w["set"] / f"{r['image_id']}.json", key)]
    if not todo:
        return
    writer = Proposer(vlm, device)
    tokenizer = CLIPTokenizer.from_pretrained(spec["model"], revision=spec["revision"], subfolder="tokenizer")
    for n, r in enumerate(todo):
        iid, t0, kept, drawn = r["image_id"], time.time(), [], 0
        image = Image.open(data / "images" / f"{iid}.png").convert("RGB")
        for k in range(w["rounds"]):
            texts, st = writer.sample(image, derive_seed(seed_cfg, "search", f"{iid}|{w['set']}|{k}", w["seed_index"]), w["instruction"])
            drawn += st["n_sampled"]
            kept = distinct(kept + fitting(texts, tokenizer, w["longest"]), w["n"])
            if len(kept) == w["n"]:
                break
        write_json(out / "written" / w["set"] / f"{iid}.json", {"image_id": iid, "made_from": key, "prompts": kept, "n_sampled": drawn, "seconds": time.time() - t0})
        print(f"write {n + 1}/{len(todo)} {iid}: {len(kept)} prompts of {drawn} drawn, {time.time() - t0:.0f} s", flush=True)


def cmd_words(cfg: dict, data: Path, out: Path, device: str) -> None:
    """More prompt sets on the pictures of `compare`: drawn, chosen and finished in the same way, without PromptMiner's search."""
    from PIL import Image
    from promptrec.gen.pipelines import Generator, load_generator_config
    c, (rows, _), specs = cfg["words"], load_inputs(data), load_generator_config()
    inputs, keys = {}, {}
    for r in rows:
        iid = r["image_id"]
        f = json.loads((data / "captions" / f"{iid}.json").read_text())
        written = {c["write"]["set"]: json.loads((out / "written" / c["write"]["set"] / f"{iid}.json").read_text())["prompts"]}
        sets = {k: (f["sets"] | written)[k] for k in c["sets"]}
        if not all(sets.values()):
            raise SystemExit(f"{iid}: a prompt set is empty")
        inputs[iid] = (sets, {k: f["again"][k] for k in c["again"]})
        keys[iid] = fingerprint(inputs[iid], r["seed"], cfg["choose"], cfg["metrics"], cfg["layout_size"], specs[c["generator"]], specs[c["final"]])
    todo = [r for r in rows if not finished(out / "compare" / f"{r['image_id']}.json", keys[r["image_id"]])]
    if not todo:
        return
    gen, close = Generator(c["generator"], specs[c["generator"]], device=device), Closeness(cfg, device)
    final = Generator(c["final"], specs[c["final"]], device=device, share=gen)
    for n, r in enumerate(todo):
        iid, t0, (sets, again), pictures, seconds = r["image_id"], time.time(), inputs[r["image_id"]], {}, {}
        original = Image.open(data / "images" / f"{iid}.png").convert("RGB")
        for name, texts in sets.items():
            t = time.time()
            pictures[name] = render_prompts(gen, texts, r["seed"], 1)
            seconds[name] = time.time() - t
        scores = {k: close(original, v) for k, v in pictures.items()}
        prompts = sets | {f"{k}_again": [text] for k, text in again.items()}
        chosen = {k: own_picks(scores, cfg["choose"])[k] for k in sets} | {f"{k}_again": (f"{k}_again", 0) for k in again}      # our rule only
        blank, ends = finish(out, cfg["pictures"], final, close, original, iid, r["seed"], prompts, pictures, chosen)
        write_json(out / "compare" / f"{iid}.json", {
            "image_id": iid, "made_from": keys[iid], "seed": int(r["seed"]), "seconds": seconds, "total_seconds": time.time() - t0,
            "prompts": prompts, "search_scores": scores, "picks": chosen, "blank": blank, "final": ends})
        print(f"words {n + 1}/{len(todo)} {iid}: {time.time() - t0:.0f} s, dreamsim " + " ".join(f"{k} {ends[k]['dreamsim']:.3f}" for k in sets), flush=True)


def cmd_sheets(cfg: dict, data: Path, out: Path, device: str) -> None:
    """Side by side: every original with the final picture of each arm, in an order of its own, named by letters. The key is a file apart."""
    from PIL import Image, ImageDraw, ImageFont
    s, rows, fmt = cfg["sheets"], json.loads((data / "images.json").read_text()), cfg["pictures"]["format"].lower()
    rng, side, gap, top = np.random.default_rng(s["order_seed"]), s["side"], s["gap"], s["label"]
    letters, key = "ABCDEFGH"[:len(s["arms"])], [("picture", "letter", "arm")]
    folder = out / s["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    font, pages = ImageFont.load_default(size=top - 10), []
    for start in range(0, len(rows), s["rows"]):
        part = rows[start:start + s["rows"]]
        page = Image.new("RGB", (gap + (side + gap) * (1 + len(letters)), gap + (side + top + gap) * len(part)), "white")
        draw = ImageDraw.Draw(page)
        for y, r in enumerate(part):
            order = rng.permutation(len(letters))
            iid, number, y0 = r["image_id"], start + y + 1, gap + (side + top + gap) * y
            shown = [("original", data / "images" / f"{iid}.png")]
            for letter, k in zip(letters, order):
                arm, (run, name) = list(s["arms"].items())[k]
                res = json.loads((out / cfg["report"]["runs"][run] / "compare" / f"{iid}.json").read_text())
                group, i = res["picks"][name]
                shown.append((letter, out / cfg["report"]["runs"][run] / "pictures" / "final" / iid / group / f"{i:03d}.{fmt}"))
                key.append((number, letter, arm))
            for x, (label, f) in enumerate(shown):
                x0 = gap + (side + gap) * x
                draw.text((x0, y0), f"{number}  original" if x == 0 else f"{number}{label}", fill="black", font=font)
                page.paste(Image.open(f).convert("RGB").resize((side, side), Image.LANCZOS), (x0, y0 + top))
        pages.append(page)
        page.save(folder / f"sheet_{len(pages):02d}.jpg", quality=s["quality"])
    pages[0].save(folder / "sheets.pdf", save_all=True, append_images=pages[1:], quality=s["quality"])
    with open(folder / "key.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(key)              # quotes names that hold a comma
    print(f"{len(rows)} pictures on {len(pages)} sheets below {folder}")


def paired(a: list[float], b: list[float], n_resamples: int, confidence: float, seed: int) -> dict:
    from promptrec.eval.stats import paired_bootstrap_diff
    d = np.asarray(a) - np.asarray(b)
    r = paired_bootstrap_diff(np.asarray(a), np.asarray(b), n_resamples=n_resamples, confidence=confidence, seed=seed)
    return {"mean": r["mean"], "low": r["low"], "high": r["high"], "a_lower": int((d < 0).sum()), "n": len(d)}


def read_groups(f: Path, ids: list[str]) -> dict[str, list[str]]:
    """The groups the results are split by; every image of the test must be in at least one, no unknown one may be named."""
    if not f.exists():
        raise SystemExit(f"{f} is missing: the promised splits need it")
    groups = json.loads(f.read_text())
    named = {i for g in groups.values() for i in g}
    if named != set(ids):
        raise SystemExit(f"{f} does not name exactly the images of images.json")
    return {"all": ids, **groups}


def print_pairs(rc: dict, groups: dict[str, list[str]], pairs: list[tuple[str, dict, dict]]) -> dict:
    """pairs: (name, values of a, values of b), values = image id -> metric -> number. Each pair uses every image both sides have."""
    res = {}
    for g, group in groups.items():
        print(f"\n{g}: a minus b (dreamsim, lpips: below 0 = a closer)")
        for name, a, b in pairs:
            ids = [i for i in group if i in a and i in b]
            if len(ids) < 2:
                print(f"  {name}: {len(ids)} images, too few")
                continue
            for x in rc["metrics"]:
                d = paired([a[i][x] for i in ids], [b[i][x] for i in ids], **rc["bootstrap"])
                res.setdefault(g, {}).setdefault(name, {})[x] = d
                if x in rc["metrics"][:2]:
                    print(f"  {name}: {x} {d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}], a lower on {d['a_lower']}/{d['n']}")
    return res


def print_means(values: dict[str, dict], metrics: list[str]) -> dict:
    out = {}
    for name, v in values.items():
        out[name] = {"n": len(v), **{x: float(np.mean([r[x] for r in v.values()])) for x in metrics}}
        print(f"{name:28} n {len(v):3} " + " ".join(f"{x} {out[name][x]:.3f}" for x in metrics))
    return out


def cmd_report(cfg: dict, data: Path, out: Path, device: str) -> None:
    """Means and paired differences of the runs of `compare`; --out is the folder of the runs."""
    rc, ids = cfg["report"], [r["image_id"] for r in json.loads((data / "images.json").read_text())]
    groups = read_groups(data / rc["groups"], ids)
    runs = {k: {p.stem: json.loads(p.read_text()) for p in sorted((out / d / "compare").glob("*.json")) if p.stem in ids} for k, d in rc["runs"].items()}
    runs = {k: v for k, v in runs.items() if v}
    if not runs:
        raise SystemExit(f"no results below {out}")
    print(", ".join(f"{k}: {len(v)} of {len(ids)} images, {sum(any(r['blank'].values()) for r in v.values())} with a blank final render" for k, v in runs.items()))
    values = {f"{k} {w}": {i: r["final"][w] for i, r in v.items()} for k, v in runs.items() for w in next(iter(v.values()))["final"]}
    values |= {f"{k} {s} all": {i: {x: float(np.mean(r["search_scores"][s][x])) for x in rc["metrics"]} for i, r in v.items()}      # mean of a set's quick drawings
               for k, v in runs.items() for s in next(iter(v.values())).get("search_scores", {})}
    pairs = [(f"{' '.join(a)} - {' '.join(b)}", values[" ".join(a)], values[" ".join(b)]) for a, b in rc["pairs"] if a[0] in runs and b[0] in runs]
    seconds = {k: {n: float(np.mean([r["seconds"][n] for r in v.values()])) for n in next(iter(v.values()))["seconds"]} for k, v in runs.items()}
    write_json(out / "report.json", {"seconds": seconds, "means": print_means(values, rc["metrics"]), "pairs": print_pairs(rc, groups, pairs)})


def cmd_report_arms(cfg: dict, data: Path, out: Path, device: str) -> None:
    """Means and paired differences of the arms of `refine` after `judge` (final renders)."""
    rc, ids = cfg["report"], [r["image_id"] for r in json.loads((data / "images.json").read_text())]
    groups, values, starts = read_groups(data / rc["groups"], ids), {}, {}
    for arm in sorted({x for pair in rc["arms"] for x in pair} - {"start"}):
        files = {p.stem: json.loads(p.read_text()) for p in sorted((out / "judge" / arm).glob("*.json"))}
        if set(files) != set(ids):
            raise SystemExit(f"arm {arm}: {len(files)} judged images, {len(ids)} expected")
        values[arm] = {i: {x: r["scores"][x][1] for x in rc["metrics"]} for i, r in files.items()}
        starts[arm] = {i: r["prompts"][0] for i, r in files.items()}
        values["start"] = {i: {x: r["scores"][x][0] for x in rc["metrics"]} for i, r in files.items()}
    if any(s != next(iter(starts.values())) for s in starts.values()):
        raise SystemExit("the arms did not start from the same prompts")
    pairs = [(f"{a} - {b}", values[a], values[b]) for a, b in rc["arms"]]
    write_json(out / "report_arms.json", {"means": print_means(values, rc["metrics"]), "pairs": print_pairs(rc, groups, pairs)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["captions", "refine", "judge", "compare", "write", "words", "report", "report_arms", "sheets"])
    ap.add_argument("--arm", help="refine: an arm of the config")
    ap.add_argument("--generator", help="captions: only this generator of the config's list")
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.generator:
        if a.generator not in cfg["captions"]["generators"]:
            raise SystemExit(f"{a.generator} is not in captions.generators")
        cfg["captions"]["generators"] = [a.generator]
    if a.command == "refine":
        cmd_refine(cfg, a.data, a.out, a.device, a.arm)
    else:
        {"captions": cmd_captions, "judge": cmd_judge, "compare": cmd_compare, "write": cmd_write, "words": cmd_words, "report": cmd_report,
         "report_arms": cmd_report_arms, "sheets": cmd_sheets}[a.command](cfg, a.data, a.out, a.device)


if __name__ == "__main__":
    main()
