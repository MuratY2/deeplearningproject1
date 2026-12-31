"""Live demo: one image in; out come the prompts our method writes, the first renders, optionally the search, and
the recreated image next to the input. Settings: configs/live_demo.yaml (the method of project notes with the
settings of the demo set).

The search (renders beyond the first k) is of the config's `search.kind`, or of the kind `run` is given:
  promptminer  PromptMiner's Phase II from the best of the first k renders (loads the rewriting VLM once)
  race         race.py over every candidate in CLIP-text order and the whole budget, the first k renders included
               (candidate c's i-th render on search seed index i - 1); no VLM. Returns the closest render and, with
               more renders than k, the mean pick as the prompt for new seeds.
With renders = k both kinds make the same k renders and give the same result (apart from `search_kind`).

In a notebook (the models stay in memory between images; loading takes minutes):
    demo = LiveDemo("configs/live_demo.yaml")
    result = demo.run("cat.png", renders=8)                         # search.kind of the config
    result = demo.run("cat.png", renders=32, search_kind="race")    # this run's search kind
    demo.sheet(result)                  # one PIL picture for the audience
    demo.save(result, "out")            # out/<name>/result.json, sheet.png, input.png, best.png, fresh.png
    demo.render_prompt("cat.png", "a cat", seed)    # any prompt on one seed, scored against the image (web page)

Command line (loads once, runs every image):
    python -m promptrec.experiments.live_demo --config configs/live_demo.yaml --image a.png --image b.png \\
        [--renders N] [--search-kind {promptminer,race}] --out <folder>

The result of `run` is a dict. Everything in it is JSON data except the key "images", which holds the PIL images:
input (the image as given, RGB), first (the k first renders, in CLIP-text order), best (the closest render found)
and fresh (the returned prompt on the fresh seed). `json_part(result)` is the dict without them.

Progress (the web site, demo_site): `run(..., on_event=f)` calls f, in order and from the thread that runs, with one
plain dict per step ("type" names it); without f the run is the same in every render, seed, score and file:
  candidates   candidates (every candidate, CLIP-text order = race order; index c below), captions, trained (the two
               lists they were joined from), k, renders, search_kind, name, image_key
  render       one per counted render, as soon as it is made: number (1, 2, ...), candidate (index into candidates, or
               None for a prompt PromptMiner's search wrote), seed_index, seed, prompt, score, image (the PIL render).
               score is None for the first k renders and for PromptMiner's search: they are scored later (the first k in
               one CLIP batch, as without f), and a `scores` step follows
  scores       numbers, scores: the scores of renders sent before with score None
  search_end   kind, renders, best (prompt, seed, seed_index, score, candidate or None), mean_pick (prompt, candidate,
               mean, renders; None unless a race made more renders than k)
  final        best (prompt, seed, seed_index, score, score_rendered_again, image), fresh (prompt, pick, seed, score, image)
The re-render of the start in PromptMiner's search, and the closest render made again, are not counted renders.

Inputs: an image whose longer side is above `input_max_side` is scaled down to it first (the rewriting VLM of
PromptMiner's search reads the image at full size). Non-square inputs: CLIP and the VLMs read the image as it is; the
recreation is always the generator's square size.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import time
from pathlib import Path

import numpy as np
import yaml

from promptrec.eval.sets import unit as unit_norm
from promptrec.experiments import race
from promptrec.experiments import recreate_test as rt
from promptrec.experiments.rank_test import _atomic_save_png, _atomic_write_json
from promptrec.seeds import derive_seed, load_seed_config

log = logging.getLogger("promptrec.live_demo")
CONFIG = "configs/live_demo.yaml"
STAGES = ("captions", "trained", "first_renders", "search", "final_renders")
SEARCH_KINDS = rt.SEARCH_KINDS                  # ("promptminer", "race"), as the batch runs
SEARCH_KEYS = {"kind", "rule", "mean_pick_min_renders"}
PICKS = ("closest_render", "mean_pick")         # result["fresh"]["pick"]: the rule that gave the returned prompt


# --------------------------------------------------------------------------
# pure helpers (tested on CPU)

def check_search_kind(kind) -> str:
    if not isinstance(kind, str) or kind not in SEARCH_KINDS:
        raise ValueError(f"unknown search kind {kind!r} (known: {list(SEARCH_KINDS)})")
    return kind


def check_search(sc) -> None:
    """Stops with a clear message on a `search` block the runs cannot use (the race settings are checked whatever the
    kind, because a run may ask for the other kind)."""
    if not isinstance(sc, dict) or set(sc) != SEARCH_KEYS:
        raise ValueError(f"search: needs exactly the keys {sorted(SEARCH_KEYS)}, not {sc!r}")
    try:
        check_search_kind(sc["kind"])
    except ValueError as e:
        raise ValueError(f"search.kind: {e}") from None
    try:
        race.check_rule(sc["rule"])
    except ValueError as e:
        raise ValueError(f"search.rule: {e}") from None
    m = sc["mean_pick_min_renders"]
    if isinstance(m, bool) or not isinstance(m, int) or m < 1:
        raise ValueError(f"search.mean_pick_min_renders must be a whole number >= 1, not {m!r}")


def load_config(path: str | Path = CONFIG) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not 1 <= cfg["k"] <= cfg["max_renders"] or not cfg["k"] <= cfg["renders"] <= cfg["max_renders"]:
        raise ValueError(f"need 1 <= k <= renders <= max_renders, got k={cfg['k']}, renders={cfg['renders']}, "
                         f"max_renders={cfg['max_renders']}")
    check_search(cfg.get("search"))
    return cfg


def image_key(image, chars: int) -> str:
    """Short sha256 of the image's size and RGB pixel bytes: the same image always gets the same key (and seeds)."""
    rgb = image.convert("RGB")
    h = hashlib.sha256(f"{rgb.width}x{rgb.height}|".encode())
    h.update(rgb.tobytes())
    return h.hexdigest()[:chars]


def fit_input(image, max_side: int):
    """The image as RGB, scaled down (aspect kept) if its longer side is above max_side."""
    from PIL import Image
    im = image.convert("RGB")
    if max(im.size) <= max_side:
        return im
    scale = max_side / max(im.size)
    return im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)


def check_renders(renders, k: int, max_renders: int) -> int:
    """The render budget of a run: a whole number with k <= renders <= max_renders."""
    if isinstance(renders, bool) or not isinstance(renders, (int, np.integer)):
        raise ValueError(f"renders must be a whole number, not {renders!r}")
    if not k <= renders <= max_renders:
        raise ValueError(f"renders must be between k = {k} and {max_renders}, not {renders}")
    return int(renders)


def safe_name(name: str) -> str:
    """A folder name: letters, digits, dot, minus and underscore; anything else becomes an underscore."""
    out = re.sub(r"[^A-Za-z0-9._-]", "_", str(name)).strip("._")
    if not out:
        raise ValueError(f"name {name!r} has no usable character")
    return out


def search_seed(seed_cfg: dict, key: str, index: int) -> int:
    """Search seed `index` of the image with this key; index 0 is the search seed of every run (the first renders
    and PromptMiner's search), indices 1, 2, ... are the later seeds of a race."""
    return derive_seed(seed_cfg, "search", key, index)


def run_seeds(seed_cfg: dict, cfg: dict, key: str) -> dict:
    """Every seed of a run on the image with this key (a race adds its later search seeds: `search_seeds`)."""
    return {"captions": derive_seed(seed_cfg, "search", key, cfg["captions"]["seed_index"]),
            "trained": derive_seed(seed_cfg, "search", key, cfg["trained"]["seed_index"]),
            "search": search_seed(seed_cfg, key, 0),
            "fresh": derive_seed(seed_cfg, "eval", key, 0)}


def join_candidates(trained: list[str], captions: list[str], joiner: str, reuse: bool) -> tuple[list[str], dict]:
    """Candidate j = trained prompt j, the joiner, caption j (as many as the shorter list has). With `reuse`, an
    image for which the trained predictor wrote fewer distinct prompts than there are captions still gets one
    candidate per caption: the trained prompts are used again in order (prompt j modulo their number), and with no
    trained prompt at all the captions stand alone. Returns the candidates and what was done:
    {"trained": number of trained prompts, "captions": number of captions, "reused": bool, "captions_alone": bool}."""
    info = {"trained": len(trained), "captions": len(captions), "reused": bool(reuse and trained and len(trained) < len(captions)),
            "captions_alone": bool(reuse and not trained)}
    return rt.concat_candidates([trained, captions], joiner, reuse=reuse), info    # the batch runs' `concat` with `reuse`: one rule


def json_part(result: dict) -> dict:
    """The result without its PIL images."""
    return {k: v for k, v in result.items() if k != "images"}


def wrap(text: str, width: float, measure=len) -> list[str]:
    """Words of `text` in lines no longer than `width` by `measure` (default: characters; the sheet measures pixels
    with its font). A word longer than a line gets a line of its own."""
    lines = [""]
    for word in text.split():
        if lines[-1] and measure(lines[-1] + " " + word) > width:
            lines.append(word)
        else:
            lines[-1] = (lines[-1] + " " + word).strip()
    return lines


def _square(image, size: int, fill):
    """The image scaled to fit a size x size tile, aspect kept, padded with `fill`."""
    from PIL import Image
    im = image.convert("RGB")
    scale = size / max(im.width, im.height)
    im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))))
    tile = Image.new("RGB", (size, size), fill)
    tile.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return tile


def compose_sheet(result: dict, sc: dict):
    """One picture: input, closest render and the returned prompt on a new seed as large tiles; the first renders
    below (best outlined); the returned prompt and one line with renders, the search's kind (if one ran), seconds and
    generator."""
    from PIL import Image, ImageDraw, ImageFont
    font = lambda size: ImageFont.load_default(size)
    f_title, f_label, f_text = font(sc["font_title"]), font(sc["font_label"]), font(sc["font_text"])
    pad, big, small = sc["pad"], sc["thumb"], sc["strip_thumb"]
    ims, first = result["images"], result["first"]
    k = len(first["prompts"])
    line = lambda f: f.getbbox("Ag")[3] + pad // 2           # height of one text line
    same = result["fresh"]["prompt"] == result["best"]["prompt"]
    returned_by = " (mean pick)" if result["fresh"]["pick"] == "mean_pick" else ""
    tiles = [(_square(ims["input"], big, sc["input_fill"]), "input image", None),
             (ims["best"].convert("RGB").resize((big, big)), f"closest render found ({result['renders']} renders)", result["best"]["score"]),
             (ims["fresh"].convert("RGB").resize((big, big)),
              "the same prompt, new seed" if same else f"the returned prompt{returned_by}, new seed", result["fresh"]["score"])]
    width = max(3 * (big + pad) + pad, k * (small + pad) + pad)
    prompt_lines = wrap(f"prompt: {result['fresh']['prompt']}", width - 2 * pad, f_text.getlength)
    total = sum(result["seconds"].values())
    searched = f", {result['search_kind']} search" if result["search"] is not None else ""
    info = f"{result['renders']} renders{searched}, {total:.0f} s, generator {result['generator']['name']}"
    height = (pad + line(f_label) + big + line(f_label) + pad + line(f_label) + small + line(f_text) + pad
              + len(prompt_lines) * line(f_text) + line(f_text) + pad)
    sheet = Image.new("RGB", (width, height), sc["background"])
    d = ImageDraw.Draw(sheet)
    y = pad
    for c, (im, label, score) in enumerate(tiles):
        x = pad + c * (big + pad)
        d.text((x, y), label, fill="black", font=f_label)
        sheet.paste(im, (x, y + line(f_label)))
        if score is not None:
            d.text((x, y + line(f_label) + big + 2), f"CLIP {score:.3f}", fill="black", font=f_label)
    y += line(f_label) + big + line(f_label) + pad
    d.text((pad, y), f"first {k} renders (CLIP text order; best outlined)", fill="black", font=f_label)
    y += line(f_label)
    for i, (im, score) in enumerate(zip(ims["first"], first["scores"])):
        x = pad + i * (small + pad)
        sheet.paste(im.convert("RGB").resize((small, small)), (x, y))
        if i == first["best"]:
            d.rectangle([x, y, x + small - 1, y + small - 1], outline=tuple(sc["outline"]), width=sc["outline_width"])
        d.text((x, y + small + 2), f"{score:.3f}", fill="black", font=f_text)
    y += small + line(f_text) + pad
    for text in prompt_lines:
        d.text((pad, y), text, fill="black", font=f_text)
        y += line(f_text)
    d.text((pad, y), info, fill="black", font=f_text)
    return sheet


# --------------------------------------------------------------------------
# the demo

def _sync() -> None:
    import torch
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


class _CountRenders:
    """The generator as PromptMiner's search sees it when progress is wanted: every render after the search's first
    (the start rendered again, not counted) is passed to `on_render(i, prompt, seed, image)`, i = 1, 2, ...; nothing
    else changes (the same renders, in the same order, on the same object)."""

    def __init__(self, gen, on_render):
        self._gen, self._on_render, self._made = gen, on_render, 0

    def render(self, prompt, seed):
        image = self._gen.render(prompt, seed)
        if self._made:
            self._on_render(self._made, prompt, seed, image)
        self._made += 1
        return image

    def __getattr__(self, name):
        return getattr(self._gen, name)


def _gpu_name(device: str) -> str:
    import torch
    return torch.cuda.get_device_name(torch.device(device)) if str(device).startswith("cuda") else "cpu"


class LiveDemo:
    """Loads the proposer (Qwen3-VL with the trained adapter, unmerged) on devices.proposer and the generator and CLIP on
    devices.render; the rewriting VLM of PromptMiner's search is loaded on devices.render by the first run that makes
    such a search (a race needs none)."""

    def __init__(self, config_path: str | Path = CONFIG):
        from promptrec.eval.metrics import ClipImageScorer
        from promptrec.experiments.sibling_test import load_parts
        from promptrec.gen.pipelines import Generator, load_generator_config
        from promptrec.vlm.propose import Proposer
        self.cfg = cfg = load_config(config_path)
        self.seed_cfg = load_seed_config(cfg["seeds"]["config"])
        self.vlm, self.pm = load_parts(cfg)
        gens = load_generator_config()
        if cfg["generator"] not in gens:
            raise ValueError(f"generator {cfg['generator']!r} is not in configs/generators.yaml (there: {sorted(gens)})")
        self.gen_spec = gens[cfg["generator"]]
        self.info = rt.adapter_info(cfg["trained"])
        if self.info is None:
            raise RuntimeError(f"the trained adapter is missing: no finished run at {cfg['trained']['path']} in the "
                               f"{cfg['trained']['repo']} repo of configs/hub.yaml (train it with notebook 15 first)")
        self.settings = {"captions": rt.sampling_of(self.vlm, cfg["captions"]),
                         "trained": rt.sampling_of(self.vlm, cfg["trained"])}
        dev = cfg["devices"]
        t0 = time.perf_counter()
        self.prop = Proposer({**self.settings["trained"], "adapter": self.info, "merge_adapter": False}, device=dev["proposer"])
        self.gen = Generator(cfg["generator"], self.gen_spec, device=dev["render"])
        c = cfg["clip"]
        self.clip_dtype = c["dtype_cuda"] if str(dev["render"]).startswith("cuda") else c["dtype_cpu"]
        self.clip = ClipImageScorer(c["model"], c["revision"], c["batch_size"], device=dev["render"], dtype=self.clip_dtype)
        self.mutator = None
        self.load_seconds = time.perf_counter() - t0
        log.info("loaded the proposer on %s and %s with CLIP on %s in %.0f s", dev["proposer"], cfg["generator"], dev["render"],
                 self.load_seconds)

    def _mutate_model(self):
        if self.mutator is None:
            from promptrec.experiments.pm_test import Qwen2VLMutator
            self.mutator = Qwen2VLMutator(self.pm["vlm"], self.cfg["devices"]["render"])
        return self.mutator

    def _sample(self, image, which: str, seed: int, adapter: bool) -> tuple[list[str], dict]:
        self.prop.cfg = {**self.prop.cfg, **self.settings[which]}
        if adapter:
            return self.prop.sample(image, seed)
        with self.prop.adapter_off():
            return self.prop.sample(image, seed)

    def _score(self, images: list, target) -> list[float]:
        return [float(x) for x in unit_norm(self.clip.embed(images)) @ unit_norm(target)]

    def models(self, searched: bool) -> dict:
        """Model names with exact revisions of a run; `searched`: a PromptMiner search ran (it lists the mutator)."""
        g, c = self.gen_spec, self.cfg["clip"]
        out = {"proposer": {"model": self.vlm["model"], "revision": self.vlm["revision"]},
               "adapter": {k: self.info[k] for k in ("repo", "path", "revision", "updates") if k in self.info},
               "generator": {"name": self.cfg["generator"], "model": g["model"], "revision": g["revision"],
                             **{part: {"model": g[part]["model"], "revision": g[part]["revision"]} for part in ("vae", "unet") if g.get(part)}},
               "clip": {"model": c["model"], "revision": c["revision"], "dtype": self.clip_dtype}}
        if searched:
            out["mutator"] = {"model": self.pm["vlm"]["model"], "revision": self.pm["vlm"]["revision"]}
        return out

    def run(self, image, renders: int | None = None, name: str | None = None, search_kind: str | None = None,
            on_event=None) -> dict:
        """The method on one image (a path or a PIL image) within `renders` renders (default: the config's), with a
        search of `search_kind` (default: the config's search.kind). The default name is <file stem or image key>_n<renders>,
        with "_race" appended for a race (so the two kinds' saved runs of one image do not overwrite each other).
        `on_event`: called with each progress step (module text); an exception in it stops the run."""
        from PIL import Image
        cfg, k = self.cfg, self.cfg["k"]
        kind = check_search_kind(cfg["search"]["kind"] if search_kind is None else search_kind)
        renders = check_renders(cfg["renders"] if renders is None else renders, k, cfg["max_renders"])
        stem = None
        if not isinstance(image, Image.Image):
            stem = Path(image).stem
            with Image.open(image) as f:
                image = f.convert("RGB")
        given = [image.width, image.height]
        image = fit_input(image, cfg["input_max_side"])
        key = image_key(image, cfg["seeds"]["key_chars"])
        default = f"{stem or key}_n{renders}" + ("_race" if kind == "race" else "")
        name = safe_name(name if name is not None else default)
        seeds = run_seeds(self.seed_cfg, cfg, key)
        secs = dict.fromkeys(STAGES, 0.0)
        log.info("%s: image %dx%d, key %s, %d renders, search kind %s", name, image.width, image.height, key, renders, kind)

        _sync()
        t = time.perf_counter()
        captions, cap_stats = self._sample(image, "captions", seeds["captions"], adapter=False)
        _sync()
        secs["captions"] = time.perf_counter() - t
        t = time.perf_counter()
        raw, tr_stats = self._sample(image, "trained", seeds["trained"], adapter=True)
        _sync()
        secs["trained"] = time.perf_counter() - t
        trained = [rt.dedup_items(x) for x in raw] if cfg["trained"]["dedup"] else list(raw)
        candidates, join = join_candidates(trained, captions, cfg["joiner"], cfg["trained"]["reuse"])
        if join["reused"] or join["captions_alone"]:
            log.info("%s: %d trained prompts for %d captions: %s", name, join["trained"], join["captions"],
                     "the captions stand alone" if join["captions_alone"] else "the trained prompts are used again in order")
        if len(candidates) < k:
            raise RuntimeError(f"{name}: only {len(candidates)} candidates ({len(trained)} trained prompts, {len(captions)} "
                               f"captions); the first renders need k = {k}")

        t = time.perf_counter()
        target = self.clip.embed([image])[0]
        order = rt.text_order(self.clip.embed_text(candidates), target, len(candidates))
        if on_event:
            on_event({"type": "candidates", "candidates": [candidates[i] for i in order], "captions": list(captions),
                      "trained": list(trained), "k": k, "renders": renders, "search_kind": kind, "name": name,
                      "image_key": key})
        first_prompts = [candidates[i] for i in order[:k]]
        first_images = []
        for c, p in enumerate(first_prompts):
            first_images.append(self.gen.render(p, seeds["search"]))
            if on_event:
                on_event({"type": "render", "number": c + 1, "candidate": c, "seed_index": 0, "seed": seeds["search"],
                          "prompt": p, "score": None, "image": first_images[-1]})
        first_scores = self._score(first_images, target)
        if on_event:
            on_event({"type": "scores", "numbers": list(range(1, k + 1)), "scores": list(first_scores)})
        _sync()
        secs["first_renders"] = time.perf_counter() - t
        stage = {"k": k, "indices": order[:k], "prompts": first_prompts, "scores": first_scores,
                 "best": int(np.argmax(first_scores))}
        search = {"start": "best_of_top", "render_seed": seeds["search"], "records": [], "stage1": stage}
        done = k                                                # renders made, re-renders included

        if kind == "race":                                      # the first k renders are the race's first k records
            search, done = self._race(target, [candidates[i] for i in order], first_scores, renders, key, name, secs,
                                      on_event)
            seeds["search_seeds"] = [search_seed(self.seed_cfg, key, j)
                                     for j in range(1 + max(r["seed_index"] for r in search["records"]))]
        elif renders > k:
            from promptrec.experiments.pm_test import phase2_search
            vlm = self._mutate_model()
            t = time.perf_counter()
            start = stage["prompts"][stage["best"]]
            pm = {**self.pm, "search": {**self.pm["search"], "max_query": renders - (k - 1)}}
            gen = self.gen
            if on_event:                                        # each search render as it is made (scored by the search)
                gen = _CountRenders(self.gen, lambda i, p, s, im: on_event(
                    {"type": "render", "number": k + i, "candidate": None, "seed_index": 0, "seed": s, "prompt": p,
                     "score": None, "image": im}))
            res = phase2_search(image, start, f"{key}#{cfg['promptminer']['search_tag']}", seeds["search"], pm, self.seed_cfg,
                                gen, self.clip, vlm, label=name)
            _sync()
            secs["search"] = time.perf_counter() - t
            if on_event:
                on_event({"type": "scores", "numbers": list(range(k + 1, k + len(res["records"]))),
                          "scores": [float(r["score"]) for r in res["records"][1:]]})
            if abs(res["records"][0]["score"] - stage["scores"][stage["best"]]) > cfg["check"]["max_restart_gap"]:
                raise RuntimeError(f"{name}: the start scores {res['records'][0]['score']:.4f} in the search but "
                                   f"{stage['scores'][stage['best']]:.4f} in the first renders (different seed or generator?)")
            search = {**search, **res, "stage1": stage}
            done += len(res["records"])
        if len(rt.trace_scores(search)) != renders:
            raise RuntimeError(f"{name}: the trace has {len(rt.trace_scores(search))} renders, {renders} were asked for")

        t = time.perf_counter()
        best_prompt, best_score = rt.best_at(search, renders)
        if kind == "race":                                      # the closest render's own seed (any seed index)
            ret = search["returned"]
            if (ret["prompt"], ret["score"]) != (best_prompt, best_score):
                raise RuntimeError(f"{name}: the race's closest render differs from best_at of its trace")
            best_seed, best_index = ret["seed"], ret["seed_index"]
        else:                                                   # every render of PromptMiner's search is on seed index 0
            best_seed, best_index = seeds["search"], 0
        if on_event:
            mean = search["mean_pick"] if kind == "race" and renders > k else None
            on_event({"type": "search_end", "kind": kind, "renders": renders,
                      "best": {"prompt": best_prompt, "seed": best_seed, "seed_index": best_index, "score": float(best_score),
                               "candidate": search["returned"]["candidate"] if kind == "race" else
                               (first_prompts.index(best_prompt) if best_prompt in first_prompts else None)},
                      "mean_pick": dict(mean) if mean else None})
        if renders > k:                                         # the closest render again, from its prompt and seed
            best_image = self.gen.render(best_prompt, best_seed)
            again = self._score([best_image], target)[0]
            done += 1
            if abs(again - best_score) > cfg["check"]["max_restart_gap"]:
                raise RuntimeError(f"{name}: the closest render scores {again:.4f} when rendered again but {best_score:.4f} "
                                   f"in the search (different seed or generator?)")
        else:
            best_image = first_images[stage["best"]]                # best_at over the first stage alone
            again = None
        if kind == "race" and renders > k:                      # a race returns its mean pick for new seeds
            returned, pick = search["mean_pick"]["prompt"], "mean_pick"
        else:
            returned, pick = rt.top_prompts(search, 1)[0][0], "closest_render"     # what the method returns (as cmd_shots)
        fresh_image = self.gen.render(returned, seeds["fresh"])
        fresh_score = self._score([fresh_image], target)[0]
        done += 1
        _sync()
        secs["final_renders"] = time.perf_counter() - t
        if on_event:
            on_event({"type": "final",
                      "best": {"prompt": best_prompt, "seed": best_seed, "seed_index": best_index, "score": float(best_score),
                               "score_rendered_again": again, "image": best_image},
                      "fresh": {"prompt": returned, "pick": pick, "seed": seeds["fresh"], "score": fresh_score,
                                "image": fresh_image}})

        result = {
            "name": name, "image_key": key, "input_size_given": given, "input_size": [image.width, image.height],
            "generator": {"name": cfg["generator"], "size": [self.gen_spec["width"], self.gen_spec["height"]]},
            "search_kind": kind,
            "models": self.models(kind == "promptminer" and renders > k),
            "devices": {r: {"device": str(d), "gpu": _gpu_name(d)} for r, d in cfg["devices"].items()},
            "seeds": seeds, "seed_indices": {"captions": cfg["captions"]["seed_index"], "trained": cfg["trained"]["seed_index"]},
            "sampling": {w: {x: self.settings[w][x] for x in ("temperature", "top_p", "top_k", "n_sample", "n_candidates", "max_new_tokens")}
                         for w in ("captions", "trained")},
            "captions": captions, "caption_stats": cap_stats,
            "trained_raw": list(raw), "trained": trained, "trained_stats": tr_stats,
            "candidates": candidates, "join": join, "clip_text_order": order,
            "first": {"prompts": first_prompts, "scores": first_scores, "best": stage["best"], "seed": seeds["search"]},
            "search": search if renders > k else None,
            "best": {"prompt": best_prompt, "seed": best_seed, "seed_index": best_index, "score": float(best_score),
                     "score_rendered_again": again},
            "fresh": {"prompt": returned, "pick": pick, "seed": seeds["fresh"], "score": fresh_score},
            "renders": renders, "renders_made": done, "seconds": secs,
            "images": {"input": image, "first": first_images, "best": best_image, "fresh": fresh_image},
        }
        log.info("%s: closest %.4f within %d renders, returned prompt (%s) %.4f on a fresh seed, %.0f s", name, best_score,
                 renders, pick, fresh_score, sum(secs.values()))
        return result

    def _race(self, target, cands: list[str], first_scores: list[float], renders: int, key: str, name: str,
              secs: dict, on_event=None) -> tuple[dict, int]:
        """The race over every candidate (`cands`: CLIP-text order) within `renders` renders. Its first k records are
        the first renders made in `run` (candidates 0..k-1 on seed index 0: every rule starts so, and their scores are
        taken as they are); every later render is candidate c on search seed index j, scored as the first renders.
        Adds the seconds of the later renders to secs["search"]. Returns the trace and the number of renders made.
        `on_event`: called with each later render (run's `render` step, with its score)."""
        cfg, k = self.cfg, len(first_scores)
        made = {(c, 0): s for c, s in enumerate(first_scores)}  # made in run, in this order
        seeds: dict[int, int] = {}

        def seed_of(j: int) -> int:
            if j not in seeds:
                seeds[j] = search_seed(self.seed_cfg, key, j)
            return seeds[j]

        later = 0

        def score(c: int, j: int) -> float:
            nonlocal later
            if (c, j) in made:
                return made.pop((c, j))
            later += 1
            image = self.gen.render(cands[c], seed_of(j))
            x = self._score([image], target)[0]
            if on_event:
                on_event({"type": "render", "number": k + later, "candidate": c, "seed_index": j, "seed": seed_of(j),
                          "prompt": cands[c], "score": x, "image": image})
            return x

        sc = cfg["search"]
        t = time.perf_counter()
        recs = race.run_race(score, len(cands), renders, sc["rule"])
        _sync()
        secs["search"] = time.perf_counter() - t if renders > k else 0.0
        if made:
            raise RuntimeError(f"{name}: the race did not start with the first {k} renders (left: {sorted(made)})")
        trace = race.trace(cands, recs, seed_of, sc["rule"], sc["mean_pick_min_renders"])
        log.info("%s: race %s, %d candidates: closest %.4f (candidate %d, seed index %d), mean pick candidate %d (%d renders, "
                 "mean %.4f)", name, sc["rule"]["name"], len(cands), trace["returned"]["score"], trace["returned"]["candidate"],
                 trace["returned"]["seed_index"], trace["mean_pick"]["candidate"], trace["mean_pick"]["renders"],
                 trace["mean_pick"]["mean"])
        return trace, k + later

    def render_prompt(self, image, prompt: str, seed: int) -> dict:
        """Renders `prompt` once on `seed` with the run's generator and scores the render against `image` (a path or
        a PIL image, prepared as in `run`: RGB, scaled down to input_max_side, the same CLIP scorer). The caller picks
        the seed; the web page (demo_app) uses derive_seed(eval, image key, 1, 2, ...), never a search seed.
        Returns a dict: prompt, seed, score, seconds, image_key, generator, and "image" (the PIL render)."""
        from PIL import Image
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("the prompt is empty")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError(f"seed must be a whole number >= 0, not {seed!r}")
        if not isinstance(image, Image.Image):
            with Image.open(image) as f:
                image = f.convert("RGB")
        image = fit_input(image, self.cfg["input_max_side"])
        key = image_key(image, self.cfg["seeds"]["key_chars"])
        _sync()
        t = time.perf_counter()
        target = self.clip.embed([image])[0]
        render = self.gen.render(prompt, int(seed))
        score = self._score([render], target)[0]
        _sync()
        secs = time.perf_counter() - t
        log.info("render of a given prompt for %s on seed %d: %.4f, %.1f s", key, seed, score, secs)
        return {"prompt": prompt, "seed": int(seed), "score": score, "seconds": secs, "image_key": key,
                "generator": {"name": self.cfg["generator"], "size": [self.gen_spec["width"], self.gen_spec["height"]]},
                "image": render}

    def sheet(self, result: dict):
        """One picture for the audience (PIL image)."""
        return compose_sheet(result, self.cfg["sheet"])

    def save(self, result: dict, out_dir: str | Path) -> Path:
        """<out_dir>/<name>/: result.json, sheet.png, input.png, best.png, fresh.png. Returns the folder."""
        folder = Path(out_dir) / result["name"]
        _atomic_write_json(folder / "result.json", json_part(result))
        _atomic_save_png(self.sheet(result), folder / "sheet.png")
        for what in ("input", "best", "fresh"):
            _atomic_save_png(result["images"][what], folder / f"{what}.png")
        return folder


    def push(self, out_dir: str | Path, message: str = "live demo runs") -> str:
        """Uploads the folder of saved runs to the results repo on the Hub, under the config's `hub_prefix`."""
        from promptrec.hub import load_hub_config, repo_id, upload_folder_retrying
        hub = load_hub_config()
        repo = repo_id(hub, "results")
        upload_folder_retrying(hub, folder_path=str(out_dir), path_in_repo=self.cfg["hub_prefix"], repo_id=repo, repo_type="dataset",
                               ignore_patterns=["*.tmp", "*.tmp.png"], commit_message=f"{self.cfg['hub_prefix']}: {message}")
        log.info("pushed %s to %s/%s", out_dir, repo, self.cfg["hub_prefix"])
        return f"{repo}/{self.cfg['hub_prefix']}"


def summary(result: dict) -> str:
    """One line per image for the command line (the search's kind only when a search ran)."""
    searched = f" ({result['search_kind']} search)" if result["search"] is not None else ""
    return (f"{result['name']}: closest {result['best']['score']:.4f} in {result['renders']} renders{searched}, "
            f"new seed {result['fresh']['score']:.4f} ({result['fresh']['pick'].replace('_', ' ')}), "
            f"{sum(result['seconds'].values()):.0f} s | {result['fresh']['prompt']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--image", action="append", required=True, help="an input image; repeat for several")
    ap.add_argument("--renders", type=int, default=None, help="render budget (default: the config's)")
    ap.add_argument("--search-kind", choices=SEARCH_KINDS, default=None, help="search of the renders beyond k (default: the config's search.kind)")
    ap.add_argument("--out", required=True, help="output folder")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    demo = LiveDemo(args.config)
    for path in args.image:
        result = demo.run(path, renders=args.renders, search_kind=args.search_kind)
        folder = demo.save(result, args.out)
        print(summary(result), f"-> {folder}", flush=True)


if __name__ == "__main__":
    main()
