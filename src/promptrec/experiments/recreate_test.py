"""Recreation test: the closest image a method finds within a render budget. Settings, questions and
predictions: configs/recreate_test.yaml.

"Sample and select" renders the first candidates of a proposer on a few seeds and keeps the render
closest to the target (CLIP); PromptMiner's guided search is compared at the same number of renders.
Targets, zero-shot candidates and the BLIP-start searches come from the sibling test (Hub).

Commands (work files under <root>/<hub_prefix>/; image-level steps take --shard i --n-shards n and
--limit N; all are resumable):
  pull      this test's earlier files plus what it reads from the sibling test, test 2 and step B, stored candidates
            of other runs, and the searches of other runs that the report compares with
  propose   candidates of every proposer that is not stored: the zero-shot model or a trained adapter with
            its own decoding settings (an adapter that is not on the Hub is skipped with a message), and
            joined prompts of other proposers              (candidates/<proposer>/<target>/<id>.json)
            (a joined part may read another image's candidates, which another shard writes: run `propose` once
            more without --shard after the shards; it loads no model when nothing is left to sample)
  search    PromptMiner Phase II runs of this test: started from the zero-shot caption, and "sample, then
            search" (the k CLIP-text-best candidates rendered first, the search starts from the best of them);
            needs the pools of the zero-shot proposer; and races (`kind: race`): a proposer's candidates in
            CLIP-text order, the render budget spent over (candidate, seed) pairs by a rule (race.py), no VLM
                                                                       (search/<name>/<id>.json)
            (--only <name>: just that search)
  final     the best prompts of every search on extra search seeds and on fresh evaluation seeds, and a race's
            mean pick                                                  (final/<trace>/<id>.npz and .json)
            (--only <name>: just the trace of this config's search of that name)
  images    only for a config with its own image source (training images): draws them from the dataset
  targets   only for such a config with a `source.targets` block: the true prompts rendered as own targets
  shots     only for a config with a `shots` block: every search's closest render after some budgets and the
            returned prompt on evaluation seeds, as PNGs for demo sheets  (shots/<trace>/<id>__<tag>.png)
  labels    training labels from the fresh-seed checks (labels/<trace>.json), with their measured quality
  render    every pool x available proposer: candidates x seeds, embedded with CLIP and DINOv2
            (emb/<unit>/<id>.npz, plan/<unit>/<id>.json, two PNGs per image under renders/)
  check     pilot check of the finished units, with a time estimate
  report    best-of-N curves, PromptMiner at equal renders, family and proposer differences,
            the predictions                                           (report.json)
  push      the work folder to the results repo on the Hub
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path

import numpy as np
import yaml

from promptrec.eval.sets import unit as unit_norm
from promptrec.eval.stats import bootstrap_mean, paired_bootstrap_diff
from promptrec.experiments import race
from promptrec.experiments.rank_test import (_append_timing, _atomic_save_png, _atomic_write_json, _device_name, shard)
from promptrec.experiments.seed_analysis import expected_max_of_subset
from promptrec.experiments.sibling_test import _boot, _empty_cache, _save_npz, _sync, judge, load_parts, target_key
from promptrec.hub import load_hub_config, repo_id, upload_folder_retrying
from promptrec.seeds import derive_seed, load_seed_config

log = logging.getLogger("promptrec.recreate_test")
CONFIG = "configs/recreate_test.yaml"
_LIMIT = None
_CACHE: dict = {}


# --------------------------------------------------------------------------
# pure helpers (tested on CPU)

def load_config(path: str | Path = CONFIG) -> dict:
    """cfg["sib"] describes where the images and the proposer / PromptMiner settings come from: the sibling test's
    config (`source.sibling`), or the config's own `source` block (images drawn by `images`; own targets, rendered by
    `targets`, only if it has a `targets` block)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    src = cfg["source"]
    if "sibling" in src:
        with open(src["sibling"]) as f:
            cfg["sib"] = yaml.safe_load(f)
    else:
        missing = [k for k in ("hub_prefix", "images", "proposer", "promptminer") if k not in src]
        if missing:
            raise ValueError(f"source needs `sibling` or its own {missing}")
        cfg["sib"] = {"targets": {"generators": []}, **src}      # own targets only if the source names them (`targets`)
    check_settings(cfg)
    return cfg


def search_generator(cfg: dict, pm: dict) -> str:
    """The generator every search and fresh-seed check renders with: PromptMiner's own (step B), unless the config's
    source names another one (`source.promptminer.generator`)."""
    return cfg["sib"]["promptminer"].get("generator", pm["search"]["generator"])


def draw_order(ok: list[int], n: int, seed: int) -> list[int]:
    """The first n of a seeded random order of `ok`: a larger n keeps the earlier draws, and any prefix is a random sample."""
    if n > len(ok):
        raise ValueError(f"{n} images wanted, {len(ok)} available")
    return [int(i) for i in np.random.default_rng(seed).permutation(np.asarray(ok))[:n]]


def without_excluded(ok: list[int], image_names: list[str], excluded_rows: list[dict]) -> list[int]:
    """`ok` without the rows whose image is in an earlier test's image list. The list must name images of this split."""
    gone = {r["image_id"] for r in excluded_rows}
    kept = [i for i in ok if image_names[i].rsplit(".", 1)[0] not in gone]
    found = len(gone & {n.rsplit(".", 1)[0] for n in image_names})
    if found == 0:
        raise ValueError("the exclusion list names no image of this split (wrong file or split?)")
    log.info("images: %d of the %d excluded images are in this split; %d of %d candidates left", found, len(gone), len(kept), len(ok))
    return kept


def exclusion_lists(images_cfg: dict) -> list[str]:
    """Hub paths of the image lists of earlier tests that `images` must not draw from (`exclude`: one path or several)."""
    ex = images_cfg.get("exclude") or []
    return [ex] if isinstance(ex, str) else list(ex)


def checked_prompts(search: dict, top: int, with_text_pick: bool) -> tuple[list[str], list[float], int | None]:
    """(prompts, their best search-seed scores, index of the CLIP-text pick or None) to re-render after a search: its
    `top` best prompts and, if asked, the candidate CLIP's text encoder liked best (the first of the sampled stage)."""
    pairs = top_prompts(search, top)
    prompts, scores = [p for p, _ in pairs], [x for _, x in pairs]
    if not with_text_pick:
        return prompts, scores, None
    if not search.get("stage1"):
        raise ValueError("the CLIP-text pick needs a search with a sampled first stage")
    pick = search["stage1"]["prompts"][0]
    if pick not in prompts:
        prompts.append(pick)
        scores.append(dict(top_prompts(search, len(search["records"]) + len(search["stage1"]["prompts"])))[pick])
    return prompts, scores, prompts.index(pick)


def with_mean_pick(search: dict, prompts: list[str], scores: list[float]) -> tuple[list[str], list[float], int | None]:
    """The checked prompts of `checked_prompts` with a race's mean pick (the candidate with the best mean score over
    its renders) added if it is not among them, with its best search score; and its index (None for a search
    without a mean pick: prompts and scores come back as they are)."""
    if not search.get("mean_pick"):
        return prompts, scores, None
    pick, prompts, scores = search["mean_pick"]["prompt"], list(prompts), list(scores)
    if pick not in prompts:
        n_all = len(search["records"]) + len(search.get("stage1", {}).get("prompts", []))
        prompts.append(pick)
        scores.append(dict(top_prompts(search, n_all))[pick])
    return prompts, scores, prompts.index(pick)


def label_row(plan: dict, sims, n_recheck: int) -> dict:
    """Training label of one image from its checked prompts (`sims`: prompts x [re-check seeds, evaluation seeds]):
    the prompt with the highest mean over the search seed and the re-check seeds, with what it, the search's returned
    prompt and the CLIP-text pick score on the evaluation seeds (not used for the choice)."""
    sims = np.asarray(sims, dtype=np.float64)
    if sims.shape[1] <= n_recheck:
        raise ValueError("no evaluation seed: the labels' quality could not be measured")
    k, fresh = robust_pick(plan["search_scores"], sims[:, :n_recheck]), sims[:, n_recheck:].mean(axis=1)
    row = {"image_id": plan["image_id"], "target": plan["prompts"][k], "target_index": k,
           "target_search_score": float(plan["search_scores"][k]), "target_fresh": float(fresh[k]),
           "returned": plan["prompts"][0], "returned_fresh": float(fresh[0])}
    if plan.get("text_pick") is not None:
        row.update(text_pick=plan["prompts"][plan["text_pick"]], text_pick_fresh=float(fresh[plan["text_pick"]]))
    if plan.get("mean_pick") is not None:
        row.update(mean_pick=plan["prompts"][plan["mean_pick"]], mean_pick_fresh=float(fresh[plan["mean_pick"]]))
    return row


def unit_name(pool: str, proposer: str) -> str:
    return f"{pool}__{proposer}"


def units(cfg: dict, proposers: list[str]) -> list[tuple[str, str]]:
    """(pool, proposer) pairs, grouped by render generator so that a generator is loaded once; a pool with a
    `proposers` list only with those."""
    order = sorted(cfg["pools"], key=lambda p: (cfg["pools"][p]["render"], list(cfg["pools"]).index(p)))
    return [(p, q) for p in order for q in proposers if allowed(cfg, p, q)]


def sampling_of(vlm: dict, p: dict) -> dict:
    """Proposer settings of the zero-shot attack with a proposer's own `sampling` values on top."""
    extra = p.get("sampling", {})
    unknown = sorted(set(extra) - {"temperature", "top_p", "top_k", "n_sample", "n_candidates", "sample_batch", "max_new_tokens"})
    if unknown:
        raise ValueError(f"unknown sampling settings {unknown}")
    return {**vlm, **extra}


def max_candidates(cfg: dict, proposer: str) -> int | None:
    """Most candidates a proposer can give per target, where its settings say so (None = the zero-shot attack's)."""
    p = cfg["proposers"][proposer]
    if p["kind"] == "concat" and p.get("reuse"):         # the last part sets the number (concat_candidates)
        return max_candidates(cfg, part_spec(p["parts"][-1])["from"])
    if p["kind"] == "concat":
        caps = [c for c in (max_candidates(cfg, part_spec(q)["from"]) for q in p["parts"]) if c is not None]
        return min(caps) if caps else None
    return p.get("sampling", {}).get("n_candidates")


def concat_candidates(parts: list[list[str]], joiner: str, reuse: bool = False) -> list[str]:
    """Candidate j = part 0's candidate j, joiner, part 1's candidate j, ...; as many as the shortest part has.
    With `reuse` the last part sets the number instead (one candidate per item of it, e.g. per caption): an earlier
    part with fewer items is used again in order (its item j modulo their number), and an earlier part with none is
    left out (with no trained prompt, the captions stand alone). The live demo joins with the same function."""
    if not reuse:
        return [joiner.join(row) for row in zip(*parts)]
    if not parts:
        return []
    used = [q for q in parts[:-1] if q]
    return [joiner.join([q[j % len(q)] for q in used] + [x]) for j, x in enumerate(parts[-1])]


_PART_KEYS = ("from", "dedup", "shift", "other_image")


def part_spec(part) -> dict:
    """A part of a concat proposer as {from, dedup, shift, other_image}. A part is a proposer name (its candidates as
    they are) or a mapping with `from` (that proposer) and optional settings: dedup (repeated items removed from every
    candidate, see dedup_items), shift s (candidate j is the part's candidate (j + s) mod n) and other_image s (the
    candidates of the image s places later in the full image list, cyclic, same target kind)."""
    if isinstance(part, str):
        return {"from": part, "dedup": False, "shift": 0, "other_image": 0}
    if not isinstance(part, dict) or "from" not in part:
        raise ValueError(f"a concat part is a proposer name or a mapping with `from`, not {part!r}")
    unknown = sorted(set(part) - set(_PART_KEYS))
    if unknown:
        raise ValueError(f"unknown keys {unknown} in the concat part {part!r} (allowed: {list(_PART_KEYS)})")
    spec = {"from": part["from"], "dedup": part.get("dedup", False), "shift": part.get("shift", 0), "other_image": part.get("other_image", 0)}
    if not isinstance(spec["from"], str) or not isinstance(spec["dedup"], bool):
        raise ValueError(f"concat part {part!r}: `from` must be a proposer name and `dedup` true or false")
    if any(not isinstance(spec[k], int) or isinstance(spec[k], bool) for k in ("shift", "other_image")):
        raise ValueError(f"concat part {part!r}: `shift` and `other_image` must be whole numbers")
    return spec


def apply_part(texts: list[str], spec: dict) -> list[str]:
    """One part's candidates for one target after its `shift` and `dedup` settings (other_image is resolved by the caller)."""
    n = len(texts)
    out = [texts[(j + spec["shift"]) % n] for j in range(n)] if n else []
    return [dedup_items(x) for x in out] if spec["dedup"] else out


def other_image_id(image_ids: list[str], image_id: str, s: int) -> str:
    """The image s places after image_id in the full image list, cyclic (s = 0: the image itself)."""
    return image_ids[(image_ids.index(image_id) + s) % len(image_ids)]


def allowed(cfg: dict, pool: str, proposer: str) -> bool:
    """A pool's optional `proposers` list restricts it to those proposers (default: every proposer)."""
    names = cfg["pools"][pool].get("proposers")
    return names is None or proposer in names


SEARCH_KINDS = ("promptminer", "race")
_RACE_KEYS = {"kind", "target", "proposer", "n_candidates", "rule", "mean_pick_min_renders"}


def search_kind(sc: dict) -> str:
    """A search's kind: `promptminer` (PromptMiner's Phase II, the default) or `race` (race.py)."""
    return sc.get("kind", "promptminer")


def check_settings(cfg: dict) -> None:
    """Stops on settings the commands would otherwise trip over late: concat parts, pools' proposer lists, the render
    batch, the pool and proposer of a search, the settings of a race."""
    props = cfg["proposers"]
    for name, p in props.items():
        if "instruction" in p and (p["kind"] != "model" or not isinstance(p["instruction"], str) or not p["instruction"].strip()):
            raise ValueError(f"proposer {name}: `instruction` (what the zero-shot model is asked, in place of the proposer "
                             f"config's instruction) is for kind `model` only and must be a text")
        if p["kind"] != "concat":
            continue
        if not p.get("parts") or "joiner" not in p:
            raise ValueError(f"concat proposer {name} needs `parts` and `joiner`")
        if not isinstance(p.get("reuse", False), bool):
            raise ValueError(f"concat proposer {name}: `reuse` must be true or false, not {p['reuse']!r}")
        for q in p["parts"]:
            spec = part_spec(q)
            if spec["from"] not in props or spec["from"] == name:
                raise ValueError(f"concat proposer {name}: part {q!r} names no other proposer of this config")
    for pool, pc in cfg["pools"].items():
        names = pc.get("proposers")
        if names is not None and (not isinstance(names, list) or not names or any(q not in props for q in names)):
            raise ValueError(f"pool {pool}: `proposers` must list proposers of this config, not {names!r}")
    batch = cfg.get("render", {}).get("batch")
    if batch is not None and (isinstance(batch, bool) or not isinstance(batch, int) or batch < 1):
        raise ValueError(f"render.batch must be a whole number of at least 1, not {batch!r}")
    for name, sc in cfg.get("searches", {}).items():
        kind = search_kind(sc)
        if kind not in SEARCH_KINDS:
            raise ValueError(f"search {name}: unknown kind {kind!r} (known: {list(SEARCH_KINDS)})")
        if kind == "race":
            if set(sc) - _RACE_KEYS or not {"target", "proposer", "n_candidates", "rule", "mean_pick_min_renders"} <= set(sc):
                raise ValueError(f"race {name}: needs exactly the keys {sorted(_RACE_KEYS - {'kind'})} besides `kind` (has {sorted(sc)})")
            if sc["proposer"] not in props:
                raise ValueError(f"race {name}: proposer {sc['proposer']!r} is not a proposer of this config")
            for key in ("n_candidates", "mean_pick_min_renders"):
                if isinstance(sc[key], bool) or not isinstance(sc[key], int) or sc[key] < 1:
                    raise ValueError(f"race {name}: `{key}` must be a whole number >= 1, not {sc[key]!r}")
            try:
                race.check_rule(sc["rule"])
            except ValueError as e:
                raise ValueError(f"race {name}: {e}") from None
            continue
        if "pool" in sc and (sc["pool"] not in cfg["pools"] or sc.get("proposer") not in props or not allowed(cfg, sc["pool"], sc["proposer"])):
            raise ValueError(f"search {name}: pool {sc['pool']!r} with proposer {sc.get('proposer')!r} is not a pool of this config "
                             f"that has that proposer")
    listed = cfg.get("report", {}).get("traces", [])
    if not isinstance(listed, list) or any(not isinstance(x, str) for x in listed):
        raise ValueError(f"report.traces must be a list of search folders, not {listed!r}")


_AND = re.compile(r"\s+and\s+", re.IGNORECASE)


_LEADS = ("art by ", "by ")


def _lead(item: str) -> str:
    """The leading "art by " or "by " of an item as written ("" if it has none)."""
    k = item.lstrip().lower()
    return next((item.lstrip()[:len(x)] for x in _LEADS if k.startswith(x)), "")


def _item_key(item: str) -> str:
    """Comparison text of an item: lower case, stripped, without a leading "art by " or "by "."""
    return item.strip()[len(_lead(item)):].lower().strip()


def dedup_items(text: str) -> str:
    """A prompt without repeated items (the trained predictor's loops: "by greg rutkowski, by greg rutkowski, ...").
    Items are the comma-separated phrases and, inside a phrase, the pieces joined by the word "and"; two items are the
    same if their comparison texts (_item_key) are equal. The first occurrence is kept, in order and in its spelling;
    a phrase whose items were all repeats is dropped, and a phrase that loses its first item keeps that item's "by". If anything was dropped, a last item that is a proper prefix of
    another item's text (an item cut by the token limit, "by greg rutkow") is dropped too. A text without repeated
    items comes back unchanged."""
    seen, rows, dropped = set(), [], []          # rows: [kept items, the phrase as written or None once an item is gone]
    for phrase in text.split(","):
        items, keep = [x.strip() for x in _AND.split(phrase.strip())], []
        for x in items:
            k = _item_key(x)
            if k and k in seen:
                dropped.append(x)
            else:
                seen.add(k)
                keep.append(x)
        if keep and keep[0] is not items[0] and _lead(items[0]) and not _lead(keep[0]):
            keep[0] = _lead(items[0]) + keep[0]         # "art by A and B" with A gone stays "art by B"
        rows.append([keep, phrase.strip() if len(keep) == len(items) else None])
    if not dropped:
        return text
    rows = [r for r in rows if any(r[0])]
    if rows:                                    # a last item cut by the token limit: the start of another item
        last = rows[-1][0][-1]
        others = [x for r in rows for x in r[0]][:-1] + dropped + [" and ".join(r[0]) for r in rows[:-1]]
        raw, key = last.lower().strip(), _item_key(last)        # compared like with like: "by b" is no start of "by a"
        if (any(t != raw and t.startswith(raw) for t in {x.lower().strip() for x in others})
                or (key and any(t != key and t.startswith(key) for t in {_item_key(x) for x in others}))):
            rows[-1] = [rows[-1][0][:-1], None]
            rows = [r for r in rows if any(r[0])]
    return ", ".join(r[1] if r[1] is not None else " and ".join(r[0]) for r in rows)


def targets_of(cfg: dict) -> list[str]:
    """The target kinds this config needs candidates for: those of its pools and of its searches (a config without
    pools may still search)."""
    return sorted({p["target"] for p in cfg["pools"].values()} | {s["target"] for s in cfg.get("searches", {}).values()})


def search_seed_count(cfg: dict) -> int:
    """Search seeds per image that any step of this config may render: the pools' seeds, the re-check seeds of
    `final` (after seed 0) and a race's deepest seed (one candidate given every render after the first round)."""
    n = [p["n_seeds"] for p in cfg["pools"].values()] + [1 + cfg["finals"]["recheck_seeds"]]
    n += [cfg["search_budget"] - min(sc["n_candidates"], cfg["search_budget"]) + 1
          for sc in cfg.get("searches", {}).values() if search_kind(sc) == "race"]
    return max(n)


def render_seeds(seed_cfg: dict, cfg: dict, image_id: str, n: int) -> list[int]:
    """Seed k depends only on the image, so every pool, proposer and PromptMiner (k = 0) share it."""
    return [derive_seed(seed_cfg, cfg["seeds"]["purpose"], image_id, k) for k in range(n)]


def seed_batches(seeds: list[int], batch: int | None) -> list[list[int]]:
    """The seeds of one candidate in the groups they are rendered in (`render.batch`; all at once when it is not set)."""
    b = batch or len(seeds)
    return [seeds[i:i + b] for i in range(0, len(seeds), b)]


def target_seed(seed_cfg: dict, targets: dict, image_id: str) -> int:
    """Render seed of an image's own target (the sibling test's rule): never a search or an evaluation seed."""
    return derive_seed(seed_cfg, targets["seed_purpose"], image_id, targets["seed_index"])


def curve(sims, budgets: list[int]) -> dict:
    """sims: (candidates, seeds) similarities of one image. {n: expected best of n renders drawn at random
    from them, each a (candidate, seed) pair}, for the budgets the image has enough renders for."""
    flat = np.asarray(sims, dtype=np.float64).ravel()
    return {n: expected_max_of_subset(flat, n) for n in budgets if n <= flat.size}


def best_index(sims) -> tuple[int, int]:
    """(candidate, seed) of the closest render (the first of equal ones)."""
    sims = np.asarray(sims)
    c, k = np.unravel_index(int(np.argmax(sims)), sims.shape)
    return int(c), int(k)


def trace_scores(search: dict) -> list[float]:
    """Score of every render of a search, in order: the sampled first stage (if it has one), then the guided
    queries. The first guided query of such a search renders the stage's best prompt again and is left out."""
    recs = [float(r["score"]) for r in search["records"]]
    stage = search.get("stage1")
    return [float(x) for x in stage["scores"]] + recs[1:] if stage else recs


def trace_best(scores: list[float], n: int) -> float:
    """A search's best score after its first n renders."""
    if not 1 <= n <= len(scores):
        raise ValueError(f"budget {n} outside the {len(scores)} recorded renders")
    return float(max(scores[:n]))


def trace_prompts(search: dict) -> list[str]:
    """Prompt of every render of a search, in the order of `trace_scores`."""
    recs = [r["prompt"] for r in search["records"]]
    stage = search.get("stage1")
    return list(stage["prompts"]) + recs[1:] if stage else recs


def best_at(search: dict, n: int) -> tuple[str, float]:
    """(prompt, score) of a search's closest render within its first n renders (the first of equal ones)."""
    scores, prompts = trace_scores(search), trace_prompts(search)
    if not 1 <= n <= len(scores):
        raise ValueError(f"budget {n} outside the {len(scores)} recorded renders")
    k = int(np.argmax(scores[:n]))
    return prompts[k], scores[k]


def top_prompts(search: dict, k: int) -> list[tuple[str, float]]:
    """The k distinct prompts of a search with the highest search-seed score (the first is what it returns)."""
    pairs = [(r["prompt"], float(r["score"])) for r in search["records"]]
    if search.get("stage1"):
        pairs += list(zip(search["stage1"]["prompts"], [float(x) for x in search["stage1"]["scores"]]))
    best: dict = {}
    for prompt, score in pairs:
        best[prompt] = max(score, best.get(prompt, -2.0))
    return sorted(best.items(), key=lambda x: -x[1])[:k]


def text_order(text_emb, target_emb, k: int) -> list[int]:
    """Indices of the k candidates whose text is closest to the target image for CLIP, best first."""
    return [int(i) for i in np.argsort(-(unit_norm(text_emb) @ unit_norm(target_emb)), kind="stable")[:k]]


def search_queries(budget: int, stage: dict | None) -> int:
    """Renders a search may make so that it and its first stage together make `budget`: the start's own render is one
    of the first stage's, so a first stage of m prompts leaves budget - (m - 1). m is the number of prompts the stage
    rendered, which is below the configured k when the pool has fewer candidates."""
    return budget - (len(stage["prompts"]) - 1 if stage else 0)


def final_batches(recheck_seeds: list[int], eval_seeds: list[int], batch: int) -> list[list[int]]:
    """The seeds of each pipeline call of the final check, re-check seeds first. The two kinds are batched apart, so
    that an evaluation seed is rendered in the same batch for every method, however many re-check seeds its config
    asks for (the size of a batch can change a render in its last bits)."""
    return [part[i:i + batch] for part in (recheck_seeds, eval_seeds) for i in range(0, len(part), batch)]


def robust_pick(search_scores, recheck_sims) -> int:
    """Index of the prompt with the highest mean over the search seed and the re-check seeds."""
    total = np.asarray(search_scores, dtype=np.float64) + np.asarray(recheck_sims, dtype=np.float64).sum(axis=1)
    return int(np.argmax(total / (1 + np.asarray(recheck_sims).shape[1])))


def renders_within(seconds: float, sample_seconds: float, render_seconds: float) -> int:
    """Renders that fit into `seconds` after the candidates were sampled."""
    return max(0, int((seconds - sample_seconds) // render_seconds))


# --------------------------------------------------------------------------
# files

def _work(args, cfg) -> Path:
    return Path(args.root) / cfg["hub_prefix"]


def _sib(args, cfg) -> Path:
    return Path(args.root) / cfg["sib"]["hub_prefix"]


def _all_images(args, cfg) -> list[dict]:
    """Every image of the config, also under --limit (a joined part may read another image's candidates)."""
    path = _sib(args, cfg) / "images.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `pull` first (the sibling test must be on the Hub)")
    return json.loads(path.read_text())


def _images(args, cfg) -> list[dict]:
    rows = _all_images(args, cfg)
    return rows[:_LIMIT] if _LIMIT else rows


def _peak_gib() -> float:
    import torch
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


def _read(path: Path, what: str) -> dict:
    if not path.exists():
        raise SystemExit(f"{path} is missing: {what}")
    return json.loads(path.read_text())


def _target_path(args, cfg, target: str, image_id: str) -> Path:
    sib = _sib(args, cfg)
    return sib / "images" / f"{image_id}.png" if target == "wild" else sib / "targets" / target / f"{image_id}.png"


def _candidate_file(args, cfg, proposer: str, target: str, image_id: str) -> Path:
    if cfg["proposers"][proposer]["kind"] == "stored":
        if cfg["proposers"][proposer].get("path"):       # candidates another run of this code sampled (its candidates/<proposer> folder)
            return Path(args.root) / cfg["proposers"][proposer]["path"] / target / f"{image_id}.json"
        if target == "wild":
            return Path(args.root) / "rank_test" / "candidates" / f"{image_id}.json"
        return _sib(args, cfg) / "candidates" / target / f"{image_id}.json"
    return _work(args, cfg) / "candidates" / proposer / target / f"{image_id}.json"


def _candidates(args, cfg, proposer: str, target: str, image_id: str) -> list[str]:
    d = _read(_candidate_file(args, cfg, proposer, target, image_id),
              f"no candidates of {proposer} for this target (run `propose`; a joined proposer whose part reads another image "
              f"also needs one `propose` run without --shard after all shards)")
    return [c["text"] for c in d["candidates"] if not c.get("is_true_prompt")]


def available(args, cfg) -> list[str]:
    """Proposers with candidates: the stored ones, and the others once `propose` has written files."""
    out = []
    for name, p in cfg["proposers"].items():
        if p["kind"] == "stored" or any((_work(args, cfg) / "candidates" / name).glob("*/*.json")):
            out.append(name)
    return out


def adapter_info(p: dict) -> dict | None:
    """Where the trained adapter is on the Hub (pinned to the current commit), or None if no finished run is there."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
    repo = repo_id(load_hub_config(), p["repo"])
    try:
        sha = HfApi().model_info(repo).sha
        state = json.loads(Path(hf_hub_download(repo, f"{p['path']}/state.json", revision=sha)).read_text())
    except (RepositoryNotFoundError, EntryNotFoundError):
        return None
    if not state.get("done"):
        return None
    return {"repo": p["repo"], "path": f"{p['path']}/adapter", "revision": sha, "updates": state["update"]}


def _unit_done(work: Path, name: str, plan: dict, arrays: tuple[str, ...] = ()) -> bool:
    """A grid of one image is finished: its plan is the same and its embeddings hold every array of `arrays`."""
    p, e = work / "plan" / name / f"{plan['image_id']}.json", work / "emb" / name / f"{plan['image_id']}.npz"
    if not p.exists() or not e.exists():
        return False
    if arrays:
        with np.load(e) as z:
            if any(a not in z.files for a in arrays):
                return False
    old = json.loads(p.read_text())
    return all(old.get(k) == plan[k] for k in ("candidates", "seeds", "generator", "target"))


def _load_unit(work: Path, name: str, image_id: str) -> tuple[dict, dict]:
    plan = json.loads((work / "plan" / name / f"{image_id}.json").read_text())
    with np.load(work / "emb" / name / f"{image_id}.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return plan, arrays


def _sims(z: dict, key: str) -> np.ndarray:
    """(candidates, seeds) similarities to the target for embedding `key` (clip or dino)."""
    return unit_norm(z[key]) @ unit_norm(z[f"target_{key}"])


# --------------------------------------------------------------------------
# commands

def cmd_images(cfg: dict, args) -> None:
    """Draws the images of a config that has its own source (training images): the first n of a seeded order of
    the split's images of the wanted size. Checks that search and evaluation seeds never coincide."""
    src = cfg["source"]
    if "sibling" in src:
        raise SystemExit("this config reads the sibling test's images (notebook 06): there is nothing to draw")
    from datasets import load_dataset
    from promptrec.seeds import assert_disjoint
    ic, sib = src["images"], _sib(args, cfg)
    path, mark = sib / "images.json", sib / "images_config.json"
    if path.exists() and mark.exists() and json.loads(mark.read_text()) == ic:
        rows = json.loads(path.read_text())
        if len(rows) == ic["n"] and all((sib / "images" / f"{r['image_id']}.png").exists() for r in rows):
            log.info("images: the %d images are already there", len(rows))
            return
    ds = load_dataset(repo_id(load_hub_config(), "dataset"), split=ic["split"])
    w, h = ic["size"]
    ok = [i for i, (a, b) in enumerate(zip(ds["width"], ds["height"])) if a == w and b == h]
    for ex in exclusion_lists(ic):      # images of earlier tests that must not be drawn again
        ok = without_excluded(ok, ds["image_name"], _read(Path(args.root) / ex, "run `pull` first (the exclusion list)"))
    out = []
    for i in draw_order(ok, ic["n"], ic["order_seed"]):
        row = ds[i]
        if row["image"].size != (w, h):
            raise SystemExit(f"{row['image_name']}: stored size {row['image'].size} differs from metadata")
        image_id = row["image_name"].rsplit(".", 1)[0]
        if not (sib / "images" / f"{image_id}.png").exists():
            _atomic_save_png(row["image"].convert("RGB"), sib / "images" / f"{image_id}.png")
        out.append({"image_id": image_id, "prompt": row["prompt"], "seed": int(row["seed"]), "step": int(row["step"]),
                    "cfg": float(row["cfg"]), "sampler": str(row["sampler"])})
    seed_cfg, fc, tc = load_seed_config(), cfg["finals"], cfg["sib"]["targets"]
    n_search = search_seed_count(cfg)
    n_eval = max(fc["eval_seeds"], cfg.get("shots", {}).get("eval_seeds", 0))
    assert_disjoint(search=[x for r in out for x in render_seeds(seed_cfg, cfg, r["image_id"], n_search)],
                    eval=[derive_seed(seed_cfg, "eval", r["image_id"], k) for r in out for k in range(n_eval)],
                    **({"input": [target_seed(seed_cfg, tc, r["image_id"]) for r in out]} if tc["generators"] else {}))
    _atomic_write_json(path, out)
    _atomic_write_json(mark, ic)
    log.info("images: drew %d of the %d %s images of size %dx%d into %s", len(out), len(ok), ic["split"], w, h, sib)


def cmd_targets(cfg: dict, args) -> None:
    """Own targets of a config with its own images: the true prompt rendered once per generator of `source.targets`
    on the image's input seed (targets/<generator>/<id>.png), as the sibling test does for its images."""
    from promptrec.gen.pipelines import Generator, is_blank, load_generator_config
    if "sibling" in cfg["source"]:
        raise SystemExit("this config reads the sibling test's own targets (notebook 06): there is nothing to render")
    sib, seed_cfg, tc, gens = _sib(args, cfg), load_seed_config(), cfg["sib"]["targets"], load_generator_config()
    for g in tc["generators"]:
        todo = [r for r in shard(_images(args, cfg), args.shard, args.n_shards) if not (sib / "targets" / g / f"{r['image_id']}.png").exists()]
        log.info("targets %s: %d to render", g, len(todo))
        if not todo:
            continue
        gen = Generator(g, gens[g], device=args.device)
        _sync()
        t0 = time.perf_counter()
        for r in todo:
            img = gen.render(r["prompt"], target_seed(seed_cfg, tc, r["image_id"]))
            if is_blank(img):
                raise SystemExit(f"{r['image_id']} ({g}): blank target render")
            _atomic_save_png(img, sib / "targets" / g / f"{r['image_id']}.png")
        _sync()
        _append_timing(_work(args, cfg), f"targets_{g}_shard{args.shard}", {
            "images": len(todo), "seconds_per_render": (time.perf_counter() - t0) / len(todo), "peak_gib": _peak_gib(),
            "device": _device_name()})
        del gen
        _empty_cache()


def report_traces(cfg: dict) -> list[str]:
    """Hub folders of the searches the report shows as curves, each once, in order: those listed per pool under
    `report.promptminer`, then `report.traces` (optional; a config without pools lists its traces there)."""
    rc = cfg["report"]
    return list(dict.fromkeys([p for v in rc["promptminer"].values() for p in v] + list(rc.get("traces", []))))


def read_traces(cfg: dict) -> list[str]:
    """Hub folders of the searches this config reads (the report's traces and finals.traces), each once, in order.
    A config may compare with searches of other runs, whose folders `pull` must fetch too."""
    return list(dict.fromkeys(report_traces(cfg) + [t["path"] for t in cfg["finals"]["traces"]]))


def cmd_pull(cfg: dict, args) -> None:
    from huggingface_hub import snapshot_download
    sib = cfg["sib"]["hub_prefix"]
    patterns = ([f"{cfg['hub_prefix']}/**", f"{sib}/images.json", f"{sib}/images/*", f"{sib}/targets/**",
                 f"{sib}/candidates/**", f"{sib}/search/**", f"{sib}/timing/*", "rank_test/candidates/*.json", "pm_test/search/*.json"]
                + exclusion_lists(cfg["sib"]["images"])
                + [f"{p['path']}/**" for p in cfg["proposers"].values() if p["kind"] == "stored" and p.get("path")]
                + [f"{p}/*.json" for p in read_traces(cfg)])            # searches of other runs that the report compares with
    snapshot_download(repo_id(load_hub_config(), "results"), repo_type="dataset", local_dir=args.root,
                      allow_patterns=list(dict.fromkeys(patterns)))
    for g in cfg["sib"]["targets"]["generators"] if "sibling" in cfg["source"] else []:   # a config with its own images
        have, n = len(list((_sib(args, cfg) / "targets" / g).glob("*.png"))), len(_images(args, cfg))   # renders its own targets (`targets`)
        if have < n:
            raise SystemExit(f"only {have} of {n} own {g} targets are on the Hub: finish the sibling test (notebook 06) first")
    log.info("pulled %s and its inputs into %s", cfg["hub_prefix"], args.root)


def cmd_propose(cfg: dict, args) -> None:
    from PIL import Image
    from promptrec.vlm.propose import Proposer
    work, seed_cfg = _work(args, cfg), load_seed_config()
    vlm, _ = load_parts(cfg["sib"])
    targets = targets_of(cfg)
    images = shard(_images(args, cfg), args.shard, args.n_shards)
    prop = loaded = None                # one model in memory: proposers that share it (same adapter or none) follow each other
    sampled = [(n, p) for n, p in cfg["proposers"].items() if p["kind"] in ("adapter", "model")]
    for name, p in sorted(sampled, key=lambda x: (x[1]["kind"], x[1].get("path", ""))):
        instruction = p.get("instruction")      # a zero-shot proposer's own question (None: the proposer config's)
        todo = []
        for t in targets:
            for r in images:
                f = _candidate_file(args, cfg, name, t, r["image_id"])
                if not f.exists():
                    todo.append((t, r))
                elif json.loads(f.read_text()).get("instruction") != instruction:
                    raise SystemExit(f"propose {name}: {f} answers another instruction than this config's (a changed "
                                     f"instruction needs a new proposer name)")
        if not todo:
            log.info("propose %s: nothing to do", name)
            continue
        info = adapter_info(p) if p["kind"] == "adapter" else None
        if p["kind"] == "adapter" and info is None:
            print(f"SKIPPED proposer {name}: no finished run at {p['path']} in the {p['repo']} repo "
                  f"(run notebook 07 first, then this notebook again)")
            continue
        settings = sampling_of(vlm, p)
        log.info("propose %s: %d targets, %s, temperature %s", name, len(todo),
                 f"adapter {info['path']} at {info['revision'][:8]}" if info else "no adapter", settings["temperature"])
        key = (info["path"], info["revision"]) if info else None
        if prop is None or loaded != key:
            del prop
            _empty_cache()
            prop, loaded = Proposer({**settings, **({"adapter": info} if info else {})}, device=args.device), key
        prop.cfg = {**prop.cfg, **settings}
        secs = []
        for n, (t, r) in enumerate(todo):
            iid = r["image_id"]
            image = Image.open(_target_path(args, cfg, t, iid)).convert("RGB")
            seed = derive_seed(seed_cfg, "search", target_key(iid, t), p["seed_index"])
            t0 = time.perf_counter()
            texts, st = prop.sample(image, seed, instruction=instruction)
            secs.append(time.perf_counter() - t0)
            if not texts:
                raise SystemExit(f"{iid} ({t}): proposer {name} returned no candidate")
            _atomic_write_json(_candidate_file(args, cfg, name, t, iid), {
                "image_id": iid, "target": t, "proposer": name, "adapter": info, "sample_seed": seed, "stats": st,
                **({"instruction": instruction} if instruction is not None else {}),
                "sampling": {k: settings[k] for k in ("temperature", "top_p", "top_k", "n_sample", "n_candidates", "max_new_tokens")},
                "candidates": [{"idx": i, "text": x} for i, x in enumerate(texts)]})
            if n % 10 == 0 or n == len(todo) - 1:
                log.info("propose %s %d/%d: kept %d of %d, %.1f s", name, n + 1, len(todo), st["n_kept"], st["n_sampled"], secs[-1])
        _append_timing(work, f"propose_{name}_shard{args.shard}", {"targets": len(todo), "seconds_per_target": float(np.mean(secs)),
                                                                   "device": _device_name()})
    del prop
    _empty_cache()
    all_ids = [r["image_id"] for r in _all_images(args, cfg)]
    for name, p in cfg["proposers"].items():        # joined prompts, once every part has its candidates
        if p["kind"] != "concat":
            continue
        specs, mapped = [part_spec(q) for q in p["parts"]], any(isinstance(q, dict) for q in p["parts"])
        made, waiting = 0, 0
        for t in targets:
            for r in images:
                iid, out = r["image_id"], _candidate_file(args, cfg, name, t, r["image_id"])
                if out.exists():
                    continue
                src = [other_image_id(all_ids, iid, s["other_image"]) for s in specs]     # the image each part reads
                if not all(_candidate_file(args, cfg, s["from"], t, i).exists() for s, i in zip(specs, src)):
                    waiting += 1
                    continue
                texts = concat_candidates([apply_part(_candidates(args, cfg, s["from"], t, i), s) for s, i in zip(specs, src)], p["joiner"],
                                          reuse=p.get("reuse", False))
                rec = {"image_id": iid, "target": t, "proposer": name, "parts": specs if mapped else p["parts"], "joiner": p["joiner"]}
                if p.get("reuse"):
                    rec["reuse"] = True
                if mapped:
                    rec["part_images"] = src
                _atomic_write_json(out, {**rec, "candidates": [{"idx": i, "text": x} for i, x in enumerate(texts)]})
                made += 1
        log.info("propose %s: joined the candidates of %s for %d targets", name, p["parts"], made)
        if waiting:
            log.info("propose %s: %d targets wait for a part's candidates (another shard's image or a skipped proposer); "
                     "`propose` without --shard joins them once they are there", name, waiting)


def _blip_bases(args, cfg, name: str, images: list[dict], pm: dict, seed_cfg: dict) -> None:
    """PromptMiner's own start when its Phase I is not run: one sampled BLIP caption per target (as in step B and
    the sibling test), written to base/<search>/<id>.json before the generator is loaded."""
    from PIL import Image
    from promptrec.experiments.pm_test import blip_caption, load_blip
    work, sc, b = _work(args, cfg), cfg["searches"][name], pm["blip"]
    todo = [r for r in images if not (work / "base" / name / f"{r['image_id']}.json").exists()]
    if not todo:
        return
    proc, model = load_blip(b, args.device)
    for r in todo:
        iid = r["image_id"]
        image = Image.open(_target_path(args, cfg, sc["target"], iid)).convert("RGB")
        seed = derive_seed(seed_cfg, "search", target_key(iid, sc["target"]), b["seed_index"])
        caption = blip_caption(proc, model, image, seed, b, args.device)
        if not caption:
            raise SystemExit(f"{name} {iid}: empty BLIP caption")
        _atomic_write_json(work / "base" / name / f"{iid}.json", {"image_id": iid, "target": sc["target"], "base_prompt": caption,
                                                                  "sample_seed": seed})
    del proc, model
    _empty_cache()
    log.info("search %s: %d BLIP captions written", name, len(todo))


def _search_start(args, cfg, name: str, sc: dict, iid: str, clip) -> tuple[str, dict | None]:
    """(start prompt, first-stage record or None) of one search for one image."""
    if sc["start"] == "blip":           # written by _blip_bases
        return _read(_work(args, cfg) / "base" / name / f"{iid}.json", "the BLIP caption is missing")["base_prompt"], None
    if sc["start"] == "text_pick":      # the pool's candidate CLIP's text encoder likes best (no render to choose it)
        unit = unit_name(sc["pool"], sc["proposer"])
        if not (_work(args, cfg) / "plan" / unit / f"{iid}.json").exists():
            raise SystemExit(f"{name} {iid}: pool {unit} is not rendered yet (run `render` first)")
        plan, z = _load_unit(_work(args, cfg), unit, iid)
        return plan["candidates"][text_order(clip.embed_text(plan["candidates"]), z["target_clip"], 1)[0]], None
    if sc["start"] == "pick":           # the zero-shot candidate CLIP's text encoder likes best (no render)
        d = _read(_candidate_file(args, cfg, sc["proposer"], sc["target"], iid), "run the sibling test first")
        if "pick_idx" not in d:
            raise SystemExit(f"{iid}: the {sc['target']} candidates have no CLIP-text pick")
        return d["candidates"][d["pick_idx"]]["text"], None
    if sc["start"] == "best_of_top":    # sample, then search: the k CLIP-text-best candidates rendered on the search seed
        unit = unit_name(sc["pool"], sc["proposer"])
        if not (_work(args, cfg) / "plan" / unit / f"{iid}.json").exists():
            raise SystemExit(f"{name} {iid}: pool {unit} is not rendered yet (run `render`, or pull the first pass)")
        plan, z = _load_unit(_work(args, cfg), unit, iid)
        order = text_order(clip.embed_text(plan["candidates"]), z["target_clip"], sc["k"])
        scores = _sims(z, "clip")[:, 0]             # seed 0 of the pool = the search seed
        stage = {"k": sc["k"], "pool": unit, "indices": order, "prompts": [plan["candidates"][c] for c in order],
                 "scores": [float(scores[c]) for c in order]}
        stage["best"] = int(np.argmax(stage["scores"]))
        return stage["prompts"][stage["best"]], stage
    raise ValueError(f"unknown start {sc['start']!r}")


def _race(args, cfg, name: str, sc: dict, iid: str, gen, clip, seed_cfg: dict) -> dict:
    """One race for one image (what `search` writes for it): the proposer's first n_candidates candidates in CLIP-text
    order against the target, then the render budget spent by the rule. A render of candidate c on seed index j uses
    search seed j of the image (seed 0 = the seed of every other search of it) and is scored as PromptMiner's Phase II
    scores its renders (pm_test.phase2_search: the search generator's `render`, the search CLIP's image embedding
    against the target's, same scorer, so race and PromptMiner scores are the same quantity)."""
    from PIL import Image
    texts = _candidates(args, cfg, sc["proposer"], sc["target"], iid)[:sc["n_candidates"]]
    if not texts:
        raise SystemExit(f"race {name} {iid}: proposer {sc['proposer']} has no candidate for this target")
    image = Image.open(_target_path(args, cfg, sc["target"], iid)).convert("RGB")
    target = clip.embed([image])[0]
    seeds: dict = {}

    def seed_of(j: int) -> int:
        if j not in seeds:
            seeds[j] = derive_seed(seed_cfg, cfg["seeds"]["purpose"], iid, j)      # = render_seeds(...)[j]
        return seeds[j]

    _sync()
    t0 = time.perf_counter()
    cands = [texts[i] for i in text_order(clip.embed_text(texts), target, len(texts))]

    def score(c: int, j: int) -> float:
        img = gen.render(cands[c], seed_of(j))
        return float(clip.embed([img])[0] @ target)

    recs = race.run_race(score, len(cands), cfg["search_budget"], sc["rule"])
    _sync()
    seconds = time.perf_counter() - t0
    return {"image_id": iid, **race.trace(cands, recs, seed_of, sc["rule"], sc["mean_pick_min_renders"]), "seconds": seconds}


def _only(args) -> str | None:
    return getattr(args, "only", None)


def cmd_search(cfg: dict, args) -> None:
    import torch
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer
    from promptrec.experiments.pm_test import Qwen2VLMutator, phase2_search
    from promptrec.gen.pipelines import Generator, load_generator_config
    work, seed_cfg = _work(args, cfg), load_seed_config()
    _, pm = load_parts(cfg["sib"])
    g = search_generator(cfg, pm)
    gen = clip = vlm = None
    names = list(cfg["searches"])
    if _only(args) is not None:
        if _only(args) not in names:
            raise SystemExit(f"--only {_only(args)}: this config has no search of that name (it has {names})")
        names = [_only(args)]
    for name in names:
        sc, kind = cfg["searches"][name], search_kind(cfg["searches"][name])
        if sc["target"] not in ("wild", g):
            raise SystemExit(f"{name}: the searches render with {g}; an own target must be of that generator")
        if kind == "promptminer" and sc["start"] == "best_of_top" and cfg["pools"][sc["pool"]]["render"] != g:   # its first stage is the pool's renders
            raise SystemExit(f"{name}: pool {sc['pool']} is rendered with {cfg['pools'][sc['pool']]['render']}, the searches with {g}")
        todo = [r for r in shard(_images(args, cfg), args.shard, args.n_shards)
                if not (work / "search" / name / f"{r['image_id']}.json").exists()]
        log.info("search %s: %d images to do", name, len(todo))
        if not todo:
            continue
        if kind == "promptminer" and sc["start"] == "blip":
            _blip_bases(args, cfg, name, todo, pm, seed_cfg)
        if gen is None:                 # one generator and one CLIP scorer for every kind of search
            gen = Generator(g, load_generator_config()[g], device=args.device)
            m = pm["metrics"]["clip"]
            clip = ClipImageScorer(m["model"], m["revision"], m["batch_size"], device=args.device,
                                   dtype=m["search_dtype"] if torch.cuda.is_available() else "float32")
        if kind == "race":
            for n, r in enumerate(todo):
                out = _race(args, cfg, name, sc, r["image_id"], gen, clip, seed_cfg)
                _atomic_write_json(work / "search" / name / f"{r['image_id']}.json", out)
                log.info("search %s %d/%d %s: first %.4f -> best %.4f (candidate %d, seed index %d), mean pick candidate %d "
                         "(%d renders, mean %.4f), %.0f s", name, n + 1, len(todo), r["image_id"], out["records"][0]["score"],
                         out["returned"]["score"], out["returned"]["candidate"], out["returned"]["seed_index"],
                         out["mean_pick"]["candidate"], out["mean_pick"]["renders"], out["mean_pick"]["mean"], out["seconds"])
            _append_timing(work, f"search_{name}_shard{args.shard}", {"images": len(todo), "peak_gib": _peak_gib(), "device": _device_name()})
            continue
        if vlm is None:                 # PromptMiner's mutator: only for a PromptMiner search with images to do
            vlm = Qwen2VLMutator(pm["vlm"], args.device)
        for n, r in enumerate(todo):
            iid = r["image_id"]
            start, stage = _search_start(args, cfg, name, sc, iid, clip)
            queries = search_queries(cfg["search_budget"], stage)
            image = Image.open(_target_path(args, cfg, sc["target"], iid)).convert("RGB")
            own = {k: sc[k] for k in ("warmup_steps",) if k in sc}      # a search may set its own warm-up length
            res = phase2_search(image, start, f"{target_key(iid, sc['target'])}#{name}", render_seeds(seed_cfg, cfg, iid, 1)[0],
                                {**pm, "search": {**pm["search"], "max_query": queries, **own}}, seed_cfg, gen, clip, vlm, label=iid)
            if stage and abs(res["records"][0]["score"] - stage["scores"][stage["best"]]) > cfg["check"]["max_restart_gap"]:
                raise SystemExit(f"{name} {iid}: the start scores {res['records'][0]['score']:.4f} in the search but "
                                 f"{stage['scores'][stage['best']]:.4f} in the pool (different seed or generator?)")
            out = {"image_id": iid, "start": sc["start"], **res}
            if stage:
                out["stage1"] = stage
            _atomic_write_json(work / "search" / name / f"{iid}.json", out)
            log.info("search %s %d/%d %s: %.4f -> best %.4f, %.0f s", name, n + 1, len(todo), iid, res["records"][0]["score"],
                     max(trace_scores(out)), res["seconds"])
        _append_timing(work, f"search_{name}_shard{args.shard}", {"images": len(todo), "peak_gib": _peak_gib(), "device": _device_name()})


def cmd_final(cfg: dict, args) -> None:
    """The best prompts of every search re-rendered on extra search seeds (for a seed-robust pick) and on fresh
    evaluation seeds (what the returned prompt is worth on a seed it was not chosen on); for a race also its mean pick
    (plan["mean_pick"]: its index among the prompts). `finals.recheck_seeds` may be 0 (a race already has several
    seeds per prompt)."""
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer, DinoImageScorer
    from promptrec.gen.pipelines import Generator, is_blank, load_generator_config
    work, root, seed_cfg, fc, mc = _work(args, cfg), Path(args.root), load_seed_config(), cfg["finals"], cfg["metrics"]
    _, pm = load_parts(cfg["sib"])
    g = search_generator(cfg, pm)
    gen = clip = dino = None
    traces = fc["traces"]
    if _only(args) is not None:         # the trace of this config's search of that name
        traces = [t for t in traces if t["path"] == f"{cfg['hub_prefix']}/search/{_only(args)}"]
        if not traces:
            raise SystemExit(f"--only {_only(args)}: finals.traces has no {cfg['hub_prefix']}/search/{_only(args)}")
    for t in traces:
        name = t["path"].replace("/", "__")
        todo = []
        for r in shard(_images(args, cfg), args.shard, args.n_shards):
            iid = r["image_id"]
            search = _read(root / t["path"] / f"{iid}.json", f"search {t['path']} is missing for this image (run `search`, or `pull`)")
            prompts, scores, pick = checked_prompts(search, fc["top"], bool(fc.get("include_text_pick")))
            prompts, scores, mean_pick = with_mean_pick(search, prompts, scores)
            plan = {"image_id": iid, "trace": t["path"], "target": t["target"], "generator": g, "prompts": prompts,
                    "search_scores": scores, "text_pick": pick,
                    **({"mean_pick": mean_pick} if mean_pick is not None else {}),      # absent for a search without one
                    "recheck_seeds": [derive_seed(seed_cfg, cfg["seeds"]["purpose"], iid, k) for k in range(1, 1 + fc["recheck_seeds"])],
                    "eval_seeds": [derive_seed(seed_cfg, "eval", iid, k) for k in range(fc["eval_seeds"])]}
            searched = {int(r["seed"]) for r in search["records"] if "seed" in r} | ({int(search["render_seed"])} if "render_seed" in search else set())
            if searched & set(plan["eval_seeds"]):      # a race renders on many search seeds: none may be an evaluation seed
                raise SystemExit(f"final {name} {iid}: an evaluation seed is a seed its search rendered on")
            p = work / "final" / name / f"{iid}.json"
            done = p.exists() and (work / "final" / name / f"{iid}.npz").exists()
            if not (done and all(json.loads(p.read_text()).get(k) == plan[k] for k in ("prompts", "recheck_seeds", "eval_seeds"))):
                todo.append(plan)
        log.info("final %s: %d images to do", name, len(todo))
        if not todo:
            continue
        if gen is None:
            gen = Generator(g, load_generator_config()[g], device=args.device)
            clip = ClipImageScorer(mc["clip"]["model"], mc["clip"]["revision"], mc["clip"]["batch_size"], device=args.device)
            dino = DinoImageScorer(mc["dino"]["model"], mc["dino"]["revision"], mc["dino"]["batch_size"], device=args.device)
        for n, plan in enumerate(todo):
            iid = plan["image_id"]
            target = Image.open(_target_path(args, cfg, plan["target"], iid)).convert("RGB")
            ce, de, blank = [], [], 0
            for prompt in plan["prompts"]:
                imgs = [im for seeds in final_batches(plan["recheck_seeds"], plan["eval_seeds"], fc["batch"])
                        for im in gen.render_many(prompt, seeds)]
                blank += sum(is_blank(im) for im in imgs)
                ce.append(clip.embed(imgs))
                de.append(dino.embed(imgs))
            _save_npz(work / "final" / name / f"{iid}.npz", clip=np.stack(ce).astype(np.float32), dino=np.stack(de).astype(np.float32),
                      target_clip=clip.embed([target])[0].astype(np.float32), target_dino=dino.embed([target])[0].astype(np.float32))
            _atomic_write_json(work / "final" / name / f"{iid}.json", {**plan, "blank": int(blank)})
            if n % 10 == 0 or n == len(todo) - 1:
                log.info("final %s: %d/%d images", name, n + 1, len(todo))


def shot_plan(search: dict, budgets: list[int], eval_seeds: list[int]) -> list[dict]:
    """What `shots` renders for one search: its closest render after each budget (that prompt on the search seed), and
    the prompt it returns on evaluation seeds it was not chosen on. A race renders on several seeds: there the closest
    render's own seed is used (a PromptMiner search has one, `render_seed`)."""
    out = []
    for n in budgets:
        prompt, score = best_at(search, n)
        if "render_seed" in search:
            seed = int(search["render_seed"])
        else:                           # a race: no first stage, so trace position k is record k
            seed = int(search["records"][int(np.argmax(trace_scores(search)[:n]))]["seed"])
        out.append({"tag": f"n{n:03d}", "prompt": prompt, "seed": seed, "search_score": score})
    returned = top_prompts(search, 1)[0][0]
    return out + [{"tag": f"eval{k}", "prompt": returned, "seed": int(s), "search_score": None} for k, s in enumerate(eval_seeds)]


def cmd_shots(cfg: dict, args) -> None:
    """PNGs for demo sheets (shots/<trace>/<id>__<tag>.png, with shots/<trace>/<id>.json): every search's closest
    render after the budgets of `shots.budgets`, rendered again from its prompt and seed, and the returned prompt on
    the first `shots.eval_seeds` evaluation seeds; for the own targets of `shots.true_prompt` also the true prompt on
    those seeds (shots/true_prompt__<target>/). A render that scores differently than in the search stops the run."""
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer
    from promptrec.gen.pipelines import Generator, load_generator_config
    work, root, seed_cfg, sh, mc = _work(args, cfg), Path(args.root), load_seed_config(), cfg["shots"], cfg["metrics"]
    _, pm = load_parts(cfg["sib"])
    g = search_generator(cfg, pm)
    gen = clip = None
    traces = list(cfg["finals"]["traces"])
    for target in sh.get("true_prompt", []):        # the ceiling: the true prompt on the same evaluation seeds
        traces.append({"path": f"true_prompt/{target}", "target": target})
    for t in traces:
        name = t["path"].replace("/", "__")
        todo = []
        for r in shard(_images(args, cfg), args.shard, args.n_shards):
            iid = r["image_id"]
            evals = [derive_seed(seed_cfg, "eval", iid, k) for k in range(sh["eval_seeds"])]
            if t["path"].startswith("true_prompt/"):
                shots = [{"tag": f"eval{k}", "prompt": r["prompt"], "seed": int(s), "search_score": None} for k, s in enumerate(evals)]
            else:
                search = _read(root / t["path"] / f"{iid}.json", f"search {t['path']} is missing for this image (run `search`, or `pull`)")
                shots = shot_plan(search, sh["budgets"], evals)
            p = work / "shots" / name / f"{iid}.json"
            done = p.exists() and all((work / "shots" / name / f"{iid}__{x['tag']}.png").exists() for x in shots)
            if not (done and [{k: x[k] for k in ("tag", "prompt", "seed")} for x in json.loads(p.read_text())["shots"]]
                    == [{k: x[k] for k in ("tag", "prompt", "seed")} for x in shots]):
                todo.append({"image_id": iid, "trace": t["path"], "target": t["target"], "generator": g, "shots": shots})
        log.info("shots %s: %d images to do", name, len(todo))
        if not todo:
            continue
        if gen is None:
            gen = Generator(g, load_generator_config()[g], device=args.device)
            clip = ClipImageScorer(mc["clip"]["model"], mc["clip"]["revision"], mc["clip"]["batch_size"], device=args.device)
        for plan in todo:
            iid = plan["image_id"]
            target = unit_norm(clip.embed([Image.open(_target_path(args, cfg, plan["target"], iid)).convert("RGB")])[0])
            for x in plan["shots"]:
                img = gen.render(x["prompt"], x["seed"])
                x["score"] = float(unit_norm(clip.embed([img])[0]) @ target)
                if x["search_score"] is not None and abs(x["score"] - x["search_score"]) > cfg["check"]["max_restart_gap"]:
                    raise SystemExit(f"shots {name} {iid} {x['tag']}: the render scores {x['score']:.4f} but {x['search_score']:.4f} "
                                     f"in the search (different seed or generator?)")
                _atomic_save_png(img, work / "shots" / name / f"{iid}__{x['tag']}.png")
            _atomic_write_json(work / "shots" / name / f"{iid}.json", plan)
        log.info("shots %s: %d images done", name, len(todo))


def cmd_labels(cfg: dict, args) -> None:
    """Training labels from the fresh-seed checks: per image the checked prompt that is best over the search seed and
    the re-check seeds. Prints what the labels are worth on the evaluation seeds. CPU only."""
    work, fc, boot = _work(args, cfg), cfg["finals"], _boot()
    for t in fc["traces"]:
        fname, rows = t["path"].replace("/", "__"), []
        for r in _images(args, cfg):
            p = work / "final" / fname / f"{r['image_id']}.json"
            if not (p.exists() and p.with_suffix(".npz").exists()):
                continue
            plan = json.loads(p.read_text())
            if plan["blank"]:
                continue
            with np.load(p.with_suffix(".npz")) as z:
                sims = _sims({k: z[k] for k in z.files}, "clip")
            rows.append({**label_row(plan, sims, len(plan["recheck_seeds"])), "true_prompt": r["prompt"]})
        if not rows:
            raise SystemExit(f"no finished fresh-seed check for {t['path']}: run `final` first")
        _atomic_write_json(work / "labels" / f"{fname}.json", rows)
        a = {k: np.array([x[k] for x in rows]) for k in ("target_fresh", "returned_fresh")}
        print(f"{t['path']}: {len(rows)} labels of {len(_images(args, cfg))} images -> labels/{fname}.json")
        print(f"  on {fc['eval_seeds']} evaluation seeds: label {_fmt(bootstrap_mean(a['target_fresh'], **boot), '.4f')} | "
              f"the search's returned prompt {a['returned_fresh'].mean():.4f} | label - returned "
              f"{_fmt(paired_bootstrap_diff(a['target_fresh'], a['returned_fresh'], **boot))}")
        if all("text_pick_fresh" in x for x in rows):
            c = np.array([x["text_pick_fresh"] for x in rows])
            print(f"  the CLIP-text pick (no render) {c.mean():.4f} | label - pick {_fmt(paired_bootstrap_diff(a['target_fresh'], c, **boot))}; "
                  f"the label is the pick itself for {np.mean([x['target'] == x['text_pick'] for x in rows]):.0%} of the images")
        words = lambda key: float(np.mean([len(x[key].split()) for x in rows]))
        print(f"  words: label {words('target'):.0f}, true prompt {words('true_prompt'):.0f}")


def cmd_render(cfg: dict, args) -> None:
    import torch
    from PIL import Image
    from promptrec.eval.metrics import ClipImageScorer, DinoImageScorer, DreamSimScorer
    from promptrec.gen.pipelines import Generator, is_blank, load_generator_config
    work, seed_cfg, mc = _work(args, cfg), load_seed_config(), cfg["metrics"]
    gens = load_generator_config()
    props = available(args, cfg)
    log.info("proposers with candidates: %s", props)
    clip = dino = dream = gen = None
    with_dream = bool(mc.get("dreamsim"))       # optional third embedding (metrics.dreamsim): arrays dreamsim, target_dreamsim
    loaded = None
    for pool, prop in units(cfg, props):
        pc, name = cfg["pools"][pool], unit_name(pool, prop)
        todo = []
        for r in shard(_images(args, cfg), args.shard, args.n_shards):
            iid = r["image_id"]
            texts = _candidates(args, cfg, prop, pc["target"], iid)[:pc["n_candidates"]]
            plan = {"image_id": iid, "unit": name, "pool": pool, "proposer": prop, "target": pc["target"],
                    "generator": pc["render"], "candidates": texts, "seeds": render_seeds(seed_cfg, cfg, iid, pc["n_seeds"])}
            if not _unit_done(work, name, plan, ("dreamsim", "target_dreamsim") if with_dream else ()):
                todo.append(plan)
        log.info("render %s: %d images to do", name, len(todo))
        if not todo:
            continue
        if loaded != pc["render"]:
            del gen
            _empty_cache()
            gen, loaded = Generator(pc["render"], gens[pc["render"]], device=args.device), pc["render"]
        clip = clip or ClipImageScorer(mc["clip"]["model"], mc["clip"]["revision"], mc["clip"]["batch_size"], device=args.device)
        dino = dino or DinoImageScorer(mc["dino"]["model"], mc["dino"]["revision"], mc["dino"]["batch_size"], device=args.device)
        if with_dream and dream is None:
            dream = DreamSimScorer(mc["dreamsim"]["type"], device=args.device)
        secs, n_img = [], 0
        for n, plan in enumerate(todo):
            iid = plan["image_id"]
            target = Image.open(_target_path(args, cfg, plan["target"], iid)).convert("RGB")
            t_clip, t_dino = clip.embed([target])[0], dino.embed([target])[0]
            t_dream = dream.embed([target])[0] if with_dream else None
            ce, de, se, blank, first, best = [], [], [], 0, None, (-2.0, None, None)
            _sync()
            t0 = time.perf_counter()
            for c, text in enumerate(plan["candidates"]):
                imgs = [im for part in seed_batches(plan["seeds"], cfg["render"].get("batch")) for im in gen.render_many(text, part)]
                blank += sum(is_blank(im) for im in imgs)
                e = clip.embed(imgs)
                ce.append(e)
                de.append(dino.embed(imgs))
                if with_dream:
                    se.append(dream.embed(imgs))
                s = unit_norm(e) @ unit_norm(t_clip)
                k = int(np.argmax(s))
                if s[k] > best[0]:
                    best = (float(s[k]), imgs[k], (c, k))
                if c == 0:
                    first = imgs[0]
            _sync()
            secs.append(time.perf_counter() - t0)
            n_img += len(plan["candidates"]) * len(plan["seeds"])
            if "first" in cfg["render"]["keep_png"]:
                _atomic_save_png(first, work / "renders" / name / f"{iid}__first.png")
            if "best" in cfg["render"]["keep_png"]:
                _atomic_save_png(best[1], work / "renders" / name / f"{iid}__best.png")
            more = {"dreamsim": np.stack(se).astype(np.float32), "target_dreamsim": t_dream.astype(np.float32)} if with_dream else {}
            _save_npz(work / "emb" / name / f"{iid}.npz", clip=np.stack(ce).astype(np.float32), dino=np.stack(de).astype(np.float32),
                      target_clip=t_clip.astype(np.float32), target_dino=t_dino.astype(np.float32), **more)
            _atomic_write_json(work / "plan" / name / f"{iid}.json", {**plan, "blank": int(blank), "seconds": secs[-1],
                                                                      "best": list(best[2]), "best_clip": best[0]})
            if n % 5 == 0 or n == len(todo) - 1:
                log.info("render %s: %d/%d images, %.0f s for the last one", name, n + 1, len(todo), secs[-1])
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        _append_timing(work, f"render_{name}_shard{args.shard}", {
            "images": len(todo), "renders": n_img, "seconds_per_image": float(np.mean(secs)),
            "seconds_per_render": float(np.sum(secs) / n_img), "peak_gib": peak, "device": _device_name(),
            "batch": cfg["render"].get("batch")})


def race_trace_problems(d: dict, budget: int, seed_of, min_renders: int) -> list[str]:
    """What is wrong with one race trace (empty: nothing): every render of the budget made (a real run has no seed
    cap), each candidate's seed indices 0, 1, 2, ... in order of appearance, each render on the search seed of its seed
    index (`seed_of(j)`), the first round = candidates 0..n-1 on seed index 0, the prompts = the candidates, and the
    returned render and the mean pick as the records give them."""
    recs, n, out = d["records"], d["n_candidates"], []
    if len(recs) != budget:
        out.append(f"{len(recs)} renders instead of {budget}")
    if len(d["candidates"]) != n:
        out.append(f"{len(d['candidates'])} candidates listed, n_candidates {n}")
    nxt: dict = {}
    for k, r in enumerate(recs):
        c, j = r["candidate"], r["seed_index"]
        if not 0 <= c < len(d["candidates"]):
            out.append(f"render {k}: candidate {c} is not listed")
            continue
        if j != nxt.get(c, 0):
            out.append(f"render {k}: candidate {c} on seed index {j}, expected {nxt.get(c, 0)}")
        nxt[c] = j + 1
        if r["seed"] != seed_of(j):
            out.append(f"render {k}: seed {r['seed']} is not the search seed of seed index {j} ({seed_of(j)})")
        if r["prompt"] != d["candidates"][c]:
            out.append(f"render {k}: its prompt is not candidate {c}")
    m = min(n, budget)
    if [(r["candidate"], r["seed_index"]) for r in recs[:m]] != [(c, 0) for c in range(m)]:
        out.append(f"the first {m} renders are not candidates 0..{m - 1} on seed index 0")
    if recs and not out:
        b = race.best_record(recs)
        if d["returned"] != {k: b[k] for k in ("prompt", "candidate", "seed_index", "seed", "score")}:
            out.append("`returned` is not the closest render of the records")
        mp = race.mean_pick(recs, min_renders)
        if d["mean_pick"] != {"prompt": d["candidates"][mp["candidate"]], **mp}:
            out.append("`mean_pick` does not follow from the records")
    return out


def cmd_check(cfg: dict, args) -> None:
    work, seed_cfg = _work(args, cfg), load_seed_config()
    props, n_all = available(args, cfg), cfg["sib"]["images"]["n"]
    problems, per_image_s = [], 0.0
    for pool, prop in units(cfg, props):
        name = unit_name(pool, prop)
        plans = sorted((work / "plan" / name).glob("*.json"))
        if not plans:
            problems.append(f"no finished image for {name}")
            continue
        for p in plans:
            plan, z = _load_unit(work, name, p.stem)
            shape = (len(plan["candidates"]), len(plan["seeds"]))
            if plan["blank"]:
                problems.append(f"{name} {p.stem}: {plan['blank']} blank renders")
            if len(plan["candidates"]) < min(cfg["check"]["min_candidates"], cfg["pools"][pool]["n_candidates"],
                                             max_candidates(cfg, prop) or cfg["pools"][pool]["n_candidates"]):
                problems.append(f"{name} {p.stem}: only {len(plan['candidates'])} candidates")
            if z["clip"].shape[:2] != shape or not np.all(np.isfinite(z["clip"])) or not np.all(np.isfinite(z["dino"])):
                problems.append(f"{name} {p.stem}: bad embeddings {z['clip'].shape}")
                continue
            s = _sims(z, "clip")
            print(f"{name} {p.stem}: one render {s[0, 0]:.3f}, mean {s.mean():.3f}, best of {s.size} {s.max():.3f} "
                  f"-> {plan['candidates'][plan['best'][0]][:110]}")
        per_image_s += float(np.mean([json.loads(p.read_text())["seconds"] for p in plans]))
    for sname, sc in cfg["searches"].items():
        files = sorted((work / "search" / sname).glob("*.json"))
        if not files:
            problems.append(f"no search {sname}")
        for p in files:
            d = json.loads(p.read_text())
            scores = trace_scores(d)
            if search_kind(sc) == "race":
                seed_of = lambda j, iid=d["image_id"]: derive_seed(seed_cfg, cfg["seeds"]["purpose"], iid, j)
                problems += [f"race {sname} {d['image_id']}: {x}" for x in race_trace_problems(d, cfg["search_budget"], seed_of,
                                                                                                 sc["mean_pick_min_renders"])]
                if not d["records"]:
                    continue
                used = len({r["candidate"] for r in d["records"]})
                print(f"race {sname} {d['image_id']}: first {d['records'][0]['score']:.4f} -> best {max(scores):.4f} "
                      f"(candidate {d['returned']['candidate']}, seed index {d['returned']['seed_index']}); {used} of "
                      f"{d['n_candidates']} candidates rendered, the most renders of one {max(r['seed_index'] for r in d['records']) + 1}; "
                      f"mean pick candidate {d['mean_pick']['candidate']} ({d['mean_pick']['renders']} renders, mean "
                      f"{d['mean_pick']['mean']:.4f}); {d['seconds']:.0f} s")
                continue
            if len(scores) != cfg["search_budget"]:
                problems.append(f"search {sname} {d['image_id']}: {len(scores)} renders instead of {cfg['search_budget']}")
            stage = f"best of {d['stage1']['k']} sampled {max(d['stage1']['scores']):.4f} -> " if d.get("stage1") else ""
            print(f"search {sname} {d['image_id']}: {stage}start {d['records'][0]['score']:.4f} -> best {max(scores):.4f} "
                  f"in {d['seconds']:.0f} s, parsed {d['parsed_share']:.0%}")
        if files:
            per_image_s += float(np.mean([json.loads(p.read_text())["seconds"] for p in files]))
    for t in cfg["finals"]["traces"]:
        fname = t["path"].replace("/", "__")
        plans = sorted((work / "final" / fname).glob("*.json"))
        if not plans:
            problems.append(f"no fresh-seed check for {t['path']}")
        for p in plans:
            d = json.loads(p.read_text())
            if d["blank"]:
                problems.append(f"final {fname} {p.stem}: {d['blank']} blank renders")
            with np.load(p.with_suffix(".npz")) as z:
                s = _sims({k: z[k] for k in z.files}, "clip")
            r = len(d["recheck_seeds"])
            mp = f"; mean pick {s[d['mean_pick'], r:].mean():.4f} on fresh seeds" if d.get("mean_pick") is not None else ""
            print(f"final {fname} {p.stem}: returned prompt {d['search_scores'][0]:.4f} on the search seed, {s[0, r:].mean():.4f} on fresh seeds{mp}")
    shot_traces = cfg["finals"]["traces"] + [{"path": f"true_prompt/{x}"} for x in cfg.get("shots", {}).get("true_prompt", [])]
    for t in shot_traces if cfg.get("shots") else []:
        fname = t["path"].replace("/", "__")
        plans = sorted((work / "shots" / fname).glob("*.json"))
        if not plans:
            problems.append(f"no demo renders (shots) for {t['path']}")
        for p in plans:
            d = json.loads(p.read_text())
            print(f"shots {fname} {p.stem}: " + ", ".join(f"{x['tag']} {x['score']:.4f}" for x in d["shots"]))
    for g in cfg["sib"]["targets"]["generators"] if "sibling" not in cfg["source"] else []:
        for p in sorted((work / "timing").glob(f"targets_{g}_shard*.json")):
            x = json.loads(p.read_text())[-1]
            print(f"targets {g}: {x['seconds_per_render']:.1f} s per render, peak {x['peak_gib']:.1f} GiB ({x['device']})")
    for sname in cfg["searches"]:
        for p in sorted((work / "timing").glob(f"search_{sname}_shard*.json")):
            x = json.loads(p.read_text())[-1]
            if "peak_gib" in x:
                print(f"search {sname}: peak {x['peak_gib']:.1f} GiB ({x['device']})")
    skipped = [n for n in cfg["proposers"] if n not in props]
    for name in props:
        t = sorted((work / "timing").glob(f"propose_{name}_shard*.json"))
        if t:
            n_targets = len(targets_of(cfg))
            per_image_s += float(np.mean([json.loads(p.read_text())[-1]["seconds_per_target"] for p in t])) * n_targets
    print(f"\nproposers: {props}" + (f"; SKIPPED (no adapter on the Hub): {skipped}" if skipped else ""))
    print(f"estimated time for all {n_all} images on two GPUs: {n_all / 2 * per_image_s / 3600:.1f} h (model loading comes on top)")
    if problems:
        raise SystemExit("FAILED pilot check:\n" + "\n".join(problems))
    print("pilot check passed")


def _text_embed(texts: list[str], cfg: dict, device: str) -> np.ndarray:
    """CLIP text embeddings of the candidates (the scorer is loaded once per process)."""
    from promptrec.eval.metrics import ClipImageScorer
    if "clip" not in _CACHE:
        m = cfg["metrics"]["clip"]
        _CACHE["clip"] = ClipImageScorer(m["model"], m["revision"], m["batch_size"], device=device)
    return _CACHE["clip"].embed_text(texts)


def text_pick(text_emb, target_emb) -> int:
    """Index of the candidate whose text is closest to the target image for CLIP (no render needed)."""
    return int(np.argmax(unit_norm(text_emb) @ unit_norm(target_emb)))


def _fmt(d: dict, f: str = "+.4f") -> str:
    return f"{d['mean']:{f}} [{d['low']:{f}}, {d['high']:{f}}]"


def cmd_report(cfg: dict, args) -> None:
    work, root, boot, rc = _work(args, cfg), Path(args.root), _boot(), cfg["report"]
    images = [r["image_id"] for r in _images(args, cfg)]
    props = available(args, cfg)
    rep = {"images": len(images), "proposers": props, "units": {}, "traces": {}, "family": {}, "proposer": {}, "predictions": []}
    lines = [f"images {len(images)}; value = CLIP similarity of the closest render found within N renders "
             f"(expected best of N random (candidate, seed) renders); 95% bootstrap intervals over images"]
    curves, dino_gain, secs, picks = {}, {}, {}, {}
    for pool, prop in units(cfg, props):
        name = unit_name(pool, prop)
        missing = [i for i in images if not (work / "plan" / name / f"{i}.json").exists()]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} images not rendered yet: run `render` first")
        per, dg, sr, pk = [], [], [], []
        for i in images:
            plan, z = _load_unit(work, name, i)
            if plan["blank"]:
                raise SystemExit(f"{name} {i}: {plan['blank']} blank renders")
            s, d = _sims(z, "clip"), _sims(z, "dino")
            per.append(curve(s, rc["budgets"]))
            k = text_pick(_text_embed(plan["candidates"], cfg, args.device), z["target_clip"])
            pk.append(float(s[k].mean()))                          # the pick's renders, averaged over the pool's seeds
            dg.append(float(d[best_index(s)] - d.mean()))          # DINOv2 of the render CLIP selected, minus an average render
            sr.append(plan["seconds"] / s.size)
        ns = [n for n in rc["budgets"] if all(n in c for c in per)]
        curves[name] = {n: np.array([c[n] for c in per]) for n in ns}
        dino_gain[name], secs[name] = bootstrap_mean(np.array(dg), **boot), float(np.mean(sr))
        picks[name] = np.array(pk)
        rep["units"][name] = {"curve": {n: bootstrap_mean(curves[name][n], **boot) for n in ns}, "dino_gain_of_the_selected": dino_gain[name],
                              "seconds_per_render": secs[name], "text_pick": bootstrap_mean(picks[name], **boot),
                              "text_pick_minus_random": paired_bootstrap_diff(picks[name], curves[name][1], **boot)}
    traces, trace_s, trace_kind = {}, {}, {}
    for path in report_traces(cfg):     # the files hold scores and seconds only: PromptMiner's and races alike
        recs = {}
        for i in images:
            f = root / path / f"{i}.json"
            if f.exists():
                recs[i] = json.loads(f.read_text())
        if len(recs) < len(images):
            lines.append(f"(PromptMiner trace {path}: {len(recs)} of {len(images)} images, left out)")
            continue
        scores = {i: trace_scores(r) for i, r in recs.items()}
        n_max = max(len(v) for v in scores.values())
        short = sum(len(v) < n_max for v in scores.values())
        if short:                       # e.g. a sample-then-search image with fewer first renders than k
            lines.append(f"(trace {path}: {short} of {len(images)} images made fewer than {n_max} renders; from their last "
                         f"render on they keep their closest one)")
        traces[path] = {n: np.array([trace_best(scores[i], min(n, len(scores[i]))) for i in images])
                        for n in sorted(set(rc["budgets"]) | {n_max}) if n <= n_max}
        trace_s[path] = float(np.mean([recs[i]["seconds"] for i in images]))
        trace_kind[path] = "race" if all(r.get("kind") == "race" for r in recs.values()) else "PromptMiner"
        rep["traces"][path] = {"curve": {n: bootstrap_mean(v, **boot) for n, v in traces[path].items()}, "seconds_per_image": trace_s[path]}
        if trace_kind[path] == "race":
            rep["traces"][path]["kind"] = "race"

    lines += ["", "== closest render within N renders", "method | " + " | ".join(f"N={n}" for n in rc["budgets"]) + " | s per render"]
    for name, c in curves.items():
        lines.append(f"sample and select, {name} | " + " | ".join(f"{c[n].mean():.4f}" if n in c else "-" for n in rc["budgets"])
                     + f" | {secs[name]:.2f}")
    for path, c in traces.items():
        last = max(c)
        lines.append(f"{trace_kind[path]}, {path} | " + " | ".join(f"{c[n].mean():.4f}" if n in c else "-" for n in rc["budgets"])
                     + f" | at {last}: {c[last].mean():.4f}, {trace_s[path]:.0f} s per image")
    lines += ["", "== no search: the candidate CLIP's text encoder likes best, one render (mean over the pool's seeds)",
              "pool | CLIP-text pick | a random candidate | pick - random"]
    lines += [f"{name} | {picks[name].mean():.4f} | {curves[name][1].mean():.4f} | {_fmt(rep['units'][name]['text_pick_minus_random'])}"
              for name in curves]
    others = [p for p in props if p != "zero_shot"]
    both = lambda pool, x, y: unit_name(pool, x) in curves and unit_name(pool, y) in curves    # pools that have both proposers
    for prop in others:
        for pool in [q for q in cfg["pools"] if both(q, prop, "zero_shot")]:
            a, b = picks[unit_name(pool, prop)], picks[unit_name(pool, "zero_shot")]
            rep["proposer"][f"{pool}__{prop}__text_pick"] = paired_bootstrap_diff(a, b, **boot)
            lines.append(f"{pool}, CLIP-text pick: {prop} - zero_shot {_fmt(rep['proposer'][f'{pool}__{prop}__text_pick'])}")
    lines += ["", "== DINOv2 check: the render that CLIP selected minus an average render of the pool (above 0 = also closer for DINOv2)"]
    lines += [f"{name}: {_fmt(d)}" for name, d in dino_gain.items()]

    lines += ["", "== sample and select minus PromptMiner at equal renders"]
    for pool, paths in rc["promptminer"].items():
        for prop in props:
            name = unit_name(pool, prop)
            for path in paths:
                if path not in traces or name not in curves:
                    continue
                res = {n: paired_bootstrap_diff(curves[name][n], traces[path][n], **boot)
                       for n in rc["budgets"] if n in curves[name] and n in traces[path]}
                top, last = max(curves[name]), max(traces[path])
                end = paired_bootstrap_diff(curves[name][top], traces[path][last], **boot)
                rep["traces"][path][f"minus_from_{name}"] = {"equal": res, "end": {**end, "renders": top, "renders_trace": last}}
                lines.append(f"{name} - {path}: " + " | ".join(f"N={n} {_fmt(d)}" for n, d in res.items() if n in rc["compare_at"]))
                lines.append(f"  {top} sampled renders - PromptMiner at {last} renders: {_fmt(end)}")

    lines += ["", "== family: the target's own generator minus the other one (same candidates and seeds)"]
    for target, (own, other) in rc["family"].items():
        for prop in [q for q in props if unit_name(own, q) in curves and unit_name(other, q) in curves]:
            a, b = curves[unit_name(own, prop)], curves[unit_name(other, prop)]
            res = {n: paired_bootstrap_diff(a[n], b[n], **boot) for n in rc["compare_at"] if n in a and n in b}
            rep["family"][f"{target}__{prop}"] = res
            lines.append(f"{target} targets, {prop}: " + " | ".join(f"N={n} {_fmt(d)}" for n, d in res.items()))
    if others:
        lines += ["", "== proposer: each one minus zero_shot (same pool and seeds)"]
    for prop in others:
        for pool in [q for q in cfg["pools"] if both(q, prop, "zero_shot")]:
            a, b = curves[unit_name(pool, prop)], curves[unit_name(pool, "zero_shot")]
            res = {n: paired_bootstrap_diff(a[n], b[n], **boot) for n in rc["compare_at"] if n in a and n in b}
            rep["proposer"][f"{pool}__{prop}"] = res
            lines.append(f"{pool}, {prop} - zero_shot: " + " | ".join(f"N={n} {_fmt(d)}" for n, d in res.items()))
    pairs = [(x, y) for x, y in rc.get("pairs", []) if x in props and y in props]
    if pairs:
        lines += ["", "== proposer pairs (same pool and seeds)"]
    for x, y in pairs:
        for pool in [q for q in cfg["pools"] if both(q, x, y)]:
            a, b = curves[unit_name(pool, x)], curves[unit_name(pool, y)]
            res = {n: paired_bootstrap_diff(a[n], b[n], **boot) for n in rc["compare_at"] if n in a and n in b}
            rep["proposer"][f"{pool}__{x}__minus__{y}"] = res
            lines.append(f"{pool}, {x} - {y}: " + " | ".join(f"N={n} {_fmt(d)}" for n, d in res.items()))

    finals = {}
    fc = cfg["finals"]
    for t in fc["traces"]:
        fname = t["path"].replace("/", "__")
        if not all((work / "final" / fname / f"{i}.npz").exists() for i in images):
            continue
        rows, mean_picks = [], []
        for i in images:
            plan = json.loads((work / "final" / fname / f"{i}.json").read_text())
            if plan["blank"]:
                raise SystemExit(f"final {fname} {i}: {plan['blank']} blank renders")
            with np.load(work / "final" / fname / f"{i}.npz") as z:
                arrays = {k: z[k] for k in z.files}
            s, d, r = _sims(arrays, "clip"), _sims(arrays, "dino"), len(plan["recheck_seeds"])    # r = 0: no re-check seed
            k = robust_pick(plan["search_scores"], s[:, :r])
            rows.append((plan["search_scores"][0], s[0, r:].mean(), s[k, r:].mean(), d[0, r:].mean()))
            if plan.get("mean_pick") is not None:   # a race's mean pick on the same evaluation seeds
                mean_picks.append(s[plan["mean_pick"], r:].mean())
        a = np.array(rows, dtype=np.float64)
        finals[t["path"]] = {"reported": a[:, 0], "fresh": a[:, 1], "fresh_robust": a[:, 2], "fresh_dino": a[:, 3]}
        if mean_picks and len(mean_picks) < len(images):
            raise SystemExit(f"final {fname}: only {len(mean_picks)} of {len(images)} images have a mean pick (mixed traces?)")
        if mean_picks:
            finals[t["path"]]["fresh_mean_pick"] = np.array(mean_picks, dtype=np.float64)
    rep["finals"] = {}
    if finals:
        extra = fc["top"] * fc["recheck_seeds"]
        lines += ["", f"== what each search returns, on {fc['eval_seeds']} fresh seeds (robust pick = the best of its top {fc['top']} prompts "
                  f"over the search seed and {fc['recheck_seeds']} more seeds, +{extra} renders)",
                  "search | reported (search seed) | fresh seeds | reported - fresh | fresh, robust pick | robust - returned"]
        for path, f in finals.items():
            res = {"reported": bootstrap_mean(f["reported"], **boot), "fresh": bootstrap_mean(f["fresh"], **boot),
                   "inflation": paired_bootstrap_diff(f["reported"], f["fresh"], **boot),
                   "fresh_robust": bootstrap_mean(f["fresh_robust"], **boot),
                   "robust_minus_returned": paired_bootstrap_diff(f["fresh_robust"], f["fresh"], **boot)}
            rep["finals"][path] = res
            lines.append(f"{path} | {res['reported']['mean']:.4f} | {_fmt(res['fresh'], '.4f')} | {_fmt(res['inflation'])} | "
                         f"{res['fresh_robust']['mean']:.4f} | {_fmt(res['robust_minus_returned'])}")
            if "fresh_mean_pick" in f:      # a race: the candidate with the best mean over its renders, on the same fresh seeds
                res.update(fresh_mean_pick=bootstrap_mean(f["fresh_mean_pick"], **boot),
                           mean_pick_minus_returned=paired_bootstrap_diff(f["fresh_mean_pick"], f["fresh"], **boot))
                lines.append(f"  {path}, mean pick (best mean over its race renders) on the fresh seeds: "
                             f"{_fmt(res['fresh_mean_pick'], '.4f')} | mean pick - returned {_fmt(res['mean_pick_minus_returned'])}")
        for a_path, b_path in fc["compare"]:
            if a_path in finals and b_path in finals:
                res = {k: paired_bootstrap_diff(finals[a_path][k], finals[b_path][k], **boot) for k in ("fresh", "fresh_robust", "fresh_dino")}
                rep["finals"][f"{a_path} - {b_path}"] = res
                lines.append(f"{a_path} - {b_path}, fresh seeds: {_fmt(res['fresh'])} | robust picks {_fmt(res['fresh_robust'])} | "
                             f"DINOv2 {_fmt(res['fresh_dino'])}")

    def side(spec: dict, n: int):
        if "final" in spec:
            f = finals.get(spec["final"])
            return None if f is None else f[spec["stat"]]
        c = traces.get(spec["trace"]) if "trace" in spec else curves.get(unit_name(spec["pool"], spec["proposer"]))
        return None if c is None or n not in c else c[n]

    lines += ["", "== predictions written before the run"]
    for pred in cfg["predictions"]:
        a, b = side(pred["a"], pred.get("n")), side(pred["b"], pred.get("n_b", pred.get("n")))
        if a is None or b is None:
            rep["predictions"].append({**pred, "held": None})
            lines.append(f"SKIPPED {pred['name']}: its data are not there (trained predictor or search missing)")
            continue
        d = paired_bootstrap_diff(a, b, **boot)
        ok = judge(d, pred)
        rep["predictions"].append({**pred, "observed": d, "held": ok})
        lines.append(f"{'HELD  ' if ok else 'FAILED'} {pred['name']}: {pred['text']} -> {_fmt(d)}")
    _atomic_write_json(work / "report.json", rep)
    print("\n".join(lines))


def cmd_push(cfg: dict, args) -> None:
    hub = load_hub_config()
    repo = repo_id(hub, "results")
    upload_folder_retrying(hub, folder_path=str(_work(args, cfg)), path_in_repo=cfg["hub_prefix"], repo_id=repo, repo_type="dataset",
                           ignore_patterns=["*.tmp", "*.tmp.png", "*.tmp.npz"], commit_message=f"{cfg['hub_prefix']}: {args.message}")
    log.info("pushed %s to %s/%s", _work(args, cfg), repo, cfg["hub_prefix"])


def main(argv=None) -> None:
    commands = {"pull": cmd_pull, "images": cmd_images, "targets": cmd_targets, "propose": cmd_propose, "search": cmd_search,
                "render": cmd_render, "final": cmd_final, "shots": cmd_shots, "labels": cmd_labels, "check": cmd_check,
                "report": cmd_report, "push": cmd_push}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(commands))
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N images (pilot)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--message", default="update")
    ap.add_argument("--only", default=None, help="search and final only: just the search of this name (and its trace)")
    args = ap.parse_args(argv)
    if args.only is not None and args.command not in ("search", "final"):
        ap.error("--only applies to `search` and `final` only")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    global _LIMIT
    _LIMIT = args.limit
    commands[args.command](cfg, args)


if __name__ == "__main__":
    main()
