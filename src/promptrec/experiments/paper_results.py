"""Every number, table and figure of the paper, rebuilt from the stored result files (settings: configs/paper_results.yaml).

Values are computed from the per-image files of the results repo, kept unrounded in results.json (with interval ends
and the number of images) and rounded once, when a LaTeX macro, a table cell or a line of tables.txt is written.

Commands (`--local <dir>`: a mirror of the results repo with the Hub layout; default: the config's `local_dir`):
  fetch    download only the files the other commands read into the local directory (resumable)
  orders   CLIP-text order of the candidates of every grid of the 50 tuning images (needs the `eval` extra; CPU is
           enough; skips images it has; written to <local>/<tuning.text_order>)
  tables   results.json, numbers.tex (one macro per value), table_<name>.tex (booktabs bodies), tables.txt
  figure   the curves figure (closest render so far against renders, with a 95% bootstrap band), PDF and PNG
  all      tables, then figure
  check    compare results.json with the config's `check` list; exits with 1 on a mismatch
  push     the output folder to <hub_prefix>/ of the results repo (the notebook keeps text_order.json in it, so a
           later `fetch` restores the orders)

Intervals: 95% paired bootstrap over images, 10,000 resamples, numpy default_rng(0) drawn afresh for every interval
(as the scratchpad scripts g11, g12, g13, g16, g17 that this module replaces); images in the order each set's config
names, because the drawn indices depend on it.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path

import numpy as np
import yaml

from promptrec.experiments import race
from promptrec.experiments import recreate_test as rt
from promptrec.experiments.rank_test import _atomic_write_json

log = logging.getLogger("promptrec.paper_results")
CONFIG = "configs/paper_results.yaml"


# --------------------------------------------------------------------------
# statistics (pure)

def boot(values, bcfg: dict) -> dict:
    """Mean of per-image values with its paired bootstrap interval: a fresh default_rng(seed) draws (resamples x n)
    image indices at once; percentile interval at the configured quantiles."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or len(v) == 0 or not np.all(np.isfinite(v)):
        raise ValueError("expected a non-empty 1-D array of finite per-image values")
    idx = np.random.default_rng(bcfg["seed"]).integers(0, len(v), (bcfg["resamples"], len(v)))
    m = v[idx].mean(1)
    lo, hi = bcfg["quantiles"]
    return {"mean": float(v.mean()), "lo": float(np.quantile(m, lo)), "hi": float(np.quantile(m, hi)), "n": len(v)}


def band(curves, bcfg: dict) -> tuple[list[float], list[float], list[float]]:
    """Mean curve and its pointwise interval (each point as `boot` gives it: the same draws at every point)."""
    c = np.asarray(curves, dtype=float)
    out = [boot(c[:, j], bcfg) for j in range(c.shape[1])]
    return [o["mean"] for o in out], [o["lo"] for o in out], [o["hi"] for o in out]


def padded(scores, budget: int) -> np.ndarray:
    """Closest render so far after 1..budget renders; a search with fewer renders keeps its closest render."""
    acc = np.maximum.accumulate(np.asarray(scores, dtype=float))
    if not 0 < len(acc) <= budget:
        raise ValueError(f"a trace with {len(acc)} renders (budget {budget})")
    return np.concatenate([acc, np.full(budget - len(acc), acc[-1])])


def reach(curve, level: float) -> int | None:
    """Renders (1-based) after which a mean curve first reaches `level`; None if it never does."""
    hit = np.nonzero(np.asarray(curve) >= level)[0]
    return int(hit[0]) + 1 if len(hit) else None


def reach_intervals(curves: dict, levels: dict, pairs: list, rcfg: dict, draws: str) -> dict:
    """{(a, b): (lo, hi)}: interval of the renders after which a's mean curve reaches b's final mean, over resampled
    images. draws "shared": one (resamples x n) draw used for every pair (g12, g11); "sequential": one generator, the
    resamples of each pair drawn after those of the pair before (g17). The quantile `method` is the config's:
    renders are whole numbers, and "inverted_cdf" returns one of the resampled values, never a value between two."""
    n = len(next(iter(curves.values())))
    rng = np.random.default_rng(rcfg["seed"])
    shared = rng.integers(0, n, (rcfg["resamples"], n)) if draws == "shared" else None
    if draws not in ("shared", "sequential"):
        raise ValueError(f"reach draws must be shared or sequential, not {draws!r}")
    out = {}
    for a, b in pairs:
        idx = shared if shared is not None else np.stack([rng.integers(0, n, n) for _ in range(rcfg["resamples"])])
        r = []
        for row in idx:
            x = reach(curves[a][row].mean(0), levels[b][row].mean())
            r.append(rcfg["not_reached"] if x is None else x)
        out[(a, b)] = tuple(float(q) for q in np.quantile(r, rcfg["quantiles"], method=rcfg["method"]))
    return out


def spread(S) -> dict:
    """Images x prompts x seeds scores: sd between the prompts' true means (unbiased, clipped at 0 per image) and sd
    between seeds of one prompt, both as the root of the mean variance over images; share of the prompt."""
    S = np.asarray(S, dtype=float)
    within = S.var(axis=2, ddof=1).mean(1)
    between = np.clip(S.mean(2).var(axis=1, ddof=1) - within / S.shape[2], 0, None)
    return {"sd_prompts": float(np.sqrt(between.mean())), "sd_seeds": float(np.sqrt(within.mean())),
            "prompt_share": float(between.mean() / (between.mean() + within.mean()))}


def fixed_order(S, order, n_prompts: int, n_seeds: int) -> np.ndarray:
    """Closest render so far of a grid read in a fixed order: the n_prompts first candidates of `order` on seed 0,
    then on seed 1, ... (S: images x candidates x seeds; order: images x candidates)."""
    seq = np.concatenate([np.take_along_axis(S[:, :, s], order[:, :n_prompts], axis=1) for s in range(n_seeds)], axis=1)
    return np.maximum.accumulate(seq, axis=1)


def rule_curves(D, rule: dict, budgets: list[int], k: int | None = None, shift: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Images x budgets closest render within the first B renders of a rule simulated on stored scores D (images x
    candidates in preference order x seeds; a candidate's j-th render is its seed j, after rolling the seeds by
    `shift`); nan where the rule stops before B. Also, per budget, the images where a prompt used every seed."""
    out = np.full((len(D), len(budgets)), np.nan)
    capped = np.zeros(len(budgets), dtype=int)
    for i, S in enumerate(D):
        S = np.roll(S, -shift, axis=1)[:k]
        recs = race.run_race(lambda c, j, S=S: float(S[c, j]), S.shape[0], max(budgets), rule, max_seeds=S.shape[1])
        sc = np.maximum.accumulate([r["score"] for r in recs])
        for j, b in enumerate(budgets):
            if b <= len(recs):
                out[i, j] = sc[b - 1]
                capped[j] += int(np.bincount([r["candidate"] for r in recs[:b]], minlength=S.shape[0]).max() >= S.shape[1])
    return out, capped


def rule_prompt_alone(D, rule: dict, budget: int, held_out: int, min_renders: int) -> tuple[np.ndarray, np.ndarray] | None:
    """The rule runs on all seeds but `held_out` consecutive ones; its prompt with the best mean over at least
    `min_renders` renders (if any has that many) is scored on the held-out seeds; every block of held-out seeds in
    turn. Per image: mean held-out score and mean score on the picking seeds. None if the rule stops before `budget`."""
    held, seen_m = [], []
    ns = D.shape[2]
    for S in D:
        hv, sv = [], []
        for h in range(0, ns, held_out):
            te = list(range(h, h + held_out))
            tr = [s for s in range(ns) if s not in te]
            T = S[:, tr]
            recs = race.run_race(lambda c, j, T=T: float(T[c, j]), T.shape[0], budget, rule, max_seeds=T.shape[1])
            if len(recs) < budget:
                return None
            mp = race.mean_pick(recs, min_renders)
            hv.append(S[mp["candidate"], te].mean())
            sv.append(mp["mean"])
        held.append(np.mean(hv))
        seen_m.append(np.mean(sv))
    return np.array(held), np.array(seen_m)


# --------------------------------------------------------------------------
# results, names and rounding (pure)

class Results:
    """Flat store: key ("<set>.<name>.<what>") -> {"kind", value or mean/lo/hi/n, ...}, every number unrounded."""

    def __init__(self, bcfg: dict):
        self.values: dict[str, dict] = {}
        self.bcfg = bcfg

    def put(self, key: str, kind: str, **v) -> None:
        if key in self.values:
            raise ValueError(f"{key} computed twice")
        if not re.fullmatch(r"[a-z0-9_]+(\.[a-z0-9_]+)*", key):
            raise ValueError(f"bad result key {key!r}")
        self.values[key] = {"kind": kind, **v}

    def num(self, key: str, kind: str, x) -> None:
        self.put(key, kind, value=None if x is None else (int(x) if kind in ("count", "renders") else float(x)))

    def ci(self, key: str, values, kind: str = "diff") -> None:
        self.put(key, kind, **boot(values, self.bcfg))


_ONES = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve",
         "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"]
_TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]


def number_word(digits: str) -> str:
    """Digits as letters: "100" -> "OneHundred", "48" -> "FortyEight"; a run with a leading zero digit by digit
    ("03" -> "ZeroThree"), so that "3" and "03" stay apart."""
    if len(digits) > 1 and digits[0] == "0":
        return "".join(_ONES[int(d)] for d in digits)
    n = int(digits)
    if n >= 1000:
        raise ValueError(f"no word for {n}")
    out = ""
    if n >= 100:
        out += _ONES[n // 100] + "Hundred"
        n %= 100
        if n == 0:
            return out
    if n < 20:
        return out + _ONES[n] if (out == "" or n) else out
    return out + _TENS[n // 10] + (_ONES[n % 10] if n % 10 else "")


def macro_name(prefix: str, key: str) -> str:
    """LaTeX macro name (letters only) of a result key: "conf.race_minus_blip.at_100" -> prConfRaceMinusBlipAtOneHundred."""
    parts = []
    for token in re.split(r"[._]", key):
        for run in re.findall(r"[a-z]+|[0-9]+", token):
            parts.append(number_word(run) if run.isdigit() else run.capitalize())
    name = prefix + "".join(parts)
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"macro name {name!r} of {key!r} is not letters only")
    return name


def fmt_number(x, spec: dict, latex: bool = False) -> str:
    """One rounding from the raw value, by the kind's spec (decimals, signed, percent)."""
    if x is None:
        return "-"
    if spec.get("percent"):
        s = f"{100 * x:.{spec.get('decimals', 0)}f}" + ("\\%" if latex else "%")
    elif "decimals" in spec:
        s = f"{x:{'+' if spec.get('signed') else ''}.{spec['decimals']}f}"
    else:
        s = str(int(x))
    if latex and s.startswith("-"):
        s = "\\ensuremath{-}" + s[1:]
    return s


def fmt_entry(e: dict, fcfg: dict, latex: bool = False) -> str:
    """Text of a result: "0.852", "+0.030 [+0.023, +0.038]", "11 (5 to 18)"."""
    k = e["kind"]
    if k == "flag":
        return "held" if e["value"] else "failed"
    if k == "reach":
        r = fcfg["renders"]
        p = "-" if e["point"] is None else fmt_number(e["point"], r, latex)
        return f"{p} ({int(e['lo'])} to {int(e['hi'])})"
    spec = fcfg[k]
    if "mean" in e:
        return f"{fmt_number(e['mean'], spec, latex)} [{fmt_number(e['lo'], spec, latex)}, {fmt_number(e['hi'], spec, latex)}]"
    return fmt_number(e["value"], spec, latex)


def macros(values: dict, fcfg: dict, prefix: str) -> list[tuple[str, str]]:
    """(name, LaTeX text) of every scalar result; an interval gives the mean, its ends, the bracket and both together;
    a reach gives its point and its interval ends. Curves and lists give none. Names must be unique."""
    out = []
    for key, e in values.items():
        k = e["kind"]
        if k in ("curve", "list"):
            continue
        base = macro_name(prefix, key)
        if k == "reach":
            spec = fcfg["renders"]
            out += [(base, "-" if e["point"] is None else fmt_number(e["point"], spec, True)),
                    (base + "Low", str(int(e["lo"]))), (base + "High", str(int(e["hi"])))]
        elif "mean" in e:
            spec = fcfg[k]
            lo, hi = fmt_number(e["lo"], spec, True), fmt_number(e["hi"], spec, True)
            out += [(base, fmt_number(e["mean"], spec, True)), (base + "Low", lo), (base + "High", hi),
                    (base + "Interval", f"[{lo}, {hi}]"), (base + "WithInterval", fmt_entry(e, fcfg, True))]
        else:
            out.append((base, fmt_entry(e, fcfg, True)))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"macro names used twice: {dup[:5]}")
    return out


def numbers_tex(values: dict, fcfg: dict, prefix: str) -> str:
    lines = ["% Written by python -m promptrec.experiments.paper_results tables; do not edit (rounded once from results.json)."]
    lines += [f"\\newcommand{{\\{n}}}{{{t}}}" for n, t in macros(values, fcfg, prefix)]
    return "\n".join(lines) + "\n"


def table_cells(values: dict, tcfg: dict, fcfg: dict, latex: bool) -> tuple[list[str], list[list[str]]]:
    heads = [c["head"] for c in tcfg["columns"]]
    rows = []
    for r in tcfg["rows"]:
        cells = []
        for c in tcfg["columns"]:
            e = values.get(f"{r['prefix']}.{r.get('keys', {}).get(c['key'], c['key'])}")
            if e is None:
                cells.append("")
            elif "mean" in e and e["kind"] != "reach":
                cells.append(fmt_number(e["mean"], fcfg[e["kind"]], latex))
            else:
                cells.append(fmt_entry(e, fcfg, latex))
        rows.append([r["label"]] + cells)
    return heads, rows


def table_tex(values: dict, tcfg: dict, fcfg: dict) -> str:
    """Body of an IEEE table (booktabs): tabular with the method in the first column."""
    heads, rows = table_cells(values, tcfg, fcfg, latex=True)
    lines = [f"% {tcfg['title']} (written by promptrec.experiments.paper_results; do not edit)",
             "\\begin{tabular}{l" + "r" * len(heads) + "}", "\\toprule", " & ".join(["Method"] + heads) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_txt(values: dict, tcfg: dict, fcfg: dict) -> str:
    heads, rows = table_cells(values, tcfg, fcfg, latex=False)
    heads = [re.sub(r"[${}]", "", h) for h in heads]
    rows = [[re.sub(r"[${}]", "", r[0])] + r[1:] for r in rows]
    w = [max(len(x) for x in col) for col in zip(["Method"] + heads, *rows)]
    line = lambda cells: "  ".join(c.ljust(w[0]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(cells))
    return "\n".join([tcfg["title"], line(["Method"] + heads)] + [line(r) for r in rows]) + "\n"


# --------------------------------------------------------------------------
# files

def load_config(path: str | Path = CONFIG) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for name, s in cfg["sets"].items():
        for k, t in s["traces"].items():
            if t not in cfg["traces"]:
                raise ValueError(f"set {name}: trace {k} names {t!r}, which is not under `traces`")
        for p in s.get("pairs", []) + s.get("reach", {}).get("pairs", []):
            if any(x not in s["traces"] for x in p):
                raise ValueError(f"set {name}: pair {p} names a trace the set does not have")
    for k, t in cfg.get("tuning", {}).get("traces", {}).items():
        if t not in cfg["traces"]:
            raise ValueError(f"tuning: trace {k} names {t!r}, which is not under `traces`")
    return cfg


def final_dir(part: dict) -> str:
    """Folder of a search's fresh-seed checks (recreate_test writes final/<trace with "/" -> "__">)."""
    return f"{part['work']}/final/{part['search'].replace('/', '__')}"


def fetch_patterns(cfg: dict) -> list[str]:
    """Hub paths (fnmatch patterns, as snapshot_download's allow_patterns) of every file the other commands read."""
    pats = []
    for parts in cfg["traces"].values():
        for p in parts:
            pats += [f"{p['search']}/*.json", f"{final_dir(p)}/*.json", f"{final_dir(p)}/*.npz"]
    for s in cfg["sets"].values():
        if "ids_json" in s["images"]:
            pats.append(s["images"]["ids_json"])
        if "race" in s and "pool_check" in s["race"]:
            pc = s["race"]["pool_check"]
            pats += [f"{pc['emb']}/*.npz", f"{pc['plan']}/*.json"]
        if "kept" in s:
            pats += [f"{s['kept']['candidates']}/*.json", f"{s['kept']['trained']}/*.json"]
        if "pools" in s:
            pats += [f"{s['pools']['a']}/*.npz", f"{s['pools']['b']}/*.npz"]
    if "tuning" in cfg:
        t = cfg["tuning"]
        pats += [t["images_json"], t["text_order"], f"{t['rerun_check']['emb']}/*.npz", f"{t['timing']}/*.json"]
        for unit in t["grids"].values():
            pats += [f"{t['grid_root']}/emb/{unit}/*.npz", f"{t['grid_root']}/plan/{unit}/*.json"]
    pats += [r["report"] for r in cfg.get("reported", {}).values()]
    return list(dict.fromkeys(pats))


def _read_json(path: Path, what: str):
    if not path.exists():
        raise SystemExit(f"{path} is missing: {what} (run `fetch`, or pass --local <mirror of the results repo>)")
    return json.loads(path.read_text())


def _load_npz(path: Path, what: str) -> dict:
    if not path.exists():
        raise SystemExit(f"{path} is missing: {what} (run `fetch`, or pass --local <mirror of the results repo>)")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _ids_in(root: Path, folder: str) -> list[str]:
    return sorted(p.stem for p in (root / folder).glob("*.json"))


def set_ids(root: Path, cfg: dict, spec: dict) -> list[str]:
    """Image ids of a set in the order its intervals were drawn with."""
    if "sorted_ids_of" in spec:
        ids = []
        for part in cfg["traces"][spec["sorted_ids_of"]]:
            ids += _ids_in(root, part["search"])
        if not ids:
            raise SystemExit(f"no search files of {spec['sorted_ids_of']} under {root}: run `fetch` or check --local")
        return sorted(ids)
    if "ids_json" in spec:
        return [r["image_id"] for r in _read_json(root / spec["ids_json"], "the image list of a set")]
    raise ValueError(f"a set's images need `sorted_ids_of` or `ids_json`, not {spec}")


def locate(root: Path, cfg: dict, trace: str, ids: list[str]) -> dict:
    """image id -> the part of a trace that holds it; stops with a message if an image is missing or held twice."""
    where: dict = {}
    for part in cfg["traces"][trace]:
        for i in _ids_in(root, part["search"]):
            if i in where:
                raise SystemExit(f"trace {trace}: image {i} in two parts ({where[i]['search']}, {part['search']})")
            where[i] = part
    missing = [i for i in ids if i not in where or not (root / final_dir(where[i]) / f"{i}.npz").exists()]
    if missing:
        raise SystemExit(f"trace {trace}: {len(missing)} of {len(ids)} images of the set have no search or no fresh-seed "
                         f"check (first: {missing[:3]}); the image sets of the traces differ")
    return where


def search_seed(search: dict):
    """Seed of a search's first render: `render_seed` of a PromptMiner search, seed index 0 of a race."""
    if "render_seed" in search:
        return search["render_seed"]
    first = [r["seed"] for r in search.get("records", []) if r.get("seed_index") == 0]
    return first[0] if first else None


def load_image(root: Path, part: dict, image_id: str, cfg: dict, check_first: bool) -> dict:
    """What every table needs of one image and one search."""
    search = _read_json(root / part["search"] / f"{image_id}.json", "a search trace")
    fd = root / final_dir(part)
    plan = _read_json(fd / f"{image_id}.json", "a fresh-seed check")
    if plan["blank"]:
        raise SystemExit(f"{fd / image_id}: blank renders")
    arr = _load_npz(fd / f"{image_id}.npz", "a fresh-seed check")
    c, d, r = rt._sims(arr, "clip"), rt._sims(arr, "dino"), len(plan["recheck_seeds"])
    if c.shape[1] - r != cfg["eval_seeds"]:
        raise SystemExit(f"{fd / image_id}: {c.shape[1] - r} evaluation seeds, not {cfg['eval_seeds']}")
    if check_first and plan["prompts"][0] != rt.top_prompts(search, 1)[0][0]:
        raise SystemExit(f"{fd / image_id}: the first checked prompt is not the search's returned prompt")
    t = rt.trace_scores(search)
    row = {"trace": padded(t, cfg["budget"]), "n_renders": len(t), "fresh": float(c[0, r:].mean()), "dino": float(d[0, r:].mean()),
           "reported": float(plan["search_scores"][0]), "robust": float(c[rt.robust_pick(plan["search_scores"], c[:, :r]), r:].mean()),
           "eval_seeds": tuple(plan["eval_seeds"]), "search_seed": search_seed(search), "returned": plan["prompts"][0],
           "seconds": search.get("seconds"), "search": search,
           "stage_renders": len(search["stage1"]["scores"]) if search.get("stage1") else None}
    if search.get("kind") == "race":
        m = plan["mean_pick"]
        row.update(mp=float(c[m, r:].mean()), mp_dino=float(d[m, r:].mean()), same=m == 0,
                   seeds=max(x["seed_index"] for x in search["records"]) + 1, n_candidates=search["n_candidates"])
    return row


def load_set(root: Path, cfg: dict, name: str) -> tuple[list[str], dict]:
    """ids and {trace key: {field: per-image array}} of a set, with the checks every set needs."""
    s = cfg["sets"][name]
    ids = set_ids(root, cfg, s["images"])
    where = {k: locate(root, cfg, t, ids) for k, t in s["traces"].items()}
    rows = {k: [] for k in s["traces"]}
    for i in ids:
        got = {k: load_image(root, where[k][i], i, cfg, s.get("returned_is_first_checked", False)) for k in s["traces"]}
        if len({g["eval_seeds"] for g in got.values()}) != 1:
            raise SystemExit(f"set {name}, image {i}: the traces were checked on different evaluation seeds")
        if s.get("same_search_seed") and len({g["search_seed"] for g in got.values()}) != 1:
            raise SystemExit(f"set {name}, image {i}: the traces have different search seeds")
        for k, g in got.items():
            rows[k].append(g)
    out = {}
    for k, rs in rows.items():
        d = {f: [r[f] for r in rs] for f in rs[0] if f not in ("search", "eval_seeds", "search_seed")}
        d = {f: (np.array(v) if f not in ("returned",) else v) for f, v in d.items()}
        d["search"] = [r["search"] for r in rs]
        out[k] = d
    return ids, out


# --------------------------------------------------------------------------
# the sets of searches (a, c, d)

def is_race(R: dict, k: str) -> bool:
    return "mp" in R[k]


def prompt_alone(R: dict, k: str, dino: bool = False) -> np.ndarray:
    """The prompt alone on the evaluation seeds: a race's mean pick, a search's returned prompt."""
    if is_race(R, k):
        return R[k]["mp_dino" if dino else "mp"]
    return R[k]["dino" if dino else "fresh"]


def compute_set(root: Path, cfg: dict, name: str, res: Results) -> tuple[list[str], dict]:
    s = cfg["sets"][name]
    ids, R = load_set(root, cfg, name)
    B = cfg["budget"]
    res.num(f"{name}.images", "count", len(ids))
    for k in s["traces"]:
        T = R[k]["trace"]
        for n in s["budgets"]:
            res.num(f"{name}.{k}.at_{n}", "score", T[:, n - 1].mean())
        res.num(f"{name}.{k}.prompt", "score", prompt_alone(R, k).mean())
        res.num(f"{name}.{k}.prompt_dino", "score", prompt_alone(R, k, dino=True).mean())
        res.num(f"{name}.{k}.returned", "score", R[k]["fresh"].mean())
        res.num(f"{name}.{k}.returned_dino", "score", R[k]["dino"].mean())
        res.num(f"{name}.{k}.reported", "score", R[k]["reported"].mean())
        res.num(f"{name}.{k}.words", "words", np.mean([len(p.split()) for p in R[k]["returned"]]))
        res.num(f"{name}.{k}.short_traces", "count", int((R[k]["n_renders"] < B).sum()))
        res.num(f"{name}.{k}.reaches_blip_level", "renders", reach(T.mean(0), R["blip"]["trace"][:, B - 1].mean()) if "blip" in R else None)
        if all(x is not None for x in R[k]["seconds"]):
            res.num(f"{name}.{k}.seconds", "seconds", np.mean(R[k]["seconds"].astype(float)))
        res.ci(f"{name}.{k}.reported_minus_returned", R[k]["reported"] - R[k]["fresh"])
        if is_race(R, k):
            res.num(f"{name}.{k}.meanpick_is_returned", "share", R[k]["same"].mean())
            res.num(f"{name}.{k}.seeds_median", "whole", np.median(R[k]["seeds"]))
            res.num(f"{name}.{k}.seeds_max", "count", R[k]["seeds"].max())
            for nc, cnt in zip(*np.unique(R[k]["n_candidates"], return_counts=True)):
                res.num(f"{name}.{k}.images_with_{int(nc)}_candidates", "count", cnt)
            res.ci(f"{name}.{k}.prompt_minus_returned", R[k]["mp"] - R[k]["fresh"])
            res.ci(f"{name}.{k}.prompt_minus_returned_dino", R[k]["mp_dino"] - R[k]["dino"])
        if s.get("band"):
            mean, lo, hi = band(T, cfg["bootstrap"])
            res.put(f"{name}.{k}.curve", "curve", mean=mean, lo=lo, hi=hi, n=len(ids))
        else:
            res.put(f"{name}.{k}.curve", "curve", mean=[float(x) for x in T.mean(0)], n=len(ids))
    for k in s.get("inflation", []):
        res.ci(f"{name}.{k}.inflation", R[k]["trace"][:, B - 1] - R[k]["fresh"])
    for a, b in s.get("pairs", []):
        key = f"{name}.{a}_minus_{b}"
        for n in s["budgets"]:
            res.ci(f"{key}.at_{n}", R[a]["trace"][:, n - 1] - R[b]["trace"][:, n - 1])
        res.ci(f"{key}.returned", R[a]["fresh"] - R[b]["fresh"])
        res.ci(f"{key}.returned_dino", R[a]["dino"] - R[b]["dino"])
        res.ci(f"{key}.robust", R[a]["robust"] - R[b]["robust"])
        res.num(f"{key}.returned_closer", "share", (R[a]["fresh"] > R[b]["fresh"]).mean())
        res.ci(f"{key}.prompt", prompt_alone(R, a) - prompt_alone(R, b))
        res.ci(f"{key}.prompt_dino", prompt_alone(R, a, True) - prompt_alone(R, b, True))
        if is_race(R, a):
            res.ci(f"{key}.prompt_vs_returned", R[a]["mp"] - R[b]["fresh"])
    for c in s.get("cross", []):
        res.ci(f"{name}.{c['a']}_at_{c['at_a']}_minus_{c['b']}_at_{c['at_b']}",
               R[c["a"]]["trace"][:, c["at_a"] - 1] - R[c["b"]]["trace"][:, c["at_b"] - 1])
    if "reach" in s:
        curves = {k: R[k]["trace"] for k in R}
        levels = {k: R[k]["trace"][:, B - 1] for k in R}
        pairs = [tuple(p) for p in s["reach"]["pairs"]]
        iv = reach_intervals(curves, levels, pairs, cfg["reach_bootstrap"], s["reach"]["draws"])
        for a, b in pairs:
            res.put(f"{name}.{a}_reaches_{b}", "reach", point=reach(curves[a].mean(0), levels[b].mean()),
                    lo=iv[(a, b)][0], hi=iv[(a, b)][1], n=len(ids))
    if "own_score_within" in s:
        ref = R[s["own_score_within"]["reference"]]["trace"][:, B - 1]
        for k in s["traces"]:
            first = np.array([reach(row, g) or B + 1 for row, g in zip(R[k]["trace"], ref)])
            for n in s["own_score_within"]["budgets"]:
                res.num(f"{name}.{k}.own_reference_within_{n}", "count", int((first <= n).sum()))
    if "race" in s:
        race_numbers(root, cfg, name, ids, R, res)
    if "kept" in s:
        kept_numbers(root, s["kept"], name, ids, R, res)
    if "pools" in s:
        pool_numbers(root, s["pools"], name, ids, res)
    return ids, R


def race_numbers(root: Path, cfg: dict, name: str, ids: list[str], R: dict, res: Results) -> None:
    """The race's own numbers (a): the gate of project notes and the check of its seed-0 renders."""
    s = cfg["sets"][name]
    rc, g = s["race"], s["gate"]
    k = rc["race"]
    B = cfg["budget"]
    srch, base = R[g["search"]], R[g["baseline"]]
    a = boot(R[k]["trace"][:, B - 1] - srch["trace"][:, B - 1], cfg["bootstrap"])
    b = boot(R[k]["mp"] - srch["fresh"], cfg["bootstrap"])
    c = boot(R[k]["trace"][:, B - 1] - base["trace"][:, B - 1], cfg["bootstrap"])
    res.put(f"{name}.gate.a_held", "flag", value=bool(a["mean"] >= g["mean_at_least"]))
    res.put(f"{name}.gate.b_held", "flag", value=bool(b["mean"] >= g["mean_at_least"]))
    res.put(f"{name}.gate.c_held", "flag", value=bool(c["lo"] > 0))
    stage = srch["stage_renders"]
    res.num(f"{name}.gate.first_renders", "whole", np.median(stage))
    res.num(f"{name}.gate.first_renders_seconds", "seconds", np.median(stage) * g["sample_seconds_per_render"])
    res.put(f"{name}.gate.d_held", "flag", value=bool(np.mean(R[k]["seconds"]) < np.mean(srch["seconds"])))
    pc = rc.get("pool_check")
    if pc:
        diffs, n_img = [], 0
        for j, i in enumerate(ids):
            f = root / pc["emb"] / f"{i}.npz"
            if not f.exists():
                continue
            arr = _load_npz(f, "a stored pool")
            plan = _read_json(root / pc["plan"] / f"{i}.json", "a stored pool")
            pool = dict(zip(plan["candidates"], rt._sims(arr, "clip")[:, 0]))
            d = [abs(r["score"] - pool[r["prompt"]]) for r in R[k]["search"][j]["records"] if r["seed_index"] == 0 and r["prompt"] in pool]
            if d:
                diffs += d
                n_img += 1
        if diffs:
            res.num(f"{name}.pool_check.renders", "count", len(diffs))
            res.num(f"{name}.pool_check.images", "count", n_img)
            res.num(f"{name}.pool_check.mean_abs", "check", np.mean(diffs))
            res.num(f"{name}.pool_check.p95_abs", "check", np.quantile(diffs, .95))
            res.num(f"{name}.pool_check.max_abs", "check", np.max(diffs))


def kept_numbers(root: Path, kcfg: dict, name: str, ids: list[str], R: dict, res: Results) -> None:
    """What PromptMiner's search keeps of the trained part of its joined start (g12's `kept`)."""
    sub, items_kept, same, w0, w1 = [], [], [], [], []
    k = kcfg["trace"]
    for j, i in enumerate(ids):
        se = R[k]["search"][j]
        start = se["stage1"]["prompts"][se["stage1"]["best"]]
        final = R[k]["returned"][j]
        cand = [c["text"] for c in _read_json(root / kcfg["candidates"] / f"{i}.json", "joined candidates")["candidates"]]
        tr = [c["text"] for c in _read_json(root / kcfg["trained"] / f"{i}.json", "trained prompts")["candidates"]]
        part = rt.dedup_items(tr[cand.index(start)])
        if not start.startswith(part):
            raise SystemExit(f"{name} {i}: the start does not begin with its trained part")
        its = [x.strip().lower() for x in part.split(",") if x.strip()]
        sub.append(part.lower() in final.lower())
        items_kept.append(np.mean([x in final.lower() for x in its]) if its else np.nan)
        same.append(final == start)
        w0.append(len(start.split()))
        w1.append(len(final.split()))
    res.num(f"{name}.kept.returned_is_start", "count", int(np.sum(same)))
    res.num(f"{name}.kept.whole_trained_part", "count", int(np.sum(sub)))
    res.num(f"{name}.kept.item_share", "fraction", np.nanmean(items_kept))
    res.num(f"{name}.kept.words_start", "words", np.mean(w0))
    res.num(f"{name}.kept.words_returned", "words", np.mean(w1))


def pool_numbers(root: Path, pcfg: dict, name: str, ids: list[str], res: Results) -> None:
    """The sampled pools (candidates x seeds) of two proposers: first render, best on seed 0, best of all, its DINOv2."""
    cols = {}
    for side in ("a", "b"):
        rows = []
        for i in ids:
            z = _load_npz(root / pcfg[side] / f"{i}.npz", "a sampled pool")
            c, dn = rt._sims(z, "clip"), rt._sims(z, "dino")
            kk = np.unravel_index(c.argmax(), c.shape)
            rows.append((c[0, 0], c[:, 0].max(), c.max(), dn[kk]))
        cols[side] = np.array(rows)
    for j, what in enumerate(("first", "best_seed0", "best", "best_dino")):
        res.num(f"{name}.pools.a.{what}", "score", cols["a"][:, j].mean())
        res.num(f"{name}.pools.b.{what}", "score", cols["b"][:, j].mean())
        res.ci(f"{name}.pools.a_minus_b.{what}", cols["a"][:, j] - cols["b"][:, j])


# --------------------------------------------------------------------------
# the 50 tuning images: grids (b)

def text_order_path(root: Path, cfg: dict) -> Path:
    return root / cfg["tuning"]["text_order"]


def load_grids(root: Path, cfg: dict) -> tuple[list[str], dict]:
    """{grid: {"S": images x candidates x seeds CLIP scores, "D" (DINOv2), "O": CLIP-text order, "texts"}}."""
    t = cfg["tuning"]
    ids = [r["image_id"] for r in _read_json(root / t["images_json"], "the 50 tuning images")]
    orders = _read_json(text_order_path(root, cfg), "the CLIP-text order of the grids (run `orders`)")["orders"]
    out = {}
    for g, unit in t["grids"].items():
        S, O = [], []
        for i in ids:
            z = _load_npz(root / t["grid_root"] / "emb" / unit / f"{i}.npz", f"grid {g}")
            plan = _read_json(root / t["grid_root"] / "plan" / unit / f"{i}.json", f"grid {g}")
            c = rt._sims(z, "clip")
            if c.shape[0] != len(plan["candidates"]):
                raise SystemExit(f"grid {g} {i}: {c.shape[0]} rows for {len(plan['candidates'])} candidates")
            o = orders.get(unit, {}).get(i)
            if o is None or sorted(o) != list(range(c.shape[0])):
                raise SystemExit(f"{text_order_path(root, cfg)}: no full CLIP-text order of {unit} {i} (run `orders`)")
            S.append(c)
            O.append(o)
        out[g] = {"S": np.stack(S), "O": np.array(O)}
    return ids, out


def compute_tuning(root: Path, cfg: dict, res: Results) -> None:
    t = cfg["tuning"]
    ids, G = load_grids(root, cfg)
    n = "tune"
    res.num(f"{n}.images", "count", len(ids))
    # stored searches of the same images (same seed 0)
    R = {}
    for k, tr in t["traces"].items():
        where = locate(root, cfg, tr, ids)
        rows = [load_image(root, where[i], i, cfg, check_first=True) for i in ids]
        R[k] = {"trace": np.stack([r["trace"] for r in rows]), "fresh": np.array([r["fresh"] for r in rows])}
    B = cfg["budget"]
    for k in R:
        for m in [x for x in t["marks"] if x <= B] + [B]:
            if f"{n}.search.{k}.at_{m}" not in res.values:
                res.num(f"{n}.search.{k}.at_{m}", "score", R[k]["trace"][:, m - 1].mean())
        res.num(f"{n}.search.{k}.prompt", "score", R[k]["fresh"].mean())
    for g, d in G.items():
        res.num(f"{n}.{g}.prompts", "count", d["S"].shape[1])
        res.num(f"{n}.{g}.seeds", "count", d["S"].shape[2])
        sp = spread(np.take_along_axis(d["S"], d["O"][:, :, None].repeat(d["S"].shape[2], 2), axis=1))
        for q, v in sp.items():
            res.num(f"{n}.{g}.{q}", "share" if q == "prompt_share" else "sd", v)
    # 1 the grid's renders against notebook 08's of the same (caption, seed) pairs
    rc = t["rerun_check"]
    old = np.stack([rt._sims(_load_npz(root / rc["emb"] / f"{i}.npz", "notebook 08's pool"), "clip") for i in ids])
    new = G[rc["grid"]]["S"][:, :old.shape[1], :old.shape[2]]
    res.num(f"{n}.rerun.mean_abs", "check", np.abs(new - old).mean())
    res.num(f"{n}.rerun.max_abs", "check", np.abs(new - old).max())
    # 2 fixed orders, against the searches at equal renders
    curves = {}
    for g, shapes in t["shapes"].items():
        S, O = G[g]["S"], G[g]["O"]
        for n_c, n_s in shapes:
            if n_c > S.shape[1] or n_s > S.shape[2]:
                raise SystemExit(f"grid {g} has no {n_c} x {n_s} shape")
            cv = fixed_order(S, O, n_c, n_s)
            curves[(g, n_c, n_s)] = cv
            key = f"{n}.fixed.{g}_{n_c}x{n_s}"
            for m in t["marks"]:
                if m <= cv.shape[1]:
                    res.num(f"{key}.at_{m}", "score", cv[:, m - 1].mean())
            if cv.shape[1] >= t["shape_vs_search_from"]:
                for k in R:
                    m = min(cv.shape[1], B)
                    res.ci(f"{key}_minus_{k}.at_{m}", cv[:, -1] - R[k]["trace"][:, m - 1])
                    if m != B:
                        res.ci(f"{key}_minus_{k}.at_{B}", cv[:, -1] - R[k]["trace"][:, B - 1])
    for (a, b) in t["prompts_vs_seeds"]:
        res.ci(f"{n}.fixed.captions_{a[0]}x{a[1]}_minus_{b[0]}x{b[1]}",
               curves[("captions", *a)][:, -1] - curves[("captions", *b)][:, -1])
    # 3 the prompt alone of a fixed grid: picked on some seeds, scored on the others (every rotation)
    for g in t["shapes"]:
        S, O = G[g]["S"], G[g]["O"]
        n_cand, n_seed = S.shape[1:]
        for n_c in sorted({min(t["prompt_alone_max_prompts"], n_cand), n_cand}):
            sub = np.take_along_axis(S, O[:, :n_c, None].repeat(n_seed, 2), axis=1)
            for n_train in sorted({1, n_seed - 1}):
                held, rep = [], []
                for first in range(n_seed):
                    trs = [(first + j) % n_seed for j in range(n_train)]
                    te = [x for x in range(n_seed) if x not in trs]
                    pick = sub[:, :, trs].mean(2).argmax(1)
                    held.append(sub[np.arange(len(sub)), pick][:, te].mean(1))
                    rep.append(sub[:, :, trs].mean(2).max(1))
                held, rep = np.mean(held, 0), np.mean(rep, 0)
                key = f"{n}.alone.{g}_{n_c}_by_{n_train}"
                res.num(f"{key}.held_out", "score", held.mean())
                res.num(f"{key}.picking_seeds", "score", rep.mean())
                for k in R:
                    res.ci(f"{key}_minus_{k}", held - R[k]["fresh"])
    # 4 timing of the grids
    for f in sorted((root / t["timing"]).glob("*.json")):
        recs = json.loads(f.read_text())
        res.put(f"{n}.timing.{re.sub(r'[^a-z0-9]+', '_', f.stem.lower())}", "list", value=recs if isinstance(recs, list) else [recs])
    compute_deep(cfg, G, R, res)


def compute_deep(cfg: dict, G: dict, R: dict, res: Results) -> None:
    """Rules that spend renders over prompts and seeds, simulated on the 16 x 16 grid (g16_deep.py, g18_cap.py)."""
    t = cfg["tuning"]
    dc = t["deep"]
    n = "tune"
    B = cfg["budget"]
    raw = G[dc["grid"]]
    D = np.take_along_axis(raw["S"], raw["O"][:, :, None].repeat(raw["S"].shape[2], 2), axis=1)   # CLIP-text order
    J = G[dc["same_renders_as"]]
    J6 = np.take_along_axis(J["S"], J["O"][:, :, None].repeat(J["S"].shape[2], 2), axis=1)
    NS = D.shape[2]
    res.num(f"{n}.deep.mean_render", "score", D.mean())
    dd = np.abs(D[:, :, :J6.shape[2]] - J6)
    res.num(f"{n}.deep.same_renders.mean_abs", "check", dd.mean())
    res.num(f"{n}.deep.same_renders.p95_abs", "check", np.quantile(dd, .95))
    res.num(f"{n}.deep.same_renders.max_abs", "check", dd.max())
    res.num(f"{n}.deep.same_renders.share_above", "fraction", (dd > dc["above"]).mean())
    budgets = dc["budgets"]
    jB = {b: j for j, b in enumerate(budgets)}
    first, avg = {}, {}
    for r, rule in dc["rules"].items():
        first[r], capped = rule_curves(D, rule, budgets)
        avg[r] = np.mean([rule_curves(D, rule, budgets, shift=s)[0] for s in range(NS)], axis=0)
        for b in budgets:
            if not np.isnan(first[r][:, jB[b]]).any():
                res.num(f"{n}.rule.{r}.at_{b}", "score", first[r][:, jB[b]].mean())
                res.num(f"{n}.rule.{r}.all_seeds_used_at_{b}", "count", capped[jB[b]])
            if not np.isnan(avg[r][:, jB[b]]).any():
                res.num(f"{n}.rule_shifts.{r}.at_{b}", "score", avg[r][:, jB[b]].mean())
    base = dc["base"]
    for r in dc["rules"]:
        if r == base:
            continue
        for b in dc["diff_budgets"]:
            if not np.isnan(first[r][:, jB[b]]).any():
                res.ci(f"{n}.rule.{r}_minus_{base}.at_{b}", first[r][:, jB[b]] - first[base][:, jB[b]])
            if not np.isnan(avg[r][:, jB[b]]).any():
                res.ci(f"{n}.rule_shifts.{r}_minus_{base}.at_{b}", avg[r][:, jB[b]] - avg[base][:, jB[b]])
    fp = dc["few_prompts"]
    for r, rule in dc["rules"].items():
        a8 = np.mean([rule_curves(D, rule, budgets, k=fp["k"], shift=s)[0] for s in range(NS)], axis=0)
        for b in fp["budgets"]:
            if not np.isnan(a8[:, jB[b]]).any() and not np.isnan(avg[r][:, jB[b]]).any():
                res.num(f"{n}.rule_shifts.{r}.first_{fp['k']}.at_{b}", "score", a8[:, jB[b]].mean())
                res.ci(f"{n}.rule_shifts.{r}.first_{fp['k']}_minus_all.at_{b}", a8[:, jB[b]] - avg[r][:, jB[b]])
    for it in dc["items"]:
        a = first[it["rule"]][:, jB[it["at"]]]
        bb = first[it["minus"]][:, jB[it["minus_at"]]] if "minus" in it else R[it["minus_trace"]]["trace"][:, it["minus_at"] - 1]
        res.ci(f"{n}.items.{it['name']}", a - bb)
    vs = dc["vs_search"]
    for r in dc["rules"]:
        for b in vs["budgets"]:
            if not np.isnan(first[r][:, jB[b]]).any():
                res.ci(f"{n}.rule.{r}_minus_{vs['trace']}.at_{b}", first[r][:, jB[b]] - R[vs["trace"]]["trace"][:, b - 1])
        if not np.isnan(first[r][:, jB[B]]).any():
            res.ci(f"{n}.rule.{r}_minus_{vs['final_vs']}.at_{B}", first[r][:, jB[B]] - R[vs["final_vs"]]["trace"][:, B - 1])
    pa = dc["prompt_alone"]
    for r, rule in dc["rules"].items():
        for b in pa["budgets"]:
            got = rule_prompt_alone(D, rule, b, pa["held_out"], pa["min_renders"])
            if got is not None:
                res.num(f"{n}.rule.{r}.prompt_at_{b}", "score", got[0].mean())
                res.num(f"{n}.rule.{r}.prompt_picking_seeds_at_{b}", "score", got[1].mean())
    for k in R:                                     # the stored searches in the rules' table
        for b in budgets:
            if f"{n}.search.{k}.at_{b}" not in res.values:
                res.num(f"{n}.search.{k}.at_{b}", "score", R[k]["trace"][:, b - 1].mean())
    sc = dc["seed_caps"]
    rule = dc["rules"][sc["rule"]]
    cb = sc["budgets"]

    def capped_run(cap, shift):
        out = np.full((len(D), len(cb)), np.nan)
        top = np.zeros((len(D), len(cb)))
        used = np.zeros((len(D), len(cb)))
        for i, S in enumerate(D):
            S = np.roll(S, -shift, axis=1)
            recs = race.run_race(lambda c, j, S=S: float(S[c, j]), S.shape[0], max(cb), rule, max_seeds=cap)
            s_ = np.maximum.accumulate([x["score"] for x in recs])
            for j, b in enumerate(cb):
                if b <= len(recs):
                    out[i, j] = s_[b - 1]
                    cnt = np.bincount([x["candidate"] for x in recs[:b]], minlength=S.shape[0])
                    top[i, j], used[i, j] = cnt.max(), (cnt >= 2).sum()
        return out, top, used

    full = np.mean([capped_run(NS, s)[0] for s in range(NS)], axis=0)
    for cap in sc["caps"]:
        a = np.mean([capped_run(cap, s)[0] for s in range(NS)], axis=0)
        o, top, used = capped_run(cap, 0)
        for j, b in enumerate(cb):
            if np.isnan(a[:, j]).any():
                continue
            key = f"{n}.seed_cap.at_most_{cap}.at_{b}"
            res.num(f"{key}.shifts", "score", np.nanmean(a[:, j]))
            res.num(f"{key}.seed0_first", "score", np.nanmean(o[:, j]))
            res.num(f"{key}.most_renders_of_one_prompt", "fraction", top[:, j].mean())
            res.num(f"{key}.prompts_with_two_renders", "fraction", used[:, j].mean())
            if cap != NS:
                res.ci(f"{key}.minus_no_cap", a[:, j] - full[:, j])


# --------------------------------------------------------------------------
# stored report values (d)

def compute_reported(root: Path, cfg: dict, res: Results) -> None:
    for name, r in cfg["reported"].items():
        rep = _read_json(root / r["report"], "a stored report")
        hit = [p for p in rep.get("predictions", []) if p["name"] == r["prediction"]]
        if len(hit) != 1 or "observed" not in hit[0]:
            raise SystemExit(f"{root / r['report']}: no observed value of prediction {r['prediction']}")
        o = hit[0]["observed"]
        res.put(f"trained.{name}", "diff", mean=float(o["mean"]), lo=float(o["low"]), hi=float(o["high"]), n=int(o["n"]))


# --------------------------------------------------------------------------
# commands

def _local(args, cfg) -> Path:
    return Path(args.local or cfg["local_dir"])


def _out(args, cfg) -> Path:
    return Path(args.out or cfg["out_dir"])


def cmd_fetch(cfg: dict, args) -> None:
    from huggingface_hub import snapshot_download

    from promptrec.hub import load_hub_config, repo_id
    root = _local(args, cfg)
    snapshot_download(repo_id(load_hub_config(), cfg["hub_repo"]), repo_type="dataset", local_dir=str(root),
                      allow_patterns=fetch_patterns(cfg))
    log.info("fetched the files of the paper's numbers into %s", root)


def cmd_orders(cfg: dict, args) -> None:
    """CLIP-text order of every grid's candidates, per image (as recreate_test.text_order; the texts are each plan's)."""
    if "tuning" not in cfg:
        raise SystemExit("this config has no `tuning` block: no grid to order")
    root = _local(args, cfg)
    t = cfg["tuning"]
    with open(t["clip_config"]) as f:
        m = yaml.safe_load(f)["metrics"]["clip"]
    path = text_order_path(root, cfg)
    have = json.loads(path.read_text()) if path.exists() else {"model": m["model"], "revision": m["revision"], "orders": {}}
    if (have["model"], have["revision"]) != (m["model"], m["revision"]):
        raise SystemExit(f"{path} was made with another CLIP ({have['model']}@{have['revision']}): remove it first")
    ids = [r["image_id"] for r in _read_json(root / t["images_json"], "the 50 tuning images")]
    scorer = None
    for unit in t["grids"].values():
        done = have["orders"].setdefault(unit, {})
        for i in ids:
            if i in done:
                continue
            if scorer is None:
                from promptrec.eval.metrics import ClipImageScorer
                scorer = ClipImageScorer(m["model"], m["revision"], m["batch_size"], device=args.device)
            plan = _read_json(root / t["grid_root"] / "plan" / unit / f"{i}.json", "a grid plan")
            z = _load_npz(root / t["grid_root"] / "emb" / unit / f"{i}.npz", "a grid")
            texts = plan["candidates"]
            done[i] = rt.text_order(scorer.embed_text(texts), z["target_clip"], len(texts))
        _atomic_write_json(path, have)
    log.info("CLIP-text orders of %d grids in %s", len(t["grids"]), path)


def compute_all(root: Path, cfg: dict) -> Results:
    res = Results(cfg["bootstrap"])
    for name in cfg["sets"]:
        compute_set(root, cfg, name, res)
    if "tuning" in cfg:
        compute_tuning(root, cfg, res)
    if "reported" in cfg:
        compute_reported(root, cfg, res)
    return res


def cmd_tables(cfg: dict, args) -> None:
    root, out = _local(args, cfg), _out(args, cfg)
    res = compute_all(root, cfg)
    fcfg = cfg["format"]
    meta = {"config": cfg, "local": str(root)}
    if "tuning" in cfg:
        meta["text_order"] = json.loads(text_order_path(root, cfg).read_text())
    out.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(out / "results.json", {"meta": meta, "values": res.values})
    _write(out / "numbers.tex", numbers_tex(res.values, fcfg, cfg["macro_prefix"]))
    txt = []
    for name, s in cfg["sets"].items():
        txt.append(f"Set {name}: {s['title']}; " + "; ".join(f"{k} = {v}" for k, v in s["labels"].items()))
    if "tuning" in cfg:
        t = cfg["tuning"]
        txt.append("Set tune: the 50 tuning images; " + "; ".join(f"{k} = {v}" for k, v in {**t["labels"], **t["deep"]["labels"]}.items()))
    txt.append("")
    for name, tc in cfg["tables"].items():
        _write(out / f"table_{name}.tex", table_tex(res.values, tc, fcfg))
        txt.append(table_txt(res.values, tc, fcfg))
    txt.append("All values (rounded once from results.json):")
    txt += [f"  {k}: {fmt_entry(e, fcfg)}" for k, e in res.values.items() if e["kind"] not in ("curve", "list")]
    _write(out / "tables.txt", "\n".join(txt) + "\n")
    log.info("%d values, %d tables in %s", len(res.values), len(cfg["tables"]), out)


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def cmd_figure(cfg: dict, args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = _out(args, cfg)
    values = _read_json(out / "results.json", "run `tables` first")["values"]
    f = cfg["figure"]
    plt.rcParams.update({"font.size": f["font_size"], "axes.labelsize": f["font_size"], "legend.fontsize": f["font_size"] - 1,
                         "xtick.labelsize": f["font_size"], "ytick.labelsize": f["font_size"], "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(f["width_in"], f["height_in"]))
    for line in f["lines"]:
        e = values.get(f"{f['set']}.{line['trace']}.curve")
        if e is None or "lo" not in e:
            raise SystemExit(f"results.json has no curve with a band for {f['set']}.{line['trace']} (set `band: true`)")
        x = np.arange(1, len(e["mean"]) + 1)
        style = line["style"] if isinstance(line["style"], str) else (line["style"][0], tuple(line["style"][1]))
        if line.get("band"):
            ax.fill_between(x, e["lo"], e["hi"], color=line["color"], alpha=f["band_alpha"], linewidth=0)
        ax.plot(x, e["mean"], color=line["color"], linestyle=style, linewidth=f["line_width"], label=line["label"])
    ax.set_xscale(f["xscale"])
    ax.set_xlim(1, cfg["budget"])
    if f.get("xticks"):
        ax.set_xticks(f["xticks"], labels=[str(t) for t in f["xticks"]])
        ax.minorticks_off()
    ax.set_xlabel(f["xlabel"])
    ax.set_ylabel(f["ylabel"])
    ax.grid(True, linewidth=0.3, alpha=0.5)
    ax.legend(loc="lower right", frameon=False, handlelength=2.6)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        tmp = out / f"{f['file']}.tmp.{ext}"
        fig.savefig(tmp, dpi=f["dpi"])
        os.replace(tmp, out / f"{f['file']}.{ext}")
    plt.close(fig)
    log.info("figure %s.pdf and .png in %s", f["file"], out)


def check_results(values: dict, expected: dict, fcfg: dict) -> list[str]:
    """Mismatches between results and the expected texts (key -> text after one rounding)."""
    bad = []
    for key, want in expected.items():
        e = values.get(key)
        got = None if e is None else fmt_entry(e, fcfg)
        if got != str(want):
            bad.append(f"{key}: expected {want}, got {got}")
    return bad


def cmd_check(cfg: dict, args) -> None:
    out = _out(args, cfg)
    values = _read_json(out / "results.json", "run `tables` first")["values"]
    bad = check_results(values, cfg["check"], cfg["format"])
    for b in bad:
        print("MISMATCH", b)
    print(f"{len(cfg['check']) - len(bad)} of {len(cfg['check'])} expected values match")
    if bad:
        sys.exit(1)


def cmd_push(cfg: dict, args) -> None:
    """The output folder to <hub_prefix>/ of the results repo (tried again after a failed upload)."""
    from promptrec.hub import load_hub_config, repo_id, upload_folder_retrying
    hub, out = load_hub_config(), _out(args, cfg)
    if not (out / "results.json").exists():
        raise SystemExit(f"{out / 'results.json'} is missing: run `all` first")
    upload_folder_retrying(hub, folder_path=str(out), path_in_repo=cfg["hub_prefix"], repo_id=repo_id(hub, cfg["hub_repo"]),
                           repo_type="dataset", ignore_patterns=["*.tmp", "*.tmp.*"], commit_message=f"{cfg['hub_prefix']}: {args.message}")
    log.info("pushed %s to %s/%s", out, repo_id(hub, cfg["hub_repo"]), cfg["hub_prefix"])


def main(argv=None) -> None:
    commands = {"fetch": cmd_fetch, "orders": cmd_orders, "tables": cmd_tables, "figure": cmd_figure, "check": cmd_check,
                "push": cmd_push}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(commands) + ["all"])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--local", default=None, help="mirror of the results repo (Hub layout); default: the config's local_dir")
    ap.add_argument("--out", default=None, help="output folder; default: the config's out_dir")
    ap.add_argument("--device", default="cpu", help="orders only: where CLIP runs")
    ap.add_argument("--message", default="update", help="push only: the commit message")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.command == "all":
        cmd_tables(cfg, args)
        cmd_figure(cfg, args)
    else:
        commands[args.command](cfg, args)


if __name__ == "__main__":
    main()
