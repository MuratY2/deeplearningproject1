"""A "race": a search stage that spends a render budget over (candidate prompt, seed) pairs, deciding each next render
only from the scores of the renders it has made. Pure functions (no torch, no files); the recreation test renders and
scores (`recreate_test.py`, searches of kind `race`), and the same rules can be simulated on a stored grid.

Candidates are in preference order (index 0 = preferred, e.g. CLIP-text order); every tie goes to the lower index.
A candidate's k-th render is always on its seed index k - 1 (0, 1, 2, ...), whatever the rule.

Rules (`rule["name"]`):
  grid     seed index 0 for every candidate in order, then seed index 1 for every candidate, and so on
  halving  round 1: every candidate on seed index 0, in order; each later round the better half (ceil(len / 2)) of the
           previous round's candidates by mean score so far, best first, gets one more seed each; when one candidate
           is left, it gets every remaining render
  ucb      one render of each candidate (seed index 0, in order), then every next render goes to the candidate with the
           highest mean score so far + rule["bonus"] / sqrt(its number of renders) (bonus 0: plain greedy)
With a budget of at most the number of candidates, every rule renders candidates 0..budget-1 once, on seed index 0.
"""

from __future__ import annotations

import math
from typing import Callable

RULES = ("grid", "halving", "ucb")


def check_rule(rule) -> None:
    """Stops with a clear message on a rule the race cannot run."""
    if not isinstance(rule, dict) or "name" not in rule:
        raise ValueError(f"a race rule is a mapping with `name` (one of {list(RULES)}), not {rule!r}")
    if rule["name"] not in RULES:
        raise ValueError(f"unknown race rule {rule['name']!r} (known: {list(RULES)})")
    allowed = {"name", "bonus"} if rule["name"] == "ucb" else {"name"}
    if set(rule) - allowed:
        raise ValueError(f"race rule {rule['name']}: unknown keys {sorted(set(rule) - allowed)} (allowed: {sorted(allowed)})")
    if rule["name"] == "ucb":
        b = rule.get("bonus")
        if b is None or isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b) or b < 0:
            raise ValueError(f"race rule ucb needs `bonus`, a number >= 0, not {b!r}")


def _whole(x, name: str, allow_none: bool = False) -> None:
    if x is None and allow_none:
        return
    if isinstance(x, bool) or not isinstance(x, int) or x < 1:
        raise ValueError(f"{name} must be a whole number >= 1{' or None' if allow_none else ''}, not {x!r}")


def _finite(x, where: str) -> float:
    """The score as a float; a score that is not a finite number stops the race (a NaN would win or lose every
    comparison by its position alone, and the race would return it as the closest render)."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"the score of {where} is {x!r}, not a finite number")
    return x


def run_race(score: Callable[[int, int], float], n_candidates: int, budget: int, rule: dict,
             max_seeds: int | None = None) -> list[dict]:
    """Records {"candidate", "seed_index", "score"} of at most `budget` renders, in the order they were made.
    `score(c, j)` is the score of candidate c on its seed index j; it is called exactly once per record, in order.
    `max_seeds` (simulation on a stored grid with that many seeds per candidate): a candidate with that many renders is
    no longer eligible, and the race may stop before the budget (see the module text for each rule)."""
    _whole(n_candidates, "n_candidates")
    _whole(budget, "budget")
    _whole(max_seeds, "max_seeds", allow_none=True)
    check_rule(rule)
    records: list[dict] = []
    seen: list[list[float]] = [[] for _ in range(n_candidates)]     # scores of each candidate, in seed-index order

    def render(c: int) -> None:
        j = len(seen[c])
        x = _finite(score(c, j), f"candidate {c}, seed index {j}")
        seen[c].append(x)
        records.append({"candidate": c, "seed_index": j, "score": x})

    def eligible(c: int) -> bool:
        return max_seeds is None or len(seen[c]) < max_seeds

    def mean(c: int) -> float:
        return sum(seen[c]) / len(seen[c])

    for c in range(min(n_candidates, budget)):                     # every rule starts with seed index 0 in order
        render(c)
    name = rule["name"]
    if name == "grid":
        while len(records) < budget:
            j = len(seen[0])                                       # every candidate has j renders here
            if max_seeds is not None and j >= max_seeds:
                break
            for c in range(n_candidates):
                if len(records) >= budget:
                    break
                render(c)
    elif name == "halving":
        members = list(range(n_candidates))
        while len(records) < budget:
            if len(members) > 1:
                ranked = sorted(members, key=lambda c: (-mean(c), c))
                members = ranked[:math.ceil(len(members) / 2)]
            todo = [c for c in members if eligible(c)]
            if not todo:
                break
            for c in todo:
                if len(records) >= budget:
                    break
                render(c)
    else:                                                          # ucb
        bonus = float(rule["bonus"])
        while len(records) < budget:
            best, best_value = None, None
            for c in range(n_candidates):
                if not eligible(c):
                    continue
                value = mean(c) + bonus / math.sqrt(len(seen[c]))
                if best_value is None or value > best_value:       # strict: a tie stays with the lower index
                    best, best_value = c, value
            if best is None:
                break
            render(best)
    return records


def mean_pick(records: list[dict], min_renders: int) -> dict:
    """{"candidate", "mean", "renders"} of the candidate with the highest mean score among those with at least
    `min_renders` records; if none has that many, among every candidate with a record. Ties: the lower index."""
    _whole(min_renders, "min_renders")
    if not records:
        raise ValueError("no record to pick from")
    by: dict[int, list[float]] = {}
    for r in records:
        by.setdefault(int(r["candidate"]), []).append(_finite(r["score"], f"candidate {r['candidate']}"))
    pool = [c for c, xs in by.items() if len(xs) >= min_renders] or list(by)
    c = min(pool, key=lambda c: (-sum(by[c]) / len(by[c]), c))
    return {"candidate": c, "mean": sum(by[c]) / len(by[c]), "renders": len(by[c])}


def best_record(records: list[dict]) -> dict:
    """The record with the highest score (the first of equal ones)."""
    if not records:
        raise ValueError("no record to pick from")
    for r in records:
        _finite(r["score"], f"candidate {r.get('candidate')}")
    return max(records, key=lambda r: r["score"])                 # max keeps the first of equal scores


def trace(candidates: list[str], records: list[dict], seed_of: Callable[[int], int], rule: dict, min_renders: int) -> dict:
    """What a race writes down (the batch runs and the live demo alike): the records of `run_race` with each render's
    prompt and seed (`seed_of(j)`: the seed of seed index j), the closest render (`returned`) and the mean pick.
    Keys: start, kind, rule, n_candidates, candidates, records (prompt, score, candidate, seed_index, seed), returned,
    mean_pick."""
    recs = [{"prompt": candidates[r["candidate"]], "score": float(r["score"]), "candidate": int(r["candidate"]),
             "seed_index": int(r["seed_index"]), "seed": seed_of(int(r["seed_index"]))} for r in records]
    best, mp = best_record(recs), mean_pick(recs, min_renders)
    return {"start": "race", "kind": "race", "rule": dict(rule), "n_candidates": len(candidates), "candidates": list(candidates),
            "records": recs, "returned": {k: best[k] for k in ("prompt", "candidate", "seed_index", "seed", "score")},
            "mean_pick": {"prompt": candidates[mp["candidate"]], **mp}}
