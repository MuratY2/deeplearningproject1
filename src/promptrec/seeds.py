"""Deterministic render seeds.

Every render's seed comes from (base, purpose, image id, index). Hashing
keeps the three purposes apart:

  input   own images rendered from the original prompts
  search  candidate renders made during search
  eval    re-renders of a method's final prompt, used for the metrics

Evaluation seeds depend only on the image and the index, never on the method,
which is what "the same evaluation seeds for all methods" requires.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

import yaml

SEED_BITS = 63  # non-negative and accepted by torch.Generator.manual_seed and numpy


def load_seed_config(path: str | Path = "configs/seeds.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def derive_seed(cfg: dict, purpose: str, image_id: str, index: int = 0) -> int:
    if purpose not in cfg["purposes"]:
        raise ValueError(f"unknown seed purpose {purpose!r}; expected one of {cfg['purposes']}")
    if index < 0:
        raise ValueError("index must be >= 0")
    key = f"{cfg['base']}|{purpose}|{image_id}|{index}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> (64 - SEED_BITS)


def seeds_for(cfg: dict, purpose: str, image_id: str, n: int) -> list[int]:
    return [derive_seed(cfg, purpose, image_id, i) for i in range(n)]


def assert_disjoint(**seed_sets: Iterable[int]) -> None:
    """Raise if any seed appears in two of the named sets, e.g. input=..., eval=...."""
    seen: dict[int, str] = {}
    for name, seeds in seed_sets.items():
        for s in seeds:
            other = seen.setdefault(s, name)
            if other != name:
                raise AssertionError(f"seed {s} is used for both {other} and {name}")
