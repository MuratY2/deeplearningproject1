"""The numbers of the paper, taken from stored results.

    python -m promptrec.experiments.paper_numbers --out generated

`configs/paper_numbers.yaml` names the result files (below --root, else downloaded from the Hub) and says which value of which file each
number of the text is. Nothing is typed into the text: a result that does not exist yet is printed as bold question marks.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import yaml

CONFIG = "configs/paper_numbers.yaml"
MISSING = r"\textbf{??}"


def blind_summary(found: dict[str, dict]) -> dict:
    """Blind seed searches, keys `picture|made or damaged|reader`: how many were right, and the median time."""
    out: dict = {}
    for key, f in found.items():
        _, kind, reader = key.split("|")
        for k in (kind, "all"):
            out.setdefault(reader, {}).setdefault(k, []).append((f["right"], f["search_seconds"], f["top"][0][1] if f["top"] else None))
    return {r: {k: {"n": len(v), "right": sum(x[0] for x in v), "seconds": float(np.median([x[1] for x in v])),
                    "lowest_right": min((x[2] for x in v if x[0]), default=None)} for k, v in kinds.items()} for r, kinds in out.items()}


def settings_summary(images: list[dict]) -> dict:
    """How many pictures were made with the settings our drawings assume (50 steps, guidance 7), and how many with others."""
    usual = sum(r["step"] == 50 and r["cfg"] == 7.0 for r in images)
    return {"usual": usual, "other": len(images) - usual}


def found_summary(rows: list[dict]) -> dict:
    """Blind seed searches of one reader: how many images, and for how many the found seed is the stored one."""
    return {"n": len({r["image_id"] for r in rows}), "right": sum(r["found"] == r["stored"] for r in rows)}


SUMMARIES = {"blind": blind_summary, "settings": settings_summary, "found": found_summary}


def text(value, how: str) -> str:
    """One value as LaTeX. `share` 0.258 -> 26, `share1` 25.8, `diff` a dict with mean, low and high, `points` the same in
    percentage points."""
    if how == "int":
        return f"{value:,.0f}".replace(",", "{,}")
    if how.startswith("share"):
        return f"{100 * value:.{int(how[5:] or 0)}f}"
    if how.startswith("fixed"):
        return f"{value:.{int(how[5:])}f}"
    if how.startswith("diff"):
        n = int(how[4:])
        return f"${value['mean']:+.{n}f}$ $[{value['low']:+.{n}f}, {value['high']:+.{n}f}]$"
    if how.startswith("points"):
        n = int(how[6:])
        return f"${100 * value['mean']:+.{n}f}$ points $[{100 * value['low']:+.{n}f}, {100 * value['high']:+.{n}f}]$"
    raise ValueError(f"unknown format {how}")


def at(data, path: list):
    for k in path:
        data = data[k]
    return data


def macros(cfg: dict, data: dict[str, dict | None]) -> tuple[dict[str, str], list[str]]:
    """Name -> LaTeX text, and the names whose result file does not exist yet. A wrong key in a file that exists is an error."""
    out, missing = {}, []
    for name, (file, path, how) in cfg["macros"].items():
        if data[file] is None:
            out[name] = MISSING
            missing.append(name)
        else:
            out[name] = text(at(data[file], path), how)
    return out, missing


def fetch(cfg: dict) -> Path:
    from huggingface_hub import snapshot_download
    from promptrec.hub import load_hub_config, repo_id
    wanted = [f"{cfg['hub_prefix']}/{f}" for f in [*(f["path"] for f in cfg["files"].values()), *cfg["figures"]]]
    return Path(snapshot_download(repo_id(load_hub_config(), "results"), repo_type="dataset", allow_patterns=wanted)) / cfg["hub_prefix"]


def load(cfg: dict, root: Path) -> dict[str, dict | None]:
    data = {}
    for name, f in cfg["files"].items():
        p = root / f["path"]
        d = None if not p.exists() else [json.loads(r) for r in p.read_text().splitlines()] if p.suffix == ".jsonl" else json.loads(p.read_text())
        data[name] = SUMMARIES[f["summary"]](d) if d is not None and "summary" in f else d
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", type=Path, help="folder with the result files (default: downloaded)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    root = a.root or fetch(cfg)
    values, missing = macros(cfg, load(cfg, root))
    a.out.mkdir(parents=True, exist_ok=True)
    for f in cfg["figures"]:
        shutil.copy(root / f, a.out / Path(f).name)
    (a.out / "story_numbers.tex").write_text("% written by promptrec.experiments.paper_numbers, do not edit\n"
                                             + "".join(f"\\newcommand{{\\ws{k}}}{{{v}}}\n" for k, v in values.items()))
    print(f"{len(values)} numbers, {len(missing)} without a result yet" + (": " + ", ".join(missing) if missing else ""))


if __name__ == "__main__":
    main()
