"""Demo sheets: the target image next to each method's recreation, with the CLIP similarity to the target.
Settings: configs/demo_sheet.yaml.

  python -m promptrec.experiments.demo_sheet --root <folder with sibling_test/ and recreate_test/> [--device cpu]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

CONFIG = "configs/demo_sheet.yaml"


def present_columns(root: Path, columns: list[dict], ids: list[str]) -> tuple[list[dict], list[str]]:
    """Columns whose file exists for every image, and the labels of those left out."""
    keep, out = [], []
    for c in columns:
        (keep if all((root / c["file"].format(id=i)).exists() for i in ids) else out).append(c)
    return keep, [c["label"] for c in out]


def similarities(images: list, cfg: dict, device: str) -> np.ndarray:
    """images: rows x columns PIL images, column 0 the target -> CLIP similarity of every tile to its row's target."""
    from promptrec.eval.metrics import ClipImageScorer
    c = cfg["clip"]
    emb = ClipImageScorer(c["model"], c["revision"], c["batch_size"], device=device).embed([im for row in images for im in row])
    emb = emb.reshape(len(images), len(images[0]), -1)
    emb = emb / np.linalg.norm(emb, axis=-1, keepdims=True)
    return np.einsum("rcd,rd->rc", emb, emb[:, 0])


def compose(images: list, labels: list[str], sims: np.ndarray, title: str, thumb: int):
    from PIL import Image, ImageDraw, ImageFont
    font = lambda size: ImageFont.load_default(size)
    pad, head, foot = 6, 64, 22
    w = len(labels) * (thumb + pad) + pad
    sheet = Image.new("RGB", (w, 34 + head + len(images) * (thumb + foot + pad) + 26), "white")
    d = ImageDraw.Draw(sheet)
    d.text((pad, 8), title, fill="black", font=font(17))
    for c, label in enumerate(labels):                      # column labels, wrapped at about 22 characters
        words, lines = label.split(), [""]
        for word in words:
            lines[-1] = (lines[-1] + " " + word).strip() if len(lines[-1]) + len(word) < 22 else lines[-1]
            if not lines[-1].endswith(word):
                lines.append(word)
        d.multiline_text((pad + c * (thumb + pad), 36), "\n".join(lines), fill="black", font=font(14), spacing=2)
    for r, row in enumerate(images):
        y = 34 + head + r * (thumb + foot + pad)
        for c, im in enumerate(row):
            x = pad + c * (thumb + pad)
            sheet.paste(im.convert("RGB").resize((thumb, thumb)), (x, y))
            if c:
                d.text((x, y + thumb + 2), f"{sims[r, c]:.3f}", fill="black", font=font(14))
    means = "   ".join(f"{lab}: {sims[:, c].mean():.3f}" for c, lab in enumerate(labels) if c)
    d.text((pad, sheet.height - 22), f"mean of these {len(images)} images   {means}", fill="black", font=font(12))
    return sheet


def main(argv=None) -> None:
    from PIL import Image
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    root = Path(args.root)
    rows = json.loads((root / cfg["images"]).read_text())
    ids = [r["image_id"] for r in rows][cfg["start"]:cfg["start"] + cfg["n_images"]]
    for name, sheet in cfg["sheets"].items():
        cols, missing = present_columns(root, sheet["columns"], ids)
        if missing:
            print(f"{name}: left out (files not there yet): {missing}")
        if len(cols) < 2 or cols[0] is not sheet["columns"][0]:
            print(f"{name}: skipped, target or recreations missing")
            continue
        images = [[Image.open(root / c["file"].format(id=i)) for c in cols] for i in ids]
        sims = similarities(images, cfg, args.device)
        out = root / "demo" / f"{name}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        compose(images, [c["label"] for c in cols], sims, sheet["title"], cfg["thumb"]).save(out)
        print(f"{name}: wrote {out} ({len(ids)} images x {len(cols)} columns)")


if __name__ == "__main__":
    main()
