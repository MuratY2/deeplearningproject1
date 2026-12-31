"""Numbers and figure of the seed part of the paper. Settings: configs/seed_report.yaml.

    python -m promptrec.experiments.seed_report draw --seen images.json [more.json] --out folder
    python -m promptrec.experiments.seed_report damage --images images.json --pictures folder --out damage.json
    python -m promptrec.experiments.seed_report pictures --images images.json --pictures folder --out damaged_folder
    python -m promptrec.experiments.seed_report numbers --images images.json [more.json] --seeds seeds.json [more.json] \
        --fresh-seeds seeds.json --damaged-seeds seeds.json --damage damage.json --samplers samplers.json \
        --out generated
    python -m promptrec.experiments.seed_report comparison --report report.json --out generated

`draw` picks pictures no part of the seed search has seen (block `fresh`): folder/random (for a blind search) and
folder/samplers (pictures made with other samplers), each with images.json (true seeds, only used to grade) and images/.
`damage` is not a search: it takes the true seed and asks whether the search's stages would let it through. It keeps what its
output file already holds; `--kinds AsMade` on folder/samplers gives the `--samplers` file. `pictures` writes damaged
pictures for a blind search. `*seeds.json` are outputs of promptrec.gen.seed_search. `numbers` writes seed_numbers.tex (LaTeX
macros) and seed.pdf. `comparison` writes comparison_numbers.tex from the report of promptrec.experiments.seed_test.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import yaml

CONFIG = "configs/seed_report.yaml"


def damaged(image, steps: list[dict]):
    from PIL import Image, ImageEnhance, ImageFilter
    for step in steps:
        (kind, v), = step.items()
        if kind == "jpeg":
            b = io.BytesIO()
            image.save(b, "JPEG", quality=v)
            image = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
        elif kind == "shrink":
            image = image.resize((v, v), Image.LANCZOS).resize(image.size, Image.LANCZOS)
        elif kind == "thumbnail":   # made small, saved small as JPEG, enlarged again by whoever finds it
            side, quality = v
            image = damaged(image.resize((side, side), Image.LANCZOS), [{"jpeg": quality}]).resize(image.size, Image.LANCZOS)
        elif kind == "bright":
            image = ImageEnhance.Brightness(image).enhance(v)
        elif kind == "grey":
            image = image.convert("L").convert("RGB")
        elif kind == "blur":
            image = image.filter(ImageFilter.GaussianBlur(v))
        elif kind == "mirror":
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            raise ValueError(f"unknown damage {kind}")
    return image


def graded(found: dict[str, dict], truth: dict[str, int]) -> dict:
    """The blind search against the true seeds. `found` is keyed by picture path or image id."""
    rows = []
    for k, r in found.items():
        i = Path(k).stem
        if "error" in r:
            raise SystemExit(f"{i} was not searched: {r['error']}")
        top = {int(s): x for s, x in r["top"]}
        rows.append({"id": i, "right": r["seed"] == truth[i], "none": r["seed"] is None, "retried": bool(r.get("retried")), "true": top.get(truth[i]),
                     "wrong": max((x for s, x in top.items() if s != truth[i]), default=None), "seconds": r["seconds"]})
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("a picture is searched twice")
    ok = [r["true"] for r in rows if r["right"]]
    return {"rows": rows, "Images": len(rows), "Seeds": len({truth[r["id"]] for r in rows}), "FirstPass": sum(r["right"] and not r["retried"] for r in rows), "Right": len(ok), "NotFound": sum(r["none"] for r in rows), "Wrong": sum(not r["right"] and not r["none"] for r in rows),
            "Retried": sum(r["retried"] for r in rows), "LowestRight": min(ok), "MedianRight": float(np.median(ok)), "HighestWrong": max(r["wrong"] for r in rows if r["wrong"] is not None),
            "Seconds": float(np.median([r["seconds"] for r in rows]))}


def trace(z: np.ndarray, noise: np.ndarray, sc: dict) -> dict[str, float]:
    """Score of the seed with this start noise over each stage's number of cells."""
    from promptrec.gen.seed_search import weights
    i, w = weights(z, max(k for k, _ in sc["stages"] + sc["retry_stages"]))
    return {str(k): float(w[:k] @ noise[i[:k]] / np.linalg.norm(w[:k])) for k in sorted({k for k, _ in sc["stages"] + sc["retry_stages"]})}


def passes(t: dict[str, float], sc: dict) -> tuple[bool, bool]:
    """Would the search return this seed in its first pass, and with the second pass (if no wrong seed beats it)?"""
    a, b = (all(t[str(k)] > c for k, c in sc[s]) and t[str(sc[s][-1][0])] >= sc["min_score"] for s in ("stages", "retry_stages"))
    return a, a or b


def trace_macros(name: str, traces: list[dict[str, float]], sc: dict) -> dict:
    last, ok = [t[str(sc["stages"][-1][0])] for t in traces], [passes(t, sc) for t in traces]
    return {f"{name}Median": f"{np.median(last):.1f}", f"{name}Lowest": f"{min(last):.1f}", f"{name}Images": len(last), f"{name}Above": sum(x >= sc["min_score"] for x in last),
            f"{name}First": sum(a for a, _ in ok), f"{name}Found": sum(b for _, b in ok)}


def blind_macros(name: str, g: dict) -> dict:
    out = {k: g[k] for k in ("Images", "Seeds", "Right", "NotFound", "Wrong", "Retried", "FirstPass")}
    out |= {k: f"{g[k]:.1f}" for k in ("LowestRight", "MedianRight", "HighestWrong")} | {"Seconds": f"{g['Seconds']:.0f}"}
    return {name + k: v for k, v in out.items()}


def write_macros(values: dict) -> str:
    return "% written by promptrec.experiments.seed_report, do not edit\n" + "".join(f"\\newcommand{{\\sd{k}}}{{{v}}}\n" for k, v in values.items())


def comparison_macros(report: dict, c: dict) -> dict:
    """Means, and differences as `mean [low, high]` with the number of pictures on which the first is lower."""
    v, n = {}, c["digits"]
    for name, key in c["means"].items():
        v |= {f"Cmp{name}{m}": f"{report['means'][key][x]:.{n}f}" for x, m in c["metrics"].items()}
        v[f"Cmp{name}Images"] = report["means"][key]["n"]
    v |= {f"Cmp{name}Seconds": f"{report['seconds'][run][k]:.0f}" for name, (run, k) in c["seconds"].items()}
    for name, key in c["pairs"].items():
        for x, m in c["metrics"].items():
            d = report["pairs"][c["group"]][key][x]
            v[f"Cmp{name}{m}"] = f"${d['mean']:+.{n}f}$ $[{d['low']:+.{n}f}, {d['high']:+.{n}f}]$"
            v[f"Cmp{name}{m}Lower"] = d["a_lower"]
    return v


def cmd_comparison(cfg: dict, a) -> None:
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "comparison_numbers.tex").write_text(write_macros(comparison_macros(json.loads(a.report.read_text()), cfg["comparison"])))


def figure(rows: list[dict], cut: float, f: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(f["width"], f["height"]))
    bins = np.arange(f["first"], f["last"] + f["bin"], f["bin"])
    ax.hist([r["wrong"] for r in rows if r["wrong"] is not None], bins=bins, color="#9aa3ad", label="best wrong seed")
    ax.hist([r["true"] for r in rows if r["right"]], bins=bins, color="#1f77b4", label="right seed")
    ax.axvline(cut, color="#c0392b", lw=1, ls="--", label="cut")
    ax.set_xlabel("score (standard deviations)", fontsize=8)
    ax.set_ylabel("pictures", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(frameon=False, fontsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)


def pick(rows: list[dict], seen: list[dict], f: dict) -> dict[str, list[dict]]:
    """`rows`: the dataset's list with split, id, seed, sampler, width, height. No picture and no seed in `seen`, no seed twice."""
    rng, gone, seeds = np.random.default_rng(f["order_seed"]), {r["image_id"] for r in seen}, {int(r["seed"]) for r in seen}
    out, per = {"random": [], "samplers": []}, {k: 0 for k in f["samplers"]["codes"]}
    for i in rng.permutation(len(rows)):
        r = rows[int(i)]
        if [r["width"], r["height"]] != f["size"] or r["image_id"] in gone or int(r["seed"]) in seeds:
            continue
        code = str(r["sampler"])
        if r["split"] == f["random"]["split"] and len(out["random"]) < f["random"]["n"]:
            out["random"].append(r)
        elif r["split"] == f["samplers"]["split"] and code in per and per[code] < f["samplers"]["each"]:
            out["samplers"].append(r)
            per[code] += 1
        else:
            continue
        seeds.add(int(r["seed"]))
    return out


def fetch(names: set[str], split: str, folder: Path) -> None:
    """Reads only the parts of the dataset on the Hub that hold these pictures."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from promptrec.hub import load_hub_config, repo_id
    fs, left = HfFileSystem(), {n for n in names if not (folder / n).exists()}
    folder.mkdir(parents=True, exist_ok=True)
    for path in sorted(fs.glob(f"datasets/{repo_id(load_hub_config(), 'dataset')}/data/{split}-*.parquet")):
        if not left:
            break
        with fs.open(path) as h:
            f = pq.ParquetFile(h)
            for g in range(f.num_row_groups):
                here = f.read_row_group(g, columns=["image_name"]).column(0).to_pylist()
                if not left & set(here):
                    continue
                pictures = f.read_row_group(g, columns=["image"]).column(0)
                for k, n in enumerate(here):
                    if n in left:
                        part = folder / (n + ".part")
                        part.write_bytes(pictures[k].as_py()["bytes"])
                        part.replace(folder / n)
                        left.discard(n)
        print(path.rsplit("/", 1)[-1], len(left), "left", flush=True)
    if left:
        raise SystemExit(f"not in the dataset: {sorted(left)}")


def cmd_draw(cfg: dict, a) -> None:
    import pandas as pd
    f = cfg["fresh"]
    d = pd.read_parquet(f["list"]).assign(image_id=lambda d: d.image_name.str.rsplit(".", n=1).str[0])
    seen = [r for x in a.seen for r in json.loads(x.read_text())]
    for name, rows in pick(d.to_dict("records"), seen, f).items():
        (a.out / name).mkdir(parents=True, exist_ok=True)
        rows = [{"image_id": r["image_id"], "seed": int(r["seed"]), "step": int(r["step"]), "cfg": float(r["cfg"]), "sampler": str(r["sampler"])} for r in rows]
        (a.out / name / "images.json").write_text(json.dumps(rows, indent=1))
        fetch({r["image_id"] + ".png" for r in rows}, f[name]["split"], a.out / name / "images")


def cmd_damage(cfg: dict, a) -> None:
    from PIL import Image
    from promptrec.gen import seed_search as Q
    from promptrec.gen.cuda_noise import cuda_randn
    d, sc = cfg["damage"], yaml.safe_load(Path(cfg["search"]).read_text())
    old = json.loads(a.out.read_text()) if a.out.exists() else {}
    kinds = {k: d["kinds"][k] for k in a.kinds or d["kinds"]}
    vae, res = Q.load_encoder(sc), {k: old.get(k, {}) for k in kinds}
    for r in json.loads(a.images[0].read_text())[:a.limit or d["n_images"]]:
        todo = [k for k in kinds if r["image_id"] not in res[k]]
        if not todo:
            continue
        im = Image.open(a.pictures / f"{r['image_id']}.png").convert("RGB")
        noise = cuda_randn(int(r["seed"]), (4 * sc["size"][0] // 8 * (sc["size"][1] // 8),))
        for k in todo:
            res[k][r["image_id"]] = trace(Q.latent(vae, damaged(im, kinds[k]), sc["size"]), noise, sc)
        part = a.out.with_suffix(".part")
        part.write_text(json.dumps(res, indent=1))
        part.replace(a.out)
        print(r["image_id"], len(todo), flush=True)
    for k, v in res.items():
        print(k, trace_macros("", list(v.values()), sc))


def cmd_pictures(cfg: dict, a) -> None:
    """Damaged pictures for a blind search: run promptrec.gen.seed_search on the folder, then grade it with `numbers`' truth."""
    from PIL import Image
    b = cfg["damage"]["blind"]
    a.out.mkdir(parents=True, exist_ok=True)
    for r in json.loads(a.images[0].read_text())[:a.limit or b["n_images"]]:
        damaged(Image.open(a.pictures / f"{r['image_id']}.png").convert("RGB"), cfg["damage"]["kinds"][b["kind"]]).save(a.out / f"{r['image_id']}.png")


def cmd_numbers(cfg: dict, a) -> None:
    sc, rows = yaml.safe_load(Path(cfg["search"]).read_text()), [r for x in a.images for r in json.loads(x.read_text())]
    truth, values, grades = {r["image_id"]: int(r["seed"]) for r in rows}, {}, {}
    for name, files in (("", a.seeds), ("Fresh", [a.fresh_seeds]), ("Blind", [a.damaged_seeds])):
        found = {}
        for f in files:
            found |= json.loads(f.read_text())
        g = grades[name] = graded(found, truth)
        values |= blind_macros(name, g)
        print(name or "Confirmation", {k: v for k, v in g.items() if k != "rows"}, "not right:", [r["id"] for r in g["rows"] if not r["right"]])
    x, y = grades[""], grades["Fresh"]
    values |= {"BothImages": x["Images"] + y["Images"], "BothLowestRight": f"{min(x['LowestRight'], y['LowestRight']):.1f}", "BothHighestWrong": f"{max(x['HighestWrong'], y['HighestWrong']):.1f}"}
    for k, v in json.loads(a.damage.read_text()).items():
        values |= trace_macros("Damage" + k, list(v.values()), sc)
    sampler, traces = {r["image_id"]: r.get("sampler") for r in rows}, json.loads(a.samplers.read_text())["AsMade"]
    for code, name in cfg["fresh"]["samplers"]["codes"].items():
        values |= trace_macros("Sampler" + name, [t for i, t in traces.items() if sampler[i] == code], sc)
    values |= trace_macros("Samplers", list(traces.values()), sc)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "seed_numbers.tex").write_text(write_macros(values))
    figure(grades[""]["rows"] + grades["Fresh"]["rows"], sc["min_score"], cfg["figure"], a.out / "seed.pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["draw", "damage", "pictures", "numbers", "comparison"])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--images", type=Path, nargs="+", help="image lists with the true seeds")
    ap.add_argument("--seen", type=Path, nargs="+", help="image lists that must not be drawn again")
    ap.add_argument("--pictures", type=Path)
    ap.add_argument("--seeds", type=Path, nargs="+")
    ap.add_argument("--damage", type=Path)
    ap.add_argument("--damaged-seeds", type=Path, help="blind search on the folder of `pictures`")
    ap.add_argument("--fresh-seeds", type=Path, help="blind search on folder/random of `draw`")
    ap.add_argument("--samplers", type=Path, help="output of `damage --kinds AsMade` on folder/samplers")
    ap.add_argument("--report", type=Path, help="report.json of `seed_test report`")
    ap.add_argument("--kinds", nargs="+")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"draw": cmd_draw, "damage": cmd_damage, "pictures": cmd_pictures, "numbers": cmd_numbers, "comparison": cmd_comparison}[a.command](yaml.safe_load(Path(a.config).read_text()), a)


if __name__ == "__main__":
    main()
