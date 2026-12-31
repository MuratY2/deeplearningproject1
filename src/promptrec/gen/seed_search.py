"""Find the seed a Stable Diffusion 1.x picture was made with, from the picture alone.

    python -m promptrec.gen.seed_search picture.png [more.png ...] --out seeds.json

The sampler never removes all of its start noise's pattern: the picture's VAE latent correlates with the noise of its
own seed (0.45 on DiffusionDB pictures) and not with that of any other seed. So every 32-bit seed is tried: the seed's
GPU noise (promptrec.gen.cuda_noise) is compared with the picture's latent at the few cells where the latent is largest,
the best cells first, and only seeds that pass go on to the rest. The score is standard normal for a wrong seed, whatever
the picture. The loop over seeds is C (seed_search.c), compiled on first use; about 2.3 minutes per picture on 4 cores.
A picture whose seed is not found is searched once more with `retry_stages`, which look at more cells before giving up.
The same loop for a graphics card is seed_search.cu; it needs Nvidia's compiler, which Colab and Kaggle have (`fastest`).

Seed recovery from the start noise is known (Prompt Pirates, arXiv 2509.09488, for CPU noise).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import yaml

DEFAULT_CONFIG = "configs/seed_search.yaml"
SOURCE = Path(__file__).with_suffix(".c")


def load_encoder(cfg: dict, device: str = "cpu"):
    import torch
    from diffusers import AutoencoderKL
    v = cfg["vae"]
    return AutoencoderKL.from_pretrained(v["model"], subfolder="vae", revision=v["revision"], variant=v["variant"],
                                         torch_dtype=getattr(torch, v["dtype"])).to(device).eval()


def latent(vae, image, size: list[int]) -> np.ndarray:
    """The picture's VAE latent (4, height / 8, width / 8)."""
    import torch
    if list(image.size) != list(size):
        raise ValueError(f"picture is {image.size}, the seed search needs {tuple(size)}")
    x = torch.from_numpy(np.asarray(image.convert("RGB")).copy()).float().permute(2, 0, 1)[None] / 127.5 - 1
    with torch.no_grad():
        return vae.encode(x.to(vae.device, vae.dtype)).latent_dist.mean[0].float().cpu().numpy()


def weights(z: np.ndarray, cells: int, scaled: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Flat indices and values of the `cells` largest entries of the latent, each channel centred and scaled first (not if `scaled` is False:
    for a network's answer in units of the noise, whose size says how much it knows)."""
    z = np.asarray(z, dtype=np.float64)
    std = z.std(axis=(1, 2), keepdims=True)
    if not np.isfinite(z).all() or (std < 1e-6).any():
        raise ValueError("latent is constant or not finite")
    x = (((z - z.mean(axis=(1, 2), keepdims=True)) / std) if scaled else z).ravel()
    i = np.argsort(-np.abs(x), kind="stable")[:cells]
    return i.astype(np.int32), x[i].astype(np.float32)


def fastest(cfg: dict, device: str = "cuda") -> dict:
    """The settings, with the search on the graphics card where there is one and a compiler for it (and `device` does not say cpu)."""
    if not str(device).startswith("cuda") or not shutil.which(cfg["gpu_compiler"][0]):
        return cfg
    import torch
    return {**cfg, "on_gpu": True} if torch.cuda.is_available() else cfg


def program(cfg: dict) -> Path:
    """The compiled search, built once per source, compiler line and processor."""
    source, compiler = (SOURCE.with_suffix(".cu"), cfg["gpu_compiler"]) if cfg.get("on_gpu") else (SOURCE, cfg["compiler"])
    cpu = Path("/proc/cpuinfo")
    flags = next((ln for ln in cpu.read_text().splitlines() if ln.startswith("flags")), "") if cpu.exists() else ""
    key = hashlib.sha256(source.read_bytes() + " ".join(compiler).encode() + flags.encode()).hexdigest()[:16]
    exe = Path(os.path.expanduser("~/.cache/promptrec")) / f"seed_search_{key}"
    if not exe.exists():
        exe.parent.mkdir(parents=True, exist_ok=True)
        tmp = exe.with_name(f"{exe.name}.{os.getpid()}")
        subprocess.run([*compiler, str(source), "-o", str(tmp), "-lm"], check=True)
        os.replace(tmp, exe)
    return exe


def search(z: np.ndarray, cfg: dict, seeds: list[int] | None = None) -> dict:
    """Best seeds in [lo, hi) with their scores; `seed` is None when the best one is not clear, also after the retry."""
    r = search_once(z, cfg, cfg["stages"], seeds)
    if r["seed"] is None and cfg.get("retry_stages"):
        again = search_once(z, cfg, cfg["retry_stages"], seeds)
        r = {**again, "seconds": r["seconds"] + again["seconds"], "retried": True}
    return r


def search_once(z: np.ndarray, cfg: dict, stages: list, seeds: list[int] | None = None) -> dict:
    lo, hi = seeds or cfg["seeds"]
    if not 0 <= lo < hi <= 2 ** 32:
        raise ValueError(f"seeds must lie in [0, 2^32): {lo}, {hi}")
    if [k for k, _ in stages] != sorted({k for k, _ in stages}):
        raise ValueError(f"stages must use more and more cells: {stages}")
    i, w = weights(z, stages[-1][0], cfg.get("scaled", True))
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "weights.bin"
        f.write_bytes(struct.pack("ii", len(stages), len(i)) + b"".join(
            struct.pack("if", int(a), float(b)) for a, b in [*stages, *zip(i, w)]))
        out = subprocess.run([str(program(cfg)), str(f), str(lo), str(hi)],
                             capture_output=True, text=True, check=True).stdout
    top = [(int(s), float(x)) for s, x in re.findall(r"(\d+):(-?[\d.]+)", out)
           if float(x) > -90 and lo <= int(s) < hi]          # the program works in blocks of 512 seeds
    found = bool(top) and top[0][1] >= cfg["min_score"]
    return {"seed": top[0][0] if found else None, "top": top, "seconds": float(out.split()[0]), "range": [lo, hi]}


def settings_key(cfg: dict) -> str:
    """Names everything in the config that can change a result."""
    used = {k: cfg.get(k) for k in ("vae", "size", "stages", "retry_stages", "seeds", "min_score")}
    if not cfg.get("scaled", True):
        used["scaled"] = False
    if cfg.get("reader"):          # only then, so that results made without a network keep their key
        used["reader"] = hashlib.sha256(Path(cfg["reader"]).read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(used, sort_keys=True).encode() + SOURCE.read_bytes()).hexdigest()[:16]


def run(pictures: list[Path], cfg: dict, out: Path, encode) -> dict:
    """Search every picture not yet in `out` (keyed by its path). A result made with other settings or from another file
    of the same name stops the run. A picture that cannot be searched is noted and tried again next time."""
    from PIL import Image
    done, settings = json.loads(out.read_text()) if out.exists() else {}, settings_key(cfg)
    for p in pictures:
        key, content = str(p), hashlib.sha256(p.read_bytes()).hexdigest()
        old = done.get(key)
        if old and "error" not in old:
            if (old["settings"], old["picture"]) != (settings, content):
                raise SystemExit(f"{out} holds a result for {key} from other settings or another picture: use another --out")
            continue
        try:
            r = search(encode(Image.open(p)), cfg)
        except (ValueError, OSError) as e:
            r = {"seed": None, "error": str(e)}
        done[key] = {**r, "settings": settings, "picture": content}
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps(done, indent=1))
        os.replace(tmp, out)
        print(key, done[key], flush=True)
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pictures", nargs="+", type=Path)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--reader", type=Path, help="trained network (promptrec.train.noise_reader) whose output replaces the latent")
    ap.add_argument("--out", type=Path, required=True, help="results file; pictures already in it are skipped")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.reader:
        cfg["reader"] = str(a.reader)
    vae, read = load_encoder(cfg), lambda z: z
    if cfg.get("reader"):
        from promptrec.train.noise_reader import load_reader
        read = load_reader(Path(cfg["reader"])).read
    run(a.pictures, cfg, a.out, lambda im: read(latent(vae, im, cfg["size"])))


if __name__ == "__main__":
    main()
