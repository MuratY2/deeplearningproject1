"""Train a small network that reads the start noise out of a picture, for the seed search.

    python -m promptrec.train.noise_reader encode --rows rows.json --pictures folder --out latents [--damage] [--limit n]
    python -m promptrec.train.noise_reader train --rows rows.json --latents latents [more] --out reader.pt

`rows.json` lists image_id and seed. The seed gives the exact start noise (promptrec.gen.cuda_noise), so labels are free.
The input is the picture's latent, each channel centred and scaled; the output has the same shape and is used as the
latent in promptrec.gen.seed_search, whose score stays standard normal for a wrong seed whatever the network writes,
because the network never sees a seed. Settings: configs/noise_reader.yaml. Both commands go on where they stopped.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

CONFIG = "configs/noise_reader.yaml"


class Block(nn.Module):
    def __init__(self, width: int, dilation: int, groups: int):
        super().__init__()
        self.f = nn.Sequential(nn.GroupNorm(groups, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation),
                               nn.GroupNorm(groups, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))

    def forward(self, x):
        return x + self.f(x)


class NoiseReader(nn.Module):
    def __init__(self, width: int, dilations: list[int], groups: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(4, width, 3, padding=1), *[Block(width, d, groups) for d in dilations],
                                 nn.GroupNorm(groups, width), nn.SiLU(), nn.Conv2d(width, 4, 3, padding=1))

    def forward(self, z):
        return self.net((z - z.mean((2, 3), keepdim=True)) / z.std((2, 3), keepdim=True).clamp_min(1e-6))

    @torch.no_grad()
    def read(self, z: np.ndarray) -> np.ndarray:
        """One latent (4, h, w) -> its predicted start noise."""
        p = next(self.parameters())
        return self(torch.from_numpy(np.asarray(z)).to(p.device, p.dtype)[None])[0].float().cpu().numpy()


def load_reader(path: Path, device: str = "cpu") -> NoiseReader:
    d = torch.load(path, map_location=device, weights_only=True)
    net = NoiseReader(**d["model"]).to(device).eval()
    net.load_state_dict(d["net"])
    return net


def noise_of(seed: int, shape: tuple[int, ...]) -> np.ndarray:
    from promptrec.gen.cuda_noise import cuda_randn
    return cuda_randn(int(seed), (int(np.prod(shape)),)).reshape(shape)


def draw_damage(kinds: list, rng: np.random.Generator) -> list[dict]:
    """One kind with its ranges replaced by drawn values: whole numbers for whole ranges."""
    def value(v):
        if isinstance(v[0], list):
            return [value(x) for x in v]
        return int(rng.integers(v[0], v[1] + 1)) if all(isinstance(x, int) for x in v) else float(rng.uniform(*v))
    return [{k: value(v) for k, v in step.items()} for step in kinds[int(rng.integers(len(kinds)))]]


def cmd_encode(cfg: dict, a) -> None:
    from PIL import Image
    from promptrec.experiments.seed_report import damaged
    from promptrec.gen.seed_search import latent, load_encoder
    sc = yaml.safe_load(Path(cfg["search"]).read_text())
    vae, files = load_encoder(sc, a.device), {p.stem: p for p in a.pictures.rglob("*") if p.is_file()}
    a.out.mkdir(parents=True, exist_ok=True)
    for n, r in enumerate(json.loads(a.rows.read_text())[:a.limit]):
        out = a.out / f"{r['image_id']}.npy"
        if out.exists():
            continue
        steps = draw_damage(cfg["damage"]["kinds"], np.random.default_rng([cfg["damage"]["seed"], n])) if a.damage else []
        z = latent(vae, damaged(Image.open(files[r["image_id"]]).convert("RGB"), steps), sc["size"])
        part = out.with_name(out.name + ".part")
        with part.open("wb") as h:
            np.save(h, z.astype(np.float32))
        os.replace(part, out)


def load_pairs(rows: list[dict], folders: list[Path]) -> list[tuple[str, list[np.ndarray], np.ndarray]]:
    """(id, the picture's latents, start noise) for every picture that all folders hold, in the order of `rows`."""
    out = []
    for r in rows:
        files = [f / f"{r['image_id']}.npy" for f in folders]
        if all(f.exists() for f in files):
            z = [np.load(f) for f in files]
            out.append((r["image_id"], z, noise_of(r["seed"], z[0].shape).astype(np.float32)))
    return out


def cmd_train(cfg: dict, a) -> None:
    t = {**cfg["train"], **({"steps": a.steps} if a.steps else {})}
    pairs = load_pairs(json.loads(a.rows.read_text()), a.latents)
    if len(pairs) <= t["hold_out"]:
        raise SystemExit(f"only {len(pairs)} pictures, {t['hold_out']} of them held out")
    train, held = pairs[:-t["hold_out"]], pairs[-t["hold_out"]:]
    made_from = {"train": t, "pictures": [p[0] for p in train], "folders": len(a.latents)}
    torch.manual_seed(t["seed"])
    net = NoiseReader(**cfg["model"]).to(a.device)
    opt, step, log = torch.optim.AdamW(net.parameters(), t["lr"], weight_decay=t["weight_decay"]), 0, []
    if a.out.exists():
        d = torch.load(a.out, map_location=a.device, weights_only=True)
        if d["made_from"] != made_from or d["model"] != cfg["model"]:
            raise SystemExit(f"{a.out} was trained with other settings or pictures: use another --out")
        net.load_state_dict(d["net"]); opt.load_state_dict(d["opt"]); step, log = d["step"], d["log"]
    print(f"{len(train)} pictures, {len(held)} held out, {sum(p.numel() for p in net.parameters())} weights, from step {step}", flush=True)
    while step < t["steps"]:
        rng = np.random.default_rng([t["seed"], step])
        pick = [train[i] for i in rng.integers(len(train), size=t["batch"])]
        z, n = (torch.from_numpy(np.stack(x)).to(a.device) for x in ([p[1][int(rng.integers(len(p[1])))] for p in pick], [p[2] for p in pick]))
        if t["flip"]:
            f = torch.from_numpy(rng.random(len(pick)) < 0.5).to(a.device)[:, None, None, None]
            z, n = torch.where(f, z.flip(3), z), torch.where(f, n.flip(3), n)
        for g in opt.param_groups:
            g["lr"] = t["lr"] * max(t["last_lr"], 1 - step / t["steps"])
        loss = (net(z) - n).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        step += 1
        if step % t["save_every"] == 0 or step == t["steps"]:
            log.append({"step": step, "loss": loss.item(), "held": [float(np.mean([np.square(net.read(p[1][k]) - p[2]).mean() for p in held])) for k in range(len(a.latents))]})
            print(log[-1], flush=True)
            part = a.out.with_name(a.out.name + ".part")
            torch.save({"model": cfg["model"], "net": net.state_dict(), "opt": opt.state_dict(), "step": step, "log": log, "made_from": made_from}, part)
            os.replace(part, a.out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["encode", "train"])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--pictures", type=Path)
    ap.add_argument("--latents", type=Path, nargs="+")
    ap.add_argument("--damage", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"encode": cmd_encode, "train": cmd_train}[a.command](yaml.safe_load(Path(a.config).read_text()), a)


if __name__ == "__main__":
    main()
