"""The two networks for small copies: one reads the start noise from the copy, the other tells the finished picture from copy and noise.

What a picture lost when it was made small was drawn from its start noise, so copy and noise together tell more than the copy alone. And the
noise itself leaves its trace in the copy, even in a tiny one. Both networks are the same U-Net, trained from scratch on public pictures whose
seeds are known (users of our training split). In go a copy as it is found (32 to 128 pixels wide, JPEG) and, for the second network, the start
noise. Out comes the best guess in the least squares sense: of the start noise (arm `reader`), which is then compared with the noise of every
seed, or of the finished picture in the generator's own space, its latent (arm `seen`; `blind` is its twin that never sees the noise). No word
and no drawing step is needed for that. In the drawing (`promptrec.train.small_copy`) the fitted correction sees the second forecast after
every step.

    python -m promptrec.train.forecast copies  --work PUBLIC --until N           small copies and start noises of N fetched pictures (no GPU needed)
    python -m promptrec.train.forecast latents --work PUBLIC --until N           their latents
    python -m promptrec.train.forecast train   --work PUBLIC --until N --arm A   N updates in all
    python -m promptrec.train.forecast tell    --work PUBLIC --data IN | --recorded WORK --arm A
                                               for the pictures of IN/images (IN/forecast_A.npz) or for recorded drawings (WORK/forecast_A.npz)
    python -m promptrec.train.forecast seeds   --data IN                         the seeds whose noise fits what the reader told (IN/forecast_reader.npz), of all
                                               2^32: IN/seeds_read.json, and IN/seeds_search.json with the scores (a GPU is used if there is one, not needed)

PUBLIC holds rows.json and the pictures of `promptrec.train.picture_tokens rows` and `fetch`. Everything goes on where it was interrupted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path as File

import numpy as np
import torch
import yaml
from torch import nn

from promptrec.experiments.seed_test import fingerprint, write_json
from promptrec.train.picture_tokens import read_rows
from promptrec.train.small_copy import CONFIG, Pictures, by_people, copies_of, found, kinds, load_config, originals_way, recorded, width_fits


def on_grid(copy, grid: int):
    """A small copy, enlarged by plain resampling to the width the networks take."""
    from PIL import Image
    return copy if copy.width == grid else copy.resize((grid, grid), Image.BICUBIC)


class Copies:
    """Picture k -> its small copies (versions, grid, grid, 3) as bytes, and their sides. The first copy is as wide as the grid, the sides of
    the others are drawn evenly in their logarithm; the first `held` pictures, those set aside, get the sides `check`. For a DataLoader."""

    def __init__(self, files: list[File], first: int, c: dict, seed: int, held: int):
        self.files, self.first, self.c, self.seed, self.held = files, first, c, seed, held

    def __len__(self) -> int:
        return len(self.files) - self.first

    def __getitem__(self, k: int):
        from PIL import Image
        k += self.first
        im, rng, c = Image.open(self.files[k]).convert("RGB"), np.random.default_rng([self.seed, 5, k]), self.c
        sides = c["check"] if k < self.held else [c["grid"], *(int(round(np.exp(rng.uniform(*np.log(c["sides"]))))) for _ in c["check"][1:])]
        some = [on_grid(found(im, s, int(rng.integers(c["quality"][0], c["quality"][1] + 1))), c["grid"]) for s in sides]
        return np.stack([np.asarray(s) for s in some]), np.array(sides, np.int16)


class Pixels:
    """Picture k -> its pixels (3, height, width) as bytes. For a DataLoader."""

    def __init__(self, files: list[File], first: int):
        self.files, self.first = files, first

    def __len__(self) -> int:
        return len(self.files) - self.first

    def __getitem__(self, k: int):
        from PIL import Image
        return np.asarray(Image.open(self.files[k + self.first]).convert("RGB")).transpose(2, 0, 1).copy()


def chosen(work: File, cfg: dict, n: int) -> list[dict]:
    """The rows whose pictures it learns from, n of them, after the ones that are set aside to look at the errors. Both of other people
    than those whose prompts are recorded in `small_copy`, where the forecasts are used."""
    rows = by_people([r for r in read_rows(work) if r["part"] == cfg["rows"]], cfg)
    return rows["aside"] + rows["learn"][:n]


def in_parts(cfg: dict, work: File, a, name: str, shapes: dict, some, batch: int, make) -> None:
    """Fills the arrays `shapes` for the pictures of `chosen`, batch by batch with `make(rows, batch)`; goes on where it was interrupted."""
    from torch.utils.data import DataLoader
    from promptrec.train.picture_tokens import picture_file
    c, rows = cfg["forecast"], chosen(work, cfg, a.until)
    f, made = work / f"forecast_{name}.json", fingerprint(c["copies"], c["seed"], [r["image_id"] for r in rows])
    state = json.loads(f.read_text()) if f.exists() else {"made_from": made, "done": 0, "held": c["held"]}
    if state["made_from"] != made:
        raise SystemExit(f"{f} was made with other settings")
    k = first = state["done"]
    if k == len(rows):
        return
    out, t0 = {n: np.lib.format.open_memmap(work / f"forecast_{n}.npy", "r+" if k else "w+", t, (len(rows), *s)) for n, (t, s) in shapes.items()}, time.time()
    for x in DataLoader(some([picture_file(work, r["image_id"]) for r in rows], k), batch_size=batch, num_workers=c["workers"]):
        n = len(x[0] if isinstance(x, list) else x)
        for m, v in make(rows[k:k + n], x).items():
            out[m][k:k + n] = v
        if (k + n) // c["log_every"] > k // c["log_every"] or k + n == len(rows):
            for m in out.values():
                m.flush()
            state["done"] = k + n
            write_json(f, state)
            print(f"{k + n} pictures of {len(rows)}: {name}, {(time.time() - t0) / (k + n - first):.3f} s each", flush=True)
        k += n


def cmd_copies(cfg: dict, base: dict, work: File, a, vae=None) -> None:
    from promptrec.train.noise_reader import noise_of
    c, size = cfg["forecast"], base["latent"]
    v, g = len(c["copies"]["check"]), c["copies"]["grid"]
    in_parts(cfg, work, a, "copies", {"copies": (np.uint8, (v, g, g, 3)), "sides": (np.int16, (v,)), "noises": (np.float16, (4, size, size))},
             lambda files, k: Copies(files, k, c["copies"], c["seed"], c["held"]), c["encode"],
             lambda rows, x: {"copies": x[0].numpy(), "sides": x[1].numpy(), "noises": np.stack([noise_of(r["seed"], (4, size, size)) for r in rows])})


def cmd_latents(cfg: dict, base: dict, work: File, a, vae=None) -> None:
    c, size, pics, gpu = cfg["forecast"], base["latent"], Pictures(base, a.device, vae), a.device != "cpu"
    if gpu:                                                                                   # the originals' latents to about a hundredth, three times as fast
        pics.vae.to(dtype=torch.float16, memory_format=torch.channels_last)

    def make(rows, x):
        with torch.no_grad():
            y = (x.to(a.device).float() / 127.5 - 1).to(pics.vae.dtype)
            return {"latents": (pics.vae.encode(y.contiguous(memory_format=torch.channels_last) if gpu else y).latent_dist.mean.float() * pics.scale).cpu().numpy()}
    in_parts(cfg, work, a, "latents", {"latents": (np.float16, (4, size, size))}, Pixels, c["encode"], make)


# --------------------------------------------------------------------------
# the network


class Block(nn.Module):
    def __init__(self, a: int, b: int):
        super().__init__()
        self.n1, self.c1, self.n2, self.c2 = nn.GroupNorm(8, a), nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.Conv2d(b, b, 3, padding=1)
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x):
        return self.skip(x) + self.c2(nn.functional.silu(self.n2(self.c1(nn.functional.silu(self.n1(x))))))


class Forecast(nn.Module):
    """A U-Net on the cells of the latent. In: the pixels of the enlarged copy that fall into every cell, how much it was enlarged (log2), and the
    four noise values of the cell (zeros for the arms that must not see them)."""

    def __init__(self, grid: int, latent: int, width: int, widths: list[int], blocks: int):
        super().__init__()
        self.grid, self.fold, w = grid, grid // latent, [width * m for m in widths]
        self.register_buffer("mean", torch.zeros(4))                                          # of what it learns to tell, by channel
        self.register_buffer("size", torch.ones(4))
        self.first = nn.Conv2d(3 * self.fold ** 2 + 1 + 4, w[0], 3, padding=1)
        some = lambda a, b: nn.Sequential(*[Block(a if j == 0 else b, b) for j in range(blocks)])          # noqa: E731
        self.down = nn.ModuleList(some(c, c) for c in w)
        self.smaller = nn.ModuleList(nn.Conv2d(a, b, 3, stride=2, padding=1) for a, b in zip(w, w[1:]))
        self.larger = nn.ModuleList(nn.Conv2d(b, a, 3, padding=1) for a, b in zip(w, w[1:]))
        self.up = nn.ModuleList(some(2 * a, a) for a in w[:-1])
        self.norm, self.last = nn.GroupNorm(8, w[0]), nn.Conv2d(w[0], 4, 3, padding=1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, copies, sides, noises):
        """`copies`: bytes (pictures, grid, grid, 3); `sides`: how wide they were found. Out comes the answer less its mean, in units of its size."""
        x = nn.functional.pixel_unshuffle(copies.permute(0, 3, 1, 2).to(noises) / 127.5 - 1, self.fold)
        far = torch.log2(self.grid / sides.to(noises))[:, None, None, None].expand(-1, 1, *noises.shape[2:])
        x, kept = self.first(torch.cat([x, far, noises], 1).contiguous(memory_format=torch.channels_last)), []
        for i, some in enumerate(self.down):
            x = some(x)
            if i < len(self.smaller):
                kept.append(x)
                x = self.smaller[i](x)
        for i in reversed(range(len(self.up))):
            x = self.up[i](torch.cat([self.larger[i](nn.functional.interpolate(x, scale_factor=2.0)), kept[i]], 1))
        return self.last(nn.functional.silu(self.norm(x)))

    def units(self, z):
        return (z - self.mean[:, None, None]) / self.size[:, None, None]

    def tell(self, copies, sides, noises):
        """The answer itself."""
        return self(copies, sides, noises).float() * self.size[:, None, None] + self.mean[:, None, None]


def by_band(d, edges: list[int]) -> list[float]:
    """Size of the errors d (pictures, 4, side, side) by band of frequencies (cycles across the picture), then of all together."""
    n = d.shape[-1]
    f = torch.fft.fftfreq(n, 1 / n, device=d.device)
    r, p = torch.hypot(f[:, None], f[None]), torch.fft.fft2(d.float()).abs() ** 2 / n ** 4
    parts = [float((p * ((r >= a) & (r < b))).sum((-1, -2)).mean()) for a, b in zip(edges, edges[1:])]
    return [round(v ** 0.5, 3) for v in (*parts, float((d.float() ** 2).mean()))]


def scores(told, noises, cells: int | None = None):
    """How far the true noise stands out against a wrong seed's, in standard deviations of the wrong ones: over the `cells` cells of which the
    network says most, or over all. This is what the search over all seeds goes by."""
    w, n = told.flatten(1).float(), noises.flatten(1).float()
    if cells:
        k = w.abs().topk(cells, 1).indices
        w, n = w.gather(1, k), n.gather(1, k)
    return (w * n).sum(1) / (w ** 2).sum(1) ** 0.5


def lr_at(update: int, total: int, c: dict) -> float:
    """Straight warm-up, then a cosine down to `last_lr` of the full rate."""
    return float(c["lr"] * min(1.0, (update + 1) / c["warmup"]) * (c["last_lr"] + (1 - c["last_lr"]) * 0.5 * (1 + np.cos(np.pi * min(1.0, update / total)))))


def arm_of(cfg: dict, arm: str) -> dict:
    """The settings of an arm: those of `forecast`, with its own on top."""
    c = cfg["forecast"]
    return {**{m: v for m, v in c.items() if m != "arms"}, **c["arms"][arm]}


def built(cfg: dict, base: dict, arm: str) -> Forecast:
    c = arm_of(cfg, arm)
    torch.manual_seed(c["seed"])
    return Forecast(c["copies"]["grid"], base["latent"], c["width"], c["widths"], c["blocks"])


def cmd_train(cfg: dict, base: dict, work: File, a) -> None:
    c, file, half = arm_of(cfg, a.arm), work / f"forecast_{a.arm}.pt", a.device != "cpu"
    notes = {m: json.loads((work / f"forecast_{m}.json").read_text()) for m in ("copies", *(["latents"] if c["goal"] == "picture" else []))}
    held, n = notes["copies"]["held"], min(v["done"] for v in notes.values())
    if len({v["made_from"] for v in notes.values()}) > 1:
        raise SystemExit("copies and latents belong to different pictures")
    of = lambda m: torch.from_numpy(np.array(np.load(work / f"forecast_{m}.npy", mmap_mode="r")[:n])).to(a.device)                      # noqa: E731
    copies, sides, noises = of("copies"), of("sides"), of("noises")
    z, net = noises if c["goal"] == "noise" else of("latents"), built(cfg, base, a.arm).to(a.device)
    net.mean[:], net.size[:] = z[held:].float().mean((0, 2, 3)), z[held:].float().std((0, 2, 3))
    net.to(memory_format=torch.channels_last)
    opt, scaler = torch.optim.AdamW(net.parameters(), lr=c["lr"], betas=tuple(c["betas"]), weight_decay=c["weight_decay"]), torch.amp.GradScaler("cuda", enabled=half)
    avg, update, log = [p.detach().clone() for p in net.parameters()], 0, []
    made = fingerprint({m: v for m, v in c.items() if m not in ("encode", "workers", "log_every", "check_every", "bands", "few", "search")}, notes["copies"]["made_from"], n, a.total)
    if file.exists():
        state = torch.load(file, map_location="cpu")
        if state["made_from"] != made:
            raise SystemExit(f"{file} was made with other settings or pictures")
        net.load_state_dict(state["now"])
        opt.load_state_dict(state["opt"])
        scaler.load_state_dict(state["scaler"])
        avg, update, log = [v.to(a.device) for v in state["average"]], state["update"], state["log"]
    print(f"forecast update {update}, {sum(p.numel() for p in net.parameters()) / 1e6:.2f} million weights, {n - held} pictures, {held} set aside", flush=True)
    t0, first, losses, turns, v = time.time(), update, [], (n - held) // c["batch"], copies.shape[1]
    while update < a.until:
        rng = np.random.default_rng([c["seed"], 1, update // turns])                          # every picture once in a turn, each time one of its copies
        some = np.stack([rng.permutation(n - held) + held, rng.integers(v, size=n - held)])[:, (update % turns) * c["batch"]:][:, :c["batch"]]
        i, k = torch.as_tensor(some, device=a.device)
        for g in opt.param_groups:
            g["lr"] = lr_at(update, a.total, c)
        with torch.autocast("cuda", torch.float16, enabled=half):
            got = net(copies[i, k], sides[i, k], noises[i].float() * c["noise"])
        loss = ((got.float() - net.units(z[i].float())) ** 2).mean()
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), c["max_grad_norm"])
        scaler.step(opt)
        scaler.update()
        update += 1
        losses.append(loss.detach())
        with torch.no_grad():
            torch._foreach_lerp_(avg, list(net.parameters()), 1 - min(c["average"], update / (update + 10)))
        if update % c["check_every"] == 0 or update == a.until:
            now, seen = [p.detach().clone() for p in net.parameters()], {}
            with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=half):
                torch._foreach_copy_(list(net.parameters()), avg)
                for k, side in enumerate(c["copies"]["check"]):
                    told = torch.cat([net.tell(copies[i:min(held, i + c["batch"]), k], sides[i:min(held, i + c["batch"]), k], noises[i:min(held, i + c["batch"])].float() * c["noise"]) for i in range(0, held, c["batch"])])
                    seen[side] = how_good(told, z[:held].float(), c)
                torch._foreach_copy_(list(net.parameters()), now)
            log.append({"update": update, "loss": round(float(torch.stack(losses).mean()), 4), "aside": seen})
            losses = []
            if best_check(log, c) == update:                                                  # kept beside the last one; `load` reads either
                torch.save({"made_from": made, "update": update, "now": net.state_dict(), "average": [v.cpu() for v in avg]}, file.with_suffix(".best"))
            torch.save({"made_from": made, "update": update, "log": log, "now": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "average": [v.cpu() for v in avg]}, file.with_suffix(".tmp"))
            os.replace(file.with_suffix(".tmp"), file)
            print(f"{a.arm} update {update}/{a.total}, {(time.time() - t0) / (update - first):.3f} s each, loss {log[-1]['loss']:.4f}, set aside, by the copies' side: {seen}", flush=True)


def best_check(log: list[dict], c: dict) -> int:
    """The update after which the averaged weights did best on the pictures set aside, by the last number of `how_good` added over the widths."""
    worth = [sum(v[-1] for v in r["aside"].values()) * (1 if c["goal"] == "noise" else -1) for r in log]
    return log[int(np.argmax(worth))]["update"]


def how_good(told, true, c: dict) -> list[float]:
    """For a picture's latent: size of the errors by band of frequencies and all together. For the noise: the true noise's scores over few
    cells and over all, the median and the value 5% of the pictures stay below."""
    if c["goal"] == "picture":
        return by_band(told - true, c["bands"])
    return [round(float(torch.quantile(scores(told, true, k), q)), 1) for k in (c["few"], None) for q in (0.5, 0.05)]


def load(cfg: dict, base: dict, file: File, device: str) -> tuple[Forecast, str]:
    """The network with its averaged weights, and what they came from."""
    state, net = torch.load(file, map_location="cpu"), built(cfg, base, file.stem.removeprefix("forecast_"))
    net.load_state_dict(state["now"])
    with torch.no_grad():
        for p, v in zip(net.parameters(), state["average"], strict=True):
            p.copy_(v)
    return net.to(device).eval(), fingerprint(state["made_from"], state["update"])


def cmd_tell(cfg: dict, base: dict, work: File, a, vae=None) -> None:
    from PIL import Image
    from promptrec.train.noise_reader import noise_of
    c, (net, by), size = arm_of(cfg, a.arm), load(cfg, base, work / f"forecast_{a.arm}.pt", a.device), base["latent"]
    if a.data:
        t, folder = cfg["test_copy"], a.data
        seeds = json.loads((a.seeds or a.data / "seeds.json").read_text()) if c["noise"] else None
        ids = sorted(seeds or (p.stem for p in (a.data / "images").glob("*.png")))
        copies = [found(Image.open(a.data / "images" / f"{i}.png").convert("RGB"), t["side"], t["quality"]) for i in ids]
        noises = np.stack([noise_of(seeds[i], (4, size, size)) for i in ids]) if seeds else np.zeros((len(ids), 4, size, size))
    else:
        folder, (rec, data), pics = a.recorded, recorded(a.recorded), Pictures(base, a.device, vae)
        width_fits(cfg, rec, a.recorded)
        ids, b, copies = [str(k) for k in range(rec["done"])], cfg["record"]["batch"], []
        for k in range(0, rec["done"], b):                                                     # the same copies as when the drawings were recorded
            images = pics.decode(torch.from_numpy(data["end"][k:k + b].astype(np.float32)).to(a.device))
            copies += [found(im, *q) for im, q in zip(images, kinds(cfg, k, len(images), "recopied" in rec)[0], strict=True)]
        level = originals_way(np.sqrt(1 / np.cumprod(1 - np.linspace(*np.sqrt(base["betas"]), base["schedule_steps"]) ** 2) - 1), cfg["steps"])[1][0]
        noises = np.asarray(data["seen"][:rec["done"], 0], np.float32) * (1 + level ** 2) ** 0.5 / level
    sides, copies = torch.tensor([s.width for s in copies], device=a.device), torch.from_numpy(np.stack([np.asarray(on_grid(s, net.grid)) for s in copies])).to(a.device)
    noises, out = torch.from_numpy(noises.astype(np.float32)).to(a.device), []
    with torch.no_grad():
        for k in range(len(ids)):
            out.append(net.tell(copies[k:k + 1], sides[k:k + 1], noises[k:k + 1] * c["noise"]).cpu())
    out, file = torch.cat(out), folder / f"forecast_{a.arm}.npz"
    with open(file.with_suffix(".part"), "wb") as h:
        np.savez(h, ids=np.array(ids), latents=out.numpy(), by=by, copies=copies_of(cfg, bool(a.data)))
    os.replace(file.with_suffix(".part"), file)
    print(f"{len(ids)} pictures told into {file}", flush=True)
    if not a.data:
        true = noises.cpu() if c["goal"] == "noise" else torch.from_numpy(data["end"][:len(ids)].astype(np.float32))
        print(f"{a.arm}, {len(ids)} pictures of the recordings, copies {cfg['copy']['side']} wide: {how_good(out, true, c)}", flush=True)


def seed_of(told: np.ndarray, how: dict, tries: list) -> dict:
    """The seed whose noise fits what the reader told, by the first of the tries that finds one; each lets more through than the one before."""
    from promptrec.gen.seed_search import search_once
    r = {"seed": None, "seconds": 0.0, "tries": 0}
    for stages in tries:
        q = search_once(told.astype(np.float32), how, stages)
        r = {"seed": q["seed"], "top": q["top"][:3], "seconds": round(r["seconds"] + q["seconds"], 1), "tries": r["tries"] + 1}
        if q["seed"] is not None:
            break
    return r


def cmd_seeds(cfg: dict, base: dict, work: File | None, a) -> None:
    from promptrec.gen.seed_search import fastest
    c = cfg["forecast"]["search"]
    how, f = {**fastest(yaml.safe_load(File(c["settings"]).read_text()), a.device), "scaled": False}, a.data / "seeds_search.json"
    with np.load(a.data / "forecast_reader.npz") as z:
        told, about = {str(i): v for i, v in zip(z["ids"], z["latents"])}, {"by": str(z["by"]), "copies": str(z["copies"])}
    made = fingerprint({i: hashlib.sha256(v.tobytes()).hexdigest() for i, v in told.items()}, c, {k: how[k] for k in ("seeds", "min_score")})
    state = json.loads(f.read_text()) if f.exists() else {"made_from": made, "reader": about, "pictures": {}}
    if state["made_from"] != made:
        raise SystemExit(f"{f} was made from other answers of the reader or with other settings")
    (a.data / "seeds_read.json").unlink(missing_ok=True)                                       # written when all are done: no older reader's seeds stay behind
    for i in sorted(set(told) - set(state["pictures"])):
        state["pictures"][i] = r = seed_of(told[i], how, c["tries"])
        write_json(f, state)
        print(f"{len(state['pictures'])} pictures of {len(told)} searched: {i[:8]} {r['seed']}, best score {r['top'][0][1] if r['top'] else '-'}, {r['seconds']:.0f} s, {r['tries']} tries", flush=True)
    write_json(a.data / "seeds_read.json", {i: r["seed"] for i, r in state["pictures"].items() if r["seed"] is not None})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["copies", "latents", "train", "tell", "seeds"])
    p.add_argument("--work", type=File, help="PUBLIC; not needed for `seeds`")
    p.add_argument("--arm", default="seen", help="train, tell: `reader` tells the start noise from the copy; `seen` the picture from copy and noise, `blind` from the copy alone")
    p.add_argument("--until", type=int, default=0, help="copies, latents: pictures besides those set aside; train: updates in all")
    p.add_argument("--total", type=int, default=0, help="train: updates the learning rate is planned for")
    p.add_argument("--data", type=File, help="tell: folder with images/<id>.png; seeds: folder with forecast_reader.npz")
    p.add_argument("--seeds", type=File, help="tell: the seeds, {id: seed}; default IN/seeds.json")
    p.add_argument("--recorded", type=File, help="tell: the --work of recorded drawings")
    p.add_argument("--side", type=int, help="tell --data: width of the small copies made of the pictures, instead of the config's")
    p.add_argument("--device", default="cuda")
    p.add_argument("--config", default=CONFIG)
    a = p.parse_args()
    if a.data is None if a.command == "seeds" else a.work is None:
        p.error("seeds needs --data, everything else --work")
    cfg = load_config(a.config)
    cfg["test_copy"]["side"] = a.side or cfg["test_copy"]["side"]
    base = yaml.safe_load(File(cfg["base"]).read_text())
    a.total = a.total or a.until
    {"copies": cmd_copies, "latents": cmd_latents, "train": cmd_train, "tell": cmd_tell, "seeds": cmd_seeds}[a.command](cfg, base, a.work, a)


if __name__ == "__main__":
    main()
