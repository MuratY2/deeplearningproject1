"""The original back from a small copy of it, at the start noise read from the copy (settings: configs/small_copy.yaml).

A picture of Stable Diffusion follows from its start noise and its words. The seed reader finds the noise even in a 128 px copy. Words
that fit the picture are read from the copy by our prompt writer; they are not the true ones, so a drawing led by them leaves the
original's way after a few steps. Two things bring it back:

  the forecast     network 2 (`promptrec.train.forecast`), trained on public pictures, tells the finished picture from the copy and the noise
  the correction   one linear map per step and per frequency ring, least squares (`follow`): it sees the state, the guess of the finished
                   picture, the copy, the noise, the forecast and what the words changed, and moves the state after every step

For fitting the correction no original is needed: public prompts are drawn once more, in the originals' own way (k-diffusion's linear
multistep, 50 steps), and every step is written down (`record`). A shorter way will not do: with 16 steps even the true words give another
picture. Then the same pictures are drawn as at use, from words read from their small copies (`follow`).

Tried first and kept for comparison (`train`): no words, but the generator itself with small trained matrices (LoRA) and the copy as an added
input, taught to answer like the generator with the true words. After 300 updates it knew far less about the true answers than words do.
Tried and taken out: a small network after the correction, trained on what is left on 80 drawings. It learned them by heart.

Commands (files under <work>/, every step can be interrupted and goes on where it was):

  record  --until N     N drawings with their small copies
  share   --data OLD               the recordings of the --work OLD for copies of another width; `copies` has to follow
  copies                           new small copies of the recorded drawings after `share` or a change of `enlarge`
  words   [--data IN]              prompts read from the small copies of the recorded drawings, or of IN/images/<id>.png
  pack    --out DIR                finished blocks of drawings as single files, to save them from this machine
  unpack  --data DIR               those blocks into the --work of a new machine
  train   --arm NAME --until N     N updates (--weights FILE: go on from saved averaged weights; --start FILE: begin with the averaged
                                   weights of a network trained on other drawings, --until 0 only takes them over)
  follow  --arm NAME --until N     the first N drawings again as at use: fits the correction after every step and writes down the states passed
  draw    --arm NAME --data IN --out OUT     pictures drawn from the small copies of IN/images/<id>.png and the seeds of IN/seeds.json
                                   (--plain: without the correction)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import time
from pathlib import Path as File

import numpy as np
import yaml

from promptrec.experiments.seed_test import fingerprint, write_json

CONFIG = "configs/small_copy.yaml"


# --------------------------------------------------------------------------
# pure helpers (tested on CPU)

def load_config(path) -> dict:
    """A settings file; `like: OTHER` takes over everything from another one except what stands here."""
    def over(a: dict, b: dict) -> dict:
        return {**a, **{k: over(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v for k, v in b.items()}}
    c = yaml.safe_load(File(path).read_text())
    return over(load_config(c.pop("like")), c) if "like" in c else c


def found(image, side: int, quality: int):
    """A small copy as it is found: side x side, JPEG."""
    from PIL import Image
    b = io.BytesIO()
    image.resize((side, side), Image.LANCZOS).save(b, "JPEG", quality=quality)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def small_copy(image, side: int, quality: int, enlarge=None):
    """The copy as it is found and enlarged again to the picture's size, by `enlarge` or by plain resampling."""
    from PIL import Image
    s = found(image, side, quality)
    big = enlarge(s) if enlarge else s
    return s, big if big.size == image.size else big.resize(image.size, Image.LANCZOS)


def enlarger(cfg: dict, device: str):
    """None for plain resampling, else the function that enlarges a small copy."""
    if cfg["enlarge"] == "plain":
        return None
    from promptrec.gen.enlarge import RealESRGAN
    return RealESRGAN.published(cfg["enlargers"][cfg["enlarge"]], device).enlarge


def originals_way(sigmas, n: int) -> tuple[list[float], list[float]]:
    """k-diffusion's n steps: the (fractional) training steps, and the noise levels with a 0 at the end."""
    t = np.linspace(len(sigmas) - 1, 0, n)
    return t.tolist(), np.r_[np.exp(np.interp(t, np.arange(len(sigmas)), np.log(np.asarray(sigmas)))), 0.0].tolist()


def lms_weights(levels: list[float], i: int, order: int) -> list[float]:
    """k-diffusion's linear multistep: how much the last `order` answers count in the step from level i to level i + 1."""
    from scipy.integrate import quad

    def one(j: int) -> float:
        def f(s: float) -> float:
            p = 1.0
            for k in range(order):
                if k != j:
                    p *= (s - levels[i - k]) / (levels[i - j] - levels[i - k])
            return p
        return quad(f, levels[i], levels[i + 1], epsrel=1e-4)[0]
    return [one(j) for j in range(order)]


def lms_step(x, answers: list, levels: list[float], i: int):
    """From level i to level i + 1 with the answers of up to four steps, the newest first."""
    return x + sum(w * a for w, a in zip(lms_weights(levels, i, len(answers)), answers, strict=True))


def at_hand(levels: list[float], k: int, state, after, clean, copies, noise, before, push, forecast):
    """What the correction sees after step k, four channels each: the state, the guess of the finished picture, the copy, the start noise, the
    guess before, the state before the step, what words change in the plain generator's answer, network 2's forecast of the finished picture.
    The states without their part of the known noise; zeros for what is missing."""
    import torch
    none = torch.zeros_like(state)
    return torch.cat([after - levels[k + 1] * noise, clean, copies, noise, before if k else none, state - levels[k] * noise if k else none,
                      none if push is None else push, none if forecast is None else forecast], 1)


def visits(k: int, n: int, seed: int) -> int:
    """Example k of a stream in which all n examples come once before any comes back."""
    return int(np.random.default_rng([seed, k // n]).permutation(n)[k % n])


# --------------------------------------------------------------------------
# the correction after every step

class Correction:
    """For every step and every ring of frequencies a real matrix: from what is `at_hand` after the step to what the state lacks. One matrix
    for a whole ring is a filter without direction or place."""

    def __init__(self, prior: float, size: int, device: str, maps: list | None = None):
        import torch
        self.prior, self.maps = prior, maps or []
        f = np.fft.fftfreq(size) * size
        ring = np.minimum(np.round(np.hypot(f[:, None], f[None])), size // 2).astype(int)
        self.rings = [torch.from_numpy(ring == r).to(device) for r in range(size // 2 + 1)]

    def fit(self, hand, lack) -> None:
        """Least squares over drawings and frequencies of a ring, as if `prior` frequencies more had shown that nothing is lacking."""
        import torch
        inputs, y, out = torch.fft.fft2(hand), torch.fft.fft2(lack), []
        for m in self.rings:
            a, b = inputs[:, :, m], y[:, :, m]
            g = torch.einsum("nav,nbv->ab", a, a.conj()).real.double().cpu()
            q = torch.einsum("nav,nbv->ab", b, a.conj()).real.double().cpu()
            g += torch.diag(torch.diagonal(g) * self.prior / (a.shape[0] * a.shape[2]) + 1e-9)
            out.append(torch.linalg.solve(g, q.T).T.float())
        self.maps.append(torch.stack(out))

    def __call__(self, k: int, hand):
        """What the state lacks after step k."""
        import torch
        inputs = torch.fft.fft2(hand)
        out = torch.zeros(len(inputs), self.maps[k].shape[1], *inputs.shape[2:], dtype=inputs.dtype, device=inputs.device)
        for matrix, m in zip(self.maps[k].to(inputs.device, inputs.dtype), self.rings, strict=True):
            out[:, :, m] = torch.einsum("ab,nbv->nav", matrix, inputs[:, :matrix.shape[1], m])              # older maps know fewer inputs
        return torch.fft.ifft2(out).real

    def save(self, file: File, about: dict) -> None:
        with open(file.with_suffix(".part"), "wb") as h:
            np.savez(h, about=json.dumps({**about, "steps": len(self.maps), "prior": self.prior}), **{f"map_{k}": m.numpy() for k, m in enumerate(self.maps)})
        os.replace(file.with_suffix(".part"), file)

    @classmethod
    def load(cls, file: File, size: int, device: str) -> tuple["Correction", dict]:
        import torch
        with np.load(file) as z:
            about = json.loads(str(z["about"]))
            return cls(about["prior"], size, device, [torch.from_numpy(z[f"map_{k}"]) for k in range(about["steps"])]), about


# --------------------------------------------------------------------------
# the network

class Redrawer:
    """The frozen generator, the published picture tokens, and what is trained: small matrices and the input for the copy."""

    def __init__(self, cfg: dict, base: dict, device: str, models: dict | None = None):
        import torch
        from peft import LoraConfig
        from promptrec.train.picture_tokens import Trainer
        self.cfg, self.base, self.device, self.copy = cfg, base, device, None
        self.t = Trainer({**base, "machine": {**base["machine"], "sizes": [{"gb": 0, "batch": cfg["train"]["micro"], "checkpointing": False}]}}, device, models)
        self.unet, self.dtype, self.power = self.t.unet, self.t.dtype, self.t.path.power
        self.steps, self.levels = originals_way(self.t.path.sigmas, cfg["steps"])
        self.t.net.requires_grad_(False)
        torch.manual_seed(cfg["train"]["seed"])
        n = cfg["network"]
        self.unet.add_adapter(LoraConfig(r=n["rank"], lora_alpha=n["rank"], init_lora_weights=True, target_modules=list(n["targets"])))
        self.t.net.requires_grad_(False)                # add_adapter leaves the picture tokens as they are; to be sure
        first = self.unet.conv_in
        self.copy_in = torch.nn.Conv2d(4, first.out_channels, 3, padding=1).to(device)
        torch.nn.init.zeros_(self.copy_in.weight)
        torch.nn.init.zeros_(self.copy_in.bias)
        first.register_forward_hook(lambda m, i, o: o if self.copy is None else o + self.copy_in(self.copy).to(o.dtype))
        for p in self.unet.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        self.trained = [p for p in self.unet.parameters() if p.requires_grad] + list(self.copy_in.parameters())
        self.on = True

    def lora(self, on: bool) -> None:
        if on != self.on:
            self.unet.enable_adapters() if on else self.unet.disable_adapters()
            for p in self.trained:                      # peft switches the training of its matrices together with their use
                p.requires_grad_(True)
            self.on = on

    def true_answer(self, x, level: float, step: float, words):
        """The plain generator's guided answer (noise) for states x in units of the noise level."""
        import torch
        self.lora(False)
        self.t.net.off()
        y = (torch.cat([x, x]) / (1 + level ** 2) ** 0.5).to(self.dtype).contiguous(memory_format=torch.channels_last)
        states = torch.cat([self.t.empty.expand(len(x), -1, -1), words])
        u, d = self.unet(y, torch.tensor(step, device=self.device), states).sample.float().chunk(2)
        return u + self.cfg["record"]["true_guidance"] * (d - u)

    def answer(self, seen, steps, tokens, copies):
        """Ours. `seen`: states as the generator gets them; `steps`: a training step each, or one for all (fractions allowed)."""
        import torch
        self.lora(True)
        self.copy = copies.float()
        self.t.net.use(tokens)
        try:
            y = seen.to(self.dtype).contiguous(memory_format=torch.channels_last)
            return self.unet(y, torch.as_tensor(steps, device=self.device), self.t.empty.expand(len(seen), -1, -1)).sample.float()
        finally:
            self.copy = None
            self.t.net.off()

    def look(self, images: list):
        import torch
        with torch.no_grad():
            return self.t.net.look(self.t.eye.features(self.t.eye.pixels(images)).float())

    def told(self, seen, step: float, words):
        """The plain generator's answers without words, and with the prompts `words` (pictures, prompts, tokens, width) on average."""
        import torch
        self.lora(False)
        self.t.net.off()
        n, m = words.shape[:2]
        states = torch.cat([self.t.empty[:, None].expand(n, 1, -1, -1).to(words), words], 1).flatten(0, 1)
        y = seen.repeat_interleave(m + 1, 0).to(self.dtype).contiguous(memory_format=torch.channels_last)
        d = self.unet(y, torch.tensor(step, device=self.device), states).sample.float().unflatten(0, (n, m + 1))
        return d[:, 0], d[:, 1:].mean(1)

    def leads(self, k: int, words) -> bool:
        """Whether words lead step k; if not, our network does."""
        return words is not None and k < self.cfg["words"]["steps"]

    def lead(self, x, k: int, tokens, copies, words):
        """The answer that leads step k from the states x, and what words change in the plain generator's (None if they do not lead)."""
        import torch
        seen, got = x / (1 + self.levels[k] ** 2) ** 0.5, []
        with torch.no_grad():
            for m in range(0, len(x), self.cfg["draw"]["batch"]):
                e = slice(m, m + self.cfg["draw"]["batch"])
                if self.leads(k, words):
                    u, d = self.told(seen[e], self.steps[k], words[e])
                    got.append((u + self.cfg["words"]["guidance"] * (d - u), d - u))
                else:
                    got.append((self.answer(seen[e], self.steps[k], tokens[e], copies[e]),))
        lead, push = [torch.cat(v) for v in zip(*got)] + [None] * (2 - len(got[0]))
        return lead, push

    def draw(self, noise, tokens, copies, words=None, fix=None, see=None, at=None, forecast=None):
        """From start noises to latents with the originals' sampler; fix(step, what is at hand) moves the state after every step. `follow`
        fits it on the way: see(k, state before the step, answer, state after it, what is at hand, what words change) comes before the
        correction of step k is used, see(k, state, guess, answers) after it. `at`: (step, state, guess, answers) to go on from."""
        first, x, before, answers = at or (0, noise * self.levels[0], None, [])
        for k in range(first, len(self.steps)):
            s = self.levels[k]
            lead, push = self.lead(x, k, tokens, copies, words)
            answers = [lead] + answers[:3]
            clean, after = x - s * lead, lms_step(x, answers, self.levels, k)
            if fix:
                hand = at_hand(self.levels, k, x, after, clean, copies, noise, before, push, forecast)
                if see:
                    see(k, x, lead, after, hand, push)
                after = after + fix(k, hand)
            x, before = after, clean
            if see:
                see(k, x, before, answers)
        return x


class Pictures:
    """Between latents and pictures."""

    def __init__(self, base: dict, device: str, vae=None):
        from promptrec.gen.seed_search import load_encoder
        self.scale, self.device = base["latent_scale"], device
        self.vae = vae or load_encoder(yaml.safe_load(File(base["seed_config"]).read_text()), device)

    def decode(self, z) -> list:
        import torch
        from PIL import Image
        out = []
        for a in z:
            with torch.no_grad():
                y = self.vae.decode((a[None] / self.scale).to(self.vae.dtype)).sample[0].float()
            out.append(Image.fromarray(((y / 2 + 0.5).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()))
        return out

    def encode(self, images: list):
        import torch
        x = torch.stack([torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1) for im in images]).to(self.device).float() / 127.5 - 1
        with torch.no_grad():
            return torch.cat([self.vae.encode(a[None].to(self.vae.dtype)).latent_dist.mean.float() for a in x]) * self.scale


class Writer:
    """Prompts read from small copies: what our trained prompt writer writes, then a plain caption (the joined candidates of `live_demo`)."""

    def __init__(self, cfg: dict, adapter: File | None, device: str):
        from promptrec.vlm.propose import Proposer
        self.c, self.demo = cfg["words"], yaml.safe_load(File(cfg["words"]["demo"]).read_text())
        self.vlm = yaml.safe_load(File(self.demo["proposer"]["config"]).read_text())["vlm"]
        where = {"dir": str(adapter)} if adapter else {k: self.c["adapter"][k] for k in ("repo", "path", "revision")}
        self.prop = Proposer({**self.vlm, "adapter": where, "merge_adapter": False}, device)

    def __call__(self, images: list, seed: int) -> list[list[str]]:
        from promptrec.experiments.recreate_test import dedup_items
        n = self.c["number"]
        many = [im for im in images for _ in range(n)]
        ours = [dedup_items(t) for t in self.prop.sample_each(many, seed, self.demo["trained"]["sampling"]["temperature"])]
        with self.prop.adapter_off():
            plain = self.prop.sample_each(many, seed + 1, self.vlm["temperature"])
        both = [self.demo["joiner"].join(t for t in pair if t) for pair in zip(ours, plain)]
        return [both[k:k + n] for k in range(0, len(both), n)]


# --------------------------------------------------------------------------
# commands

ARRAYS = ("seen", "answer", "end", "copy", "tokens")


def recorded(work: File) -> tuple[dict, dict]:
    state = json.loads((work / "record.json").read_text())
    return state, {n: np.load(work / f"record_{n}.npy", mmap_mode="r") for n in ARRAYS}


def by_people(rows: list[dict], cfg: dict) -> dict[str, list[dict]]:
    """Whole users drawn by lot, so that nobody is on two sides: `record`, the drawings that are written down (one of each user first,
    then a second one, ...; the first `train.hold` users, whose drawings are held out, give one only); `aside`, pictures on which
    network 2's errors are looked at; `learn`, the pictures it learns from, in the order of the rows."""
    c, hold = cfg["record"], cfg["train"]["hold"]
    if any("user" not in r for r in rows):
        raise SystemExit("rows.json does not say whose the pictures are: delete it and run `promptrec.train.picture_tokens rows` again")
    users = sorted({r["user"] for r in rows})
    lot = [users[k] for k in np.random.default_rng([c["seed"], 1]).permutation(len(users))]
    of = {u: [] for u in users}
    for r in rows:
        of[r["user"]].append(r)
    first, most = lot[:c["people"]], max(len(v) for v in of.values())
    record = [of[u][k] for k in range(most) for m, u in enumerate(first) if k < len(of[u]) and not (k and m < hold)]
    aside, n = [], cfg["forecast"]["held"]
    for u in lot[c["people"]:]:
        if len(aside) >= n:
            break
        aside += of[u]
    apart = {r["user"] for r in record + aside} | set(first)
    return {"record": record, "aside": aside[:n], "learn": [r for r in rows if r["user"] not in apart]}


def cmd_record(cfg: dict, base: dict, work: File, a, models: dict | None = None, vae=None) -> None:
    import torch
    from promptrec.train.noise_reader import noise_of
    from promptrec.train.picture_tokens import read_rows
    c, cc = cfg["record"], cfg["copy"]
    rows = by_people([r for r in read_rows(work) if r["part"] == cfg["rows"]], cfg)["record"][:a.room]
    made, f, size, k_steps = fingerprint(c, cfg["steps"], cc, base["generator"], base["start"], [r["image_id"] for r in rows]), work / "record.json", base["latent"], cfg["steps"]
    state = json.loads(f.read_text()) if f.exists() else None
    if state and state["made_from"] != made:
        raise SystemExit(f"{f} was made with other settings: use another --work")
    if state and (state.get("enlarge", "plain") != cfg["enlarge"] or "copies" in state):
        raise SystemExit(f"the copies of {f} were enlarged in another way: run `copies` first")
    if state and state["done"] >= min(a.until, len(rows)):
        return
    net = Redrawer(cfg, base, a.device, models)
    net.lora(False)
    pics, wide = Pictures(base, a.device, vae), net.t.net.look(net.t.eye.features(net.t.eye.pixels([_blank()])).float()).shape[1:]
    shapes = {"seen": (len(rows), k_steps, 4, size, size), "answer": (len(rows), k_steps, 4, size, size), "end": (len(rows), 4, size, size),
              "copy": (len(rows), cc["versions"], 4, size, size), "tokens": (len(rows), cc["versions"], *wide)}
    if state is None:
        for n in ARRAYS:
            np.lib.format.open_memmap(work / f"record_{n}.npy", "w+", np.float16, shapes[n]).flush()
        state = {"made_from": made, "enlarge": cfg["enlarge"], "side": cc["side"], "done": 0}
    out, t0, first, enlarge = {n: np.load(work / f"record_{n}.npy", mmap_mode="r+") for n in ARRAYS}, time.time(), state["done"], enlarger(cfg, a.device)
    for k in range(first, min(a.until, len(rows)), c["batch"]):
        some = rows[k:k + c["batch"]]
        x = torch.from_numpy(np.stack([noise_of(r["seed"], (4, size, size)) for r in some]).astype(np.float32)).to(a.device) * net.levels[0]
        words, answers = net.t.states([r["prompt"] for r in some]), []
        with torch.no_grad():
            for j, (t, s) in enumerate(zip(net.steps, net.levels)):
                answers = [net.true_answer(x, s, t, words)] + answers[:3]
                out["seen"][k:k + len(some), j] = (x / (1 + s ** 2) ** 0.5).cpu().numpy()
                out["answer"][k:k + len(some), j] = answers[0].cpu().numpy()
                x = lms_step(x, answers, net.levels, j)
        out["end"][k:k + len(some)] = x.cpu().numpy()
        images = pics.decode(x)
        write_copies(cfg, net, pics, enlarge, images, out, k)
        for m in out.values():
            m.flush()
        state["done"] = k + len(some)
        write_json(f, state)
        if (k // c["batch"]) % 5 == 0 or k + len(some) >= min(a.until, len(rows)):
            if a.show and k == first:
                images[0].save(work / "record_first.png")
            print(f"{k + len(some)} pictures recorded, {(time.time() - t0) / (k + len(some) - first):.2f} s each", flush=True)


def kinds(cfg: dict, k: int, n: int, again: bool = False) -> list[list[tuple[int, int]]]:
    """Side and JPEG quality of the small copies of drawings k to k + n (one batch of `record`), for every version. `again`: made by `copies`."""
    cc, seed = cfg["copy"], cfg["record"]["seed"]
    rng = np.random.default_rng([seed, 1, k] if again else [seed, k])
    pick = lambda r: int(rng.integers(r[0], r[1] + 1))                                        # noqa: E731
    return [[(pick(cc["side"]), pick(cc["quality"])) for _ in range(n)] for _ in range(cc["versions"])]


def write_copies(cfg: dict, net: Redrawer, pics: "Pictures", enlarge, images: list, out: dict, k: int, again: bool = False) -> None:
    """The small copies of drawings k, k + 1, ... as the network gets them: latents and picture tokens."""
    for v, some in enumerate(kinds(cfg, k, len(images), again)):
        seen = [small_copy(im, *q, enlarge)[1] for im, q in zip(images, some, strict=True)]
        out["copy"][k:k + len(images), v] = pics.encode(seen).cpu().numpy()
        out["tokens"][k:k + len(images), v] = net.look(seen).cpu().numpy()


def cmd_share(cfg: dict, base: dict, work: File, a) -> None:
    """The recordings of a.data in a folder of their own, for copies of another width: the drawings are links, `copies` makes the copies."""
    f = work / "record.json"
    if f.exists():
        return
    state, _ = recorded(a.data)
    if "side" not in state or "copies" in state:
        raise SystemExit(f"{a.data}: recorded before the width was written down, or its copies are half done")
    for n in ARRAYS:
        old, new = (a.data / f"record_{n}.npy").resolve(), work / f"record_{n}.npy"
        new.unlink(missing_ok=True)
        if n in ("copy", "tokens"):
            shutil.copyfile(old, new)
        else:
            new.symlink_to(old)
    write_json(f, {**state, "made_from": fingerprint(state["made_from"], cfg["copy"])})


def copies_of(cfg: dict, pictures: bool) -> str:
    """The copies an answer was made from, the config's for pictures of a folder or for the recorded drawings. Written beside every answer, so that
    answers for copies of different widths are never put together."""
    return json.dumps(cfg["test_copy"] if pictures else cfg["copy"]["side"], sort_keys=True)


def words_made(cfg: dict, of) -> str:
    """What prompts came from: how they were written, and the copies they were read from."""
    return fingerprint({k: cfg["words"][k] for k in ("demo", "adapter", "number", "seed")}, cfg["enlarge"], of)


def width_fits(cfg: dict, state: dict, work: File) -> None:
    if state.get("side", cfg["copy"]["side"]) != cfg["copy"]["side"] or "copies" in state:
        raise SystemExit(f"the copies in {work} are {state.get('side')} wide or half done, the config says {cfg['copy']['side']}: run `copies` first")


def cmd_copies(cfg: dict, base: dict, work: File, a, models: dict | None = None, vae=None) -> None:
    """New small copies of all recorded drawings, as wide and enlarged as the config says now; the drawings stay."""
    import torch
    f, c = work / "record.json", cfg["record"]
    state, data = recorded(work)
    kind = {"enlarge": cfg["enlarge"], "side": cfg["copy"]["side"]}
    if {"enlarge": state.get("enlarge", "plain"), "side": state.get("side", kind["side"])} == kind and "copies" not in state:
        return
    if {**kind, **{m: v for m, v in state.get("copies", kind).items() if m != "done"}} != kind:
        raise SystemExit(f"{f}: copies of another kind are half done, finish them first")
    net, pics, enlarge, n = Redrawer(cfg, base, a.device, models), Pictures(base, a.device, vae), enlarger(cfg, a.device), state["done"]
    net.lora(False)
    out, t0, first = {m: np.load(work / f"record_{m}.npy", mmap_mode="r+") for m in ("copy", "tokens")}, time.time(), state.get("copies", {"done": 0})["done"]
    for k in range(first, n, c["batch"]):
        e = min(k + c["batch"], n)
        images = pics.decode(torch.from_numpy(data["end"][k:e].astype(np.float32)).to(a.device))
        write_copies(cfg, net, pics, enlarge, images, out, k, again=True)
        for m in out.values():
            m.flush()
        state["copies"] = {**kind, "done": e}
        write_json(f, state)
        if (k // c["batch"]) % 5 == 0 or e == n:
            print(f"{e} pictures copied again, {(time.time() - t0) / (e - first):.2f} s each", flush=True)
    del state["copies"]
    write_json(f, {**state, **kind, "recopied": True})


def cmd_words(cfg: dict, base: dict, work: File, a, writer=None, vae=None) -> None:
    """Prompts read from the small copies of the recorded drawings (WORK/words.json), or of the pictures in IN (IN/words.json)."""
    import torch
    from PIL import Image
    c = cfg["words"]
    if a.data:
        f, ids = a.data / "words.json", [p.stem for p in sorted((a.data / "images").glob("*.png"))][:a.room]
    else:
        rec, data = recorded(work)
        width_fits(cfg, rec, work)
        f, ids = work / "words.json", [str(k) for k in range(min(a.until, rec["done"]) if a.until else rec["done"])]
    made = words_made(cfg, cfg["test_copy"] if a.data else rec["made_from"])
    state = json.loads(f.read_text()) if f.exists() else {"made_from": made, "prompts": {}}
    if state["made_from"] != made:
        raise SystemExit(f"{f} was made with other settings")
    todo = [i for i in ids if i not in state["prompts"]]
    if not todo:
        return
    writer, t0 = writer or Writer(cfg, a.adapter, a.device), time.time()
    pics, enlarge = None if a.data else Pictures(base, a.device, vae), enlarger(cfg, a.device) if a.data else None
    for k in range(0, len(todo), c["batch"]):
        some = todo[k:k + c["batch"]]
        if a.data:
            images = [small_copy(Image.open(a.data / "images" / f"{i}.png").convert("RGB"), cfg["test_copy"]["side"], cfg["test_copy"]["quality"], enlarge)[1] for i in some]
        else:                                                                                 # the copy went through the generator's own space, the prompt writer does not mind
            images = pics.decode(torch.from_numpy(np.stack([data["copy"][int(i), 0] for i in some]).astype(np.float32)).to(a.device))
        state["prompts"].update(zip(some, writer(images, int(fingerprint(some[0], c["seed"]), 16) % 2 ** 31), strict=True))
        write_json(f, state)
        print(f"{k + len(some)} pictures put into words, {(time.time() - t0) / (k + len(some)):.2f} s each", flush=True)


def states_of(net: Redrawer, file: File, ids: list[str]):
    """The generator's reading of the prompts written for these pictures: (pictures, prompts, tokens, width)."""
    import torch
    prompts = json.loads(file.read_text())["prompts"]
    with torch.no_grad():
        return torch.stack([net.t.states(prompts[i][:net.cfg["words"]["use"]]) for i in ids])


def cmd_pack(cfg: dict, base: dict, work: File, a, models: dict | None = None) -> None:
    """Every full block of recorded drawings as one file in --out, so that it can be kept away from a machine that may vanish."""
    state, data = recorded(work)
    if "copies" in state:
        raise SystemExit("the copies are being made again: finish `copies` first")
    size = cfg["block"]
    a.out.mkdir(parents=True, exist_ok=True)
    for k in range(0, state["done"] // size * size, size):
        f = a.out / f"block_{k:05d}.npz"
        if f.exists():
            continue
        about = {"made_from": state["made_from"], "enlarge": state.get("enlarge", "plain"), **({"side": state["side"]} if "side" in state else {}), "first": k, "room": len(data["end"]), "drawings": size}
        with open(f.with_suffix(".part"), "wb") as h:
            np.savez(h, about=json.dumps(about), **{n: np.asarray(data[n][k:k + size]) for n in ARRAYS})
        os.replace(f.with_suffix(".part"), f)
        print(f"{k + size} pictures packed", flush=True)


def cmd_unpack(cfg: dict, base: dict, work: File, a, models: dict | None = None) -> None:
    """The blocks in --data back into --work, on a new machine; `record` goes on after them."""
    f = work / "record.json"
    state = json.loads(f.read_text()) if f.exists() else None
    for b in sorted(a.data.glob("block_*.npz")):
        with np.load(b) as z:
            about = json.loads(str(z["about"]))
            if state is None:
                state = {"made_from": about["made_from"], "enlarge": about["enlarge"], **({"side": about["side"]} if "side" in about else {}), "done": 0}
                for n in ARRAYS:
                    np.lib.format.open_memmap(work / f"record_{n}.npy", "w+", np.float16, (about["room"], *z[n].shape[1:])).flush()
            if (about["made_from"], about["enlarge"], about.get("side")) != (state["made_from"], state.get("enlarge", "plain"), state.get("side")):
                raise SystemExit(f"{b} belongs to other recordings")
            k, done, e = about["first"], state["done"], about["first"] + about["drawings"]
            if e <= done:
                continue
            if k != done:
                raise SystemExit(f"{b} starts at drawing {k}, but {done} are there: a block is missing")
            for n in ARRAYS:
                m = np.load(work / f"record_{n}.npy", mmap_mode="r+")
                m[k:e] = z[n]
                m.flush()
        state["done"] = e
        write_json(f, state)
    print(f"{state['done'] if state else 0} pictures unpacked", flush=True)


def _blank():
    from PIL import Image
    return Image.new("RGB", (512, 512))


def cmd_train(cfg: dict, base: dict, work: File, a, models: dict | None = None) -> None:
    import torch
    from promptrec.gen.known_noise import blur
    from promptrec.train.picture_tokens import Averages, lr_at
    arm, c = cfg["arms"][a.arm], {**cfg["train"], **cfg["arms"][a.arm].get("train", {}), "updates": a.total}
    if arm["goal"] == "none":
        raise SystemExit(f"{a.arm} stands for the published parts, there is nothing to train")
    rec, data = recorded(work)
    if rec.get("enlarge", "plain") != cfg["enlarge"] or "copies" in rec:
        raise SystemExit("the recorded copies were enlarged in another way: run `copies` first")
    out = work / "arms" / a.arm
    out.mkdir(parents=True, exist_ok=True)
    f, made, state = out / "state.pt", fingerprint(c, arm, cfg["network"], rec["made_from"], cfg["enlarge"], cfg["words"]["steps"]), None
    if f.exists():
        state = torch.load(f, map_location="cpu")
        if state["made_from"] != made:
            raise SystemExit(f"{f} was made with other settings: use another --work or arm name")
        if state["update"] >= a.until:
            return
        a.start = None
    elif a.weights:                                                                          # only the averaged weights were saved from a lost machine
        state = torch.load(a.weights, map_location="cpu")
        if state["made_from"] != made:
            raise SystemExit(f"{a.weights} was made with other settings")
    net = Redrawer(cfg, base, a.device, models)
    params = net.trained
    added = list(net.copy_in.parameters())
    opt = torch.optim.AdamW([{"params": params[:-len(added)], "times": 1.0}, {"params": added, "times": float(c["copy_lr"])}], lr=c["lr"],
                            betas=tuple(c["adam_betas"]), weight_decay=c["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=net.dtype == torch.float16, init_scale=c["init_scale"])
    avg, update, log, fresh, begun = Averages(params, c["average"]), 0, [], None, state and state.get("begun")
    if a.start and not state:                                                                 # a network trained on other drawings, its count starts anew
        other = torch.load(a.start, map_location="cpu")
        with torch.no_grad():
            for p, v in zip(params, other["average"], strict=True):
                p.copy_(v)
        avg, begun = Averages(params, c["average"]), [other["made_from"], other["update"]]
        print(f"resumed from {a.start}, trained elsewhere for {other['update']} updates", flush=True)
    if state:
        whole = "opt" in state
        with torch.no_grad():
            for p, v in zip(params, state["params" if whole else "average"], strict=True):
                p.copy_(v)
        update, log = state["update"], state["log"]
        avg.p, avg.n, fresh = [v.to(a.device, torch.float32, copy=True) for v in state["average"]], state.get("average_n", update), state.get("fresh")
        if whole:
            opt.load_state_dict(state["opt"])
            scaler.load_state_dict(state["scaler"])
        else:
            fresh = update                                                                    # the optimizer starts anew: warm up once more
        print(f"resumed at update {update}{'' if whole else ' from the averaged weights'}", flush=True)

    def save() -> None:
        tmp = f.with_name("state.pt.part")
        torch.save({"made_from": made, "enlarge": cfg["enlarge"], "params": [p.detach().cpu() for p in params], "average": [p.cpu() for p in avg.p], "average_n": avg.n,
                    "opt": opt.state_dict(), "scaler": scaler.state_dict(), "update": update, "log": log, "fresh": fresh, "begun": begun}, tmp)
        os.replace(tmp, f)
        write_json(out / "log.json", log)

    lead, dev, held = list(range(cfg["words"]["steps"], cfg["steps"])), a.device, c["hold"]      # words lead the steps before; the first drawings are never trained on
    n = rec["done"] - held
    if not lead:
        raise SystemExit("words lead all steps, no step is left for the network")
    if n < 1:
        raise SystemExit(f"{rec['done']} drawings recorded, the first {held} are held out: record more")
    follow = json.loads((out / "follow.json").read_text()) if (out / "follow.json").exists() else {"n": 0}
    own = {m: np.load(out / f"follow_{m}.npy", mmap_mode="r") for m in ("seen", "answer")} if follow["n"] else {}
    on = lambda name, idx: torch.from_numpy(np.stack([data[name][i] for i in idx]).astype(np.float32)).to(dev)      # noqa: E731

    def error(d, steps):
        """An error in step j of the drawing counts by what it does to the finished picture (the length of the step, and per frequency how much
        of a picture is visible at its level), but not the whole way: divided by the root mean square of these weights, because later steps
        can correct earlier ones and the fine detail is made by the late, light steps."""
        if arm["goal"] != "replay":
            return (d ** 2).mean((1, 2, 3))
        w = torch.stack([(net.levels[j] - net.levels[j + 1]) * (net.power / (net.power + net.levels[j] ** 2)).sqrt() for j in steps])
        return (blur(d, w) ** 2).mean((1, 2, 3)) / (w ** 2).mean((1, 2, 3)) ** 0.5

    def check() -> None:
        """The same error on the held-out drawings, early and late steps apart."""
        e, got = [(i, j) for i in range(held) for j in lead[i % c["hold_every"]::c["hold_every"]]], []
        with torch.no_grad():
            for m in range(0, len(e), c["micro"]):
                some = e[m:m + c["micro"]]
                steps, v = [j for _, j in some], [(i, 0) for i, _ in some]
                d = net.answer(on("seen", some), [net.steps[j] for j in steps], on("tokens", v), on("copy", v)) - on("answer", some)
                got += zip(steps, error(d, steps).tolist())
        early, late = ([x for j, x in got if (net.steps[j] < c["late"]) == is_late] or [float("nan")] for is_late in (False, True))
        log.append([update, "held", float(np.mean(early)), float(np.mean(late))])
        print(f"{a.arm} update {update}, held-out drawings: error in early steps {np.mean(early):.5f}, in late steps {np.mean(late):.5f}", flush=True)
    if not update and held and arm["goal"] == "replay":
        check()
    t0, losses, first, bad = time.time(), [], update, 0
    while update < min(a.until, a.total):
        again = 1.0 if fresh is None else min(1.0, (update - fresh + 1) / c["warmup"])
        for g in opt.param_groups:
            g["lr"] = lr_at(update, c) * g["times"] * again
        for m in range(0, c["size"], c["micro"]):
            e = [update * c["size"] + m + j for j in range(c["micro"])]
            rng = np.random.default_rng([c["seed"], 7, e[0]])
            at = [(held + i, lead[j]) for i, j in (divmod(visits(j, n * len(lead), c["seed"]), len(lead)) for j in e)]        # (picture, step) of the recordings
            mine = [i < follow["n"] and rng.random() < c["own_share"] for i, _ in at]        # a state of our own drawing instead of the recorded one
            versions = [(i, 0 if m else int(rng.integers(cfg["copy"]["versions"]))) for (i, _), m in zip(at, mine)]
            tokens, copies = on("tokens", versions), on("copy", versions)
            if arm["goal"] == "replay":
                steps = [j for _, j in at]
                times = [net.steps[j] for j in steps]
                seen, aim = (torch.from_numpy(np.stack([(own if m else data)[name][i] for i, m in zip(at, mine)]).astype(np.float32)).to(dev) for name in ("seen", "answer"))
            else:                                                                             # the usual training: fresh noise on the finished picture
                steps = times = [int(v) for v in rng.integers(1, len(net.t.path.sigmas), len(e))]
                s = torch.tensor([net.t.path.sigma(t) for t in times], device=dev)[:, None, None, None]
                aim = torch.from_numpy(rng.standard_normal((len(e), *data["end"].shape[1:])).astype(np.float32)).to(dev)
                seen = (on("end", [i for i, _ in at]) + s * aim) / (1 + s ** 2).sqrt()
            l = error(net.answer(seen, times, tokens, copies) - aim, steps)
            if not torch.isfinite(l).all():
                bad += 1
                if bad > c["max_bad"]:
                    raise SystemExit(f"update {update}: {bad} losses were not finite")
                l = torch.nan_to_num(l.detach(), 0.0, 0.0, 0.0) * 0 + sum((p * 0).sum() for p in params)
            scaler.scale(l.mean() * c["micro"] / c["size"]).backward()
            losses.append(float(l.detach().mean()))
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, c["max_grad_norm"])
        scaler.step(opt)
        scaler.update()
        opt.zero_grad()
        avg.update(params)
        update += 1
        if update % c["log_every"] == 0:
            part = losses[-c["log_every"] * (c["size"] // c["micro"]):]
            log.append([update, float(np.mean(part)), float(np.median(part))])
            print(f"{a.arm} update {update}/{a.total}, {(time.time() - t0) / ((update - first) * c['size']):.3f} s an example, loss {np.mean(part):.5f} (median {np.median(part):.5f}), "
                  f"{n} drawings, left out {bad}", flush=True)
        if update % c["save_every"] == 0:
            if held and arm["goal"] == "replay":
                check()
            save()
    save()


def cmd_follow(cfg: dict, base: dict, work: File, a, models: dict | None = None) -> None:
    """The recorded pictures drawn again by our own network, all side by side, from the same start noise. After every step the correction
    of this step is fitted on where the drawings are and where the recorded ones were, and moves them; the held-out drawings are moved
    but never fitted on. Written down as well: the states passed, the answer given there, what words changed in it, and the answer that
    leads back to the recorded guess of the finished picture. Training on them teaches a network to correct such errors. A later call
    with newer weights replaces all.

    `--noise other` fits the control: every drawing starts from the noise of another seed. The way it is moved back to is the recorded one
    with this noise in the place of the right one, so it begins at the other noise and still ends at the recorded picture."""
    import torch
    from promptrec.train.noise_reader import noise_of
    rec, data = recorded(work)
    width_fits(cfg, rec, work)
    c, out, held, n = cfg["follow"], corrected_in(cfg, work, a), cfg["train"]["hold"], min(a.until, rec["done"])
    if n <= held:
        raise SystemExit(f"the first {held} drawings are held out: --until must be larger")
    out.mkdir(parents=True, exist_ok=True)
    saved, f, part = weights_of(cfg, work, a.arm), out / "follow.json", out / "follow_part.pt"
    told, (forecast, source) = cfg["words"]["steps"] and json.loads((work / "words.json").read_text()), forecasts(work, a.forecast, [str(k) for k in range(n)], a.device, copies_of(cfg, False))
    made = {"by": fingerprint(saved and [saved["made_from"], saved["update"], saved.get("begun")], rec["made_from"], n, c["prior"], held, told and [cfg["words"], told["made_from"]], *([source] if source else []),
                                *([["other noise", a.other_seed]] if a.noise == "other" else [])),
            "update": saved["update"] if saved else 0, "n": n}
    if f.exists() and json.loads(f.read_text()) == made:
        return
    f.unlink(missing_ok=True)
    net = Redrawer(cfg, base, a.device, models)
    if saved:
        load_average(net, saved)
    own = {m: np.lib.format.open_memmap(out / f"follow_{m}.npy", "w+" if not (out / f"follow_{m}.npy").exists() else "r+", np.float16, data["seen"].shape) for m in ("seen", "answer", "lead", "push")}
    on = lambda x: torch.from_numpy(np.asarray(x, dtype=np.float32)).to(a.device)                        # noqa: E731
    levels = net.levels
    noise, copies, tokens, end = on(data["seen"][:n, 0]) * (1 + levels[0] ** 2) ** 0.5 / levels[0], on(data["copy"][:n, 0]), on(data["tokens"][:n, 0]), on(data["end"][:n])
    turn = 0 * noise if a.noise == "seed" else on(np.stack([noise_of(a.other_seed + 1 + k, tuple(noise.shape[1:])) for k in range(n)])) - noise
    noise = noise + turn
    state = lambda k: on(data["seen"][:n, k]) * (1 + levels[k] ** 2) ** 0.5 + levels[k] * turn if k < len(net.steps) else end          # noqa: E731

    def wrong(x, true, s: float) -> str:
        """How far the held-out drawings are from the recorded ones: at the end as a share of the picture's variance, before in units of the noise."""
        d = ((x[:held] - true[:held]) ** 2).mean((1, 2, 3))
        return f"{float((d.sqrt() / s).mean() if s else (d / true[:held].var((1, 2, 3))).mean()):.3f}" if held else "-"
    fix, at = Correction(c["prior"], base["latent"], a.device), None
    if part.exists():
        p = torch.load(part, map_location="cpu")
        if p["made"] == made:
            fix.maps, at = p["maps"], (len(p["maps"]), p["x"].to(a.device), p["before"].to(a.device), [v.to(a.device) for v in p["answers"]])
    t0, was = time.time(), None

    def see(k: int, x, second, third, hand=None, push=None) -> None:
        nonlocal was
        s, goal = levels[k], state(k + 1)
        if hand is not None:                                                                  # after the step, before its correction: x, the answer, the state after
            own["seen"][:n, k], own["answer"][:n, k] = (x / (1 + s ** 2) ** 0.5).cpu().numpy(), ((x - state(k)) / s + on(data["answer"][:n, k]) + turn).cpu().numpy()
            own["lead"][:n, k] = second.cpu().numpy()
            own["push"][:n, k] = 0 if push is None else push.cpu().numpy()
            was = wrong(third, goal, levels[k + 1])
            fix.fit(hand[held:], (goal - third)[held:])
        elif (k + 1) % c["save_every"] == 0 or k + 1 == len(net.steps):                        # corrected: x, the guess, the answers so far
            for m in own.values():
                m.flush()
            torch.save({"made": made, "maps": fix.maps, "x": x.cpu(), "before": second.cpu(), "answers": [v.cpu() for v in third]}, part.with_suffix(".tmp"))
            os.replace(part.with_suffix(".tmp"), part)
            print(f"{n} pictures followed to step {k + 1}, noise level {levels[k + 1]:.2f}: held-out drawings wrong by {was}, corrected {wrong(x, goal, levels[k + 1])}, {time.time() - t0:.0f} s", flush=True)
    net.draw(noise, tokens, copies, states_of(net, work / "words.json", [str(k) for k in range(n)]) if told else None, fix, see, at, forecast)
    fix.save(out / "correction.npz", {**made, "enlarge": cfg["enlarge"], "words": [cfg["words"][m] for m in ("steps", "use")], "forecast": source, "side": cfg["copy"]["side"]})
    write_json(f, made)
    part.unlink()


def corrected_in(cfg: dict, work: File, a) -> File:
    """The folder of the correction: the arm's own, or a second one for the control that starts from another noise."""
    if a.noise == "other" and a.forecast and cfg["forecast"]["arms"][a.forecast]["noise"]:
        raise SystemExit(f"the forecasts of `{a.forecast}` were told from the right noise: the control needs the arm that never saw it")
    return work / "arms" / (a.arm if a.noise == "seed" else f"{a.arm}_other_noise")


def forecasts(folder: File, arm: str | None, ids: list[str], device: str, copies: str):
    """What network 2 (`promptrec.train.forecast`) told of the finished pictures, in this order, and what it came from; None, None without `arm`.
    `copies`: those it has to have seen (`copies_of`)."""
    import torch
    if not arm:
        return None, None
    with np.load(folder / f"forecast_{arm}.npz") as z:
        if (seen := str(z["copies"]) if "copies" in z else "unknown") != copies:
            raise SystemExit(f"{folder}/forecast_{arm}.npz was told from copies {seen}, the config says {copies}: run `tell` again")
        place = {str(i): k for k, i in enumerate(z["ids"])}
        return torch.from_numpy(z["latents"][[place[i] for i in ids]].astype(np.float32)).to(device), str(z["by"])


def covers(about: dict, side: int) -> bool:
    """Whether a correction was fitted on copies as wide as this."""
    return "side" in about and about["side"][0] <= side <= about["side"][1]


def weights_of(cfg: dict, work: File, arm: str) -> dict | None:
    """The state of a trained arm; None for the arm that stands for the published parts as they are."""
    import torch
    return None if cfg["arms"][arm]["goal"] == "none" else torch.load(work / "arms" / arm / "state.pt", map_location="cpu")


def load_average(net: Redrawer, saved: dict) -> None:
    import torch
    with torch.no_grad():
        for p, v in zip(net.trained, saved["average"], strict=True):
            p.copy_(v)


def cmd_draw(cfg: dict, base: dict, work: File, a, models: dict | None = None, vae=None) -> None:
    """OUT/<name>/<id>.png for every picture of IN, from its small copy and the noise of its seed (or of another one)."""
    import torch
    from PIL import Image
    from promptrec.train.noise_reader import noise_of
    seeds, size = json.loads((a.seeds or a.data / "seeds.json").read_text()), base["latent"]
    ids = [i for i in sorted(seeds) if not a.only or any(i.startswith(p) for p in a.only.split(","))][:a.room]
    folder, where, t = a.out / a.name, a.arm and corrected_in(cfg, work, a), cfg["test_copy"]
    folder.mkdir(parents=True, exist_ok=True)
    saved, fix, (forecast, source) = weights_of(cfg, work, a.arm) if a.arm else None, None, forecasts(a.data, a.forecast, ids, "cpu", copies_of(cfg, True))
    if a.arm and not a.plain:
        fix, about = Correction.load(where / "correction.npz", size, a.device)
        if (about["update"], about["enlarge"], about["words"], about.get("forecast")) != (saved["update"] if saved else 0, cfg["enlarge"], [cfg["words"][m] for m in ("steps", "use")], source):
            raise SystemExit(f"the correction of {a.arm} was fitted at update {about['update']}, [steps led by words, prompts] {about['words']}, forecasts {about.get('forecast')}: run `follow` first, or draw with --plain")
        if not covers(about, t["side"]):
            raise SystemExit(f"the correction of {a.arm} was fitted on copies {about.get('side')} wide, these are {t['side']}")
    if saved and saved["enlarge"] != cfg["enlarge"]:
        raise SystemExit(f"{a.arm} was trained with copies enlarged by `{saved['enlarge']}`, the config says `{cfg['enlarge']}`")
    told = cfg["words"]["steps"] and json.loads((a.data / "words.json").read_text())
    if told and told["made_from"] != words_made(cfg, t):
        raise SystemExit(f"{a.data}/words.json was not read from copies like these ({t}) with these settings: run `words` in a folder of their own")
    made = fingerprint(cfg["enlarge"], a.arm, told and [cfg["words"], told], saved and [saved["made_from"], saved["update"]], {i: seeds[i] for i in ids}, a.noise == "other" and a.other_seed, about["by"] if fix else cfg["steps"], cfg["test_copy"])
    if (folder / "made.json").exists() and json.loads((folder / "made.json").read_text())["made_from"] != made:
        raise SystemExit(f"{folder} holds pictures from other weights, seeds or settings: use another --name")
    write_json(folder / "made.json", {"made_from": made, "arm": a.arm, "update": saved and saved["update"], "noise": a.noise, "corrected": bool(fix), "forecast": source, "copies": t, "seeds": (a.seeds or a.data / "seeds.json").name})
    todo = [i for i in ids if not (folder / f"{i}.png").exists()]
    if not todo:
        return
    net, pics, enlarge = Redrawer(cfg, base, a.device, models), Pictures(base, a.device, vae), enlarger(cfg, a.device)
    if saved:
        load_average(net, saved)
    for k in range(0, len(todo), cfg["draw"]["at_once"]):
        some = todo[k:k + cfg["draw"]["at_once"]]
        copies = [small_copy(Image.open(a.data / "images" / f"{i}.png").convert("RGB"), t["side"], t["quality"], enlarge)[1] for i in some]
        noise = torch.from_numpy(np.stack([noise_of(seeds[i] if a.noise == "seed" else a.other_seed, (4, size, size)) for i in some]).astype(np.float32)).to(a.device)
        tokens, copies = net.look(copies), pics.encode(copies)
        words = states_of(net, a.data / "words.json", some) if told else None
        told_of = None if forecast is None else forecast[[ids.index(i) for i in some]].to(a.device)
        for i, im in zip(some, pics.decode(net.draw(noise, tokens, copies, words, fix, forecast=told_of))):
            im.save(folder / f"{i}.part", "PNG")
            os.replace(folder / f"{i}.part", folder / f"{i}.png")
        print(f"{k + len(some)} pictures drawn into {folder}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["record", "share", "copies", "words", "pack", "unpack", "train", "follow", "draw"])
    p.add_argument("--work", type=File, required=True)
    p.add_argument("--arm")
    p.add_argument("--until", type=int, default=0, help="record: drawings; train: updates; both in all, not on top of what is there")
    p.add_argument("--total", type=int, default=0, help="train: updates the learning rate is planned for")
    p.add_argument("--weights", type=File, help="train: averaged weights saved from a lost machine, to go on from")
    p.add_argument("--start", type=File, help="train: averaged weights of a network trained on other drawings, to begin with")
    p.add_argument("--room", type=int, default=6000, help="record: most drawings there will ever be; draw: most pictures")
    p.add_argument("--show", action="store_true")
    p.add_argument("--data", type=File, help="words, draw: folder with images/<id>.png; share, unpack: where the recordings are")
    p.add_argument("--out", type=File)
    p.add_argument("--name", help="draw: name of the folder")
    p.add_argument("--seeds", type=File, help="draw: the seeds, {id: seed}; default IN/seeds.json")
    p.add_argument("--noise", choices=["seed", "other"], default="seed", help="draw: from the picture's seed, or all from --other-seed; follow: the correction for one or the other")
    p.add_argument("--other-seed", type=int, default=12345)
    p.add_argument("--plain", action="store_true", help="draw: without the correction")
    p.add_argument("--only")
    p.add_argument("--device", default="cuda")
    p.add_argument("--adapter", type=File, help="words: folder of the trained prompt writer; default from the Hub")
    p.add_argument("--led", type=int, help="follow, draw, train: how many steps words lead, instead of the config's number")
    p.add_argument("--prompts", type=int, help="follow, draw: how many of the written prompts lead together")
    p.add_argument("--forecast", metavar="ARM", help="follow, draw: the correction sees network 2's forecasts, forecast_ARM.npz in --work (follow) or --data (draw)")
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--enlarge", help="instead of the config's")
    a = p.parse_args()
    cfg = load_config(a.config)
    cfg["enlarge"] = a.enlarge or cfg["enlarge"]
    if a.led is not None:
        cfg["words"]["steps"] = a.led
    cfg["words"]["use"] = a.prompts or cfg["words"]["use"]
    base = yaml.safe_load(File(cfg["base"]).read_text())
    a.work.mkdir(parents=True, exist_ok=True)
    if a.command == "train" and not (0 < a.until <= a.total or a.start and a.until == 0 < a.total):
        p.error("train needs --until and --total, with 0 < until <= total (0 only with --start)")
    if a.command in ("record", "follow") and a.until < 1:
        p.error(f"{a.command} needs --until")
    if a.arm and a.arm not in cfg["arms"]:
        p.error(f"--arm must be one of {sorted(cfg['arms'])}")
    {"record": cmd_record, "share": cmd_share, "copies": cmd_copies, "words": cmd_words, "pack": cmd_pack, "unpack": cmd_unpack, "train": cmd_train, "follow": cmd_follow, "draw": cmd_draw}[a.command](cfg, base, a.work, a)


if __name__ == "__main__":
    main()
