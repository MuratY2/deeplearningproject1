"""Teaches picture tokens (promptrec.gen.picture_tokens) to redraw a picture from its own start noise.

For a DiffusionDB picture everything is public: the prompt, the seed and so the start noise. So its drawing can be done once
more, and every step of it written down: what the generator saw and what it answered. The network looks at the finished picture
and gives the generator its tokens (no words); the generator should then answer at every step as it did with the true prompt.
Arms (configs/picture_tokens.yaml):

  noise  read: the picture's own start noise | random: a fresh random noise
  goal   replay: a recorded step of the picture's own drawing and the recorded, guided answer; drawn with guidance 1
         noise: the usual training of such adapters, the picture with noise on it, the noise to be found
         guided, prompt: without a recording: points near the drawing path; the generator's answer to the true prompt there, with
         or without guidance
         picture: points on the straight line from the noise to the picture, the straight way as the answer (did not work: a real
         drawing passes far from that line)

Commands (files under <work>/; every step skips what is finished):

  rows    chooses pictures from DiffusionDB's public table: usual settings, users of our training split only
  fetch   downloads their archives and keeps the chosen pictures
  encode  their latents
  replay  their drawings once more, step by step
  train   --arm NAME; resumable. Reports on held-out pictures how far the redrawn picture still is from the original
  test    pictures to test on, of people whose pictures nothing was ever trained, tuned or decided on: test.json and images/
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path as File

import numpy as np
import yaml

from promptrec.experiments.seed_test import fingerprint, write_json

log = logging.getLogger("promptrec.picture_tokens")
CONFIG = "configs/picture_tokens.yaml"


# --------------------------------------------------------------------------
# pure helpers (tested on CPU)

def choose_rows(table: list[dict], c: dict, split: dict, rng: np.random.Generator) -> list[dict]:
    """Whole archives in a random order until there are enough pictures: fewer downloads than single pictures would need.

    Only users of no evaluation bucket. Then `n_held` of these users are set aside: one picture of each is held out, their others
    are not used."""
    from promptrec.data.diffusiondb import user_bucket
    evals = set(split["val_buckets"]) | set(split["test_buckets"]) | set(split["own_test_buckets"])
    by_part: dict[int, list[dict]] = {}
    for r in table:
        if any(r[k] != v for k, v in c["settings"].items()) or r["image_nsfw"] > c["max_nsfw"] or r["prompt_nsfw"] > c["max_nsfw"]:
            continue
        b = user_bucket(r["user_name"], split["n_user_buckets"])
        if b >= 0 and b not in evals and r["prompt"].strip() and r["image_name"].removesuffix(".png") not in c["exclude"]:
            by_part.setdefault(int(r["part_id"]), []).append(r)
    out, parts = [], sorted(by_part)
    for p in rng.permutation(len(parts)):
        out += by_part[parts[int(p)]][:c["n_pictures"] - len(out)]
    if len(out) < c["n_pictures"]:
        raise ValueError(f"only {len(out)} pictures")
    users = sorted({r["user_name"] for r in out})
    if len(users) <= c["n_held"]:
        raise ValueError(f"only {len(users)} users")
    aside, seen, rows, number = {users[int(k)] for k in rng.choice(len(users), c["n_held"], replace=False)}, set(), [], {u: k for k, u in enumerate(users)}
    for r in out:
        u = r["user_name"]
        if u in seen:
            continue
        if u in aside:
            seen.add(u)
        rows.append({"image_id": r["image_name"].removesuffix(".png"), "archive": int(r["part_id"]), "seed": int(r["seed"]),
                     "prompt": r["prompt"], "part": "held" if u in aside else "train", "user": number[u]})
    return rows


def fits(r: dict, settings: dict, other: bool = False) -> bool:
    """Whether a picture was made with these settings; with `other`: as large as they say, but with something else set otherwise."""
    same = {k: r[k] == v for k, v in settings.items()}
    return same["width"] and same["height"] and not all(same.values()) if other else all(same.values())


def choose_test(table: list[dict], c: dict, split: dict, t: dict, apart: set | frozenset = frozenset()) -> list[dict]:
    """Pictures to test on that nothing was ever trained, tuned or decided on: users of the buckets `t["buckets"]` of the split, but not those
    in `apart`, drawn by lot, one picture of each, also by lot. With `t["other_settings"]` pictures made with other settings, which are noted."""
    from promptrec.data.diffusiondb import user_bucket
    of, other = {}, t.get("other_settings", False)
    for r in table:
        if not fits(r, c["settings"], other) or r["image_nsfw"] > c["max_nsfw"] or r["prompt_nsfw"] > c["max_nsfw"] or not r["prompt"].strip():
            continue
        if user_bucket(r["user_name"], split["n_user_buckets"]) in split[t["buckets"]] and r["user_name"] not in apart:
            of.setdefault(r["user_name"], []).append(r)
    rng, users = np.random.default_rng([t["seed"], 2]), sorted(of)
    if len(users) < t["n"]:
        raise ValueError(f"only {len(users)} users")
    one = [sorted(of[users[int(k)]], key=lambda r: r["image_name"]) for k in rng.permutation(len(users))[:t["n"]]]
    return [{"image_id": r["image_name"].removesuffix(".png"), "archive": int(r["part_id"]), "seed": int(r["seed"]), "prompt": r["prompt"],
             **({"settings": {k: float(r[k]) for k in c["settings"]}} if other else {})}
            for v in one for r in [v[int(rng.integers(len(v)))]]]


def example(step: int, k: int, n: int, seed: int, steps: list[int]) -> tuple[int, int, np.random.Generator]:
    """Picture and noise level of example k of a step; the same in every arm. Every picture once before any comes back."""
    i = step + k
    order = np.random.default_rng([seed, 1, i // n]).permutation(n)
    rng = np.random.default_rng([seed, 2, i])
    return int(order[i % n]), int(rng.integers(steps[0], steps[1])), rng


def lr_at(update: int, c: dict) -> float:
    """Straight warm-up, then a cosine down to `last_lr` of the full rate."""
    w = min(1.0, (update + 1) / c["warmup"])
    x = min(1.0, update / max(1, c["updates"]))
    return float(c["lr"] * w * (c["last_lr"] + (1 - c["last_lr"]) * 0.5 * (1 + np.cos(np.pi * x))))      # a plain float: it is saved with the optimizer


def arm_settings(cfg: dict, arm: str) -> dict:
    return {**cfg["train"], **cfg["arms"][arm].get("train", {})}


def machine(c: dict, gb: float) -> dict:
    """The settings for a GPU of this size."""
    return {**{k: c[k] for k in ("workers", "log_every", "test_every")}, **next(s for s in c["sizes"] if gb >= s["gb"])}


# --------------------------------------------------------------------------
# data

def cmd_rows(cfg: dict, work: File, a) -> None:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    c = cfg["pictures"]
    data = yaml.safe_load(File(c["data_config"]).read_text())
    out, made = work / "rows.json", fingerprint(c, data["split"], data["source"])
    if out.exists() and json.loads(out.read_text())["made_from"] == made:
        return
    cols = ["image_name", "prompt", "part_id", "seed", "step", "cfg", "sampler", "width", "height", "user_name", "image_nsfw", "prompt_nsfw"]
    t = pd.read_parquet(hf_hub_download(data["source"]["repo_id"], "metadata.parquet", repo_type="dataset", revision=data["source"]["revision"]), columns=cols)
    known = pd.read_parquet(File(data["paths"]["selection_dir"]) / "public.parquet", columns=["image_name", "split"])
    c = {**c, "exclude": {n.removesuffix(".png") for n in known.image_name[known.split != "train"]}}
    for k, v in c["settings"].items():
        t = t[t[k] == v]
    rng = np.random.default_rng(c["seed"])
    t = t[t.part_id.isin(rng.choice(np.unique(t.part_id), c["archives"], replace=False))]        # far more than needed, but not the whole table
    rows = choose_rows(t.to_dict("records"), c, data["split"], rng)
    write_json(out, {"made_from": made, "rows": rows})
    print(f"{len(rows)} pictures from {len({r['archive'] for r in rows})} archives", flush=True)


def cmd_test(cfg: dict, work: File, a) -> None:
    """WORK/test.json and WORK/images/<id>.png: the pictures of `choose_test`, read one by one out of their archives; the settings are those of
    the section --pictures. The people of the pictures in --apart, a test.json, are left out."""
    import zipfile
    import pandas as pd
    from huggingface_hub import HfFileSystem, hf_hub_download
    c, t = cfg["pictures"], cfg[a.pictures]
    others = [r["image_id"] + ".png" for r in json.loads(a.apart.read_text())["rows"]] if a.apart else []
    data = yaml.safe_load(File(c["data_config"]).read_text())
    source, out, made = data["source"], work / "test.json", fingerprint(c["settings"], c["max_nsfw"], t, data["split"], data["source"], *([others] if others else []))
    if not out.exists() or json.loads(out.read_text())["made_from"] != made:
        cols = ["image_name", "prompt", "part_id", "seed", "step", "cfg", "sampler", "width", "height", "user_name", "image_nsfw", "prompt_nsfw"]
        table = pd.read_parquet(hf_hub_download(source["repo_id"], "metadata.parquet", repo_type="dataset", revision=source["revision"]), columns=cols)
        apart = set(table.user_name[table.image_name.isin(others)])
        for k in ("width", "height") if t.get("other_settings") else c["settings"]:
            table = table[table[k] == c["settings"][k]]
        if t.get("other_settings"):
            table = table[(table[list(c["settings"])] != pd.Series(c["settings"])).any(axis=1)]
        work.mkdir(parents=True, exist_ok=True)
        write_json(out, {"made_from": made, "rows": choose_test(table.to_dict("records"), c, data["split"], t, apart)})
    rows, fs = json.loads(out.read_text())["rows"], HfFileSystem()
    (work / "images").mkdir(exist_ok=True)
    for r in rows:
        f = work / "images" / f"{r['image_id']}.png"
        if not f.exists():
            with fs.open(f"datasets/{source['repo_id']}@{source['revision']}/images/part-{r['archive']:06d}.zip", block_size=t["block"]) as h, zipfile.ZipFile(h) as z:
                f.with_suffix(".part").write_bytes(z.read(f"{r['image_id']}.png"))
            os.replace(f.with_suffix(".part"), f)
    print(f"{len(rows)} pictures to test on in {work}", flush=True)


def picture_file(work: File, image_id: str) -> File:
    for end in ("png", "webp"):
        f = work / "pictures" / f"{image_id}.{end}"
        if f.exists():
            return f
    raise FileNotFoundError(f"{image_id}: no picture under {work / 'pictures'}")


def _fetch(job: tuple) -> int:
    import tempfile
    import zipfile
    from huggingface_hub import hf_hub_download
    archive, names, source, folder = job
    with tempfile.TemporaryDirectory(dir=folder) as td:
        z = hf_hub_download(source["repo_id"], f"images/part-{archive:06d}.zip", repo_type="dataset", revision=source["revision"], local_dir=td)
        with zipfile.ZipFile(z) as f:
            for n in names:
                tmp = File(folder) / f"{n}.part"
                tmp.write_bytes(f.read(f"{n}.png"))
                os.replace(tmp, File(folder) / f"{n}.png")
    return len(names)


def cmd_fetch(cfg: dict, work: File, a) -> None:
    from concurrent.futures import ProcessPoolExecutor
    source = yaml.safe_load(File(cfg["pictures"]["data_config"]).read_text())["source"]
    folder = work / "pictures"
    folder.mkdir(parents=True, exist_ok=True)
    todo: dict[int, list[str]] = {}
    for r in read_rows(work):
        if not (folder / f"{r['image_id']}.png").exists():
            todo.setdefault(r["archive"], []).append(r["image_id"])
    t0, n = time.time(), 0
    with ProcessPoolExecutor(cfg["pictures"]["downloads"]) as ex:
        for k in ex.map(_fetch, [(p, v, source, str(folder)) for p, v in todo.items()]):
            n += k
            print(f"{n} pictures, {time.time() - t0:.0f} s", flush=True)


def read_rows(work: File) -> list[dict]:
    return json.loads((work / "rows.json").read_text())["rows"]


class Pixels:
    """Pictures as (3, height, width) bytes, all of the same size."""

    def __init__(self, files: list[File], size: list[int]):
        self.files, self.size = files, list(size)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, k: int) -> np.ndarray:
        from PIL import Image
        im = Image.open(self.files[k]).convert("RGB")
        if list(im.size) != self.size:
            raise ValueError(f"{self.files[k]} is {im.size}, not {self.size}")
        return np.asarray(im).transpose(2, 0, 1).copy()


def cmd_encode(cfg: dict, work: File, a) -> None:
    """Latents of the originals (times 0.18215) and their start noises, one array each, in the order of the rows."""
    import torch
    from torch.utils.data import DataLoader
    from promptrec.gen.seed_search import load_encoder
    from promptrec.train.noise_reader import noise_of
    rows, sc = read_rows(work), yaml.safe_load(File(cfg["seed_config"]).read_text())
    shape = (len(rows), 4, cfg["latent"], cfg["latent"])
    out, done = work / "latents.npy", work / "encoded.json"
    ids = fingerprint([r["image_id"] for r in rows], sc["vae"])
    if done.exists() and json.loads(done.read_text())["made_from"] == ids:
        return
    e = np.lib.format.open_memmap(work / "noises.npy", "w+", np.float32, shape)
    for k, r in enumerate(rows):
        e[k] = noise_of(r["seed"], shape[1:])
    e.flush()
    vae, z, t0, n = load_encoder(sc, a.device), np.lib.format.open_memmap(out, "w+", np.float32, shape), time.time(), 0
    files = [picture_file(work, r["image_id"]) for r in rows]
    for x in DataLoader(Pixels(files, sc["size"]), batch_size=cfg["encode"]["batch"], num_workers=cfg["encode"]["workers"]):
        with torch.no_grad():
            z[n:n + len(x)] = vae.encode((x.to(a.device).float() / 127.5 - 1).to(vae.dtype)).latent_dist.mean.float().cpu().numpy() * cfg["latent_scale"]
        n += len(x)
        if n // cfg["log_every"] > (n - len(x)) // cfg["log_every"]:
            print(f"encode {n}/{len(rows)}, {time.time() - t0:.0f} s", flush=True)
    z.flush()
    write_json(done, {"made_from": ids})


def cmd_replay(cfg: dict, work: File, a, models: dict | None = None) -> None:
    """The first training pictures drawn once more with their true prompt from their own start noise. Of every step it is written down
    what the generator saw (`replay_seen.npy`) and what it answered, with guidance (`replay_answer.npy`). Resumable."""
    import torch
    from promptrec.gen.picture_tokens import new_scheduler
    c, rows, f = cfg["replay"], read_rows(work), work / "replay.json"
    idx = [i for i, r in enumerate(rows) if r["part"] == "train"][:c["pictures"]]
    made = fingerprint(c["steps"], cfg["true_guidance"], cfg["generator"], [rows[i]["image_id"] for i in idx])
    state = json.loads(f.read_text()) if f.exists() else None
    if state and state["made_from"] != made:
        raise SystemExit(f"{f} was made with other settings: use another --work")
    if state and len(state["wrong"]) == len(idx):
        return
    tr = Trainer(cfg, a.device, models)
    levels = [int(t) for t in new_scheduler(tr.spec, c["steps"], tr.schedule).timesteps]
    shape, names = (len(idx), len(levels), 4, cfg["latent"], cfg["latent"]), ("replay_seen.npy", "replay_answer.npy")
    if state is None:
        for n in names:
            np.lib.format.open_memmap(work / n, "w+", np.float16, shape).flush()
        state = {"made_from": made, "rows": idx, "levels": levels, "wrong": []}
    seen, answer = [np.load(work / n, mmap_mode="r+") for n in names]
    z, e = [np.load(work / f"{n}.npy", mmap_mode="r") for n in ("latents", "noises")]
    t0, first = time.time(), len(state["wrong"])
    for k in range(first, len(idx), c["batch"]):
        i = idx[k:k + c["batch"]]
        sched = new_scheduler(tr.spec, c["steps"], tr.schedule)
        x = torch.as_tensor(np.array(e[i])).to(a.device) * sched.init_noise_sigma
        text = torch.cat([tr.empty.expand(len(i), -1, -1), tr.states([rows[j]["prompt"] for j in i])])
        with torch.no_grad():
            tr.net.off()
            for j, t in enumerate(sched.timesteps):
                y = sched.scale_model_input(torch.cat([x, x]), t).to(tr.dtype).contiguous(memory_format=torch.channels_last)
                u, d = tr.unet(y, t, text).sample.float().chunk(2)
                d = u + cfg["true_guidance"] * (d - u)
                seen[k:k + len(i), j], answer[k:k + len(i), j] = y[:len(i)].float().cpu().numpy(), d.cpu().numpy()
                x = sched.step(d, t, x).prev_sample
        state["wrong"] += [float(((p - q) ** 2).mean() / q.var()) for p, q in zip(x.cpu().numpy(), z[i])]
        if (k - first) // c["batch"] % c["save_every"] == 0 or k + len(i) == len(idx):
            seen.flush()
            answer.flush()
            write_json(f, state)
            print(f"replay {k + len(i)}/{len(idx)}, {(time.time() - t0) / (k + len(i) - first):.2f} s a picture, end against the original: "
                  f"share wrong median {np.median(state['wrong']):.3f}, above {c['max_wrong']}: {np.mean(np.array(state['wrong']) > c['max_wrong']):.3f}", flush=True)


class Examples:
    """Example k -> what the network sees of the picture, its latent, noise and prompt. For a DataLoader (order = k).

    Goal "replay": a step of the picture's recorded drawing in place of the prompt. Every time a picture comes, another of its steps."""

    def __init__(self, cfg: dict, work: File, arm: dict, first: int, count: int):
        from transformers import CLIPImageProcessor
        self.c, self.work, self.arm, self.first, self.count = cfg, work, arm, first, count
        rows = read_rows(work)
        self.index = [i for i, r in enumerate(rows) if r["part"] == "train"]
        self.rows, self.see, self.replay = rows, CLIPImageProcessor(), None
        if arm["goal"] == "replay":
            self.replay = json.loads((work / "replay.json").read_text())
            if len(self.replay["wrong"]) != len(self.replay["rows"]):
                raise SystemExit("the replay is not finished")
            self.index = [k for k, w in enumerate(self.replay["wrong"]) if w <= cfg["replay"]["max_wrong"]]        # places in the replay

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, k: int) -> dict:
        from PIL import Image
        from promptrec.experiments.seed_report import damaged
        from promptrec.train.noise_reader import draw_damage
        t = self.c["train"]
        j, step, rng = example(self.first, k, len(self.index), t["seed"], t["noise_steps"])
        i, more = self.index[j], {}
        if self.replay:
            place, times = i, (self.first + k) // len(self.index)
            n = int(np.random.default_rng([t["seed"], 3, place]).permutation(len(self.replay["levels"]))[times % len(self.replay["levels"])])
            i, step = self.replay["rows"][place], self.replay["levels"][n]
            more = {m: np.array(np.load(self.work / f"replay_{m}.npy", mmap_mode="r")[place, n], np.float32) for m in ("seen", "answer")}
        im = Image.open(picture_file(self.work, self.rows[i]["image_id"])).convert("RGB")
        if rng.random() < t["damage_share"]:                                       # what the network sees; the goal stays the original
            im = damaged(im, draw_damage(self.c["damage"], rng))
        z = np.load(self.work / "latents.npy", mmap_mode="r")[i]
        e = np.load(self.work / "noises.npy", mmap_mode="r")[i] if self.arm["noise"] == "read" else rng.standard_normal(z.shape)
        return {"pixels": self.see(images=im, return_tensors="np").pixel_values[0].astype(np.float32), "z": np.array(z, np.float32),
                "e": np.array(e, np.float32), "t": step, "prompt": self.rows[i]["prompt"], **more}


# --------------------------------------------------------------------------
# training

class Trainer:
    def __init__(self, cfg: dict, device: str, models: dict | None = None):
        import torch
        from promptrec.gen.picture_tokens import Path, PictureTokens
        self.cfg, self.device = cfg, device
        kind = "cuda" if device.startswith("cuda") else "cpu"
        self.dtype = getattr(torch, cfg["dtype"][kind])
        m = models or self._load()
        self.spec, self.schedule = m["spec"], m.get("schedule")      # the generator's entry; `schedule` (tests): its sampler's settings
        self.unet, self.text, self.tokenizer, self.eye = m["unet"].to(device, self.dtype).eval(), m["text"].to(device).eval(), m["tokenizer"], m["eye"]
        self.unet.to(memory_format=torch.channels_last)
        self.text.requires_grad_(False)
        self.net = PictureTokens.published(self.unet, m["weights"]).to(device)
        self.machine = machine(cfg["machine"], torch.cuda.get_device_properties(0).total_memory / 1e9 if kind == "cuda" else 0)
        if self.machine["checkpointing"] and kind == "cuda":
            self.unet.enable_gradient_checkpointing()
            self.unet.train()                       # the switch for checkpointing; the network has no dropout or batch statistics
        p = yaml.safe_load(File(cfg["path_config"]).read_text())["net"] if isinstance(cfg["path_config"], str) else cfg["path_config"]
        self.path = Path(p["power"], cfg["latent"], p["power_scale"], cfg["betas"], cfg["schedule_steps"], device)
        self.empty = self.states([""])

    def _load(self) -> dict:
        import torch
        from diffusers import UNet2DConditionModel
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import CLIPTextModel, CLIPTokenizer
        from promptrec.gen.picture_tokens import Eye
        from promptrec.gen.pipelines import load_generator_config
        g, c = load_generator_config()[self.cfg["generator"]], self.cfg["start"]
        kw = {"revision": g["revision"], "variant": g.get("variant", "fp16")}
        kind = "cuda" if self.device.startswith("cuda") else "cpu"
        return {"spec": g, "unet": UNet2DConditionModel.from_pretrained(g["model"], subfolder="unet", torch_dtype=torch.float32, **kw),
                "text": CLIPTextModel.from_pretrained(g["model"], subfolder="text_encoder", torch_dtype=torch.float32, **kw),
                "tokenizer": CLIPTokenizer.from_pretrained(g["model"], subfolder="tokenizer", revision=g["revision"]),
                "eye": Eye(c["repo"], c["revision"], c["eye"], self.device, self.cfg["dtype"][kind]),
                "weights": load_file(hf_hub_download(c["repo"], c["file"], revision=c["revision"]))}

    def states(self, prompts: list[str]):
        import torch
        n = self.tokenizer.model_max_length
        ids = self.tokenizer(prompts, padding="max_length", max_length=n, truncation=True, return_tensors="pt").input_ids
        with torch.no_grad():
            return self.text(ids.to(self.device))[0].to(self.dtype)

    def levels(self, t):
        import torch
        return torch.tensor([self.path.sigma(int(v)) for v in t], device=self.device)[:, None, None, None]

    def answer(self, x, t, states, scaled: bool = False):
        """The generator's prediction of the noise in x (noise level of training step t[i] each). `scaled`: x is what it sees."""
        import torch
        y = (x if scaled else x / (1 + self.levels(t) ** 2).sqrt()).to(self.dtype).contiguous(memory_format=torch.channels_last)
        return self.unet(y, torch.as_tensor(np.asarray(t), device=self.device), states).sample.float()

    def error(self, d, t, guidance: float = 1.0):
        """Size of the change an error d of the prediction makes in the finished picture, one number per example."""
        import torch
        from promptrec.gen.known_noise import blur
        w = torch.stack([self.path.weight(int(v), self.cfg["train"]["span"], guidance) for v in t])
        return (blur(d, w) ** 2).mean((1, 2, 3))

    def points(self, z, e, t, goal: str):
        import torch
        if goal == "noise":
            return z + self.levels(t) * e
        way = self.path.line if goal == "picture" else self.path.point
        return torch.cat([way(z[k:k + 1], e[k:k + 1], self.path.sigma(int(v))) for k, v in enumerate(t)])

    def loss(self, batch: dict, arm: dict):
        import torch
        z, e = (torch.as_tensor(batch[k]).to(self.device).float() for k in "ze")
        t, goal = [int(v) for v in batch["t"]], arm["goal"]
        nothing = self.empty.expand(len(t), -1, -1)
        with torch.no_grad():
            seen = self.eye.features(torch.as_tensor(batch["pixels"]))
            self.net.off()
            if goal == "replay":                                        # a recorded step of the picture's drawing
                x, aim = (torch.as_tensor(batch[k]).to(self.device).float() for k in ("seen", "answer"))
            else:
                x = self.points(z, e, t, goal)
                if goal == "noise":                                     # the usual training of a picture adapter
                    aim = e
                elif goal == "picture":
                    aim = self.path.slope(z, e)
                else:                                                   # the generator's own answer to the true prompt
                    aim = self.answer(x, t, self.states(list(batch["prompt"])))
                    if goal == "guided":                                # ... as it is used in drawing: with guidance
                        plain = self.answer(x, t, nothing)
                        aim = plain + self.cfg["true_guidance"] * (aim - plain)
        self.net.use(self.net.look(seen.float()))
        d = self.answer(x, t, nothing, scaled=goal == "replay") - aim
        return (d ** 2).mean((1, 2, 3)) if goal == "noise" else self.error(d, t, arm["guidance"])


class Averages:
    """Running averages of the trained weights; the ones that are tested and kept."""

    def __init__(self, params: list, most: float):
        self.p, self.most, self.n = [p.detach().clone() for p in params], most, 0

    def update(self, params: list) -> None:
        import torch
        self.n += 1
        b = min(self.most, (1 + self.n) / (10 + self.n))
        with torch.no_grad():
            for a, p in zip(self.p, params):
                a.mul_(b).add_(p.detach(), alpha=1 - b)

    def swap(self, params: list) -> None:
        for a, p in zip(self.p, params):
            keep = p.data.clone()
            p.data.copy_(a)
            a.copy_(keep)


def held_out(work: File) -> list[int]:
    return [i for i, r in enumerate(read_rows(work)) if r["part"] == "held"]


class Judge:
    """DreamSim distance between drawn latents and the original pictures."""

    def __init__(self, cfg: dict, device: str):
        from promptrec.eval.metrics import DreamSimScorer
        from promptrec.gen.seed_search import load_encoder
        self.scale = cfg["latent_scale"]
        self.vae = load_encoder(yaml.safe_load(File(cfg["seed_config"]).read_text()), device)
        self.dream = DreamSimScorer(**yaml.safe_load(File(cfg["score_config"]).read_text())["metrics"]["dreamsim"], device=device)

    def __call__(self, latents, originals: list) -> list[float]:
        import torch
        from PIL import Image
        out = []
        for x, original in zip(latents, originals, strict=True):
            with torch.no_grad():
                y = self.vae.decode((x[None] / self.scale).to(self.vae.dtype)).sample[0].float()
            y = ((y / 2 + 0.5).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
            a, b = self.dream.embed([original, Image.fromarray(y)])
            out.append(float(1 - a @ b))
        return out


def redraw(tr: Trainer, work: File, cfg: dict, guidance: float, judge=None) -> dict:
    """Held-out pictures drawn from their own start noise with the network's tokens and no words. Per picture the share of the
    original latent's variance that is wrong (0 = the original, as decoded by the generator; a grey picture = 1) and, with a judge,
    its distance to the original picture."""
    import torch
    from PIL import Image
    from promptrec.gen.picture_tokens import draw, new_scheduler
    c, rows, idx = cfg["held_out"], read_rows(work), held_out(work)
    z, e = [np.load(work / f"{n}.npy", mmap_mode="r") for n in ("latents", "noises")]
    wrong, like, far = [], [], []
    for a in range(0, len(idx), c["batch"]):
        k = idx[a:a + c["batch"]]
        originals = [Image.open(picture_file(work, rows[i]["image_id"])).convert("RGB") for i in k]
        with torch.no_grad():
            tokens = tr.net.look(tr.eye.features(tr.eye.pixels(originals)).float())
        x = draw(tr.unet, tr.net, new_scheduler(tr.spec, c["steps"], tr.schedule), torch.as_tensor(np.array(e[k])).to(tr.device),
                 tr.empty, tr.empty.expand(len(k), -1, -1), tokens, 1.0, guidance)
        far += judge(x, originals) if judge else []
        for p, q in zip(x.cpu().numpy(), z[k]):
            wrong.append(float(((p - q) ** 2).mean() / q.var()))
            like.append(float(np.corrcoef(p.ravel(), q.ravel())[0, 1]))
    return {"wrong": wrong, "like": like, **({"far": far} if judge else {})}


def cmd_train(cfg: dict, work: File, a, models: dict | None = None, judge=None) -> None:
    import torch
    from torch.utils.data import DataLoader
    arm, c = cfg["arms"][a.arm], arm_settings(cfg, a.arm)
    out = work / "arms" / a.arm
    out.mkdir(parents=True, exist_ok=True)
    made = fingerprint(c, arm, cfg["damage"], cfg["start"], cfg["generator"], cfg["path_config"], [r["image_id"] for r in read_rows(work)],
                       [json.loads((work / "replay.json").read_text())["made_from"], cfg["replay"]["max_wrong"]] if arm["goal"] == "replay" else None)
    f, state = out / "state.pt", None
    if f.exists():
        state = torch.load(f, map_location="cpu")
        if state["made_from"] != made:
            raise SystemExit(f"{f} was made with other settings: use another --work or arm name")
        if state["update"] >= c["updates"]:
            return
    tr = Trainer(cfg, a.device, models)
    params, judge = list(tr.net.parameters()), judge or (Judge(cfg, a.device) if cfg["held_out"]["judge"] else None)
    opt = torch.optim.AdamW(params, lr=c["lr"], betas=tuple(c["adam_betas"]), weight_decay=c["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=tr.dtype == torch.float16, init_scale=c["init_scale"])
    avg, update, history = Averages(params, c["average"]), 0, []
    if state:
        with torch.no_grad():
            for p, v in zip(params, state["params"]):
                p.copy_(v)
        opt.load_state_dict(state["opt"])
        scaler.load_state_dict(state["scaler"])
        avg.p, avg.n, update, history = [v.to(a.device) for v in state["average"]], state["average_n"], state["update"], state["history"]
        print(f"resumed at update {update}", flush=True)

    def test() -> None:
        avg.swap(params)
        h = {"update": update, **redraw(tr, work, cfg, arm["guidance"], judge)}
        history.append(h)
        avg.swap(params)
        print(f"{a.arm} update {update}: redrawn held-out pictures, " + (f"DreamSim {np.mean(h['far']):.3f}, " if judge else "")
              + f"share wrong {np.mean(h['wrong']):.3f}, correlation {np.mean(h['like']):.3f}", flush=True)

    def save() -> None:
        tmp = f.with_name("state.pt.part")
        torch.save({"made_from": made, "params": [p.detach().cpu() for p in params], "average": [p.cpu() for p in avg.p], "average_n": avg.n,
                    "opt": opt.state_dict(), "scaler": scaler.state_dict(), "update": update, "history": history}, tmp)
        os.replace(tmp, f)
        write_json(out / "history.json", {"arm": a.arm, "history": history})

    if not history:
        test()
    m = tr.machine
    size, accum, skipped, bad = c["size"], c["size"] // m["batch"], 0, 0
    if accum * m["batch"] != size:
        raise ValueError(f"{size} examples per update do not split into batches of {m['batch']}")
    data = DataLoader(Examples(cfg, work, arm, update * size, (c["updates"] - update) * size), batch_size=m["batch"], num_workers=m["workers"], shuffle=False)
    t0, losses, n = time.time(), [], 0
    for batch in data:
        l = tr.loss(batch, arm)
        if not torch.isfinite(l).all():                     # half precision overflowed in the forward pass: left out
            bad += 1
            if bad > c["max_bad"]:
                raise SystemExit(f"update {update}: {bad} losses were not finite")
            l = torch.nan_to_num(l.detach(), 0.0, 0.0, 0.0) * 0 + sum((p * 0).sum() for p in params)
        scaler.scale(l.mean() / accum).backward()
        losses.append(float(l.detach().mean()))
        n += 1
        if n % accum:
            continue
        for g in opt.param_groups:
            g["lr"] = lr_at(update, c)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, c["max_grad_norm"])
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skipped += scaler.get_scale() < before              # half precision overflowed: this update was left out
        opt.zero_grad()
        avg.update(params)
        update += 1
        if update % m["log_every"] == 0:
            print(f"{a.arm} update {update}/{c['updates']}, {(time.time() - t0) / (n * m['batch']):.3f} s an example, "
                  f"loss {np.mean(losses[-m['log_every'] * accum:]):.4f}, left out {skipped} updates, {bad} losses", flush=True)
        if update % m["test_every"] == 0:
            test()
            save()
        if a.seconds and time.time() - t0 > a.seconds:
            break
    if not history or history[-1]["update"] != update:
        test()
    save()


def export(work: File, arm: str):
    """The averaged weights of a trained arm, as a list in the order of PictureTokens.parameters()."""
    import torch
    return torch.load(work / "arms" / arm / "state.pt", map_location="cpu")["average"]


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["rows", "fetch", "encode", "replay", "train", "test"])
    p.add_argument("--work", type=File, required=True)
    p.add_argument("--arm")
    p.add_argument("--pictures", default="test_pictures", help="test: the section of the settings that says which")
    p.add_argument("--apart", type=File, help="test: test.json of another set, whose people are left out")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seconds", type=float, default=0, help="stop training after this time (resumable)")
    p.add_argument("--config", default=CONFIG)
    a = p.parse_args()
    cfg = yaml.safe_load(File(a.config).read_text())
    a.work.mkdir(parents=True, exist_ok=True)
    if a.command == "train" and a.arm not in cfg["arms"]:
        p.error(f"--arm must be one of {sorted(cfg['arms'])}")
    {"rows": cmd_rows, "fetch": cmd_fetch, "encode": cmd_encode, "replay": cmd_replay, "train": cmd_train, "test": cmd_test}[a.command](cfg, a.work, a)


if __name__ == "__main__":
    main()
