"""One small copy of a Stable Diffusion picture in, the picture itself out, as well as we can bring it back (settings: configs/restore.yaml).

    python -m promptrec.experiments.restore --out OUT COPY.jpg ...                   small copies, as found
    python -m promptrec.experiments.restore --out OUT --shrink 128 PICTURE.png ...   whole pictures: the copy is made from them first
    python -m promptrec.experiments.restore --out OUT --make "a prompt" [--seed N]   an original of our own, then its copy

The method of `promptrec.train.small_copy` with the two networks of `promptrec.train.forecast`, one picture at a time and with everything loaded:

  seed       network 1 tells the start noise from the copy, and the one seed of all 2^32 is looked for whose noise fits (on the graphics card
             in seconds, on a processor in a minute or so)
  enlarged   Real-ESRGAN enlarges the copy. If no seed was found, this is the answer and it ends here
  words      our prompt writer reads prompts out of the enlarged copy
  forecast   network 2 tells the finished picture from the copy and the noise
  picture    the generator draws from the noise, led by the words; the fitted correction moves it after every step

Every picture gets a folder OUT/<name> with the pictures of these steps and steps.json (seed and its score, words, seconds of every step).
The generator's settings are not read from the copy: it is taken for a picture of the settings the method was fitted for (512 x 512, k_lms,
50 steps, guidance 7).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path as File

import numpy as np
import yaml

from promptrec.experiments.seed_test import write_json
from promptrec.gen.seed_search import fastest
from promptrec.train import forecast as F
from promptrec.train import small_copy as C

CONFIG = "configs/restore.yaml"


def fetcher(cfg: dict, folder: File | None):
    """Name of a file of ours -> its place: below `folder`, or on the Hub."""
    from promptrec.hub import load_hub_config, repo_id

    def get(name: str) -> File:
        if folder:
            return folder / name
        from huggingface_hub import hf_hub_download
        return File(hf_hub_download(repo_id(load_hub_config(), cfg["repo"]), name, revision=cfg["revision"]))
    return get


class Restorer:
    def __init__(self, cfg: dict, device: str, get, parts: dict | None = None):
        """`parts`: models for tests instead of the published ones (generator, vae, writer, enlarge)."""
        self.cfg, self.device, parts = cfg, device, parts or {}
        self.small = small = C.load_config(cfg["small_copy"])
        base = yaml.safe_load(File(small["base"]).read_text())
        self.size, c = base["latent"], small["forecast"]["search"]
        self.how, self.tries = {**fastest(yaml.safe_load(File(c["settings"]).read_text()), device), "scaled": False}, c["tries"]
        self.reader = F.load(small, base, get(cfg["reader"]), device)[0]
        self.widths = {}
        for width, w in cfg["widths"].items():
            seen, by = F.load(small, base, get(w["seen"]), device)
            fix, about = C.Correction.load(get(w["correction"]), self.size, device)
            if (about["update"], about["enlarge"], about["words"], about["forecast"]) != (0, small["enlarge"], [small["words"][m] for m in ("steps", "use")], by):
                raise SystemExit(f"{w['correction']} was not fitted with {w['seen']} and these settings: {about}")
            if not C.covers(about, width):
                raise SystemExit(f"{w['correction']} was not fitted on copies {width} wide: {about}")
            self.widths[width] = (seen, fix)
        self.net = C.Redrawer(small, base, device, parts.get("generator"))
        self.pics = C.Pictures(base, device, parts.get("vae"))
        self.enlarge = parts.get("enlarge") or C.enlarger(small, device)
        self.write = parts.get("writer") or C.Writer(small, None, device)

    def noise(self, seed: int):
        import torch
        from promptrec.train.noise_reader import noise_of
        return torch.from_numpy(noise_of(seed, (4, self.size, self.size)).astype(np.float32))[None].to(self.device)

    def make(self, prompt: str, seed: int):
        """An original: the generator's picture for a prompt and a seed, with the settings the method is made for."""
        import torch
        with torch.no_grad():
            words = self.net.t.states([prompt])[None]
        return self.pics.decode(self.net.draw(self.noise(seed), None, None, words))[0]

    def __call__(self, copy, see=None) -> dict:
        """The steps of the way; `see(step, its picture or None)` is told of each when it is done, and of the guesses while the generator draws."""
        import torch
        from PIL import Image
        copy, side = copy.convert("RGB"), 8 * self.size
        fit = max((w for w in self.widths if w <= copy.width), default=None)
        if copy.width != copy.height or fit is None or copy.width > max(self.widths):
            raise ValueError(f"the copy is {copy.width} x {copy.height}: it has to be square and {min(self.widths)} to {max(self.widths)} pixels wide")
        (seen, fix), out, t = self.widths[fit], {"width": copy.width, "fitted_for": fit, "seconds": {}}, time.time()

        def done(step: str, picture=None) -> None:
            nonlocal t
            out["seconds"][step], t = round(time.time() - t, 1), time.time()
            if picture is not None:
                out[step] = picture
            if see:
                see(step, picture)
        grid, width = torch.from_numpy(np.asarray(F.on_grid(copy, seen.grid)).copy())[None].to(self.device), torch.tensor([copy.width], device=self.device)
        with torch.no_grad():
            told = self.reader.tell(grid, width, torch.zeros(1, 4, self.size, self.size, device=self.device))[0].cpu().numpy()
        r = F.seed_of(told, self.how, self.tries)
        out.update(seed=r["seed"], score=r["top"][0][1] if r["top"] else None)
        done("seed")
        big = self.enlarge(copy)
        big = big if big.width == side else big.resize((side, side), Image.LANCZOS)
        done("enlarged", big)
        if out["seed"] is None:
            out["picture"] = big
            return out
        out["words"] = self.write([big], self.cfg["words_seed"])[0][:self.small["words"]["use"]]
        done("words")
        noise = self.noise(out["seed"])
        with torch.no_grad():
            ahead = seen.tell(grid, width, noise)
            words = self.net.t.states(out["words"])[None]
        done("forecast", self.pics.decode(ahead)[0])

        def watch(k: int, x, second, third, hand=None, push=None) -> None:
            if see and hand is None and (k + 1) % self.cfg["show_every"] == 0 and k + 1 < len(self.net.steps):
                see(f"step {k + 1}", self.pics.decode(second)[0])
        done("picture", self.pics.decode(self.net.draw(noise, None, self.pics.encode([big]), words, fix, watch, forecast=ahead))[0])
        return out


def save(out: dict, folder: File, **more) -> None:
    """The pictures as PNG, the rest as steps.json."""
    from PIL import Image
    folder.mkdir(parents=True, exist_ok=True)
    both = {**more, **out}
    for name, im in both.items():
        if isinstance(im, Image.Image):
            im.save(folder / f"{name}.part", "PNG")
            os.replace(folder / f"{name}.part", folder / f"{name}.png")
    write_json(folder / "steps.json", {k: v for k, v in both.items() if not isinstance(v, Image.Image)})


def main() -> None:
    from PIL import Image
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pictures", type=File, nargs="*")
    p.add_argument("--out", type=File, required=True)
    p.add_argument("--shrink", type=int, help="the pictures are whole ones: make copies this wide from them")
    p.add_argument("--make", action="append", default=[], metavar="PROMPT")
    p.add_argument("--seed", type=int, default=0, help="--make: of the first prompt, the next ones get the next seeds")
    p.add_argument("--weights", type=File, help="folder with our files; default from the Hub")
    p.add_argument("--device", default="cuda")
    p.add_argument("--config", default=CONFIG)
    a = p.parse_args()
    if a.make and not a.shrink or not (a.make or a.pictures):
        p.error("give small copies, or whole pictures or --make with --shrink")
    cfg = yaml.safe_load(File(a.config).read_text())
    r = Restorer(cfg, a.device, fetcher(cfg, a.weights))
    todo = [(f.stem, lambda f=f: Image.open(f).convert("RGB")) for f in a.pictures]
    todo += [(f"made_{a.seed + k}", lambda t=t, k=k: r.make(t, a.seed + k)) for k, t in enumerate(a.make)]
    for name, load in todo:
        whole = load()
        copy = C.found(whole, a.shrink, r.small["test_copy"]["quality"]) if a.shrink else whole
        out = r(copy)
        save(out, a.out / name, copy=copy, **({"original": whole} if a.shrink else {}))
        print(json.dumps({"name": name, **{k: out[k] for k in ("seed", "score", "seconds")}}), flush=True)


if __name__ == "__main__":
    main()
