"""A LiveDemo with stand-in parts instead of models, for working on the web site without a GPU (demo_site --stub) and
for CPU tests. Settings: block `stub` of configs/demo_site.yaml.

The run itself is LiveDemo's own code (candidates, CLIP-text order, the race, the closest render, the mean pick, the
progress steps, save and sheet); only the parts that would load a model are replaced:
  proposer   writes word lists drawn from the seed it is given (captions with the adapter off, short prompts with it on)
  generator  draws a square in a colour of the prompt, moved a little by the seed (waits stub.render_seconds)
  CLIP       an image is its mean colour, a text a colour of its words; similarity = cosine of the two
So a candidate's renders score alike on every seed, as real ones roughly do, and the race has something to find.
Only the race works (search.kind promptminer would need the rewriting VLM).
"""

from __future__ import annotations

import contextlib
import hashlib
import random
import time

import numpy as np

from promptrec.experiments import live_demo as ld
from promptrec.experiments import recreate_test as rt
from promptrec.seeds import load_seed_config

STUB = "stub"               # the name in place of every model and revision
WORDS = {                   # stand-in text (not settings)
    "subject": ["cat", "lighthouse", "knight", "forest", "robot", "city street", "dragon", "teacup", "mountain lake",
                "portrait of a woman", "old car", "spaceship"],
    "look": ["at sunset", "in the rain", "under neon light", "in morning fog", "at night", "in a snowy field"],
    "style": ["oil painting", "digital art", "photograph", "watercolor", "concept art", "pencil sketch"],
    "extra": ["highly detailed", "trending on artstation", "8k", "soft light", "dramatic", "cinematic"],
}


def _colour(text: str) -> np.ndarray:
    """A colour (3 numbers in 0..255) that depends only on the text."""
    return np.frombuffer(hashlib.sha256(text.encode()).digest()[:3], dtype=np.uint8).astype(np.float64)


class StubProposer:
    def __init__(self, cfg: dict, wait: float):
        self.cfg, self.wait, self.off = dict(cfg), wait, False

    @contextlib.contextmanager
    def adapter_off(self):
        self.off = True
        try:
            yield
        finally:
            self.off = False

    def sample(self, image, seed):
        time.sleep(self.wait)
        rng, w = random.Random(seed), WORDS
        out = []
        for _ in range(self.cfg["n_candidates"]):
            if self.off:
                out.append(f"a {rng.choice(w['style'])} of a {rng.choice(w['subject'])} {rng.choice(w['look'])}")
            else:
                out.append(f"{rng.choice(w['subject'])}, {rng.choice(w['style'])}, {rng.choice(w['extra'])}")
        return out, {"n_kept": len(out)}


class StubGenerator:
    def __init__(self, size: int, wait: float, noise: float):
        self.size, self.wait, self.noise = size, wait, noise

    def render(self, prompt, seed):
        from PIL import Image
        time.sleep(self.wait)
        rng = np.random.default_rng(int(seed))
        base = np.clip(_colour(prompt) + rng.uniform(-self.noise, self.noise, 3), 0, 255)
        ramp = np.linspace(0.75, 1.0, self.size)[:, None, None]                   # a soft vertical gradient
        a = np.broadcast_to(base * ramp, (self.size, self.size, 3)).round().astype(np.uint8)
        return Image.fromarray(np.ascontiguousarray(a))


class StubClip:
    @staticmethod
    def _unit(colours: np.ndarray) -> np.ndarray:
        """Colours around mid grey, with one constant part so that grey itself is no zero vector."""
        x = np.concatenate([colours / 255.0 - 0.5, np.full((len(colours), 1), 0.5)], axis=1)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def embed(self, images) -> np.ndarray:
        return self._unit(np.stack([np.asarray(im.convert("RGB"), dtype=np.float64).reshape(-1, 3).mean(axis=0)
                                    for im in images]))

    def embed_text(self, texts) -> np.ndarray:
        return self._unit(np.stack([_colour(t) for t in texts]))


def stub_demo(live_demo_config: str, stub: dict) -> ld.LiveDemo:
    """A LiveDemo on the settings of `live_demo_config` (k, renders, seeds, search, sampling counts) with stand-in
    parts; devices are "cpu". `stub`: block `stub` of demo_site.yaml."""
    from promptrec.experiments.sibling_test import load_parts
    cfg = ld.load_config(live_demo_config)
    cfg["devices"] = {"proposer": "cpu", "render": "cpu"}
    demo = ld.LiveDemo.__new__(ld.LiveDemo)                    # no __init__: it would load the models
    vlm, pm = load_parts(cfg)
    names = {"model": STUB, "revision": STUB}
    demo.cfg, demo.seed_cfg = cfg, load_seed_config(cfg["seeds"]["config"])
    demo.settings = {"captions": rt.sampling_of(vlm, cfg["captions"]), "trained": rt.sampling_of(vlm, cfg["trained"])}
    demo.vlm, demo.pm = {**vlm, **names}, {**pm, "vlm": {**pm["vlm"], **names}}
    demo.gen_spec = {**names, "width": stub["size"], "height": stub["size"]}
    demo.info = {"repo": STUB, "path": STUB, "revision": STUB, "updates": 0}
    demo.prop = StubProposer(demo.settings["trained"], stub["sample_seconds"])
    demo.gen = StubGenerator(stub["size"], stub["render_seconds"], stub["seed_noise"])
    demo.clip, demo.clip_dtype = StubClip(), cfg["clip"]["dtype_cpu"]
    demo.mutator, demo.load_seconds = None, 0.0
    return demo
