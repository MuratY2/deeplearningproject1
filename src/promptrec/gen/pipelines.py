"""Text-to-image generators from configs/generators.yaml.

    gen = Generator("sd15", load_generator_config()["sd15"], device="cuda")
    image = gen.render("a castle on a hill", seed=123)

Every setting (model, revision, dtype, size, steps, guidance, scheduler, and an
optional replacement UNet file) comes from the config, so a render is reproducible from (generator name, prompt,
seed). diffusers and torch are imported inside the class, so the package stays
importable on CPU-only machines without them.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import yaml

DEFAULT_CONFIG = "configs/generators.yaml"
_SHA = re.compile(r"^[0-9a-f]{40}$")
REQUIRED = ("role", "model", "revision", "dtype", "width", "height", "steps", "guidance")


def load_generator_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for name, spec in cfg.items():
        validate_spec(name, spec)
    return cfg


def validate_spec(name: str, spec: dict) -> None:
    missing = [k for k in REQUIRED if k not in spec]
    if missing:
        raise ValueError(f"generator {name!r}: missing {missing}")
    if spec["role"] not in ("family", "standin"):
        raise ValueError(f"generator {name!r}: role must be 'family' or 'standin'")
    if spec.get("unet") and sorted(spec["unet"]) != ["file", "model", "revision"]:
        raise ValueError(f"generator {name!r}: unet needs exactly model, revision and file")
    shas = [spec["revision"]] + [spec[k]["revision"] for k in ("vae", "unet") if spec.get(k)]
    for sha in shas:
        if not _SHA.match(str(sha)):
            raise ValueError(f"generator {name!r}: revision {sha!r} is not a full 40-character commit sha")


def is_blank(image, threshold: float = 2.0) -> bool:
    """True for (nearly) uniform images: black outputs from fp16 overflow or a safety checker."""
    return float(np.asarray(image.convert("L"), dtype=np.float32).std()) < threshold


def load_unet_file(spec: dict, dtype):
    """The base model's UNet architecture with the weights of one checkpoint file (`unet` block: a few-step
    distilled UNet such as SDXL-Lightning's). Every key must match: a wrong file stops here."""
    from accelerate import init_empty_weights
    from diffusers import UNet2DConditionModel
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    u = spec["unet"]
    config = UNet2DConditionModel.load_config(spec["model"], subfolder="unet", revision=spec["revision"])
    with init_empty_weights():          # no random weights in memory first (10 GB for SDXL in float32, per process)
        unet = UNet2DConditionModel.from_config(config)
    unet.load_state_dict(load_file(hf_hub_download(u["model"], u["file"], revision=u["revision"])), assign=True)
    return unet.to(dtype)


class Generator:
    def __init__(self, name: str, spec: dict, device: str = "cuda", share: Generator | None = None):
        """`share`: a loaded generator of the same weights; only the scheduler is new, the rest is used by both."""
        import diffusers
        import torch
        from diffusers import AutoencoderKL, AutoPipelineForText2Image

        validate_spec(name, spec)
        self.name, self.spec, self.device, self.torch = name, spec, device, torch
        if share is not None:
            own = ("scheduler", "steps", "guidance", "role")
            if {k: v for k, v in spec.items() if k not in own} != {k: v for k, v in share.spec.items() if k not in own} or not spec.get("scheduler"):
                raise ValueError(f"{name} and {share.name} differ in more than their sampling: they cannot share weights")
            cls = getattr(diffusers, spec["scheduler"]["class"])
            base = cls.load_config(spec["model"], subfolder="scheduler", revision=spec["revision"])
            self.pipe = type(share.pipe)(**{**share.pipe.components, "scheduler": cls.from_config(base, **(spec["scheduler"].get("kwargs") or {}))},
                                         **({"requires_safety_checker": False} if spec.get("disable_safety_checker") else {}))
            self.pipe.set_progress_bar_config(disable=True)
            return
        dtype = getattr(torch, spec["dtype"])
        kwargs = {"revision": spec["revision"], "dtype": dtype}
        if spec.get("variant"):
            kwargs["variant"] = spec["variant"]
        if spec.get("vae"):
            kwargs["vae"] = AutoencoderKL.from_pretrained(
                spec["vae"]["model"], revision=spec["vae"]["revision"], dtype=dtype)
        if spec.get("unet"):
            kwargs["unet"] = load_unet_file(spec, dtype)
        if spec.get("disable_safety_checker"):
            kwargs.update(safety_checker=None, requires_safety_checker=False)
        pipe = AutoPipelineForText2Image.from_pretrained(spec["model"], **kwargs)
        sched = spec.get("scheduler")
        if sched:
            cls = getattr(diffusers, sched["class"])
            pipe.scheduler = cls.from_config(pipe.scheduler.config, **(sched.get("kwargs") or {}))
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe.to(device)

    def render(self, prompt: str, seed: int, noise_device: str | None = None):
        """One image. The start noise is drawn on `noise_device` (default: the pipeline's device; the same
        seed gives different noise on "cpu" and on "cuda")."""
        generator = self.torch.Generator(device=noise_device or self.device).manual_seed(int(seed))
        out = self.pipe(
            prompt=prompt,
            num_inference_steps=self.spec["steps"],
            guidance_scale=self.spec["guidance"],
            width=self.spec["width"],
            height=self.spec["height"],
            generator=generator,
        )
        return out.images[0]

    def render_many(self, prompt: str, seeds: list[int]) -> list:
        """One call for several seeds of the same prompt. Each image starts from the noise
        of its own seed, as in `render`; results agree up to fp16 batch rounding."""
        generators = [self.torch.Generator(device=self.device).manual_seed(int(s)) for s in seeds]
        out = self.pipe(
            prompt=prompt,
            num_images_per_prompt=len(seeds),
            num_inference_steps=self.spec["steps"],
            guidance_scale=self.spec["guidance"],
            width=self.spec["width"],
            height=self.spec["height"],
            generator=generators,
        )
        return list(out.images)
