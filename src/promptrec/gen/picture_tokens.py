"""Picture tokens for Stable Diffusion 1.x: a small network looks at a picture and gives the generator a few extra tokens, read
through key and value matrices of their own that are added to every cross-attention. The design and the starting weights are
IP-Adapter's (arXiv 2308.06721); what we train on top of them is in promptrec.train.picture_tokens.

The generator itself is never changed: with the tokens switched off it gives exactly what it gave before.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Switch:
    """What every added attention reads: the tokens (batch, n, width) and how much they count. No tokens = plain generator."""

    def __init__(self):
        self.tokens, self.scale = None, 1.0


class TokenAttention(nn.Module):
    """Cross-attention to the text as before, plus a second one, with the same queries, to the picture tokens."""

    def __init__(self, switch: Switch, key: torch.Tensor, value: torch.Tensor):
        super().__init__()
        self._switch = [switch]                     # in a list, so that it is not taken for a part of the network
        self.key, self.value = nn.Parameter(key.clone().float()), nn.Parameter(value.clone().float())

    def forward(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        if attention_mask is not None or attn.spatial_norm is not None or attn.group_norm is not None or hidden_states.ndim != 3:
            raise NotImplementedError("made for the cross-attention of Stable Diffusion 1.x")

        def heads(x):
            return x.view(x.shape[0], -1, attn.heads, x.shape[-1] // attn.heads).transpose(1, 2)

        q = heads(attn.to_q(hidden_states))
        out = F.scaled_dot_product_attention(q, heads(attn.to_k(encoder_hidden_states)), heads(attn.to_v(encoder_hidden_states)))
        s = self._switch[0]
        if s.tokens is not None:
            t = s.tokens.to(hidden_states.dtype)
            k, v = F.linear(t, self.key.to(t.dtype)), F.linear(t, self.value.to(t.dtype))
            out = out + s.scale * F.scaled_dot_product_attention(q, heads(k), heads(v))
        out = out.transpose(1, 2).reshape(hidden_states.shape[0], -1, q.shape[1] * q.shape[3])
        return attn.to_out[1](attn.to_out[0](out)) / attn.rescale_output_factor


def cross_attentions(unet) -> list[str]:
    """Names of the cross-attentions, in the order in which IP-Adapter numbers them."""
    return [n for n in unet.attn_processors if not n.endswith("attn1.processor")]


class PictureTokens(nn.Module):
    """The trainable part: `look` turns picture features into tokens, the matrices sit inside `unet`."""

    def __init__(self, unet, look: nn.Module, matrices: list[tuple[torch.Tensor, torch.Tensor]]):
        super().__init__()
        names = cross_attentions(unet)
        if len(names) != len(matrices):
            raise ValueError(f"{len(matrices)} pairs of matrices for {len(names)} cross-attentions")
        self.look, self.switch = look.float(), Switch()
        self.attention = nn.ModuleList([TokenAttention(self.switch, k, v) for k, v in matrices])
        unet.requires_grad_(False)
        unet.set_attn_processor({**unet.attn_processors, **dict(zip(names, self.attention))})
        self.requires_grad_(True)                   # the generator is frozen, this part is not

    @classmethod
    def published(cls, unet, weights: dict[str, torch.Tensor]) -> "PictureTokens":
        """From the weights file of IP-Adapter-plus (keys image_proj.* and ip_adapter.<odd number>.to_{k,v}_ip.weight)."""
        from diffusers.loaders.unet import UNet2DConditionLoadersMixin
        look = {k.removeprefix("image_proj."): v.float() for k, v in weights.items() if k.startswith("image_proj.")}
        look = UNet2DConditionLoadersMixin._convert_ip_adapter_image_proj_to_diffusers(None, look, low_cpu_mem_usage=False)
        n = len(cross_attentions(unet))
        return cls(unet, look, [tuple(weights[f"ip_adapter.{2 * i + 1}.to_{a}_ip.weight"] for a in "kv") for i in range(n)])

    def use(self, tokens: torch.Tensor | None = None, scale: float = 1.0) -> None:
        self.switch.tokens, self.switch.scale = tokens, scale

    def off(self) -> None:
        self.use(None)


class Eye:
    """What the network sees of a picture: the patch features of IP-Adapter's image encoder (CLIP ViT-H, layer before the last)."""

    def __init__(self, model: str, revision: str, subfolder: str, device: str, dtype: str):
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
        self.device, self.dtype = device, getattr(torch, dtype)
        self.net = CLIPVisionModelWithProjection.from_pretrained(model, revision=revision, subfolder=subfolder, torch_dtype=self.dtype).to(device).eval()
        self.prepare = CLIPImageProcessor()         # its default settings are the ones IP-Adapter uses

    def pixels(self, images: list) -> torch.Tensor:
        return self.prepare(images=images, return_tensors="pt").pixel_values

    @torch.no_grad()
    def features(self, pixels: torch.Tensor) -> torch.Tensor:
        """(n, 3, 224, 224) -> (n, 257, 1280)."""
        return self.net(pixels.to(self.device, self.dtype), output_hidden_states=True).hidden_states[-2]


def new_scheduler(spec: dict, steps: int, config: dict | None = None):
    """The sampler of a generator of configs/generators.yaml with its steps set. `config` (tests): instead of the model's own file."""
    import diffusers
    cls = getattr(diffusers, spec["scheduler"]["class"])
    config = config or cls.load_config(spec["model"], subfolder="scheduler", revision=spec["revision"])
    s = cls.from_config(config, **(spec["scheduler"].get("kwargs") or {}))
    s.set_timesteps(steps)
    return s


class Path:
    """Points of the drawing path between a start noise and its picture, without calling the network.

    x(s) = s * noise + gain(s) * picture. At noise level s the generator's guess of the clean picture shows only what is visible
    there, G(s) = P / (P + s^2) per frequency, where P is the power of natural latents times `power_scale` (the prompt sharpens
    the guess). Solving dx/ds = (x - G(s) picture) / s from the start noise gives the gain."""

    def __init__(self, table: list[list[float]], size: int, power_scale: float, betas: tuple[float, float], n_steps: int, device: str):
        from promptrec.gen.known_noise import power_map
        self.power = (power_map(table, size) * power_scale).to(device)
        b = torch.linspace(betas[0] ** 0.5, betas[1] ** 0.5, n_steps, dtype=torch.float64) ** 2
        a = (1 - b).cumprod(0)
        self.sigmas = ((1 - a) / a).sqrt()          # noise level of every training step

    def sigma(self, t: int) -> float:
        return float(self.sigmas[t])

    def gain(self, s: float) -> torch.Tensor:
        q, top = self.power.sqrt(), self.sigma(-1)
        return (1 - s / top) - s / q * (torch.atan(top / q) - torch.atan(s / q))

    def point(self, picture: torch.Tensor, noise: torch.Tensor, s: float) -> torch.Tensor:
        from promptrec.gen.known_noise import blur
        return s * noise + blur(picture, self.gain(s))

    def line(self, picture: torch.Tensor, noise: torch.Tensor, s: float) -> torch.Tensor:
        """The straight way from the start noise alone to the picture: the path of a generator that guesses the picture rightly at
        every step. Its prediction of the noise is the same all along: `slope`."""
        return s * noise + (1 - s / self.sigma(-1)) * picture

    def slope(self, picture: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return noise - picture / self.sigma(-1)

    def weight(self, t: int, span: int, guidance: float) -> torch.Tensor:
        """What an error of the noise prediction at step t, kept for `span` training steps, does to the final picture, per frequency."""
        s = self.sigma(t)
        ds = s - (self.sigma(t - span) if t >= span else 0.0)
        return guidance * ds * (self.power / (self.power + s * s)).sqrt()


def network_input(x: torch.Tensor, s: float) -> torch.Tensor:
    return x / math.sqrt(1 + s * s)


@torch.no_grad()
def draw(unet, net: PictureTokens, scheduler, noise: torch.Tensor, empty: torch.Tensor, text: torch.Tensor, tokens: torch.Tensor | None,
         scale: float, guidance: float) -> torch.Tensor:
    """Latents drawn from the start noises (n, 4, h, w). The guidance is away from the plain generator with no words and no tokens,
    as when the originals were made: tokens of zeros add nothing, because the added matrices have no bias."""
    x, one = noise * scheduler.init_noise_sigma, guidance == 1                        # guidance 1: the plain generator is not asked
    states = text if one else torch.cat([empty.expand(len(noise), -1, -1), text])
    net.use(tokens if one or tokens is None else torch.cat([torch.zeros_like(tokens), tokens]), scale)
    try:
        for t in scheduler.timesteps:
            y = scheduler.scale_model_input(x if one else torch.cat([x, x]), t)
            d = unet(y.to(unet.dtype), t, states.to(unet.dtype)).sample.float()
            if not one:
                u, c = d.chunk(2)
                d = u + guidance * (c - u)
            x = scheduler.step(d, t, x).prev_sample
    finally:
        net.off()
    return x
