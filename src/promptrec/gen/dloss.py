"""Denoising loss of an image under a text-to-image model, given a prompt.

For an image x0 (VAE latent z0) and a prompt c, the loss at timestep t and
noise e is || e - eps_theta(sqrt(a_t) z0 + sqrt(1 - a_t) e, t, c) ||^2: how
well the model can remove known noise from the image when told the prompt.
A lower mean over (t, e) draws means the prompt explains the image better
(a Monte Carlo estimate of the diffusion ELBO up to weighting and a constant).

All candidates of one image share the same (t, e) draws (common random
numbers), so differences between candidates are not drowned by draw noise.
Works with epsilon-prediction U-Net pipelines (SD 1.x).
"""

from __future__ import annotations

import numpy as np


def draw_timesteps_and_noise(seed: int, k: int, t_min: int, t_max: int, latent_shape: tuple):
    """Deterministic (t, noise) draws on the CPU, so they do not depend on the GPU."""
    import torch
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    t = torch.randint(t_min, t_max + 1, (k,), generator=g)
    noise = torch.randn((k, *latent_shape), generator=g)
    return t, noise


class DenoisingScorer:
    def __init__(self, generator):
        """`generator`: a promptrec.gen.pipelines.Generator holding an SD 1.x pipeline."""
        import torch
        from diffusers import DDPMScheduler
        pipe = generator.pipe
        self.torch, self.pipe, self.device = torch, pipe, generator.device
        sched_cfg = pipe.scheduler.config
        if sched_cfg.get("prediction_type", "epsilon") != "epsilon":
            raise ValueError("denoising loss is implemented for epsilon-prediction models only")
        # training noise schedule (the sampler swapped in for rendering has the same betas)
        self.alphas_cumprod = DDPMScheduler.from_config(sched_cfg).alphas_cumprod.to(torch.float32)
        self.dtype = pipe.unet.dtype

    def encode_image(self, image):
        torch = self.torch
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device, self.pipe.vae.dtype)
        with torch.inference_mode():
            z = self.pipe.vae.encode(x).latent_dist.mean * self.pipe.vae.config.scaling_factor
        return z[0]

    def text_embeds(self, texts: list[str]):
        with self.torch.inference_mode():
            emb, _ = self.pipe.encode_prompt(list(texts), self.device, 1, do_classifier_free_guidance=False)
        return emb

    def losses(self, z0, embeds, t, noise, batch: int) -> np.ndarray:
        """Array [n_texts, k] of per-draw losses (fp32 mean over latent elements)."""
        torch = self.torch
        n, k = embeds.shape[0], len(t)
        out = np.empty((n, k), dtype=np.float64)
        with torch.inference_mode():
            for j in range(k):
                a = self.alphas_cumprod[int(t[j])]
                e = noise[j].to(self.device, torch.float32)
                xt = (a.sqrt() * z0.float() + (1 - a).sqrt() * e).to(self.dtype)
                tt = torch.tensor([int(t[j])], device=self.device)
                for s in range(0, n, batch):
                    emb = embeds[s:s + batch]
                    pred = self.pipe.unet(xt.unsqueeze(0).expand(len(emb), -1, -1, -1), tt.expand(len(emb)),
                                          encoder_hidden_states=emb).sample
                    out[s:s + len(emb), j] = ((pred.float() - e) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
        return out
