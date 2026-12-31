"""New words for a picture whose start noise is known (settings: configs/learned_words.yaml).

A Stable Diffusion picture follows from its start noise and its words. Once the noise has been read from the picture
(promptrec.train.noise_reader), it can be worked out what the words must do at every step of the drawing. So a few new
word vectors in front of our prompt can be learned with gradient steps that go through the network only once each:

    1. draw the present words from the noise: states x_k, guesses D_k of the finished picture, end z_own
    2. move every guess towards the original z:  D_k + G_k (z - z_own), where G_k is the part of a difference that can be
       seen at the noise level of step k (a Wiener gain per frequency)
    3. each moved point asks for a certain push from the words; fit the new vectors to it, one point per gradient step
    4. draw again; the closer drawing gives a better path for the next round

`fit_anywhere` is the rival: ordinary textual inversion (Gal et al. 2022), with random noise at random noise levels.
Neither changes the network; what is learned is `n_words` vectors, a file that other programs load as an embedding.
"""

from __future__ import annotations

import numpy as np


def power_map(table: list[list[float]], size: int):
    """Power of natural latents per channel and frequency, from a table per channel and distance from frequency 0."""
    import torch
    k = np.fft.fftfreq(size) * size
    r = np.minimum(np.round(np.sqrt(k[:, None] ** 2 + k[None] ** 2)).astype(int), len(table[0]) - 1)
    return torch.tensor(np.asarray(table, dtype=np.float32)[:, r])


def visible_share(sigma: float, power):
    """Share of a difference between two clean pictures that shows in the guess at noise level sigma (Wiener gain)."""
    return power / (power + sigma ** 2)


def blur(x, gain):
    import torch
    return torch.fft.ifft2(torch.fft.fft2(x) * gain).real


class KnownNoise:
    """A Stable Diffusion 1.x network that draws from given start noise, and new words learned at that noise."""

    def __init__(self, spec: dict, cfg: dict, device: str = "cuda", models: dict | None = None):
        """`spec`: a generator of configs/generators.yaml. `models` (tests): unet, text, tokenizer, scheduler_config."""
        import diffusers
        import torch
        m = models or self._load(spec, cfg["dtype"][device.split(":")[0]])
        self.torch, self.cfg, self.guidance, self.device = torch, cfg, spec["guidance"], device
        self.unet, self.text, self.tokenizer = m["unet"].to(device).eval(), m["text"].to(device).float().eval(), m["tokenizer"]
        self.dtype = next(self.unet.parameters()).dtype
        for p in (*self.unet.parameters(), *self.text.parameters()):
            p.requires_grad_(False)
        cls = getattr(diffusers, spec["scheduler"]["class"])
        self.new_schedule = lambda: cls.from_config(m["scheduler_config"], **(spec["scheduler"].get("kwargs") or {}))
        ab = self.new_schedule().alphas_cumprod.double()
        self.a, self.s = ab.sqrt(), (1 - ab).sqrt()
        self.power = power_map(cfg["power"], cfg["latent"]).to(device) * cfg["power_scale"]
        self._words = None
        self.text.get_input_embeddings().register_forward_hook(self._put_words)
        with torch.no_grad():
            self.empty = self.states("")

    @staticmethod
    def _load(spec: dict, dtype: str) -> dict:
        import diffusers
        import torch
        from transformers import CLIPTextModel, CLIPTokenizer
        kw = {"revision": spec["revision"], **({"variant": spec["variant"]} if spec.get("variant") else {})}
        return {"unet": diffusers.UNet2DConditionModel.from_pretrained(spec["model"], subfolder="unet", torch_dtype=getattr(torch, dtype), **kw),
                "text": CLIPTextModel.from_pretrained(spec["model"], subfolder="text_encoder", **kw),
                "tokenizer": CLIPTokenizer.from_pretrained(spec["model"], subfolder="tokenizer", revision=spec["revision"]),
                "scheduler_config": getattr(diffusers, spec["scheduler"]["class"]).load_config(
                    spec["model"], subfolder="scheduler", revision=spec["revision"])}

    # ------------------------------------------------------------------ words

    def _put_words(self, module, inputs, output):
        if self._words is None:
            return None
        out = output.clone()
        out[:, 1:1 + len(self._words)] = self._words.to(out.dtype)
        return out

    def states(self, prompt: str, words=None):
        """Text states (1, length, d) of a prompt, with the new word vectors (n, d) in front of it."""
        t, n = self.tokenizer, 0 if words is None else len(words)
        length = t.model_max_length
        ids = t(prompt, truncation=True, max_length=length - n).input_ids
        ids = ids[:1] + [ids[0]] * n + ids[1:]
        ids = self.torch.tensor([ids + [t.pad_token_id] * (length - len(ids))], device=self.device)
        self._words = words
        try:
            return self.text(ids)[0]
        finally:
            self._words = None

    def start_words(self, n: int):
        """n new vectors, all starting at the comma (a word that does little), told apart by a little noise."""
        torch = self.torch
        comma = self.tokenizer(",", add_special_tokens=False).input_ids[0]
        v = self.text.get_input_embeddings().weight[comma].detach().float().cpu()
        noise = torch.randn(n, len(v), generator=torch.Generator().manual_seed(self.cfg["init_seed"]))
        return (v[None].repeat(n, 1) + self.cfg["init_noise"] * noise).to(self.device)

    # ------------------------------------------------------------------ drawing

    def predict(self, x, t: int, states):
        return self.unet(x.to(self.dtype), t, encoder_hidden_states=states.to(self.dtype)).sample.float()

    def draw(self, states, noise):
        """Draws from `noise` (1, 4, h, w). -> ([(state, step, guided guess of the finished picture)], end)"""
        torch, h, out = self.torch, self.new_schedule(), []
        h.set_timesteps(self.cfg["steps"])
        with torch.no_grad():
            x = noise.to(self.device) * h.init_noise_sigma
            for t in h.timesteps:
                u, c = self.predict(torch.cat([x, x]), t, torch.cat([self.empty, states])).chunk(2)
                e, k = u + self.guidance * (c - u), int(t)
                out.append((x, k, (x - float(self.s[k]) * e) / float(self.a[k])))
                x = h.step(e, t, x).prev_sample
        return out, x

    def aims(self, points: list, end, z, noise) -> list[dict]:
        """The original's path as far as it can be told: our path, every guess moved by the visible part of what is missing
        at the end. Only the steps above `min_sigma`, where a picture gets its content. -> state, step, wanted push, what counts"""
        torch, h, out = self.torch, self.new_schedule(), []
        h.set_timesteps(self.cfg["steps"])
        with torch.no_grad():
            x, d = noise.to(self.device) * h.init_noise_sigma, z.to(self.device) - end
            for t, (_, k, guess) in zip(h.timesteps, points):
                a, s = float(self.a[k]), float(self.s[k])
                if s / a <= self.cfg["min_sigma"]:
                    break
                g = visible_share(s / a, self.power)
                e = (x - a * (guess + blur(d, g))) / s
                u = self.predict(x, t, self.empty)
                out.append({"x": x, "t": t, "u": u, "push": e - u, "count": g.sqrt()})
                x = h.step(e, t, x).prev_sample
        return out

    # ------------------------------------------------------------------ learning

    def _descend(self, words, steps: int, lr: float, loss_at) -> list[float]:
        """Adam on the word vectors, a third of the rate in the second half. Losses are scaled for half precision."""
        torch, c = self.torch, self.cfg["adam"]
        v = words.detach().clone().requires_grad_(True)
        opt, scale, losses = torch.optim.Adam([v], lr=lr, betas=tuple(c["betas"])), float(c["loss_scale"]), []
        for m in range(steps):
            if m == steps // 2:
                opt.param_groups[0]["lr"] = lr / 3
            while True:
                loss = loss_at(m, v)
                opt.zero_grad()
                (loss * scale).backward()
                if torch.isfinite(v.grad).all():
                    break
                scale /= 4
                if scale < c["min_loss_scale"]:
                    raise RuntimeError("gradients are not finite")
            v.grad /= scale
            opt.step()
            losses.append(float(loss.detach()))
        return v.detach(), losses

    def fit(self, prompt: str, words, aims: list[dict], steps: int, lr: float):
        """Fits the words to the wanted pushes, one drawing step per gradient step. Loss = share of the push not explained."""
        def loss_at(m, v):
            p = aims[m % len(aims)]
            push = self.guidance * (self.predict(p["x"], p["t"], self.states(prompt, v)) - p["u"])
            return (blur(push - p["push"], p["count"]) ** 2).sum() / (blur(p["push"], p["count"]) ** 2).sum()
        return self._descend(words, steps, lr, loss_at)

    def fit_anywhere(self, prompt: str, words, z, steps: int, lr: float, seed: int):
        """The rival: textual inversion. Predict random noise mixed into the picture at a random noise level."""
        torch, g, z = self.torch, self.torch.Generator().manual_seed(seed), z.to(self.device)
        def loss_at(m, v):
            if m not in cache:
                cache.clear()
                cache[m] = (int(torch.randint(0, len(self.a), (1,), generator=g)), torch.randn(z.shape, generator=g).to(self.device))
            k, n = cache[m]
            x = float(self.a[k]) * z + float(self.s[k]) * n
            return ((self.predict(x, k, self.states(prompt, v)) - n) ** 2).mean()
        cache: dict = {}
        return self._descend(words, steps, lr, loss_at)

    def learn(self, prompt: str, z, noise, rounds: int, steps: int, lr: float, n_words: int) -> list[dict]:
        """All rounds. -> per round the words (None in round 0: our prompt alone), the end of their drawing and the losses"""
        words, out = self.start_words(n_words), []
        with self.torch.no_grad():
            points, end = self.draw(self.states(prompt), noise)
        out.append({"words": None, "end": end, "losses": []})
        for r in range(rounds):
            words, losses = self.fit(prompt, words, self.aims(points, end, z, noise), steps, lr / (1 + r))
            with self.torch.no_grad():
                points, end = self.draw(self.states(prompt, words), noise)
            out.append({"words": words.cpu(), "end": end, "losses": losses})
        return out
