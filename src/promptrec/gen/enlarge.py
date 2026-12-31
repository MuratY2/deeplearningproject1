"""Real-ESRGAN x4plus (Wang et al. 2021, arXiv 2107.10833), the usual tool that makes a small or compressed picture four times
as wide. The network is written out here because the published package needs others that no longer install."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class DenseBlock(nn.Module):
    def __init__(self, n: int = 64, grow: int = 32):
        super().__init__()
        for i in range(5):
            setattr(self, f"conv{i + 1}", nn.Conv2d(n + i * grow, grow if i < 4 else n, 3, 1, 1))

    def forward(self, x):
        seen = [x]
        for i in range(4):
            seen.append(F.leaky_relu(getattr(self, f"conv{i + 1}")(torch.cat(seen, 1)), 0.2))
        return x + 0.2 * self.conv5(torch.cat(seen, 1))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = DenseBlock(), DenseBlock(), DenseBlock()

    def forward(self, x):
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class RealESRGAN(nn.Module):
    def __init__(self, blocks: int = 23):
        super().__init__()
        self.conv_first = nn.Conv2d(3, 64, 3, 1, 1)
        self.body = nn.Sequential(*[Block() for _ in range(blocks)])
        self.conv_body, self.conv_up1, self.conv_up2, self.conv_hr = (nn.Conv2d(64, 64, 3, 1, 1) for _ in range(4))
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

    @classmethod
    def published(cls, spec: dict, device: str) -> "RealESRGAN":
        """`spec`: repo, file, revision of the weights on the Hugging Face Hub."""
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        net = cls()
        net.load_state_dict(load_file(hf_hub_download(spec["repo"], spec["file"], revision=spec["revision"])))
        return net.to(device).eval().requires_grad_(False)

    def forward(self, x):
        act = lambda v: F.leaky_relu(v, 0.2)                                      # noqa: E731
        f = self.conv_first(x)
        f = f + self.conv_body(self.body(f))
        f = act(self.conv_up1(F.interpolate(f, scale_factor=2)))
        f = act(self.conv_up2(F.interpolate(f, scale_factor=2)))
        return self.conv_last(act(self.conv_hr(f)))

    @torch.no_grad()
    def enlarge(self, image):
        """A PIL picture four times as wide and as high."""
        from PIL import Image
        p = self.conv_last.weight
        x = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32).copy() / 255).permute(2, 0, 1)[None].to(p.device, p.dtype)
        y = (self(x)[0].float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(y)
