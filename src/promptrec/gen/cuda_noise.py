"""The start noise a CUDA GPU draws for a seed, computed on the CPU, so stored GPU renders can be made again without one.

torch draws CUDA normal noise with Philox4x32-10 (key = the seed, one counter per element) and Box-Muller; the CPU
generator uses another algorithm, so the same seed gives another picture there. With this noise SDXL-Turbo in bfloat16 on
a CPU gave stored fp16 GPU renders back at 26 to 31 dB PSNR (3 images, 2026-12-22; 10 to 14 dB with CPU noise): the same
picture to the eye, not the same pixels.
"""

from __future__ import annotations

import numpy as np

_MASK = np.uint64(0xFFFFFFFF)


def philox4x32(seed: int, n: int) -> list[np.ndarray]:
    """Philox4x32-10 at counters (0, 0, i, 0), i < n, under the 64-bit key `seed`: four arrays of 32-bit words."""
    u = np.uint64
    c = [np.zeros(n, u), np.zeros(n, u), np.arange(n, dtype=u), np.zeros(n, u)]
    k0, k1 = seed & 0xFFFFFFFF, seed >> 32
    for _ in range(10):
        p0, p1 = c[0] * u(0xD2511F53), c[2] * u(0xCD9E8D57)
        c = [(p1 >> u(32)) ^ c[1] ^ u(k0), p1 & _MASK, (p0 >> u(32)) ^ c[3] ^ u(k1), p0 & _MASK]
        k0, k1 = (k0 + 0x9E3779B9) & 0xFFFFFFFF, (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return c


def cuda_randn(seed: int, shape: tuple[int, ...]) -> np.ndarray:
    """float32 array equal (up to rounding) to torch.randn(shape, generator=torch.Generator("cuda").manual_seed(seed))."""
    x, y, _, _ = philox4x32(int(seed), int(np.prod(shape)))
    inv = 2.3283064365386963e-10                                   # 2 ** -32
    r = np.sqrt(-2.0 * np.log(x.astype(np.float64) * inv + inv / 2))
    return (r * np.sin(2 * np.pi * (y.astype(np.float64) * inv + inv / 2))).astype(np.float32).reshape(shape)
