"""Cost accounting: renders and seconds per target image.

The proposal counts every search render. Wrap the generator call in
`meter.render(...)` and the whole per-image work (prediction, renders,
scoring) in `with meter.image(image_id):`, so seconds per image include
everything a method does for that image, and renders are counted where they
happen.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import contextmanager


class RenderMeter:
    def __init__(self, sync: Callable[[], None] | None = None):
        # sync: e.g. torch.cuda.synchronize, so GPU work is finished before the clock is read
        self._sync = sync or (lambda: None)
        self._current: dict | None = None
        self.records: list[dict] = []

    @contextmanager
    def image(self, image_id: str):
        if self._current is not None:
            raise RuntimeError("meter.image() blocks cannot be nested")
        self._sync()
        rec = {"image_id": image_id, "renders": 0, "seconds": 0.0}
        self._current = rec
        start = time.perf_counter()
        try:
            yield rec
        finally:
            self._sync()
            rec["seconds"] = time.perf_counter() - start
            self._current = None
        self.records.append(rec)  # only images that finished without an error are recorded

    def render(self, fn: Callable, *args, n: int = 1, **kwargs):
        """Call the generator; `n` is the number of images this call renders (batching)."""
        if self._current is None:
            raise RuntimeError("meter.render() must be called inside a meter.image() block")
        if n < 1:
            raise ValueError("n must be >= 1")
        out = fn(*args, **kwargs)
        self._current["renders"] += n
        return out
