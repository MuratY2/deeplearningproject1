"""Per-image metrics.

  KaggleScorer     the competition's score: cosine similarity between
                   all-MiniLM-L6-v2 embeddings of predicted and true prompts
  ClipImageScorer  cosine similarity between CLIP image embeddings
  LpipsScorer      LPIPS distance (lower is more similar)
  DinoImageScorer  cosine similarity between DINOv2 CLS embeddings
  DreamSimScorer   DreamSim distance (lower is more similar); a perceptual
                   metric trained on human similarity judgements

Every scorer returns one value per image, in input order, so results can be
paired across methods for bootstrap intervals. Heavy libraries are imported
inside the classes so the rest of the package stays importable on CPU-only
machines without them.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def rowwise_cosine(a, b) -> np.ndarray:
    """Cosine similarity between a[i] and b[i] for every row i."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"expected two 2-D arrays of the same shape, got {a.shape} and {b.shape}")
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    if np.any(na < _EPS) or np.any(nb < _EPS):
        raise ValueError("zero-length embedding")
    return (a * b).sum(axis=1) / (na * nb)


def _device(device):
    import torch
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


class KaggleScorer:
    def __init__(self, model: str, revision: str, batch_size: int, device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.batch_size = batch_size
        self.model = SentenceTransformer(model, revision=revision, device=_device(device))

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=self.batch_size,
                                 convert_to_numpy=True, show_progress_bar=False)

    def score(self, predicted: list[str], reference: list[str]) -> np.ndarray:
        if len(predicted) != len(reference):
            raise ValueError("predicted and reference must have the same length")
        return rowwise_cosine(self.embed(predicted), self.embed(reference))


class ClipImageScorer:
    def __init__(self, model: str, revision: str, batch_size: int, device: str | None = None,
                 dtype: str = "float32"):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch = torch
        self.device = _device(device)
        self.dtype = getattr(torch, dtype)
        self.batch_size = batch_size
        self.processor = AutoProcessor.from_pretrained(model, revision=revision)
        self.model = AutoModel.from_pretrained(model, revision=revision, dtype=self.dtype)
        self.model.to(self.device).eval()

    def embed(self, images) -> np.ndarray:
        """L2-normalised image embeddings for a list of PIL images."""
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(images), self.batch_size):
                batch = [im.convert("RGB") for im in images[i:i + self.batch_size]]
                px = self.processor(images=batch, return_tensors="pt")["pixel_values"]
                feats = self.model.get_image_features(pixel_values=px.to(self.device, self.dtype))
                if not isinstance(feats, self.torch.Tensor):  # some transformers versions return an output object
                    feats = feats.pooler_output
                feats = self.torch.nn.functional.normalize(feats.float(), dim=-1)
                out.append(feats.cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0))

    def embed_text(self, texts: list[str]) -> np.ndarray:
        """L2-normalised text embeddings; texts longer than CLIP's 77 tokens are truncated."""
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                tok = self.processor.tokenizer(list(texts[i:i + self.batch_size]), padding=True, truncation=True,
                                               max_length=77, return_tensors="pt").to(self.device)
                feats = self.model.get_text_features(**tok)
                if not isinstance(feats, self.torch.Tensor):
                    feats = feats.pooler_output
                out.append(self.torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0))

    def similarity(self, images_a, images_b) -> np.ndarray:
        if len(images_a) != len(images_b):
            raise ValueError("images_a and images_b must have the same length")
        return rowwise_cosine(self.embed(images_a), self.embed(images_b))


class DinoImageScorer:
    """DINOv2 CLS-token embeddings; sensitive to texture and style as well as content."""

    def __init__(self, model: str, revision: str, batch_size: int, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        self.torch = torch
        self.device = _device(device)
        self.batch_size = batch_size
        self.processor = AutoImageProcessor.from_pretrained(model, revision=revision)
        self.model = AutoModel.from_pretrained(model, revision=revision).to(self.device).eval()

    def embed(self, images) -> np.ndarray:
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(images), self.batch_size):
                batch = [im.convert("RGB") for im in images[i:i + self.batch_size]]
                px = self.processor(images=batch, return_tensors="pt")["pixel_values"].to(self.device)
                cls = self.model(pixel_values=px).last_hidden_state[:, 0]
                out.append(self.torch.nn.functional.normalize(cls.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0))


class DreamSimScorer:
    """DreamSim (Fu et al., NeurIPS 2023). Distance = 1 - cosine of its embeddings."""

    def __init__(self, dreamsim_type: str = "ensemble", device: str | None = None,
                 cache_dir: str = "~/.cache/dreamsim"):
        import os

        import torch
        from dreamsim import dreamsim
        from filelock import FileLock
        cache_dir = os.path.expanduser(cache_dir)
        os.makedirs(cache_dir, exist_ok=True)  # dreamsim creates only the last folder level itself
        self.torch = torch
        self.device = _device(device)
        with FileLock(os.path.join(cache_dir, "load.lock")):  # it unpacks its files where another process may just read them
            self.model, self.preprocess = dreamsim(pretrained=True, device=self.device,
                                                   cache_dir=cache_dir, dreamsim_type=dreamsim_type)
        self.model.eval()

    def embed(self, images) -> np.ndarray:
        out = []
        with self.torch.inference_mode():
            for im in images:
                e = self.model.embed(self.preprocess(im.convert("RGB")).to(self.device))
                out.append(self.torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0))


def _lpips(net: str, version: str):
    """The package's own network. Its weights file has PyTorch's format from before version 1.6, which newer versions open only on request."""
    import os

    import lpips
    import torch
    model = lpips.LPIPS(net=net, version=version, verbose=False, pretrained=False)      # False: only its last layers are left out
    f = os.path.join(os.path.dirname(lpips.__file__), "weights", f"v{version}", f"{net}.pth")
    last = torch.load(f, map_location="cpu", weights_only=False)
    if not last or model.load_state_dict(last, strict=False).unexpected_keys:
        raise RuntimeError(f"{f} does not fit the package's network")
    return model


class LpipsScorer:
    def __init__(self, net: str, version: str, device: str | None = None):
        import torch
        self.torch = torch
        self.device = _device(device)
        self.model = _lpips(net, version).to(self.device).eval()

    def _tensor(self, im):
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 127.5 - 1.0  # LPIPS expects [-1, 1]
        return self.torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    def distance(self, images_a, images_b) -> np.ndarray:
        if len(images_a) != len(images_b):
            raise ValueError("images_a and images_b must have the same length")
        out = []
        with self.torch.inference_mode():
            for a, b in zip(images_a, images_b):
                if a.size != b.size:
                    raise ValueError(f"image sizes differ: {a.size} vs {b.size}; render at the input's size")
                d = self.model(self._tensor(a).to(self.device), self._tensor(b).to(self.device))
                out.append(float(d.flatten()[0]))
        return np.asarray(out)
