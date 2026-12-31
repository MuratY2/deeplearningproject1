"""Candidate prompts from a vision-language model (Qwen3-VL), and their log-probabilities.

    prop = Proposer(cfg["vlm"], device="cuda")
    texts = prop.sample(image, seed=123)          # distinct, cleaned candidates
    lp = prop.logprobs(image, texts)              # mean and sum token log-probability of each

With a trained adapter and `merge_adapter: false`, one loaded model gives both the trained prompts and the
zero-shot captions:
    with prop.adapter_off():
        captions, _ = prop.sample(image, seed=456)

Pure helpers (clean_candidate, distinct) are tested on CPU.
"""

from __future__ import annotations

import re

import numpy as np

_PREFIX = re.compile(r"^\s*(prompt|answer|stable diffusion prompt)\s*[:\-]\s*", re.IGNORECASE)
_QUOTES = "\"'`“”‘’"


def clean_candidate(text: str) -> str:
    """First non-empty line, without a 'Prompt:' prefix or wrapping quotes."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    s = _PREFIX.sub("", lines[0]).strip()
    while len(s) >= 2 and s[0] in _QUOTES and s[-1] in _QUOTES:
        s = s[1:-1].strip()
    return s


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def distinct(texts: list[str], limit: int) -> list[str]:
    """First `limit` non-empty texts that differ after lower-casing and whitespace collapsing."""
    seen, out = set(), []
    for t in texts:
        key = normalise(t)
        if key and key not in seen:
            seen.add(key)
            out.append(t)
            if len(out) == limit:
                break
    return out


def set_max_pixels(processor, max_pixels: int) -> None:
    """Qwen-VL: size["longest_edge"] is the maximum pixel count (a SizeDict in transformers 5, a dict before)."""
    ip = processor.image_processor
    if isinstance(ip.size, dict):
        ip.size["longest_edge"] = int(max_pixels)
    else:
        ip.size.longest_edge = int(max_pixels)


def adapter_dir(adapter: dict) -> str:
    """Local folder of a trained LoRA adapter: {"dir": path}, or {"repo": key in configs/hub.yaml,
    "path": folder in that repo, "revision": commit} (downloaded from the Hub)."""
    if adapter.get("dir"):
        return str(adapter["dir"])
    from huggingface_hub import snapshot_download
    from promptrec.hub import load_hub_config, repo_id
    root = snapshot_download(repo_id(load_hub_config(), adapter["repo"]), repo_type="model",
                             revision=adapter["revision"], allow_patterns=[f"{adapter['path']}/*"])
    return f"{root}/{adapter['path']}"


def merges_adapter(cfg: dict) -> bool:
    """cfg["merge_adapter"] (default true): merge a trained adapter into the model (what every batch run did).
    false keeps it as a separate layer, so that it can be switched off (Proposer.adapter_off)."""
    merge = cfg.get("merge_adapter", True)
    if not isinstance(merge, bool):
        raise ValueError(f"merge_adapter must be true or false, not {merge!r}")
    return merge


class Proposer:
    """cfg["adapter"] (optional, see adapter_dir): a trained LoRA adapter, merged into the model unless
    cfg["merge_adapter"] is false. An unmerged adapter can be switched off with `adapter_off()`, so one model in
    memory gives both the trained prompts and the zero-shot captions (two merged copies do not fit on a 15 GB T4).
    Note: unmerged, the adapter runs as a separate layer (peft keeps its weights in float32); in float16 the outputs
    can differ in the last digits from the merged model that the batch runs used, so sampled texts can differ too."""

    def __init__(self, cfg: dict, device: str = "cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.cfg, self.device = torch, cfg, device
        self.processor = AutoProcessor.from_pretrained(cfg["model"], revision=cfg["revision"])
        set_max_pixels(self.processor, cfg["image_max_pixels"])
        dtype = getattr(torch, cfg["dtype"])
        model = AutoModelForImageTextToText.from_pretrained(cfg["model"], revision=cfg["revision"], dtype=dtype)
        self.has_adapter, self.merged = bool(cfg.get("adapter")), merges_adapter(cfg)
        if self.has_adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model.to(device), adapter_dir(cfg["adapter"]))
            if self.merged:
                model = model.merge_and_unload()
                if any(p.dtype != dtype for p in model.parameters()):
                    raise RuntimeError("merging the adapter changed the model's dtype")
        self.model = model.to(device).eval()
        tok = self.processor.tokenizer
        self.stop_ids = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else self.stop_ids[1]

    def adapter_off(self):
        """Context manager: inside it the model samples without the adapter (the zero-shot model). Needs an unmerged
        adapter (merge_adapter: false); without an adapter it changes nothing."""
        import contextlib
        if not getattr(self, "has_adapter", False):
            return contextlib.nullcontext()
        if self.merged:
            raise ValueError("the adapter is merged into the model and cannot be switched off: set merge_adapter to false")
        return self.model.disable_adapter()

    def _inputs(self, image, instruction: str | None = None):
        text = instruction if instruction is not None else self.cfg["instruction"]
        images = image if isinstance(image, (list, tuple)) else [image]       # several pictures: shown in this order
        messages = [{"role": "user", "content": [*({"type": "image", "image": im.convert("RGB")} for im in images),
                                                 {"type": "text", "text": text}]}]
        return self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  return_dict=True, return_tensors="pt")

    def sample(self, image, seed: int, instruction: str | None = None) -> tuple[list[str], dict]:
        """Distinct cleaned candidates (at most n_candidates) and sampling statistics.
        `instruction` replaces the configured instruction (e.g. one with style examples).
        temperature 0 = greedy decoding: one deterministic answer, so n_sample must be 1."""
        torch, c = self.torch, self.cfg
        greedy = c["temperature"] == 0
        if greedy and c["n_sample"] != 1:
            raise ValueError("greedy decoding (temperature 0) gives one answer: set n_sample to 1")
        how = {"do_sample": False} if greedy else {"do_sample": True, "temperature": c["temperature"],
                                                   "top_p": c["top_p"], "top_k": c["top_k"]}
        inputs = self._inputs(image, instruction).to(self.device)
        n_prompt = inputs["input_ids"].shape[1]
        raw = []
        calls = 0
        cap = c["sample_batch"]
        oom_retries = 0
        while len(raw) < c["n_sample"]:
            b = min(cap, c["n_sample"] - len(raw))
            torch.manual_seed(int(seed) + calls)  # also seeds every CUDA device
            out = None
            try:
                with torch.inference_mode():
                    out = self.model.generate(**inputs, **how, max_new_tokens=c["max_new_tokens"],
                                              num_return_sequences=b, eos_token_id=self.stop_ids,
                                              pad_token_id=self.pad_id)
            except torch.OutOfMemoryError:
                if b == 1:
                    raise
            if out is None:  # out of memory: free outside the except block (it keeps tensors alive), halve, retry
                torch.cuda.empty_cache()
                cap = max(1, b // 2)
                oom_retries += 1
                continue
            raw += self.processor.tokenizer.batch_decode(out[:, n_prompt:], skip_special_tokens=True)
            del out
            calls += 1
            if len(distinct([clean_candidate(r) for r in raw], c["n_candidates"])) >= c["n_candidates"]:
                break
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # give the generation cache back before the next step
        cleaned = [clean_candidate(r) for r in raw]
        kept = distinct(cleaned, c["n_candidates"])
        stats = {"n_sampled": len(raw), "n_empty": sum(not x for x in cleaned), "n_kept": len(kept),
                 "n_prompt_tokens": int(n_prompt), "oom_retries": oom_retries}
        return kept, stats

    def sample_each(self, images: list, seed: int, temperature: float) -> list[str]:
        """One sampled, cleaned prompt per picture, all in one call; the pictures must have one size (no padding is needed then)."""
        torch, c = self.torch, self.cfg
        inputs = [self._inputs(im) for im in images]
        if len({x["input_ids"].shape[1] for x in inputs}) != 1:
            raise ValueError("the pictures of one call must have the same size")
        batch = {k: torch.cat([x[k] for x in inputs]).to(self.device) for k in inputs[0]}
        torch.manual_seed(int(seed))
        with torch.inference_mode():
            out = self.model.generate(**batch, do_sample=True, temperature=temperature, top_p=c["top_p"], top_k=c["top_k"],
                                      max_new_tokens=c["max_new_tokens"], eos_token_id=self.stop_ids, pad_token_id=self.pad_id)
        return [clean_candidate(t) for t in self.processor.tokenizer.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)]

    def logprobs(self, image, texts: list[str]) -> list[dict]:
        """Teacher-forced log-probability of each text as the assistant's answer (text + <|im_end|>)."""
        torch = self.torch
        inputs = self._inputs(image)
        prompt_ids = inputs["input_ids"][0]
        extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
        tok = self.processor.tokenizer
        results = []
        bs = self.cfg["logprob_batch"]
        for s in range(0, len(texts), bs):
            chunk = texts[s:s + bs]
            answers = [tok(t, add_special_tokens=False)["input_ids"] + [self.stop_ids[0]] for t in chunk]
            seqs = [torch.cat([prompt_ids, torch.tensor(a)]) for a in answers]
            length = max(len(q) for q in seqs)
            ids = torch.full((len(seqs), length), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(seqs), length), dtype=torch.long)
            for i, q in enumerate(seqs):  # right padding: positions of real tokens are unchanged
                ids[i, :len(q)] = q
                mask[i, :len(q)] = 1
            batch = {"input_ids": ids, "attention_mask": mask}
            for k, v in extra.items():
                if k == "pixel_values":
                    batch[k] = torch.cat([v] * len(seqs))
                elif k == "image_grid_thw":
                    batch[k] = v.repeat(len(seqs), 1)
                elif k == "mm_token_type_ids":  # zeros for the appended answer tokens
                    t = torch.zeros((len(seqs), length), dtype=v.dtype)
                    t[:, :v.shape[1]] = v
                    batch[k] = t
                else:
                    raise KeyError(f"unexpected processor output {k!r}; extend Proposer.logprobs")
            batch = {k: v.to(self.device) for k, v in batch.items()}
            # Only the answer positions need vocabulary logits (the logits at position p predict token p + 1).
            # Computing them for the whole sequence needs about 5 GB at batch 8 and ran out of memory on a T4.
            start = len(prompt_ids) - 1
            keep = torch.arange(start, length - 1, device=self.device)
            with torch.inference_mode():
                logits = self.model(**batch, logits_to_keep=keep).logits  # [batch, len(keep), vocab]
                target = batch["input_ids"][:, start + 1:length]
                picked = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1).float()
                tlp = (picked - torch.logsumexp(logits.float(), dim=-1)).cpu().numpy()
            del logits
            for i, a in enumerate(answers):
                vals = tlp[i, :len(a)]
                if not np.all(np.isfinite(vals)):
                    raise FloatingPointError("non-finite log-probability (fp16 overflow?)")
                results.append({"logprob_sum": float(vals.sum()), "logprob_mean": float(vals.mean()),
                                "n_tokens": len(a)})
        return results
