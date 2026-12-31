"""Trains the prompt writer on drawings: prompts whose drawing from the picture's own seed came out closer are preferred (DPO,
arXiv 2305.18290). The reference model is the same model with the adapter switched off. Settings: configs/prefer.yaml.

Work files under <root>/<folder>/; every step skips what is finished. The pictures are those of promptrec.train.corrector_pairs
(`rows`), read from <root>/<its hub_prefix>/. Nothing is fetched from or sent to the Hub.

  write   n prompts per picture (prompts/<set>/<id>.json); --set train | base | after
  draw    every prompt drawn from the picture's seed and scored (scores/<set>/<id>.json)
  pairs   preferred / other prompt per picture (pairs.json)
  train   the adapter (run/), resumable
  gate    did training move the model towards the closer prompt on the held-out `check` pictures? Ends with exit code 3 if not
  report  test pictures: closest of k before (`base`) and after training, paired bootstrap
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import yaml

from promptrec.experiments.seed_test import fingerprint, finished, write_json
from promptrec.seeds import derive_seed, load_seed_config
from promptrec.train.lora import IGNORE, _save, image_path, lr_at, update_rows

log = logging.getLogger("promptrec.prefer")
CONFIG = "configs/prefer.yaml"
SETS = {"train": ("train", "check"), "base": ("test",), "after": ("test",)}     # set of prompts -> parts of the pictures


# --------------------------------------------------------------------------
# pure helpers (tested on CPU)

def parts(rows: list[dict], c: dict) -> dict[str, list[dict]]:
    """The pictures of each part; training, check and test pictures never overlap."""
    tr, va = [r for r in rows if r["part"] == "train"], [r for r in rows if r["part"] == "val"]
    k = c["n_train"] + c["n_check"]
    out = {"train": tr[:c["n_train"]], "check": tr[c["n_train"]:k], "test": (va + tr[k:])[:c["n_test"]]}
    if len(tr) < k or len(out["test"]) < c["n_test"]:
        raise ValueError("fewer pictures than the settings ask for")
    ids = [r["image_id"] for p in out.values() for r in p]
    if len(set(ids)) != len(ids):
        raise ValueError("a picture is in two parts")
    return out


def shard_of(rows: list[dict], size: int, shard: str) -> list[list[dict]]:
    i, n = map(int, shard.split("/"))
    if not 1 <= i <= n:
        raise ValueError(f"shard {shard}: i/n with 1 <= i <= n")
    return [rows[k:k + size] for k in range(0, len(rows), size)][i - 1::n]


def reward(scores: dict[str, list[float]], names: list[str]) -> np.ndarray:
    return np.sum([scores[n] for n in names], axis=0)


def make_pairs(prompts: list[str], r: np.ndarray, per_picture: int, min_gap: float) -> list[tuple[str, str, float]]:
    """(closer prompt, other prompt, gap): rank k against rank k + per_picture."""
    order = np.argsort(-np.asarray(r), kind="stable")
    out = []
    for k in range(min(per_picture, len(order) - per_picture)):
        a, b = int(order[k]), int(order[k + per_picture])
        if r[a] - r[b] >= min_gap:
            out.append((prompts[a], prompts[b], float(r[a] - r[b])))
    return out


def row_logps(model, batch: dict, amp: bool):
    """Log-probability of every row's answer (sum over its tokens), float32; vocabulary logits only at answer positions."""
    import torch
    labels = batch["labels"]
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    keep = labels[:, 1:] != IGNORE
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        hidden = core.model(**{k: v for k, v in batch.items() if k != "labels"}).last_hidden_state
        picked = core.lm_head(hidden[:, :-1][keep])
    nll = torch.nn.functional.cross_entropy(picked.float(), labels[:, 1:][keep], reduction="none")
    row = torch.arange(len(labels), device=labels.device)[:, None].expand_as(keep)[keep]
    return -torch.zeros(len(labels), device=nll.device).index_add(0, row, nll)


def closest_of(q: dict, choose: list[str], grade: str, k: int) -> float:
    """Grade of the drawing kept by `choose` among k drawings, averaged over every choice of k of the drawings."""
    r, g = reward(q, choose), q[grade]
    return float(np.mean([g[max(s, key=lambda i: r[i])] for s in itertools.combinations(range(len(r)), k)]))


def gate_result(rows: list[dict], c: dict) -> dict:
    """rows: image_id, margin, closer, other (change of the two log-probabilities against the reference) per check pair."""
    from promptrec.eval.stats import bootstrap_mean
    by = {}
    for x in rows:
        by.setdefault(x["image_id"], []).append(x["margin"] > 0)
    b = bootstrap_mean(np.array([np.mean(v) for v in by.values()]), **c)
    return {"favours_closer": b, "pictures": len(by), "passed": bool(b["low"] > 0.5), **{f"change_{k}": float(np.mean([x[k] for x in rows])) for k in ("closer", "other")}}


def merge(base: dict, over: dict) -> dict:
    return {**base, **{k: merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v for k, v in over.items()}}


def dpo_loss(policy, reference, beta: float):
    """policy, reference: [closer, other] log-probabilities. Returns the loss and the margin, which is positive when the
    trained model favours the closer prompt more than the reference does."""
    import torch
    margin = (policy[0] - policy[1]) - (reference[0] - reference[1])
    return -torch.nn.functional.logsigmoid(beta * margin), margin


# --------------------------------------------------------------------------
# commands

class Work:
    def __init__(self, cfg: dict, root: Path):
        p = yaml.safe_load(Path(cfg["pictures"]["config"]).read_text())
        self.cfg, self.dir, self.src, self.p = cfg, root / cfg["folder"], root / p["hub_prefix"], p
        self.parts = parts(json.loads((self.src / "rows.json").read_text()), cfg["pictures"])

    def groups(self, name: str, shard: str) -> list[list[dict]]:
        """The pictures of one generate call each; shard "i/n" is every n-th of them, so that n machines can share the work."""
        return shard_of([r for part in SETS[name] for r in self.parts[part]], self.cfg["writer"]["pictures"], shard)

    def picture(self, image_id: str):
        from PIL import Image
        return Image.open(image_path(self.src / "original", image_id, self.p["nest"], self.p["images"]["format"].lower())).convert("RGB")

    def file(self, kind: str, name: str, image_id: str) -> Path:
        return self.dir / kind / name / f"{image_id}.json"

    def read(self, kind: str, name: str, image_id: str) -> dict:
        return json.loads(self.file(kind, name, image_id).read_text())


def cmd_write(w: Work, a) -> None:
    from promptrec.vlm.propose import Proposer
    c, seeds = w.cfg["writer"], load_seed_config()
    vlm = yaml.safe_load(Path(c["vlm_config"]).read_text())["vlm"]
    vlm.update(c.get("vlm", {}))
    groups = w.groups(a.set, a.shard)
    made = fingerprint(vlm, c["n"], c["pictures"], c["seed_index"])
    if a.set == "after":
        state = json.loads((w.dir / "run" / "state.json").read_text())
        if not state["done"]:
            raise SystemExit("the training is not finished")
        vlm.update(adapter={"dir": str(w.dir / "run" / "adapter")}, merge_adapter=False)
        made = fingerprint(made, state["config_hash"])
    todo = [g for g in groups if not all(finished(w.file("prompts", a.set, r["image_id"]), fingerprint(made, [x["image_id"] for x in g])) for r in g)]
    if not todo:
        return
    prop, t0 = Proposer(vlm, device=a.device), time.time()
    for n, g in enumerate(todo):
        images = [im for r in g for im in [w.picture(r["image_id"])] * c["n"]]
        out = prop.sample_each(images, derive_seed(seeds, "search", g[0]["image_id"], c["seed_index"]), vlm["temperature"])
        for k, r in enumerate(g):
            texts = [x for x in out[k * c["n"]:(k + 1) * c["n"]] if x]
            if not texts:
                raise SystemExit(f"{r['image_id']}: no prompt")
            write_json(w.file("prompts", a.set, r["image_id"]), {"made_from": fingerprint(made, [x["image_id"] for x in g]), "prompts": [texts[j % len(texts)] for j in range(c["n"])]})
        if (n + 1) % 10 == 0 or n + 1 == len(todo):
            print(f"write {a.set} {n + 1}/{len(todo)} calls, {(time.time() - t0) / (n + 1) / len(g):.2f} s a picture, peak {_peak():.1f} GiB", flush=True)


def _peak() -> float:
    import torch
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


def cmd_draw(w: Work, a) -> None:
    from promptrec.experiments.seed_test import Closeness, render_prompts
    from promptrec.gen.pipelines import Generator, load_generator_config
    c, spec = w.cfg["draw"], load_generator_config()[w.cfg["draw"]["generator"]]
    s = yaml.safe_load(Path(c["score_config"]).read_text())
    s["metrics"] = {k: s["metrics"][k] for k in c["metrics"]}
    todo = []
    kept = {r["image_id"] for r in w.parts["test"][:c["keep"]]} if a.set != "train" else set()
    for r in [x for g in w.groups(a.set, a.shard) for x in g]:
        ps = w.read("prompts", a.set, r["image_id"])["prompts"]
        made = fingerprint(ps, r["seed"], spec, s["metrics"], s["layout_size"])
        if not finished(w.file("scores", a.set, r["image_id"]), made):
            todo.append((r, ps, made))
    if not todo:
        return
    gen, judge, t0 = Generator(c["generator"], spec, device=a.device), Closeness(s, a.device), time.time()
    for n, (r, ps, made) in enumerate(todo):
        u = list(dict.fromkeys(ps))
        pictures = render_prompts(gen, u, r["seed"], c["batch"])
        q = judge(w.picture(r["image_id"]), pictures)
        if r["image_id"] in kept:
            for k, p in enumerate(ps):
                f = w.dir / "pictures" / a.set / r["image_id"] / f"{k}.webp"
                f.parent.mkdir(parents=True, exist_ok=True)
                pictures[u.index(p)].save(f, "WEBP", quality=90)
        write_json(w.file("scores", a.set, r["image_id"]), {"made_from": made, "scores": {m: [v[u.index(p)] for p in ps] for m, v in q.items()}})
        if (n + 1) % 20 == 0 or n + 1 == len(todo):
            print(f"draw {a.set} {n + 1}/{len(todo)}, {(time.time() - t0) / (n + 1):.2f} s a picture, peak {_peak():.1f} GiB", flush=True)


def cmd_pairs(w: Work, a) -> None:
    c, out = w.cfg["pairs"], []
    for part in SETS["train"]:
        for r in w.parts[part]:
            ps, q = w.read("prompts", "train", r["image_id"])["prompts"], w.read("scores", "train", r["image_id"])["scores"]
            out += [{"image_id": r["image_id"], "part": part, "closer": x, "other": y, "gap": g}
                    for x, y, g in make_pairs(ps, reward(q, c["reward"]), c["per_picture"], c["min_gap"]) if x != y]
    write_json(w.dir / "pairs.json", out)
    print({p: sum(x["part"] == p for x in out) for p in SETS["train"]}, "pairs")


def _pair(w: Work, x: dict) -> list[dict]:
    im = w.picture(x["image_id"])
    return [{"image": im, "prompt": x[s]} for s in ("closer", "other")]


def _step(model, batcher, items: list[dict], device: str, amp: bool, beta: float, scaler, share: float, single: bool) -> float:
    """Loss and gradient of one pair. `single`: one row at a time (less memory); the gradient is the same, because the loss
    reaches the weights only through the two log-probabilities."""
    import torch
    parts_ = [[x] for x in items] if single else [items]
    with torch.no_grad(), model.disable_adapter():
        ref = torch.cat([row_logps(model, batcher(p, device), amp) for p in parts_])
    if not single:
        loss, _ = dpo_loss(row_logps(model, batcher(items, device), amp), ref, beta)
        scaler.scale(loss * share).backward()
        return float(loss.detach())
    with torch.no_grad():
        now = torch.cat([row_logps(model, batcher(p, device), amp) for p in parts_])
    now.requires_grad_()
    loss, _ = dpo_loss(now, ref, beta)
    loss.backward()
    for p, g in zip(parts_, now.grad.tolist()):
        scaler.scale(row_logps(model, batcher(p, device), amp).sum() * g * share).backward()
    return float(loss.detach())


def cmd_train(w: Work, a) -> None:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from promptrec.train.lora import Batcher, enable_checkpointing, load_base
    t, o, folder = w.cfg["train"], w.cfg["train"]["optim"], w.dir / "run"
    vlm = {**yaml.safe_load(Path(w.cfg["writer"]["vlm_config"]).read_text())["vlm"], **w.cfg["writer"].get("vlm", {})}
    data = json.loads((w.dir / "pairs.json").read_text())
    pairs = [x for x in data if x["part"] == "train"]
    if t.get("longest"):                # the pilot meets the peak memory in its first update
        pairs.sort(key=lambda x: -len(x["closer"]) - len(x["other"]))
    total = len(pairs) // (o["batch"] * o["accum"]) * t["epochs"]
    h = fingerprint(data, t, vlm)
    state = json.loads((folder / "state.json").read_text()) if (folder / "state.json").exists() else None
    if state and state["config_hash"] != h:
        raise SystemExit(f"{folder} holds a checkpoint of other settings or pairs: move it away")
    if state and state["done"]:
        return
    amp = str(a.device).startswith("cuda") and vlm["dtype"] == "float16"
    processor, base = load_base(vlm, a.device)
    enable_checkpointing(base)
    if state:
        model = PeftModel.from_pretrained(base, str(folder / "adapter"), is_trainable=True)
    else:
        lc = t["lora"]
        torch.manual_seed(o["seed"])
        model = get_peft_model(base, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], target_modules=lc["target_modules"], bias="none"))
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any(p.dtype != torch.float32 for p in params):
        raise SystemExit("the adapter weights must be float32")
    opt = torch.optim.AdamW(params, lr=o["lr"], betas=tuple(o["betas"]), weight_decay=o["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=o["init_scale"], enabled=amp)
    records, start, seconds, single = [], 0, 0.0, False
    if state:
        saved = torch.load(folder / "opt.pt", map_location=a.device)
        opt.load_state_dict(saved["opt"])
        scaler.load_state_dict(saved["scaler"])
        records, start, seconds = [json.loads(x) for x in (folder / "log.jsonl").read_text().splitlines()], state["update"], state["seconds"]
    batcher = Batcher(processor, vlm, t["max_answer_tokens"])
    model.train()
    stop = min(total, a.max_updates) if a.max_updates else total
    for u in range(start, stop):
        t0 = time.perf_counter()
        for g in opt.param_groups:
            g["lr"] = lr_at(u, total, o)
        n = o["batch"] * o["accum"]
        items = list(range(u * n, (u + 1) * n)) if t.get("longest") else [i for b in update_rows(np.arange(len(pairs)), u, o, t["order_seed"]) for i in b]
        repeats = 0
        while True:
            opt.zero_grad(set_to_none=True)
            losses, oom = [], False
            try:
                for i in items:
                    losses.append(_step(model, batcher, _pair(w, pairs[i]), a.device, amp, t["beta"], scaler, 1 / len(items), single))
            except torch.OutOfMemoryError:
                if single:
                    raise
                oom = True
            if oom:                     # free it outside the except block, then one row at a time from here on
                single = True
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"update {u + 1}: out of memory, one row at a time from here on", flush=True)
                continue
            if not np.isfinite(losses).all():
                raise FloatingPointError(f"update {u}: non-finite loss")
            scaler.unscale_(opt)
            norm = float(torch.nn.utils.clip_grad_norm_(params, o["max_grad_norm"]))
            scaler.step(opt)            # skipped by the scaler if a gradient is not finite, and the scale drops
            scaler.update()
            if math.isfinite(norm):
                break
            repeats += 1
            if repeats > o["max_repeats"]:
                raise FloatingPointError(f"update {u}: gradients not finite after {o['max_repeats']} repeats")
        seconds += time.perf_counter() - t0
        done = u + 1
        rec = {"update": done, "loss": float(np.mean(losses)), "one_row": single, "lr": lr_at(u, total, o), "grad_norm": norm, "seconds": seconds}
        records.append(rec)
        if done % t["log_every"] == 0 or done == stop:
            print(f"update {done}/{total}", {k: round(v, 6) for k, v in rec.items() if k != "update"}, f"peak {_peak():.1f} GiB", flush=True)
        if done % t["save_every"] == 0 or done == stop:
            folder.mkdir(parents=True, exist_ok=True)
            _save(folder, model, opt, scaler, {"update": done, "total": total, "config_hash": h, "seconds": seconds, "done": done >= total, "peak_gib": _peak()}, records)


def cmd_gate(w: Work, a) -> None:
    import torch
    from peft import PeftModel
    from promptrec.train.lora import Batcher, load_base
    t = w.cfg["train"]
    vlm = {**yaml.safe_load(Path(w.cfg["writer"]["vlm_config"]).read_text())["vlm"], **w.cfg["writer"].get("vlm", {})}
    state = json.loads((w.dir / "run" / "state.json").read_text())
    if not state["done"]:
        raise SystemExit("the training is not finished")
    amp = str(a.device).startswith("cuda") and vlm["dtype"] == "float16"
    processor, base = load_base(vlm, a.device)
    model = PeftModel.from_pretrained(base, str(w.dir / "run" / "adapter")).eval()
    batcher, rows = Batcher(processor, vlm, t["max_answer_tokens"]), []
    with torch.no_grad():
        for x in json.loads((w.dir / "pairs.json").read_text()):
            if x["part"] == "check":
                b = batcher(_pair(w, x), a.device)
                with model.disable_adapter():
                    ref = row_logps(model, b, amp)
                d = (row_logps(model, b, amp) - ref).tolist()
                rows.append({"image_id": x["image_id"], "margin": d[0] - d[1], "closer": d[0], "other": d[1], "gap": x["gap"]})
    out = gate_result(rows, t["gate"])
    write_json(w.dir / "gate.json", {**out, "rows": rows, "config_hash": state["config_hash"]})
    print("gate", json.dumps(out, default=float), flush=True)
    if not out["passed"] and not a.pilot:
        raise SystemExit(3)


def test_report(before: list[dict], after: list[dict], c: dict) -> dict:
    """before / after: per picture the scores of its prompts. Differences are after - before, one value per picture."""
    from promptrec.eval.stats import paired_bootstrap_diff
    out = {}
    for k in c["of"]:
        for g in c["grade"]:
            x, y = (np.array([closest_of(q, c["choose"], g, k) for q in s]) for s in (before, after))
            out[f"closest of {k}, {g}"] = {"before": float(x.mean()), "after": float(y.mean()), "diff": paired_bootstrap_diff(y, x, **c["bootstrap"]), "lower_on": int((y < x).sum()), "n": len(x)}
    return out


def cmd_report(w: Work, a) -> None:
    ids, c = [r["image_id"] for r in w.parts["test"]], w.cfg["test"]
    out = test_report(*[[w.read("scores", s, i)["scores"] for i in ids] for s in ("base", "after")], c)
    texts = {s: [w.read("prompts", s, i)["prompts"] for i in ids] for s in ("base", "after")}
    out["words"] = {s: float(np.mean([len(p.split()) for ps in v for p in ps])) for s, v in texts.items()}
    out["different prompts a picture"] = {s: float(np.mean([len(set(ps)) for ps in v])) for s, v in texts.items()}
    first = out[f"closest of {c['of'][0]}, {c['grade'][0]}"]
    out["passed"] = bool(first["diff"]["high"] < 0)
    write_json(w.dir / "report.json", out)
    print(json.dumps(out, indent=1, default=float))


def main() -> None:
    commands = {"write": cmd_write, "draw": cmd_draw, "pairs": cmd_pairs, "train": cmd_train, "gate": cmd_gate, "report": cmd_report}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(commands))
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--set", choices=list(SETS), default="train")
    ap.add_argument("--shard", default="1/1", help="write / draw: i/n, this machine's part of the work")
    ap.add_argument("--pilot", action="store_true", help="the small run of the config's `pilot` block, in its own folder")
    ap.add_argument("--max-updates", type=int)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = yaml.safe_load(Path(a.config).read_text())
    commands[a.command](Work(merge(cfg, cfg["pilot"]) if a.pilot else cfg, a.root), a)


if __name__ == "__main__":
    main()
