"""Do picture tokens taught at the known start noise bring the recreation closer? (configs/picture_tokens.yaml)

    python -m promptrec.experiments.picture_tokens keep   --data in --out out                 our 16 prompts drawn, the closest one kept
    python -m promptrec.experiments.picture_tokens draw   --data in --out out --work work     every condition of the config
    python -m promptrec.experiments.picture_tokens report --out out

--data has the format of promptrec.experiments.seed_test (images.json with the seed read from each picture, images/, captions/).
--work is the folder of promptrec.train.picture_tokens with the trained arms. A condition names the weights of the picture tokens
(none, published or an arm), the words given with them (ours = the kept prompt, empty), their scale, the guidance and the start
noise (read from the picture, or another one). One file per condition and picture; finished work is skipped.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from promptrec.experiments.learned_words import LATENT_SCALE, keep, read_arm, shard
from promptrec.experiments.seed_test import Closeness, fingerprint, finished, load_inputs, paired, render_prompts, write_json
from promptrec.train.picture_tokens import CONFIG, Trainer, arm_settings, export


def check_conditions(cfg: dict) -> None:
    for name, c in cfg["conditions"].items():
        if c["weights"] not in ("none", "published", *cfg["arms"]) or c["text"] not in ("ours", "empty") or c["noise"] not in ("read", "other"):
            raise ValueError(f"condition {name}: {c}")
        if (c["weights"] == "none") != ("scale" not in c) or "guidance" not in c:
            raise ValueError(f"condition {name}: every one needs a guidance, and a scale goes with picture tokens and only with them")


def cmd_keep(cfg: dict, data: Path, out: Path, device: str, which: str) -> None:
    from PIL import Image
    from promptrec.gen.pipelines import Generator, load_generator_config
    rows, texts = load_inputs(data)
    k, spec = cfg["keep"], load_generator_config()[cfg["generator"]]
    key = {r["image_id"]: fingerprint(k, spec, texts[r["image_id"]][:k["prompts"]], r["seed"]) for r in rows}
    todo = [r for r in shard(rows, which) if not finished(out / "kept" / f"{r['image_id']}.json", key[r["image_id"]])]
    if not todo:
        return
    gen, close = Generator(cfg["generator"], spec, device=device), Closeness(yaml.safe_load(open(cfg["score_config"])), device)
    for n, r in enumerate(todo):
        i, t = r["image_id"], time.time()
        p = texts[i][:k["prompts"]]
        s = close(Image.open(data / "images" / f"{i}.png").convert("RGB"), render_prompts(gen, p, r["seed"], k["batch"]))
        best = keep(s, k["choose"])
        write_json(out / "kept" / f"{i}.json", {"made_from": key[i], "seed": r["seed"], "prompts": p, "scores": s, "kept": best, "prompt": p[best], "seconds": time.time() - t})
        print(f"kept {n + 1}/{len(todo)} {i[:8]}", flush=True)


class Bench:
    """The generator with exchangeable picture tokens, the decoder and the scores."""

    def __init__(self, cfg: dict, work: Path, device: str, models: dict | None = None, vae=None, close=None):
        from promptrec.gen.seed_search import load_encoder
        self.cfg, self.work, self.tr = cfg, work, Trainer(cfg, device, models)
        self.sets, self.now = {"published": [p.detach().clone() for p in self.tr.net.parameters()]}, "published"
        self.vae = vae or load_encoder(yaml.safe_load(open(cfg["seed_config"])), device)
        self.close = close or Closeness(yaml.safe_load(open(cfg["score_config"])), device)

    def load(self, weights: str) -> None:
        import torch
        if weights == self.now:
            return
        new = self.sets["published"] if weights == "published" else export(self.work, weights)
        with torch.no_grad():
            for p, q in zip(self.tr.net.parameters(), new, strict=True):
                p.copy_(q)
        self.now = weights

    def noise(self, image_id: str, seed: int, which: str):
        import torch
        from promptrec.seeds import derive_seed, load_seed_config
        from promptrec.train.noise_reader import noise_of
        if which == "other":
            seed = derive_seed(load_seed_config(), "eval", image_id, 0) % 2 ** 32       # not the picture's own
        n = self.cfg["latent"]
        return torch.as_tensor(noise_of(int(seed), (4, n, n)).astype(np.float32))[None].to(self.tr.device), int(seed)

    def features(self, images: list):
        return self.tr.eye.features(self.tr.eye.pixels(images)).float()

    def draw(self, c: dict, features, noise, prompts: list[str]):
        """One picture per start noise and prompt, all at once."""
        import torch
        from promptrec.gen.picture_tokens import draw, new_scheduler
        tr, tokens = self.tr, None
        if c["weights"] != "none":
            self.load(c["weights"])
            with torch.no_grad():
                tokens = tr.net.look(features)
        sched = new_scheduler(tr.spec, self.cfg["steps"], tr.schedule)
        text = tr.states(prompts if c["text"] == "ours" else [""] * len(prompts))
        return draw(tr.unet, tr.net, sched, noise, tr.empty, text, tokens, c.get("scale", 1.0), c["guidance"])

    def picture(self, end):
        import torch
        from PIL import Image
        with torch.no_grad():
            x = self.vae.decode((end / LATENT_SCALE).to(self.vae.dtype)).sample[0].float()
        return Image.fromarray(((x / 2 + .5).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())


def cmd_draw(cfg: dict, data: Path, out: Path, work: Path, device: str, which: str, only: list[str] | None = None, bench=None) -> None:
    import torch
    from PIL import Image
    rows, _ = load_inputs(data)
    names = only or list(cfg["conditions"])
    trained = {c["weights"] for n, c in cfg["conditions"].items() if n in names} - {"none", "published"}
    made = {a: json.loads((work / "arms" / a / "history.json").read_text())["history"][-1] for a in sorted(trained)}      # ties results to the weights
    for a, h in made.items():
        if h["update"] != arm_settings(cfg, a)["updates"]:
            raise SystemExit(f"arm {a} is not finished: {h['update']} of {arm_settings(cfg, a)['updates']} updates")
    kept = {r["image_id"]: json.loads((out / "kept" / f"{r['image_id']}.json").read_text())["prompt"] for r in rows}
    key = {(n, r["image_id"]): fingerprint(cfg["conditions"][n], cfg["steps"], cfg["start"], cfg["generator"], r["seed"], kept[r["image_id"]],
                                           made.get(cfg["conditions"][n]["weights"])) for n in names for r in rows}
    todo = [(n, r) for n in names for r in shard(rows, which) if not finished(out / n / f"{r['image_id']}.json", key[n, r["image_id"]])]
    if not todo:
        return
    b, k = bench or Bench(cfg, work, device), 0
    for n in names:                                           # one condition after the other: the weights change rarely
        rows_n = [r for m, r in todo if m == n]
        for a in range(0, len(rows_n), cfg["draw_batch"]):
            part, c, t = rows_n[a:a + cfg["draw_batch"]], cfg["conditions"][n], time.time()
            images = [Image.open(data / "images" / f"{r['image_id']}.png").convert("RGB") for r in part]
            noises = [b.noise(r["image_id"], r["seed"], c["noise"]) for r in part]
            ends = b.draw(c, b.features(images) if c["weights"] != "none" else None, torch.cat([e for e, _ in noises]), [kept[r["image_id"]] for r in part])
            pictures = [b.picture(x[None]) for x in ends]
            seconds = (time.time() - t) / len(part)
            for r, image, p, (_, seed) in zip(part, images, pictures, noises):
                i, k = r["image_id"], k + 1
                f = out / "pictures" / i / f"{n}.png"
                f.parent.mkdir(parents=True, exist_ok=True)
                p.save(f)
                s = {m: v[0] for m, v in b.close(image, [p]).items()}
                write_json(out / n / f"{i}.json", {"image_id": i, "made_from": key[n, i], "noise_seed": seed, "scores": s, "seconds": seconds})
                print(f"draw {k}/{len(todo)} {n} {i[:8]} {cfg['grade'][0]} {s[cfg['grade'][0]]:.3f}", flush=True)


def report(cfg: dict, out: Path) -> dict:
    done = {n: read_arm(out, n) for n in cfg["conditions"]}
    done = {n: d for n, d in done.items() if d}
    if not done:
        raise SystemExit("nothing to report yet")
    ids = sorted(set.intersection(*(set(d) for d in done.values())))
    v = {n: {m: [d[i]["scores"][m] for i in ids] for m in cfg["grade"]} for n, d in done.items()}
    bs = cfg["report"]["bootstrap"]
    return {"pictures": len(ids), "means": {n: {m: float(np.mean(x)) for m, x in d.items()} for n, d in v.items()},
            "pairs": {f"{x} - {y}": {m: paired(v[x][m], v[y][m], bs["n_resamples"], bs["confidence"], bs["seed"]) for m in cfg["grade"]}
                      for x, y in cfg["report"]["pairs"] if x in v and y in v}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["keep", "draw", "report"])
    p.add_argument("--data", type=Path)
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", default=None, help="comma list of conditions; default: all of the config")
    p.add_argument("--shard", default="1/1")
    p.add_argument("--device", default="cuda")
    p.add_argument("--config", default=CONFIG)
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    check_conditions(cfg)
    if a.command == "keep":
        cmd_keep(cfg, a.data, a.out, a.device, a.shard)
    elif a.command == "draw":
        cmd_draw(cfg, a.data, a.out, a.work, a.device, a.shard, a.only.split(",") if a.only else None)
    else:
        r = report(cfg, a.out)
        write_json(a.out / "report.json", r)
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
