"""Do a few new words, learned at a picture's known start noise, bring the recreation closer? (configs/learned_words.yaml)

    python -m promptrec.experiments.learned_words run --data in --out out [--arms known,anywhere] [--shard 1/2]
    python -m promptrec.experiments.learned_words report --out out

--data has the format of promptrec.experiments.seed_test: images.json (image_id and the seed read from the picture),
images/<id>.png and captions/<id>.json. Per picture the first `prompts` candidates are drawn from that seed and the closest
one is kept (`start`), as in our method. Every arm begins with that prompt; its way of going on is set in the config:

  known      new words learned at the known start noise (promptrec.gen.known_noise), in rounds
  anywhere   ordinary textual inversion: as many gradient steps on random noise; drawn from the known start noise
  draw       no learning: the next candidates are drawn too, and the closest of all is kept (equal cost)

All pictures that are compared are drawn by the same sampler. Finished work is skipped; one file per picture and arm.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import yaml

from promptrec.experiments.seed_test import (Closeness, fingerprint, finished, load_inputs, paired, render_prompts, total,
                                             write_json)

CONFIG = "configs/learned_words.yaml"
LATENT_SCALE = 0.18215          # of the Stable Diffusion 1.x image encoder


def shard(rows: list, which: str) -> list:
    i, n = map(int, which.split("/"))
    if not 1 <= i <= n:
        raise ValueError(f"shard {which}: i/n with 1 <= i <= n")
    return rows[i - 1::n]


def keep(scores: dict[str, list[float]], choose: list[str]) -> int:
    return int(np.argmax(total(scores, choose)))


class Bench:
    """The models, loaded once: the drawing pipeline of our method, the same network for learning, encoder and scores."""

    def __init__(self, cfg: dict, device: str):
        from promptrec.gen.known_noise import KnownNoise
        from promptrec.gen.pipelines import Generator, load_generator_config
        from promptrec.gen.seed_search import load_encoder
        self.cfg, self.device = cfg, device
        self.score_cfg = yaml.safe_load(open(cfg["score_config"]))
        self.seed_cfg = yaml.safe_load(open(cfg["seed_config"]))
        spec = load_generator_config()[cfg["generator"]]
        self.gen = Generator(cfg["generator"], spec, device=device)
        pipe = self.gen.pipe
        self.net = KnownNoise(spec, cfg["net"], device, {
            "unet": pipe.unet, "text": copy.deepcopy(pipe.text_encoder), "tokenizer": pipe.tokenizer, "scheduler_config": pipe.scheduler.config})
        self.encoder = load_encoder(self.seed_cfg, device)
        self.close = Closeness(self.score_cfg, device)

    def latent(self, image):
        import torch
        from promptrec.gen.seed_search import latent
        return torch.as_tensor(np.asarray(latent(self.encoder, image, self.seed_cfg["size"])), dtype=torch.float32)[None] * LATENT_SCALE

    def noise(self, seed: int):
        import torch
        from promptrec.train.noise_reader import noise_of
        n = self.cfg["net"]["latent"]
        return torch.as_tensor(noise_of(int(seed), (4, n, n)).astype(np.float32))[None]

    def picture(self, end):
        import torch
        from PIL import Image
        with torch.no_grad():
            x = self.gen.pipe.vae.decode((end / LATENT_SCALE).to(self.gen.pipe.vae.dtype)).sample[0].float()
        return Image.fromarray(((x / 2 + .5).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())


def start(b: Bench, image, row: dict, texts: list[str]) -> dict:
    """Our prompts drawn from the read seed; the closest one is kept by the usual rule."""
    t = time.time()
    n = b.cfg["prompts"]
    pictures = render_prompts(b.gen, texts[:n], row["seed"], b.cfg["batch"])
    s = b.close(image, pictures)
    k = keep(s, b.cfg["choose"])
    return {"prompts": texts[:n], "scores": s, "kept": k, "prompt": texts[k], "seconds": time.time() - t}


def run_arm(b: Bench, arm: dict, image, z, row: dict, first: dict, texts: list[str]) -> tuple[dict, list, object]:
    """-> (record, pictures of every stage, words). Stage 0 of a learning arm is the kept prompt alone, same sampler."""
    from promptrec.seeds import derive_seed, load_seed_config
    net, t = b.net, time.time()
    if arm["way"] == "draw":
        n = b.cfg["prompts"]
        more = texts[n:n + arm["n"]]
        if len(more) < arm["n"]:
            raise ValueError(f"{row['image_id']}: {len(more)} further candidates, the arm needs {arm['n']}")
        s = b.close(image, render_prompts(b.gen, more, row["seed"], b.cfg["batch"]))
        both = {m: first["scores"][m] + s[m] for m in s}
        k = keep(both, b.cfg["choose"])
        prompt = (first["prompts"] + more)[k]
        words, ends = None, [net.draw(net.states(prompt), b.noise(row["seed"]))[1]]
        rounds, losses = [{"prompt": prompt, "place": k}], [[]]
    else:
        seed = row["seed"]
        if arm["noise"] == "other":
            seed = derive_seed(load_seed_config(), "eval", row["image_id"], 0) % 2 ** 32      # not the picture's own
        e, prompt = b.noise(seed), first["prompt"]
        if arm["way"] == "known":
            r = net.learn(prompt, z, e, arm["rounds"], arm["steps"], arm["lr"], arm["words"])
            words, ends, losses = [x["words"] for x in r], [x["end"] for x in r], [x["losses"] for x in r]
        else:
            w, l = net.fit_anywhere(prompt, net.start_words(arm["words"]), z, arm["steps"], arm["lr"], seed=b.cfg["rival_seed"])
            words, ends, losses = [None, w.cpu()], [net.draw(net.states(prompt, v), e)[1] for v in (None, w)], [[], l]
        rounds = [{"noise_seed": int(seed)} for _ in ends]
    seconds = time.time() - t
    pictures = [b.picture(x) for x in ends]
    s = b.close(image, pictures)
    for k, x in enumerate(rounds):
        x.update(scores={m: v[k] for m, v in s.items()}, latent_error=float(((ends[k].cpu() - z) ** 2).mean() / z.var()), losses=losses[k])
    return {"prompt": prompt, "rounds": rounds, "seconds": seconds}, pictures, words


def cmd_run(cfg: dict, data: Path, out: Path, device: str, arms: list[str], which: str) -> None:
    import torch
    from PIL import Image
    rows, texts_of = load_inputs(data)
    rows = shard(rows, which)
    unknown = set(arms) - set(cfg["arms"])
    if unknown:
        raise SystemExit(f"unknown arms {sorted(unknown)}")
    base = {r["image_id"]: fingerprint(texts_of[r["image_id"]][:cfg["prompts"]], r["seed"], cfg["generator"], cfg["choose"]) for r in rows}
    key = {(a, i): fingerprint(base[i], texts_of[i] if cfg["arms"][a]["way"] == "draw" else None, cfg["arms"][a], cfg["net"]) for a in arms for i in base}
    todo = [r for r in rows if any(not finished(out / a / f"{r['image_id']}.json", key[a, r["image_id"]]) for a in arms)
            or not finished(out / "start" / f"{r['image_id']}.json", base[r["image_id"]])]
    if not todo:
        return
    b = Bench(cfg, device)
    for n, r in enumerate(todo):
        i, f = r["image_id"], out / "start" / f"{r['image_id']}.json"
        image = Image.open(data / "images" / f"{i}.png").convert("RGB")
        if not finished(f, base[i]):
            write_json(f, {"image_id": i, "made_from": base[i], "seed": r["seed"], **start(b, image, r, texts_of[i])})
        first, z = json.loads(f.read_text()), b.latent(image).cpu()
        for a in arms:
            g = out / a / f"{i}.json"
            if finished(g, key[a, i]):
                continue
            rec, pictures, words = run_arm(b, cfg["arms"][a], image, z, r, first, texts_of[i])
            folder = out / "pictures" / i
            folder.mkdir(parents=True, exist_ok=True)
            for k, p in enumerate(pictures):
                p.save(folder / f"{a}_{k}.png")
            if words is not None:
                torch.save({f"<{i[:8]}>": words[-1]}, folder / f"{a}.pt")         # loads as a textual-inversion embedding
            write_json(g, {"image_id": i, "arm": a, "made_from": key[a, i], **rec})
            m = cfg["grade"][0]
            print(f"{n + 1}/{len(todo)} {i[:8]} {a}: {rec['seconds']:.0f} s, {m} {[round(x['scores'][m], 3) for x in rec['rounds']]}", flush=True)


def read_arm(out: Path, arm: str) -> dict[str, dict]:
    return {f.stem: json.loads(f.read_text()) for f in sorted((out / arm).glob("*.json"))}


def report(cfg: dict, out: Path) -> dict:
    """Last stage of every arm against the kept prompt alone (stage 0 of `known`, same sampler) and against each other."""
    done = {a: read_arm(out, a) for a in cfg["arms"]}
    done = {a: d for a, d in done.items() if d}
    ref = cfg["report"]["reference"]
    ids = sorted(i for i in done.get(ref, {}) if all(i in d for d in done.values()))
    if not ids:
        raise SystemExit("nothing to report yet")
    value = {a: {m: [done[a][i]["rounds"][-1]["scores"][m] for i in ids] for m in cfg["grade"]} for a in done}
    value["start"] = {m: [done[ref][i]["rounds"][0]["scores"][m] for i in ids] for m in cfg["grade"]}
    bs, res = cfg["report"]["bootstrap"], {"pictures": len(ids), "means": {a: {m: float(np.mean(v)) for m, v in x.items()} for a, x in value.items()}, "pairs": {}}
    res["by_round"] = {a: {m: [float(np.mean([done[a][i]["rounds"][k]["scores"][m] for i in ids])) for k in range(len(done[a][ids[0]]["rounds"]))]
                           for m in cfg["grade"]} for a in done}
    for x, y in cfg["report"]["pairs"]:
        if x in value and y in value:
            res["pairs"][f"{x} - {y}"] = {m: paired(value[x][m], value[y][m], bs["n_resamples"], bs["confidence"], bs["seed"]) for m in cfg["grade"]}
    res["seconds"] = {a: float(np.mean([d[i]["seconds"] for i in ids])) for a, d in done.items()}
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", default=None, help="comma list; default: every arm of the config")
    p.add_argument("--shard", default="1/1")
    p.add_argument("--device", default="cuda")
    p.add_argument("--config", default=CONFIG)
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.command == "run":
        if a.data is None:
            p.error("run needs --data")
        cmd_run(cfg, a.data, a.out, a.device, a.arms.split(",") if a.arms else list(cfg["arms"]), a.shard)
        return
    r = report(cfg, a.out)
    write_json(a.out / "report.json", r)
    print(f"{r['pictures']} pictures")
    for arm, m in r["means"].items():
        print(f"  {arm:16s}", "  ".join(f"{k} {v:.3f}" for k, v in m.items()))
    for name, d in r["pairs"].items():
        print(f"  {name}:", "  ".join(f"{k} {v['mean']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]" for k, v in d.items()))


if __name__ == "__main__":
    main()
