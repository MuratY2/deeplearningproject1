"""Does our fine-tuned prompt writer bring a picture closer at its own seed, even a little? Many pictures by new people: configs/writers.yaml.

    python -m promptrec.experiments.writers pick --root R --metadata metadata.parquet      once: chooses and fetches the pictures (rows.json, original/)
    python -m promptrec.experiments.writers pull --root R          pictures from the Hub, and earlier work of this test
    python -m promptrec.experiments.writers write --root R --shard 1/2     the written arms' prompts (prompts/<arm>/<id>.json)
    python -m promptrec.experiments.writers draw --root R --shard 1/2      every drawn arm: all its prompts quickly from the picture's seed, the closest
                                                                   once more in full quality (scores/<arm>/<id>.json, pictures/<arm>/<id>_*.webp)
    python -m promptrec.experiments.writers report --root R        the pairs of the config, once every picture is finished
    python -m promptrec.experiments.writers push --root R

Finished files are skipped; one made from other settings stops the run. `--limit` takes the first pictures only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from promptrec.experiments.seed_test import fingerprint, finished, write_json
from promptrec.seeds import derive_seed, load_seed_config
from promptrec.train.prefer import closest_of

CONFIG = "configs/writers.yaml"


class Arms:
    def __init__(self, cfg: dict, root: Path, limit: int | None = None):
        self.cfg, self.dir = cfg, root / cfg["hub_prefix"]
        self.rows = json.loads((self.dir / "rows.json").read_text())[:limit]

    def shard(self, shard: str) -> list[dict]:
        i, n = map(int, shard.split("/"))
        if not 1 <= i <= n:
            raise SystemExit(f"shard {shard}: i/n with 1 <= i <= n")
        return self.rows[i - 1::n]

    def file(self, kind: str, arm: str, image_id: str) -> Path:
        return self.dir / kind / arm / f"{image_id}.json"

    def picture(self, image_id: str):
        from PIL import Image
        return Image.open(self.dir / "original" / f"{image_id}.png").convert("RGB")

    def drawn(self) -> list[str]:
        return [name for name, a in self.cfg["arms"].items() if a.get("draw", True)]

    def prompts(self, arm: str, image_id: str) -> list[str]:
        """n prompts of an arm; a writer with fewer different ones is used again in order, as in the method."""
        a, n = self.cfg["arms"][arm], self.cfg["n"]
        if "control" in a:
            from promptrec.analysis.word_match import add_controls
            c = a["control"]
            sets = {k: [self.prompts(k, image_id)] for k in {"captions", c["front"], c["as_long_as"]}}
            return add_controls(sets, {arm: c}, a["joiner"])[arm][0]
        if "front" in a:
            return [f"{p}{a['joiner']}{c}" for p, c in zip(self.prompts(a["front"], image_id), self.prompts(a["then"], image_id), strict=True)]
        own = json.loads(self.file("prompts", arm, image_id).read_text())["prompts"]
        return [own[k % len(own)] for k in range(n)]


def choose_pictures(meta, c: dict, data_cfg: dict, used: set[str]) -> list[dict]:
    """One random picture each of c["n"] people from the groups set aside, nobody with a picture in `used`."""
    from promptrec.data.diffusiondb import _role_table, normalize_prompt
    from promptrec.train.corrector_pairs import image_id_of
    s, f = c["settings"], data_cfg["filter"]
    known = set(meta.user_name[meta.image_name.map(image_id_of).isin(used)])
    m = meta[(meta.width == s["width"]) & (meta.height == s["height"]) & (meta.step == s["step"]) & (meta.cfg == s["cfg"]) & (meta.sampler == s["sampler"])
             & (meta.prompt_nsfw < f["max_prompt_nsfw"]) & (meta.image_nsfw < f["max_image_nsfw"]) & meta.user_name.notna() & ~meta.user_name.isin(known)]
    m = m[_role_table(m.user_name, data_cfg["split"]).isin(c["people"]) & (m.prompt.map(normalize_prompt).str.len() >= f["min_prompt_chars"])]
    m = m.sort_values("image_name").sample(frac=1, random_state=c["order_seed"]).drop_duplicates("user_name")                 # a random picture of each
    m = m.sample(frac=1, random_state=c["order_seed"])[:c["n"]]                 # and the people in a random order: until here people with many pictures come first
    if len(m) < c["n"]:
        raise SystemExit(f"only {len(m)} people have such a picture")
    return [{"image_id": image_id_of(n), "image_name": n, "part_id": int(p), "seed": int(x), "prompt": t}
            for n, p, x, t in zip(m.image_name, m.part_id, m.seed, m.prompt)]


def cmd_pick(cfg: dict, root: Path, metadata: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from promptrec.data.same_seed import Zip, _getter
    from promptrec.hub import load_hub_config, repo_id
    c, data_cfg, out = cfg["pictures"], yaml.safe_load(Path("configs/data.yaml").read_text()), root / cfg["hub_prefix"]
    used = set(json.loads(Path(hf_hub_download(repo_id(load_hub_config(), "results"), c["exclude"], repo_type="dataset")).read_text()))
    cols = ["image_name", "prompt", "part_id", "seed", "step", "cfg", "sampler", "width", "height", "user_name", "image_nsfw", "prompt_nsfw"]
    rows = choose_pictures(pd.read_parquet(metadata, columns=cols), c, data_cfg, used)
    (out / "original").mkdir(parents=True, exist_ok=True)

    def one(r):
        f = out / "original" / f"{r['image_id']}.png"
        if not f.exists():
            data = Zip(_getter(data_cfg["source"]["repo_id"], data_cfg["source"]["revision"], r["part_id"], c["fetch"])).read(r["image_name"])
            f.with_suffix(".part").write_bytes(data)
            f.with_suffix(".part").replace(f)
    with ThreadPoolExecutor(c["fetch"]["workers"]) as pool:
        list(pool.map(one, rows))
    write_json(out / "rows.json", rows)
    print(f"{len(rows)} pictures below {out}")


def cmd_write(t: Arms, a) -> None:
    from promptrec.experiments.recreate_test import dedup_items
    from promptrec.vlm.propose import Proposer, distinct
    seeds, vlm0, n = load_seed_config(), yaml.safe_load(Path(t.cfg["vlm_config"]).read_text())["vlm"], t.cfg["n"]
    for arm, c in t.cfg["arms"].items():
        if "sampling" not in c:
            continue                                        # made of other arms' prompts
        vlm = {**vlm0, **c["sampling"]}
        if "adapter" in c:
            vlm["adapter"] = c["adapter"]                   # pinned to a commit, so that a later session goes on with the same files
        made = fingerprint(vlm, n, c.get("dedup", False), c["seed_index"], seeds, *_weights(c.get("adapter", {})))
        todo = [r for r in t.shard(a.shard) if not finished(t.file("prompts", arm, r["image_id"]), made)]
        if not todo:
            continue
        writer, t0 = Proposer(vlm, device=a.device), time.time()
        for k, r in enumerate(todo):
            iid = r["image_id"]
            texts, _ = writer.sample(t.picture(iid), derive_seed(seeds, "search", f"{iid}|{arm}", c["seed_index"]), vlm["instruction"])
            kept = distinct([dedup_items(x) if c.get("dedup") else x for x in texts], n)
            if not kept:
                raise SystemExit(f"{iid}: {arm} wrote no prompt")
            write_json(t.file("prompts", arm, iid), {"made_from": made, "prompts": kept})
            if (k + 1) % 25 == 0 or k + 1 == len(todo):
                print(f"write {arm} {a.shard}: {k + 1}/{len(todo)}, {(time.time() - t0) / (k + 1):.1f} s a picture", flush=True)
        del writer
        _free()


def _weights(adapter: dict) -> list[str]:
    """What tells two local adapters of one path apart (a pilot after a second training); a pinned one is told by its commit."""
    if "dir" not in adapter:
        return []
    import hashlib
    return [hashlib.sha256((Path(adapter["dir"]) / "adapter_model.safetensors").read_bytes()).hexdigest()]


def _free() -> None:
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cmd_draw(t: Arms, a) -> None:
    """The closest quick drawing by the method's rule is drawn once more as the originals were made; both pictures are kept."""
    from promptrec.experiments.seed_test import Closeness, render_prompts
    from promptrec.gen.pipelines import Generator, load_generator_config
    c, todo, specs = t.cfg["draw"], [], load_generator_config()
    quick, full, s, pic = specs[c["generator"]], specs[c["final"]], yaml.safe_load(Path(c["score_config"]).read_text()), c["pictures"]
    for r in t.shard(a.shard):
        for arm in t.drawn():
            ps = t.prompts(arm, r["image_id"])
            made = fingerprint(ps, r["seed"], quick, full, t.cfg["choose"], s["metrics"], s["layout_size"], c["batch"], pic)
            if not finished(t.file("scores", arm, r["image_id"]), made):
                todo.append((r, arm, ps, made))
    if not todo:
        return
    gen = Generator(c["generator"], quick, device=a.device)
    final, judge, t0 = Generator(c["final"], full, device=a.device, share=gen), Closeness(s, a.device), time.time()
    for k, (r, arm, ps, made) in enumerate(todo):
        if a.stop_at and time.time() > a.stop_at:
            print(f"draw {a.shard}: stopped at {k}/{len(todo)} because the session ends soon; start again to go on", flush=True)
            return
        iid, u = r["image_id"], list(dict.fromkeys(ps))
        original, drawings = t.picture(iid), render_prompts(gen, u, r["seed"], c["batch"])
        q = judge(original, drawings)
        q = {m: [v[u.index(p)] for p in ps] for m, v in q.items()}
        best = int(np.argmax(sum(np.array(q[m]) for m in t.cfg["choose"])))
        end = render_prompts(final, [ps[best]], r["seed"], 1)
        for name, im in (("quick", drawings[u.index(ps[best])]), ("final", end[0])):
            f = t.dir / "pictures" / arm / f"{iid}_{name}.{pic['format'].lower()}"
            f.parent.mkdir(parents=True, exist_ok=True)
            im.save(f, pic["format"], quality=pic["quality"])
        write_json(t.file("scores", arm, iid), {"made_from": made, "different": len(u), "scores": q, "picked": best,
                                                "final": {m: v[0] for m, v in judge(original, end).items()}})
        if (k + 1) % 30 == 0 or k + 1 == len(todo):
            print(f"draw {a.shard}: {k + 1}/{len(todo)}, {(time.time() - t0) / (k + 1):.1f} s for an arm of a picture", flush=True)


def returned(q: dict, choose: list[str], grade: str) -> float:
    """Grade of the picture the method hands over: the final drawing, or the quick one it was made from if the method's rule finds that closer."""
    quick = {m: v[q["picked"]] for m, v in q["scores"].items()}
    return (q["final"] if sum(q["final"][m] for m in choose) > sum(quick[m] for m in choose) else quick)[grade]


def compare(old: list[dict], new: list[dict], cfg: dict) -> dict:
    """One arm against another on the same pictures, new minus old: every grade for the returned picture, the closest of k quick drawings and the final drawing."""
    from promptrec.eval.stats import paired_bootstrap_diff
    c, out = cfg["report"], {}
    lines = [("returned", lambda q, g: returned(q, cfg["choose"], g))] + [(f"closest of {k}", lambda q, g, k=k: closest_of(q["scores"], cfg["choose"], g, k)) for k in c["of"]]
    lines += [("final", lambda q, g: q["final"][g])]
    for name, value in lines:
        for g in c["grade"]:
            x, y = (np.array([value(q, g) for q in s]) for s in (new, old))
            d = paired_bootstrap_diff(x, y, **c["bootstrap"])
            out[f"{name}, {g}"] = {"against": float(y.mean()), "arm": float(x.mean()), "mean": d["mean"], "low": d["low"], "high": d["high"],
                                   "lower_on": int((x < y).sum()), "n": len(x)}
    return out


def pooled(a: list[dict], b: list[dict]) -> list[dict]:
    """The quick drawings of two arms side by side, picture by picture: what the method could choose from if it drew both."""
    return [{"scores": {m: list(x["scores"][m]) + list(y["scores"][m]) for m in x["scores"]}} for x, y in zip(a, b, strict=True)]


def decide(s: dict[str, list[dict]], cfg: dict) -> dict:
    """The deciding lines, fixed before the start. With n of them each gets an interval of 1 - 0.05 / n, so that one of them comes out below 0 by
    luck in at most 5% of such tests."""
    from promptrec.eval.stats import paired_bootstrap_diff
    c, out = cfg["report"], {}
    grade, how = c["grade"][0], {**c["bootstrap"], "confidence": 1 - (1 - c["bootstrap"]["confidence"]) / len(c["decide"])}
    for d in c["decide"]:
        if d["picture"] == "returned":
            x, y = (np.array([returned(q, cfg["choose"], grade) for q in s[arm]]) for arm in (d["arm"], d["against"]))
        else:
            x, y = (np.array([closest_of(q["scores"], cfg["choose"], grade, len(q["scores"][grade])) for q in pooled(*(s[arm] for arm in d[k]))]) for k in ("arm", "against"))
        b = paired_bootstrap_diff(x, y, **how)
        name = f"{d['arm']} - {d['against']}, {d['picture']}, {grade}" if d["picture"] == "returned" else f"{' and '.join(d['arm'])} - {' and '.join(d['against'])}, {d['picture']}, {grade}"
        out[name] = {"against": float(y.mean()), "arm": float(x.mean()), "mean": b["mean"], "low": b["low"], "high": b["high"], "confidence": how["confidence"],
                     "lower_on": int((x < y).sum()), "n": len(x), "closer": bool(b["high"] < 0)}
    return out


def cmd_report(t: Arms, a) -> None:
    """Numbers only when every picture is finished: the number of pictures was fixed before, and nobody looks at a part."""
    left = [r["image_id"] for r in t.rows if any(not t.file("scores", arm, r["image_id"]).exists() for arm in t.drawn())]
    if left:
        print(f"{len(t.rows) - len(left)} of {len(t.rows)} pictures are finished: start the notebook once more, it goes on from there")
        return
    s, res = {arm: [json.loads(t.file("scores", arm, r["image_id"]).read_text()) for r in t.rows] for arm in t.drawn()}, {}
    print(f"{len(t.rows)} pictures; different prompts a picture: " + ", ".join(f"{arm} {np.mean([x['different'] for x in v]):.2f}" for arm, v in s.items()))
    res["decide"] = decide(s, t.cfg)
    print("\nThe deciding lines")
    for key, d in res["decide"].items():
        print(f"  {key}: {d['against']:.4f} -> {d['arm']:.4f}: {d['mean']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}] ({d['confidence']:.1%}), lower on {d['lower_on']} of {d['n']}: "
              + ("closer" if d["closer"] else "not shown to be closer"))
    for new, old in t.cfg["report"]["pairs"]:
        res[f"{new} - {old}"] = compare(s[old], s[new], t.cfg)
        print(f"\n{new} minus {old}")
        for key, d in res[f"{new} - {old}"].items():
            print(f"  {key:24} {d['against']:.4f} -> {d['arm']:.4f}: {d['mean']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}], lower on {d['lower_on']} of {d['n']}")
    write_json(t.dir / "report.json", res)


def cmd_pull(t_cfg: dict, root: Path) -> None:
    import tarfile
    from huggingface_hub import snapshot_download
    from promptrec.hub import load_hub_config, repo_id
    # one download for both: if the Hub does not answer, the inputs are missing too and the run stops, instead of doing finished work again
    snapshot_download(repo_id(load_hub_config(), "results"), repo_type="dataset", local_dir=root,
                      allow_patterns=[t_cfg["inputs"], *(f"{t_cfg['hub_prefix']}/{k}/*" for k in ("prompts", "scores"))])
    with tarfile.open(root / t_cfg["inputs"]) as f:
        f.extractall(root, filter="data")
    print(f"inputs below {root}, earlier work: {len(list((root / t_cfg['hub_prefix']).glob('scores/*/*.json')))} scored arms", flush=True)


def cmd_push(t: Arms, a) -> None:
    from promptrec.hub import load_hub_config, repo_id, upload_folder_retrying
    hub = load_hub_config()
    upload_folder_retrying(hub, repo_id=repo_id(hub, "results"), repo_type="dataset", folder_path=str(t.dir), path_in_repo=t.cfg["hub_prefix"],
                           ignore_patterns=["*.tmp", "*.tgz", "original/*"], commit_message=f"writers: {a.message}")


def main() -> None:
    commands = {"write": cmd_write, "draw": cmd_draw, "report": cmd_report, "push": cmd_push}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["pick", "pull", *commands])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--shard", default="1/1", help="i/n: this process's part of the pictures")
    ap.add_argument("--limit", type=int, help="only the first pictures of the random order")
    ap.add_argument("--message", default="results")
    ap.add_argument("--stop-at", type=float, help="draw: start nothing new after this time (seconds since 1970)")
    ap.add_argument("--metadata", type=Path, help="pick: DiffusionDB's metadata.parquet")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.command == "pick":
        cmd_pick(cfg, a.root, a.metadata)
    elif a.command == "pull":
        cmd_pull(cfg, a.root)
    else:
        commands[a.command](Arms(cfg, a.root, a.limit), a)


if __name__ == "__main__":
    main()
