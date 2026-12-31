"""How close pictures brought back from small copies come to the originals.

    python -m promptrec.experiments.small_test rivals --data IN --out PICS
    python -m promptrec.experiments.small_test grade --data IN --out PICS --names ours,esrgan
    python -m promptrec.experiments.small_test report --data IN --out PICS --names ours,esrgan --read READ --users USERS
    python -m promptrec.experiments.small_test kinds --data IN --out PICS --reader WEIGHTS

IN holds images/<id>.png, the originals, and seeds.json ({id: seed}: the pictures that count). PICS holds one folder of pictures per method.
`rivals` makes what needs no seed: the copy as it is found (small), enlarged plainly (cubic) and by Real-ESRGAN (esrgan, then plainly the
rest; esrgan2: twice in a row, then made smaller).
`grade` scores the pictures of the named methods against the originals into PICS/grades.json; a picture that has changed, or was scored without
one of the scores or with another `fine_from`, is scored again.
`report` compares the first name with the others, picture by picture: means, difference, 95% bootstrap intervals over pictures and over users
({id: user} in USERS). READ holds the seeds that were really read ({id: seed}). Where there is none, the answer of every method that draws from
a seed (`--seeded`, the first name if not said) is the `fallback` picture, whatever its folder holds. A picture drawn from a seed that was read
wrong counts as that method's answer; the report names it. Pictures drawn from the listed seeds are compared only with `--listed`.
`kinds` asks how well the seed reader (`promptrec.train.forecast`, arm `reader`, its state in WEIGHTS) copes with copies made in other ways
than those it learned from: how far the true seed stands out, and on how many pictures it would pass the cuts of the seed search, which is
the same as being found (that a wrong seed gets as far is ruled out by `min_score`). No search is run. Into PICS/kinds.json.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path as File

import numpy as np

from promptrec.experiments.seed_test import psnr, write_json
from promptrec.train.small_copy import enlarger, found, load_config

CONFIG = "configs/small_test.yaml"
GREY = np.array([0.299, 0.587, 0.114])


def fine(a, b, first: float) -> float:
    """Correlation of the brightness of two pictures of the same size, only of the detail of at least `first` cycles across the picture; 0 when one has none."""
    x, y = (np.fft.fft2(np.asarray(im.convert("RGB"), dtype=np.float64) @ GREY) for im in (a, b))
    h, w = x.shape
    some = np.hypot(np.fft.fftfreq(h)[:, None] * h, np.fft.fftfreq(w)[None] * w) >= first
    n = np.sqrt((np.abs(x[some]) ** 2).sum() * (np.abs(y[some]) ** 2).sum())
    return float((x[some] * y[some].conj()).real.sum() / n) if n > 1e-9 else 0.0


def ssim(a, b) -> float:
    """Structural similarity of the brightness of two pictures, as published (Wang et al. 2004): a Gaussian window 11 pixels wide, sigma 1.5."""
    from scipy.ndimage import gaussian_filter
    x, y = (np.asarray(im.convert("RGB"), dtype=np.float64) @ GREY for im in (a, b))
    near = lambda v: gaussian_filter(v, 1.5, radius=5)                                          # noqa: E731
    mx, my, c1, c2 = near(x), near(y), (0.01 * 255) ** 2, (0.03 * 255) ** 2
    both, vx, vy = near(x * y) - mx * my, near(x * x) - mx ** 2, near(y * y) - my ** 2
    s = (2 * mx * my + c1) * (2 * both + c2) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return float(s[5:-5, 5:-5].mean())


class Scores:
    """Every score of one picture against its original."""

    def __init__(self, cfg: dict, device: str | None):
        import yaml
        from promptrec.eval.metrics import DreamSimScorer, LpipsScorer
        m = yaml.safe_load(File(cfg["scores"]).read_text())["metrics"]
        self.first, self.lpips, self.dream = cfg["fine_from"], LpipsScorer(**m["lpips"], device=device), DreamSimScorer(**m["dreamsim"], device=device)

    def __call__(self, original, picture) -> dict[str, float]:
        a, b = self.dream.embed([original, picture])
        return {"lpips": float(self.lpips.distance([original], [picture])[0]), "dreamsim": float(1 - a @ b), "psnr": psnr(original, picture),
                "ssim": ssim(original, picture), "fine": fine(original, picture, self.first)}


def counted(data: File) -> list[str]:
    return sorted(json.loads((data / "seeds.json").read_text()))


def cmd_rivals(cfg: dict, a, enlarge=None) -> None:
    from PIL import Image
    small = load_config(cfg["small_copy"])
    enlarge, t = enlarge or enlarger(small, a.device or "cpu"), small["test_copy"]
    names = ["small", "cubic", *("esrgan" + (str(k) if k > 1 else "") for k in range(1, cfg["times"] + 1))]
    for n in names:
        (a.out / n).mkdir(parents=True, exist_ok=True)
    for k, i in enumerate(counted(a.data)):
        if (a.out / names[-1] / f"{i}.png").exists():
            continue
        original = Image.open(a.data / "images" / f"{i}.png").convert("RGB")
        s = found(original, t["side"], t["quality"])
        some = {"small": s, "cubic": s.resize(original.size, Image.BICUBIC)}
        for n in names[2:]:
            s = enlarge(s)
            some[n] = s if s.size == original.size else s.resize(original.size, Image.LANCZOS)
        for n in names:
            some[n].save(a.out / n / f"{i}.png")
        print(f"{k + 1} pictures: copies of {t['side']} pixels enlarged", flush=True)


def cmd_grade(cfg: dict, a, scores=None) -> None:
    from PIL import Image
    f = a.out / "grades.json"
    grades = json.loads(f.read_text()) if f.exists() else {}
    for n in a.names:
        mine = grades.setdefault(n, {})
        for i in counted(a.data):
            p = a.out / n / f"{i}.png"
            made = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None
            if made is None:
                mine.pop(i, None)
            elif (old := mine.get(i, {})).get("made_from") != made or old.get("fine_from") != cfg["fine_from"] or set(cfg["compare"]) - set(old):
                scores = scores or Scores(cfg, a.device)
                mine[i] = {**scores(Image.open(a.data / "images" / f"{i}.png").convert("RGB"), Image.open(p).convert("RGB")), "fine_from": cfg["fine_from"], "made_from": made}
        write_json(f, grades)
        print(f"{len(mine)} pictures of {n}: " + ", ".join(f"{m} {np.mean([r[m] for r in mine.values()]):.3f}" for m in cfg["compare"] if mine), flush=True)


def over_users(d: np.ndarray, users: list[str], how: dict) -> tuple[float, float]:
    """Interval of the mean difference when users are drawn, each with all of their pictures."""
    some = sorted(set(users))
    total, count = (np.array([v[np.array(users) == u].sum() for u in some]) for v in (d, np.ones(len(d))))
    pick = np.random.default_rng(how["seed"]).integers(0, len(some), (how["n_resamples"], len(some)))
    e = (1 - how["confidence"]) / 2
    return tuple(float(v) for v in np.quantile(total[pick].sum(1) / count[pick].sum(1), [e, 1 - e]))


def against(cfg: dict, x: dict, y: dict, users: dict | None) -> dict:
    """Method x against method y ({id: scores} each) on the pictures of both, for every score."""
    from promptrec.eval.stats import paired_bootstrap_diff
    ids, out = sorted(set(x) & set(y)), {}
    for m in cfg["compare"]:
        p, q = (np.array([g[i][m] for i in ids]) for g in (x, y))
        d, good = p - q, 1 if m in cfg["higher_is_closer"] else -1
        r = paired_bootstrap_diff(p, q, **cfg["bootstrap"])
        out[m] = {"mean": float(p.mean()), "other": float(q.mean()), "difference": r["mean"], "low": r["low"], "high": r["high"],
                  "closer": int((d * good > 0).sum()), "further": int((d * good < 0).sum())}
        if users:
            out[m]["low_users"], out[m]["high_users"] = over_users(d, [users[i] for i in ids], cfg["bootstrap"])
    return {"pictures": len(ids), "users": len({users[i] for i in ids}) if users else None, "scores": out}


def cmd_report(cfg: dict, a) -> dict:
    grades, ids, true = json.loads((a.out / "grades.json").read_text()), counted(a.data), json.loads((a.data / "seeds.json").read_text())
    ours, rest = a.names[0], a.names[1:]
    users = json.loads(a.users.read_text()) if a.users else None
    if bool(a.read) == a.listed:
        raise SystemExit("say either which seeds were read from the copies (--read) or that the pictures were drawn from the listed ones (--listed)")
    out = {"ours": ours, "listed": a.listed, "against": {}}
    if a.read:
        read = json.loads(a.read.read_text())
        for n in a.seeded or [ours]:
            grades[n] = {i: (grades[n] if i in read else grades[cfg["fallback"]])[i] for i in ids}
        out.update(read=len(set(read) & set(ids)), wrong=[i for i in ids if i in read and read[i] != true[i]], seeded=a.seeded or [ours])
        print(f"seeds read for {out['read']} of {len(ids)} pictures, wrong: {out['wrong'] or 'none'}; {cfg['fallback']} stands in for the others in {', '.join(out['seeded'])}", flush=True)
    mine = grades[ours]
    for n in rest:
        some = {i: r for i, r in grades[n].items() if i in ids}
        if missing := set(ids) - set(some) | set(ids) - set(mine):
            print(f"{n}: only {len(ids) - len(missing)} of {len(ids)} pictures", flush=True)
        r = out["against"][n] = against(cfg, {i: v for i, v in mine.items() if i in ids}, some, users)
        for m, v in r["scores"].items():
            print(f"{ours} against {n}, {r['pictures']} pictures, {m}: {v['mean']:.3f} against {v['other']:.3f}, {v['difference']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]"
                  + (f", over {r['users']} users [{v['low_users']:+.3f}, {v['high_users']:+.3f}]" if users else "") + f", closer on {v['closer']}, further on {v['further']}", flush=True)
    write_json(a.out / f"report_{ours}.json", out)
    return out


def copy_of(image, kind: dict, usual: dict):
    """A small copy of an image, made like the usual one (`test_copy` of the drawing's settings) except for what `kind` says."""
    from PIL import Image
    k, b = {"filter": "LANCZOS", "format": "JPEG", **usual, **kind}, io.BytesIO()
    image.resize((k["side"], k["side"]), Image.Resampling[k["filter"]]).save(b, k["format"], quality=k["quality"])
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def passes(told, noises, tries: list, least: float) -> np.ndarray:
    """For every picture whether its true seed gets through the seed search: above every cut of one of the tries, and `least` at its end."""
    from promptrec.train.forecast import scores
    of = lambda cells: scores(told, noises, cells).numpy()                                      # noqa: E731
    return np.any([np.all([of(m) > cut for m, cut in stages], 0) & (of(stages[-1][0]) >= least) for stages in tries], 0)


def cmd_kinds(cfg: dict, a, net=None) -> dict:
    import torch
    import yaml
    from PIL import Image
    from promptrec.train import forecast as F
    from promptrec.train.noise_reader import noise_of
    small, ids, seeds = load_config(cfg["small_copy"]), counted(a.data), json.loads((a.data / "seeds.json").read_text())
    base, search, out = yaml.safe_load(File(small["base"]).read_text()), small["forecast"]["search"], {}
    net, least = net or F.load(small, base, a.reader, a.device or "cpu")[0], yaml.safe_load(File(search["settings"]).read_text())["min_score"]
    noises = torch.from_numpy(np.stack([noise_of(seeds[i], (4, base["latent"], base["latent"])) for i in ids]).astype(np.float32))
    for name, kind in cfg["kinds"].items():
        told = []
        for i in ids:
            s = copy_of(Image.open(a.data / "images" / f"{i}.png").convert("RGB"), kind, small["test_copy"])
            with torch.no_grad():
                told.append(net.tell(torch.from_numpy(np.asarray(F.on_grid(s, net.grid)).copy())[None].to(a.device or "cpu"), torch.tensor([s.width], device=a.device or "cpu"),
                                     0 * noises[:1].to(a.device or "cpu")).cpu())
        told = torch.cat(told)
        score, ok = F.scores(told, noises).numpy(), passes(told, noises, search["tries"], least)
        out[name] = {**kind, "pictures": len(ids), "found": int(ok.sum()), "score": [round(float(np.quantile(score, q)), 1) for q in (0.05, 0.5, 0.95)]}
        write_json(a.out / "kinds.json", out)
        print(f"{name}: {ok.sum()} of {len(ids)} seeds would be found; true seed's score, 5% / middle / 95%: {out[name]['score']}", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["rivals", "grade", "report", "kinds"])
    p.add_argument("--data", type=File, required=True)
    p.add_argument("--out", type=File, required=True)
    p.add_argument("--names", type=lambda s: s.split(","), default=[])
    p.add_argument("--read", type=File)
    p.add_argument("--seeded", type=lambda s: s.split(","), help="report: the methods that draw from the seeds in READ; default the first name")
    p.add_argument("--listed", action="store_true", help="report: the pictures were drawn from the listed seeds, not from seeds read from the copies")
    p.add_argument("--users", type=File)
    p.add_argument("--reader", type=File, help="kinds: forecast_reader.pt")
    p.add_argument("--device")
    p.add_argument("--config", default=CONFIG)
    a = p.parse_args()
    {"rivals": cmd_rivals, "grade": cmd_grade, "report": cmd_report, "kinds": cmd_kinds}[a.command](load_config(a.config), a)


if __name__ == "__main__":
    main()
