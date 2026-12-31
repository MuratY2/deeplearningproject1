"""Demo set on a 1024 px generator (configs/demo_set.yaml): own targets for a config with its own images, the search
generator named by the config, several exclusion lists, and the PNGs for demo sheets (`shots`)."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from promptrec.experiments import recreate_test as rt
from promptrec.seeds import derive_seed, load_seed_config

DEMO, SHEET = "configs/demo_set.yaml", "configs/demo_set_sheet.yaml"


def test_demo_set_config_is_consistent():
    from promptrec.experiments.sibling_test import load_parts
    from promptrec.gen.pipelines import load_generator_config
    cfg, gens = rt.load_config(DEMO), load_generator_config()
    g = rt.search_generator(cfg, load_parts(cfg["sib"])[1])
    assert g == "sdxl_lightning" and g in gens and cfg["sib"]["targets"]["generators"] == [g]
    assert cfg["sib"]["hub_prefix"] == cfg["hub_prefix"]                     # targets and images are pushed with the work folder
    assert rt.exclusion_lists(cfg["sib"]["images"]) == ["sibling_test/images.json", "recreate_more/images.json"]
    for pc in cfg["pools"].values():
        assert pc["target"] == g and pc["render"] == g
    listed = [f"{cfg['hub_prefix']}/search/{n}" for n in cfg["searches"]]
    assert listed == [t["path"] for t in cfg["finals"]["traces"]] == [p for v in cfg["report"]["promptminer"].values() for p in v]
    assert all(t["target"] == g for t in cfg["finals"]["traces"]) and all(a in listed and b in listed for a, b in cfg["finals"]["compare"])
    for sc in cfg["searches"].values():
        assert sc["target"] == g and sc["start"] in ("blip", "best_of_top")
        if sc["start"] == "best_of_top":
            pc = cfg["pools"][sc["pool"]]
            assert rt.allowed(cfg, sc["pool"], sc["proposer"]) and sc["k"] <= pc["n_candidates"] and sc["k"] < cfg["search_budget"]
    sh = cfg["shots"]
    assert all(1 <= n <= cfg["search_budget"] for n in sh["budgets"]) and sh["true_prompt"] == [g] and 1 <= sh["eval_seeds"] <= cfg["finals"]["eval_seeds"]
    names = [p["name"] for p in cfg["predictions"]]
    assert len(names) == len(set(names))
    for p in cfg["predictions"]:
        for side in (p["a"], p["b"]):
            if "pool" in side:
                pc = cfg["pools"][side["pool"]]
                assert rt.allowed(cfg, side["pool"], side["proposer"]) and p["n"] <= pc["n_candidates"] * pc["n_seeds"]
            elif "final" in side:
                assert side["final"] in listed and side["stat"] == "fresh"
            else:
                assert side["trace"] in listed and p["n"] <= cfg["search_budget"]
    used = {int(x) for other in Path("configs").glob("*.yaml") if other.name != Path(DEMO).name
            for x in re.findall(r"seed_index:\s*(\d+)", other.read_text())}
    own = [p["seed_index"] for p in cfg["proposers"].values() if "seed_index" in p]
    assert len(own) == len(set(own)) == 2 and not set(own) & used             # no sampling seed shared with another config
    s = rt.sampling_of(load_parts(cfg["sib"])[0], cfg["proposers"]["turbo_t05"])
    joined = rt.load_config("configs/joined_test.yaml")["proposers"]
    assert cfg["proposers"]["turbo_t05"]["path"] == joined["turbo_t05"]["path"] and cfg["proposers"]["turbo_t05"]["sampling"] == joined["turbo_t05"]["sampling"]
    assert cfg["proposers"]["joined"] == joined["joined"] and (s["temperature"], s["n_candidates"]) == (0.5, 16)
    # the configs of earlier runs keep PromptMiner's own generator and have no own targets to render
    main = rt.load_config()
    assert rt.search_generator(main, load_parts(main["sib"])[1]) == "sdxl_turbo"
    more = rt.load_config("configs/recreate_more.yaml")
    assert more["sib"]["targets"] == {"generators": []} and rt.exclusion_lists(more["sib"]["images"]) == ["sibling_test/images.json"]
    assert rt.exclusion_lists({}) == []


def test_sheet_config_names_files_the_set_writes():
    cfg, sheet = rt.load_config(DEMO), yaml.safe_load(open(SHEET))
    assert sheet["images"] == f"{cfg['hub_prefix']}/images.json"
    tags = [f"n{n:03d}" for n in cfg["shots"]["budgets"]] + [f"eval{k}" for k in range(cfg["shots"]["eval_seeds"])]
    ok = {f"{cfg['hub_prefix']}/targets/{g}/{{id}}.png" for g in cfg["sib"]["targets"]["generators"]}
    ok |= {f"{cfg['hub_prefix']}/shots/{t['path'].replace('/', '__')}/{{id}}__{tag}.png" for t in cfg["finals"]["traces"] for tag in tags}
    ok |= {f"{cfg['hub_prefix']}/shots/true_prompt__{g}/{{id}}__eval{k}.png" for g in cfg["shots"]["true_prompt"] for k in range(cfg["shots"]["eval_seeds"])}
    for s in sheet["sheets"].values():
        assert s["columns"][0]["label"] == "target" and all(c["file"] in ok for c in s["columns"])
        assert len({c["label"] for c in s["columns"]}) == len(s["columns"])


def _search(with_stage: bool) -> dict:
    recs = [{"prompt": p, "score": s} for p, s in (("s0.60", 0.60), ("s0.50", 0.50), ("s0.70", 0.70), ("s0.90", 0.90), ("s0.80", 0.80))]
    out = {"records": recs, "render_seed": 77}
    if with_stage:      # the first guided query renders the stage's best prompt again and is left out of the trace
        out["stage1"] = {"k": 3, "prompts": ["s0.40", "s0.60", "s0.55"], "scores": [0.40, 0.60, 0.55], "best": 1}
    return out


def test_trace_prompts_best_at_and_shot_plan():
    plain, staged = _search(False), _search(True)
    assert rt.trace_prompts(plain) == ["s0.60", "s0.50", "s0.70", "s0.90", "s0.80"]
    assert rt.trace_prompts(staged) == ["s0.40", "s0.60", "s0.55", "s0.50", "s0.70", "s0.90", "s0.80"]
    assert len(rt.trace_prompts(staged)) == len(rt.trace_scores(staged))
    assert rt.best_at(plain, 1) == ("s0.60", 0.60) and rt.best_at(plain, 3) == ("s0.70", 0.70) and rt.best_at(plain, 5) == ("s0.90", 0.90)
    assert rt.best_at(staged, 2) == ("s0.60", 0.60) and rt.best_at(staged, 4) == ("s0.60", 0.60) and rt.best_at(staged, 7) == ("s0.90", 0.90)
    with pytest.raises(ValueError, match="outside"):
        rt.best_at(plain, 6)
    shots = rt.shot_plan(staged, [2, 7], [5, 6])
    assert [(x["tag"], x["prompt"], x["seed"], x["search_score"]) for x in shots] == [
        ("n002", "s0.60", 77, 0.60), ("n007", "s0.90", 77, 0.90), ("eval0", "s0.90", 5, None), ("eval1", "s0.90", 6, None)]


class _FakeSplit:
    def __init__(self, n):
        self.rows = [{"image": Image.new("RGB", (8, 8), (i, 0, 0)), "image_name": f"im{i:03d}.png", "prompt": f"prompt {i}", "seed": i, "step": 50,
                      "cfg": 7.0, "sampler": "k_lms", "width": 8, "height": 8} for i in range(n)]

    def __getitem__(self, key):
        return [r[key] for r in self.rows] if isinstance(key, str) else self.rows[key]


class _FakeGenerator:
    """A prompt "s<score>" renders an image that the fake scorer puts at that similarity to the target; any other
    prompt (the true prompt) renders the target itself."""
    made, calls = 0, []

    def __init__(self, name, spec, device="cpu"):
        type(self).made += 1
        self.name = name

    def render(self, prompt, seed):
        type(self).calls.append((prompt, int(seed)))
        red = round(float(prompt[1:]) * 255) if prompt.startswith("s0.") else 255
        a = np.zeros((8, 8, 3), dtype=np.uint8)
        a[..., 0], a[..., 1] = red, np.arange(64).reshape(8, 8) * 4          # the red channel carries the score; green keeps it from being blank
        return Image.fromarray(a)


class _FakeClip:
    def __init__(self, *a, **k):
        pass

    def embed(self, images):
        c = np.array([im.getpixel((0, 0))[0] / 255 for im in images])
        return np.stack([c, np.sqrt(1 - c ** 2)], axis=1)


def test_targets_and_shots_on_made_up_data(tmp_path, monkeypatch):
    import datasets
    import promptrec.eval.metrics as metrics
    import promptrec.gen.pipelines as pipelines
    cfg = rt.load_config(DEMO)
    cfg["source"]["images"].update(n=3, size=[8, 8], exclude=[])
    cfg["search_budget"] = 5
    cfg["shots"]["budgets"] = [2, 5]
    monkeypatch.setattr(datasets, "load_dataset", lambda repo, split: _FakeSplit(12))
    monkeypatch.setattr(pipelines, "Generator", _FakeGenerator)
    monkeypatch.setattr(metrics, "ClipImageScorer", _FakeClip)
    _FakeGenerator.made, _FakeGenerator.calls = 0, []
    args = argparse.Namespace(root=str(tmp_path), device="cpu", shard=0, n_shards=1)
    work, seed_cfg = tmp_path / cfg["hub_prefix"], load_seed_config()
    rt.cmd_images(cfg, args)
    rows = json.loads((work / "images.json").read_text())
    assert len(rows) == 3

    rt.cmd_targets(cfg, args)
    assert _FakeGenerator.calls == [(r["prompt"], derive_seed(seed_cfg, "input", r["image_id"], 0)) for r in rows]
    assert all((work / "targets" / "sdxl_lightning" / f"{r['image_id']}.png").exists() for r in rows)
    timing = json.loads((work / "timing" / "targets_sdxl_lightning_shard0.json").read_text())
    assert timing[-1]["images"] == 3 and "peak_gib" in timing[-1]
    rt.cmd_targets(cfg, args)
    assert _FakeGenerator.made == 1 and len(_FakeGenerator.calls) == 3          # nothing is rendered twice
    with pytest.raises(SystemExit, match="nothing to render"):
        rt.cmd_targets(rt.load_config(), args)                                  # a config that reads the sibling test's targets

    for name, sc in cfg["searches"].items():
        (work / "search" / name).mkdir(parents=True)
        for r in rows:
            (work / "search" / name / f"{r['image_id']}.json").write_text(json.dumps(_search(sc["start"] == "best_of_top")))
    _FakeGenerator.made, _FakeGenerator.calls = 0, []
    rt.cmd_shots(cfg, args)
    iid = rows[0]["image_id"]
    ev = derive_seed(seed_cfg, "eval", iid, 0)
    d = json.loads((work / "shots" / "demo_set__search__plus" / f"{iid}.json").read_text())
    assert [(x["tag"], x["prompt"], x["seed"]) for x in d["shots"]] == [("n002", "s0.60", 77), ("n005", "s0.70", 77), ("eval0", "s0.90", ev)]
    assert d["generator"] == "sdxl_lightning" and all(abs(x["score"] - float(x["prompt"][1:])) < 0.01 for x in d["shots"])
    b = json.loads((work / "shots" / "demo_set__search__pm_blip" / f"{iid}.json").read_text())
    assert [(x["tag"], x["prompt"]) for x in b["shots"]] == [("n002", "s0.60"), ("n005", "s0.90"), ("eval0", "s0.90")]
    t = json.loads((work / "shots" / "true_prompt__sdxl_lightning" / f"{iid}.json").read_text())
    assert [(x["tag"], x["prompt"], x["seed"]) for x in t["shots"]] == [("eval0", rows[0]["prompt"], ev)] and t["shots"][0]["score"] == pytest.approx(1.0)
    for folder, tags in (("demo_set__search__pm_blip", ("n002", "n005", "eval0")), ("demo_set__search__plus_joined", ("n002", "n005", "eval0")),
                         ("true_prompt__sdxl_lightning", ("eval0",))):
        assert all((work / "shots" / folder / f"{r['image_id']}__{tag}.png").exists() for r in rows for tag in tags)
    n_calls = len(_FakeGenerator.calls)
    assert n_calls == 3 * (3 * 3 + 1) and _FakeGenerator.made == 1
    rt.cmd_shots(cfg, args)
    assert len(_FakeGenerator.calls) == n_calls                                 # finished images are skipped

    bad = _search(False)
    bad["records"][4]["score"] = 0.95                                           # "s0.80" renders at 0.80: not what the search recorded
    (work / "search" / "pm_blip" / f"{iid}.json").write_text(json.dumps({**bad, "render_seed": 78}))
    with pytest.raises(SystemExit, match="scores"):
        rt.cmd_shots(cfg, args)
