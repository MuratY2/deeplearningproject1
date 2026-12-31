"""The layout test (configs/layout_test.yaml): a zero-shot proposer with its own instruction, joins in either order
and DreamSim embeddings next to CLIP's and DINOv2's, run with the recreation test's code on tiny fakes."""
import argparse
import copy
import glob
import json

import numpy as np
import pytest
import yaml
from PIL import Image

from promptrec.experiments import recreate_test as rt

CONFIG = "configs/layout_test.yaml"
IDS = ["img_a", "img_b"]


def test_config_is_consistent():
    cfg = rt.load_config(CONFIG)
    props, pools = cfg["proposers"], cfg["pools"]
    assert cfg["hub_prefix"] == "layout_test" and not cfg["searches"] and not cfg["finals"]["traces"]
    assert props["layout"]["kind"] == "model" and all(w in props["layout"]["instruction"] for w in ("framing", "background", "one line"))
    assert [q["from"] if isinstance(q, dict) else q for q in props["layout_joined_rev"]["parts"]] == ["layout", "turbo_t05"]
    assert [q["from"] if isinstance(q, dict) else q for q in props["joined_rev"]["parts"]] == ["zero_shot", "turbo_t05"]
    assert [q["from"] if isinstance(q, dict) else q for q in props["layout_joined"]["parts"]] == ["turbo_t05", "layout"]
    kinds = [pc["proposers"] for pc in pools.values()]
    assert kinds == [["joined"], ["layout_joined_rev"], ["layout"], ["joined_rev"], ["layout_joined"]]        # the order they are rendered in
    assert all(pc["target"] == "wild" and pc["render"] == "sdxl_turbo" and pc["n_candidates"] == 16 and pc["n_seeds"] == 2 for pc in pools.values())
    assert rt.targets_of(cfg) == ["wild"] and cfg["render"]["batch"] == 2 and cfg["metrics"]["dreamsim"] == {"type": "ensemble"}
    used = []                                        # the layout proposer's sampling seed index is nobody else's
    for path in glob.glob("configs/*.yaml"):
        if path != CONFIG:
            used += [int(x) for x in __import__("re").findall(r"seed_index:\s*(\d+)", open(path).read())]
    assert props["layout"]["seed_index"] not in used
    with open("pyproject.toml") as f:
        assert "dreamsim==0.2.1" in f.read()         # the version the config's comment names


def test_an_instruction_is_for_a_zero_shot_proposer_only():
    cfg = rt.load_config(CONFIG)
    for name, value in (("turbo_t05", "x"), ("layout_joined_rev", "x"), ("layout", ""), ("layout", 3)):
        bad = copy.deepcopy(cfg)
        bad["proposers"][name]["instruction"] = value
        with pytest.raises(ValueError, match="instruction"):
            rt.check_settings(bad)


class FakeProposer:
    asked: list = []

    def __init__(self, cfg, device=None):
        self.cfg = cfg

    def sample(self, image, seed, instruction=None):
        FakeProposer.asked.append(instruction)
        return [f"wide shot of thing {k}" for k in range(self.cfg["n_candidates"])], {"n_sampled": 3, "n_kept": 3}


class FakeGen:
    def __init__(self, *args, **kwargs):
        pass

    def render_many(self, prompt, seeds):
        out = []
        for s in seeds:
            im = Image.new("RGB", (2, 2), (len(prompt) % 200, int(s) % 200, 0))
            im.putpixel((1, 1), (0, 255, 0))                  # not uniform: not a blank render
            out.append(im)
        return out


class FakeScorer:
    def __init__(self, *args, **kwargs):
        self.args = args

    def embed(self, images):
        return np.array([[1.0, sum(im.convert("RGB").getpixel((0, 0))) / 600.0, 0.5] for im in images])


@pytest.fixture
def run(tmp_path, monkeypatch):
    import promptrec.eval.metrics as metrics
    import promptrec.gen.pipelines as pipelines
    import promptrec.vlm.propose as propose
    cfg = copy.deepcopy(rt.load_config(CONFIG))
    for pc in cfg["pools"].values():
        pc["n_candidates"] = 3
    cfg["proposers"]["layout"]["sampling"] = {"n_candidates": 3, "n_sample": 3, "sample_batch": 3}
    sib = tmp_path / cfg["sib"]["hub_prefix"]
    (sib / "images").mkdir(parents=True)
    (sib / "images.json").write_text(json.dumps([{"image_id": i, "prompt": "true"} for i in IDS]))

    def stored(path, texts):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"candidates": [{"idx": k, "text": t} for k, t in enumerate(texts)]}))
    for i in IDS:
        Image.new("RGB", (2, 2), (0, 0, 255)).save(sib / "images" / f"{i}.png")
        stored(tmp_path / "rank_test" / "candidates" / f"{i}.json", [f"caption {k}" for k in range(5)])
        stored(tmp_path / "joined_test" / "candidates" / "turbo_t05" / "wild" / f"{i}.json", ["tag, tag, art", "knight", "frog"])
        stored(tmp_path / "joined_test" / "candidates" / "joined" / "wild" / f"{i}.json", [f"tag, art, caption {k}" for k in range(3)])
    FakeProposer.asked = []
    monkeypatch.setattr(propose, "Proposer", FakeProposer)
    monkeypatch.setattr(pipelines, "Generator", FakeGen)
    monkeypatch.setattr(pipelines, "load_generator_config", lambda path=None: {"sdxl_turbo": {}})
    for name in ("ClipImageScorer", "DinoImageScorer", "DreamSimScorer"):
        monkeypatch.setattr(metrics, name, FakeScorer)
    monkeypatch.setattr(rt, "_device_name", lambda: "cpu")
    return cfg, argparse.Namespace(root=str(tmp_path), device="cpu", shard=0, n_shards=1), tmp_path


def _cands(root, cfg, name, iid):
    return json.loads((root / cfg["hub_prefix"] / "candidates" / name / "wild" / f"{iid}.json").read_text())


def test_propose_asks_with_the_instruction_and_joins_in_the_configs_order(run):
    cfg, args, root = run
    rt.cmd_propose(cfg, args)
    assert FakeProposer.asked == [cfg["proposers"]["layout"]["instruction"]] * len(IDS)
    d = _cands(root, cfg, "layout", IDS[0])
    assert d["instruction"] == cfg["proposers"]["layout"]["instruction"] and len(d["candidates"]) == 3
    first = lambda name: _cands(root, cfg, name, IDS[0])["candidates"][0]["text"]
    assert first("layout_joined_rev") == "wide shot of thing 0, tag, art"          # caption first; the trained part's repeat removed
    assert first("joined_rev") == "caption 0, tag, art" and first("layout_joined") == "tag, art, wide shot of thing 0"
    rt.cmd_propose(cfg, args)                                # finished work is skipped
    assert len(FakeProposer.asked) == len(IDS)
    changed = copy.deepcopy(cfg)
    changed["proposers"]["layout"]["instruction"] = "Describe the picture."
    with pytest.raises(SystemExit, match="another instruction"):
        rt.cmd_propose(changed, args)


def test_render_stores_dreamsim_embeddings_when_the_config_asks(run):
    cfg, args, root = run
    rt.cmd_propose(cfg, args)
    rt.cmd_render(cfg, args)
    work = root / cfg["hub_prefix"]
    for pool, pc in cfg["pools"].items():
        name = rt.unit_name(pool, pc["proposers"][0])
        for i in IDS:
            plan, z = rt._load_unit(work, name, i)
            assert len(plan["candidates"]) == 3 and len(plan["seeds"]) == 2
            assert z["clip"].shape == z["dino"].shape == z["dreamsim"].shape == (3, 2, 3) and z["target_dreamsim"].shape == (3,)
            assert rt._sims(z, "dreamsim").shape == (3, 2)
            assert rt._unit_done(work, name, plan, ("dreamsim", "target_dreamsim")) and rt._unit_done(work, name, plan)
            assert not rt._unit_done(work, name, plan, ("another",))
    rt.cmd_check(cfg, args)                                  # the stored grids pass the check

    plain = copy.deepcopy(cfg)                               # without metrics.dreamsim: no such arrays, and no DreamSim model
    plain["hub_prefix"], plain["metrics"] = "layout_plain", {k: v for k, v in cfg["metrics"].items() if k != "dreamsim"}
    rt.cmd_propose(plain, args)
    rt.cmd_render(plain, args)
    plan, z = rt._load_unit(root / "layout_plain", "a_joined__joined", IDS[0])
    assert "dreamsim" not in z and z["clip"].shape == (3, 2, 3)
    assert not rt._unit_done(root / "layout_plain", "a_joined__joined", plan, ("dreamsim",))   # a later run with DreamSim renders it again
