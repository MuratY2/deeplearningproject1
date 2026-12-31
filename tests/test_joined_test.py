"""Joined-prompt test (configs/joined_test.yaml): de-duplication, concat parts with dedup / shift / other_image,
pools restricted to some proposers, and that the configs of earlier runs behave as before."""
import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from promptrec.experiments import recreate_test as rt

JOINED = "configs/joined_test.yaml"
EARLIER = ["configs/recreate_test.yaml", "configs/decode_test.yaml", "configs/search_eval.yaml", "configs/distill_data.yaml",
           "configs/recreate_more.yaml", "configs/turbo_eval.yaml"]


# --------------------------------------------------------------------------
# dedup_items

@pytest.mark.parametrize("text, want", [
    ("a detailed drawing of a cavern, by greg rutkowski, by greg rutkowski, by greg rutkow",
     "a detailed drawing of a cavern, by greg rutkowski"),
    ("pink trees and columns, fantasy, art by artgerm and greg rutkowski and artgerm and artgerm",
     "pink trees and columns, fantasy, art by artgerm and greg rutkowski"),
    ("time magazine cover, time magazine cover, time magazine cover, time m", "time magazine cover"),
    ("a cat, by artgerm, art by Artgerm, ARTGERM", "a cat, by artgerm"),                     # "by" / "art by" / case
    ("a cat and a dog, a dog and a bird", "a cat and a dog, a bird"),                       # "and" pieces are items
    ("a cat, red, red, b", "a cat, red, b"),                                               # "b" is no prefix of an item
    ("x, by greg rutkowski and artgerm, by greg rutkowski, by greg rutk", "x, by greg rutkowski and artgerm"),   # cut last item
    ("a, a,", "a"),                                                                        # empty phrases go once something changed
    ("Bob Ross, 1 9 7 0 s, 3 5 m m film, 1 9 7 0 s", "Bob Ross, 1 9 7 0 s, 3 5 m m film"),
    ("a castle, by greg rutkowski, sharp focus, art by greg rutkowski and kyle hawthorne and artgerm",
     "a castle, by greg rutkowski, sharp focus, art by kyle hawthorne and artgerm"),          # a phrase keeps its "art by"
    ("x, by a and by b and by a", "x, by a and by b"),                                    # "b" is no start of "by a"
    ("a castle, by john sydall, by greg rutkowski, by john sydall, by g", "a castle, by john sydall, by greg rutkowski"),
    ("a castle, art by artgerm and greg rutkowski and artgerm and greg rutk", "a castle, art by artgerm and greg rutkowski"),
])
def test_dedup_items(text, want):
    assert rt.dedup_items(text) == want
    assert rt.dedup_items(want) == want                                                   # idempotent


@pytest.mark.parametrize("text", ["", "cat", "  cat  ", "pink trees and columns, fantasy, artstation, art by artgerm and greg rutkowski",
                                  "a frog wearing a green dress, 4 k, 8 k,", "portrait of a woman, portrait", "rock AND  roll,a,,b",
                                  "by greg rutkowski, art by greg rutkowskis"])
def test_dedup_leaves_texts_without_repeats_alone(text):
    assert rt.dedup_items(text) == text


def test_dedup_is_idempotent_on_loops():
    for text in ["demon, dark, scary, scary, scary, scary, sca", "art by artgerm and artgerm and artgerm and art",
                 "a dark, menacing monster, a dark, gloomy atmosphere", "8k, 4k, ultra hd, 8 k, 4 k, ultra hd, 8 k, 4"]:
        once = rt.dedup_items(text)
        assert rt.dedup_items(once) == once and len(once) < len(text)


# --------------------------------------------------------------------------
# concat parts and pools

def test_part_spec_apply_and_other_image():
    assert rt.part_spec("a") == {"from": "a", "dedup": False, "shift": 0, "other_image": 0}
    assert rt.part_spec({"from": "a", "shift": 1}) == {"from": "a", "dedup": False, "shift": 1, "other_image": 0}
    for bad in ({"from": "a", "dedupe": True}, {"shift": 1}, {"from": "a", "shift": "1"}, {"from": "a", "dedup": 1}, 3):
        with pytest.raises(ValueError):
            rt.part_spec(bad)
    assert rt.apply_part(["a", "b", "c"], {"shift": 1, "dedup": False}) == ["b", "c", "a"]                # cyclic
    assert rt.apply_part(["a", "b", "c"], {"shift": 5, "dedup": False}) == ["c", "a", "b"]
    assert rt.apply_part(["x, x", "y"], {"shift": 0, "dedup": True}) == ["x", "y"] and rt.apply_part([], {"shift": 1, "dedup": True}) == []
    ids = ["i0", "i1", "i2"]
    assert [rt.other_image_id(ids, i, 1) for i in ids] == ["i1", "i2", "i0"] and rt.other_image_id(ids, "i1", 0) == "i1"


def _bad_config(tmp_path, change) -> Path:
    cfg = yaml.safe_load(open(JOINED))
    change(cfg)
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.parametrize("change, match", [
    (lambda c: c["proposers"]["joined"]["parts"][0].update(dedupe=True), "unknown keys"),
    (lambda c: c["proposers"]["joined"]["parts"].append({"from": "nobody"}), "names no other proposer"),
    (lambda c: c["pools"]["turbo_turbo"].update(proposers=["zero_shot", "nobody"]), "pool turbo_turbo"),
    (lambda c: c["searches"]["plus_joined_own"].update(proposer="zero_shot"), "search plus_joined_own"),
])
def test_config_errors_stop_the_load(tmp_path, change, match):
    with pytest.raises(ValueError, match=match):
        rt.load_config(_bad_config(tmp_path, change))


def test_max_candidates_with_mapping_parts():
    cfg = rt.load_config(JOINED)
    assert rt.max_candidates(cfg, "joined") == rt.max_candidates(cfg, "joined_other_image") == rt.max_candidates(cfg, "joined_raw") == 16
    assert rt.max_candidates(cfg, "caption_twice") is None and rt.max_candidates(cfg, "zero_shot") is None


def test_units_respect_pool_proposers():
    cfg = rt.load_config(JOINED)
    five = ["zero_shot", "joined", "joined_raw", "caption_twice", "joined_other_image"]
    u = rt.units(cfg, list(cfg["proposers"]))
    assert u == [("turbo_turbo", p) for p in five] + [("wild_turbo", p) for p in five] + [("turbo_turbo_16", "joined"), ("wild_turbo_16", "joined")]
    assert rt.units(cfg, ["zero_shot", "turbo_t05"]) == [("turbo_turbo", "zero_shot"), ("wild_turbo", "zero_shot")]   # turbo_t05 is in no pool
    assert rt.allowed(cfg, "turbo_turbo_16", "joined") and not rt.allowed(cfg, "turbo_turbo_16", "zero_shot")


# unit lists of the earlier configs, computed with the code before pools could name their proposers
PINNED = {
    "configs/turbo_eval.yaml": [(p, q) for p in ("turbo_turbo", "wild_turbo") for q in (
        "zero_shot", "zero_shot_t0", "zero_shot_t05", "small_t0", "small_t05", "turbo_t0", "turbo_t05",
        "both_small_t0", "both_small_t05", "both_turbo_t0", "both_turbo_t05")],
    "configs/recreate_test.yaml": [(p, q) for p in ("sd15_sd15", "wild_sd15", "turbo_turbo", "sd15_turbo", "wild_turbo")
                                   for q in ("zero_shot", "trained")],
}


@pytest.mark.parametrize("path", EARLIER)
def test_earlier_configs_load_with_all_units(path):
    cfg = rt.load_config(path)
    props = list(cfg["proposers"])
    u = rt.units(cfg, props)
    assert len(u) == len(cfg["pools"]) * len(props) and not any("proposers" in p for p in cfg["pools"].values())
    if path in PINNED:
        assert u == PINNED[path]


def test_joined_config_is_consistent():
    cfg, main = rt.load_config(JOINED), rt.load_config()
    from promptrec.experiments.sibling_test import load_parts
    vlm, _ = load_parts(cfg["sib"])
    props, pools = cfg["proposers"], cfg["pools"]
    assert cfg["source"] == main["source"] and props["zero_shot"] == main["proposers"]["zero_shot"]     # the same images and captions
    used = {vlm["seed_index"]}
    for other in Path("configs").glob("*.yaml"):
        if other.name != Path(JOINED).name:
            text = other.read_text()
            used |= {int(x) for x in __import__("re").findall(r"seed_index:\s*(\d+)", text)}
    seeds = [p["seed_index"] for p in props.values() if "seed_index" in p]
    assert seeds == [9700] and not set(seeds) & used                                     # no sampling seed shared with another config
    s = rt.sampling_of(vlm, props["turbo_t05"])
    assert (s["temperature"], s["n_sample"], s["n_candidates"]) == (0.5, 48, 16) and props["turbo_t05"]["path"] == "predictor/turbo_small"
    specs = {n: [rt.part_spec(q) for q in p["parts"]] for n, p in props.items() if p["kind"] == "concat"}
    assert specs["joined"][0] == {"from": "turbo_t05", "dedup": True, "shift": 0, "other_image": 0} and specs["joined"][1]["from"] == "zero_shot"
    assert specs["joined_raw"] == [rt.part_spec("turbo_t05"), rt.part_spec("zero_shot")]
    assert specs["caption_twice"][0] == {"from": "zero_shot", "dedup": False, "shift": 1, "other_image": 0}
    assert specs["joined_other_image"][0] == {"from": "turbo_t05", "dedup": True, "shift": 0, "other_image": 1}
    assert all(sp[1] == rt.part_spec("zero_shot") and props[n]["joiner"] == ", " for n, sp in specs.items())
    for name in ("turbo_turbo", "wild_turbo"):
        assert pools[name] == {**main["pools"][name], "n_candidates": 8, "n_seeds": 2, "proposers": pools[name]["proposers"]}
    assert cfg["seeds"] == main["seeds"] and cfg["search_budget"] == main["search_budget"]
    for name, sc in cfg["searches"].items():                                             # the plus searches of the recreation test, other candidates
        ref = main["searches"]["plus_own" if sc["target"] == "sdxl_turbo" else "plus_wild"]
        assert {**sc, "pool": ref["pool"], "proposer": ref["proposer"]} == ref and sc["proposer"] == "joined"
        pc = pools[sc["pool"]]
        assert pc["target"] == sc["target"] and pc["render"] == "sdxl_turbo" and pc["n_seeds"] == 1 and pc["n_candidates"] == 16
        assert rt.allowed(cfg, sc["pool"], sc["proposer"]) and sc["k"] <= min(pc["n_candidates"], cfg["check"]["min_candidates"])
    fc, mf = cfg["finals"], main["finals"]
    assert {k: fc[k] for k in ("top", "recheck_seeds", "eval_seeds", "batch")} == {k: mf[k] for k in ("top", "recheck_seeds", "eval_seeds", "batch")}
    assert [t["path"] for t in fc["traces"]] == [f"{cfg['hub_prefix']}/search/{n}" for n in cfg["searches"]]
    listed = [p for paths in cfg["report"]["promptminer"].values() for p in paths]
    assert set(listed) >= {t["path"] for t in fc["traces"]} and all(p in [t["path"] for t in mf["traces"]] for p in listed if "joined" not in p)
    assert set(cfg["report"]["compare_at"]) <= set(cfg["report"]["budgets"])
    for x, y in cfg["report"]["pairs"]:
        assert any(rt.allowed(cfg, p, x) and rt.allowed(cfg, p, y) for p in pools)
    names = [p["name"] for p in cfg["predictions"]]
    assert len(names) == len(set(names)) == 6
    for p in cfg["predictions"]:
        for side in (p["a"], p["b"]):
            if "pool" in side:
                pc = pools[side["pool"]]
                cap = min(rt.max_candidates(cfg, side["proposer"]) or pc["n_candidates"], pc["n_candidates"])
                assert rt.allowed(cfg, side["pool"], side["proposer"]) and p["n"] <= cap * pc["n_seeds"]
            else:
                assert side["trace"] in listed and p["n"] <= cfg["search_budget"]
        assert any(k in p for k in ("mean_above", "mean_below", "low_above", "high_below", "low_below"))


# --------------------------------------------------------------------------
# propose: joins across shards, render: a missing join stops it

IDS = [f"img{i}" for i in range(5)]


def _root(tmp_path, cfg):
    """Sibling images and own targets, stored zero-shot captions (12 per target) for 5 images."""
    from PIL import Image
    sib = tmp_path / cfg["sib"]["hub_prefix"]
    (sib / "images").mkdir(parents=True)
    (sib / "targets" / "sdxl_turbo").mkdir(parents=True)
    (sib / "candidates" / "sdxl_turbo").mkdir(parents=True)
    (tmp_path / "rank_test" / "candidates").mkdir(parents=True)
    (sib / "images.json").write_text(json.dumps([{"image_id": i, "prompt": "p"} for i in IDS]))
    for i in IDS:
        Image.new("RGB", (8, 8)).save(sib / "images" / f"{i}.png")
        Image.new("RGB", (8, 8)).save(sib / "targets" / "sdxl_turbo" / f"{i}.png")
        for t, path in (("sdxl_turbo", sib / "candidates" / "sdxl_turbo" / f"{i}.json"), ("wild", tmp_path / "rank_test" / "candidates" / f"{i}.json")):
            path.write_text(json.dumps({"candidates": [{"idx": k, "text": f"caption {k} of {i} {t}"} for k in range(12)]
                                       + [{"idx": 12, "text": "true prompt", "is_true_prompt": True}]}))


def _fake_proposer(monkeypatch, loads):
    import promptrec.vlm.propose as propose

    class Fake:
        def __init__(self, cfg, device="cuda"):
            self.cfg = cfg
            loads.append(cfg.get("adapter"))

        def sample(self, image, seed, instruction=None):
            texts = [f"style {k} {seed % 1000}, by greg rutkowski, by greg rutkowski, by greg rutk" for k in range(self.cfg["n_candidates"])]
            return texts, {"n_sampled": len(texts), "n_empty": 0, "n_kept": len(texts), "n_prompt_tokens": 1, "oom_retries": 0}

    monkeypatch.setattr(propose, "Proposer", Fake)
    monkeypatch.setattr(rt, "adapter_info", lambda p: {"repo": p["repo"], "path": p["path"] + "/adapter", "revision": "abc12345", "updates": 1})
    monkeypatch.setattr(rt, "_device_name", lambda: "cpu")
    monkeypatch.setattr(rt, "_empty_cache", lambda: None)


def _files(work: Path) -> dict:
    return {str(p.relative_to(work)): json.loads(p.read_text()) for p in sorted((work / "candidates").glob("*/*/*.json"))}


def test_propose_joins_across_shards_and_without_shards(tmp_path, monkeypatch, caplog):
    import logging
    caplog.set_level(logging.INFO)
    cfg, loads = rt.load_config(JOINED), []
    _fake_proposer(monkeypatch, loads)
    one, two = tmp_path / "one", tmp_path / "two"
    for root in (one, two):
        _root(root, cfg)
    rt.cmd_propose(cfg, argparse.Namespace(root=str(one), device="cpu", shard=0, n_shards=1))       # all images in one run
    for s in (0, 1):                                                                              # two shards, then one run without shards
        rt.cmd_propose(cfg, argparse.Namespace(root=str(two), device="cpu", shard=s, n_shards=2))
    work = two / cfg["hub_prefix"]
    late = [f"candidates/joined_other_image/{t}/{i}.json" for t in ("sdxl_turbo", "wild") for i in ("img0", "img2")]
    assert all(not (work / f).exists() for f in late)          # shard 0 (img0, img2, img4) ran first: the images after img0 and img2 were not there yet
    assert "wait for a part's candidates" in caplog.text
    loads.clear()
    monkeypatch.setattr(rt, "adapter_info", lambda p: pytest.fail("no sampled work is left: nothing may be looked up or loaded"))
    rt.cmd_propose(cfg, argparse.Namespace(root=str(two), device="cpu", shard=0, n_shards=1))
    assert loads == [] and all((work / f).exists() for f in late)
    assert _files(work) == _files(one / cfg["hub_prefix"])                                        # shards do not change any candidate

    c = _files(work)
    trained = [x["text"] for x in c["candidates/turbo_t05/sdxl_turbo/img4.json"]["candidates"]]
    trained0 = [x["text"] for x in c["candidates/turbo_t05/sdxl_turbo/img0.json"]["candidates"]]
    assert len(trained) == 16
    joined, raw = c["candidates/joined/sdxl_turbo/img4.json"], c["candidates/joined_raw/sdxl_turbo/img4.json"]
    assert len(joined["candidates"]) == 12                                                       # as many as the shorter part (12 captions)
    assert joined["candidates"][3]["text"] == rt.dedup_items(trained[3]) + ", caption 3 of img4 sdxl_turbo"
    assert joined["candidates"][3]["text"].startswith(trained[3].split(",")[0] + ", by greg rutkowski, caption")
    assert raw["candidates"][3]["text"] == trained[3] + ", caption 3 of img4 sdxl_turbo" and raw["parts"] == ["turbo_t05", "zero_shot"]
    assert "part_images" not in raw and joined["parts"][0] == {"from": "turbo_t05", "dedup": True, "shift": 0, "other_image": 0}
    other = c["candidates/joined_other_image/sdxl_turbo/img4.json"]                              # cyclic: the image after img4 is img0
    assert other["part_images"] == ["img0", "img4"] and other["candidates"][5]["text"] == rt.dedup_items(trained0[5]) + ", caption 5 of img4 sdxl_turbo"
    twice = c["candidates/caption_twice/wild/img1.json"]
    assert [x["text"] for x in twice["candidates"]][10:] == ["caption 11 of img1 wild, caption 10 of img1 wild",
                                                             "caption 0 of img1 wild, caption 11 of img1 wild"]   # shift 1 of 12, cyclic
    assert all("true prompt" not in x["text"] for f in c.values() for x in f["candidates"])


def test_other_image_reads_the_full_list_under_limit(tmp_path, monkeypatch):
    cfg, loads = rt.load_config(JOINED), []
    _fake_proposer(monkeypatch, loads)
    _root(tmp_path, cfg)
    monkeypatch.setattr(rt, "_LIMIT", 2)
    rt.cmd_propose(cfg, argparse.Namespace(root=str(tmp_path), device="cpu", shard=0, n_shards=1))
    work = tmp_path / cfg["hub_prefix"]
    assert (work / "candidates/joined_other_image/wild/img0.json").exists()
    assert not (work / "candidates/joined_other_image/wild/img1.json").exists()      # its partner img2 is outside the pilot: not img0
    monkeypatch.setattr(rt, "_LIMIT", 3)
    rt.cmd_propose(cfg, argparse.Namespace(root=str(tmp_path), device="cpu", shard=0, n_shards=1))
    assert json.loads((work / "candidates/joined_other_image/wild/img1.json").read_text())["part_images"] == ["img2", "img1"]


class _FakeScorer:
    def __init__(self, *args, **kwargs):
        pass

    def embed(self, images):
        return np.random.default_rng(len(images)).normal(size=(len(images), 4)).astype(np.float32)


class _FakeGenerator:
    def __init__(self, name, spec, device="cuda"):
        pass

    def render_many(self, prompt, seeds):
        from PIL import Image
        return [Image.fromarray(np.random.default_rng(s).integers(0, 255, (8, 8, 3), dtype=np.uint8)) for s in seeds]


def test_render_respects_pools_and_stops_on_a_missing_join(tmp_path, monkeypatch):
    import promptrec.eval.metrics as metrics
    import promptrec.gen.pipelines as pipelines
    cfg, loads = rt.load_config(JOINED), []
    _fake_proposer(monkeypatch, loads)
    _root(tmp_path, cfg)
    monkeypatch.setattr(pipelines, "Generator", _FakeGenerator)
    monkeypatch.setattr(pipelines, "load_generator_config", lambda path=None: {"sdxl_turbo": {}})
    monkeypatch.setattr(metrics, "ClipImageScorer", _FakeScorer)
    monkeypatch.setattr(metrics, "DinoImageScorer", _FakeScorer)
    monkeypatch.setattr(rt, "_sync", lambda: None)
    for s in (0, 1):
        rt.cmd_propose(cfg, argparse.Namespace(root=str(tmp_path), device="cpu", shard=s, n_shards=2))
    args = argparse.Namespace(root=str(tmp_path), device="cpu", shard=0, n_shards=1)
    with pytest.raises(SystemExit, match="no candidates of joined_other_image .*without --shard"):
        rt.cmd_render(cfg, args)                                  # the joins of the shards' border images are missing
    rt.cmd_propose(cfg, args)
    rt.cmd_render(cfg, args)
    work = tmp_path / cfg["hub_prefix"]
    made = sorted(p.name for p in (work / "plan").iterdir())
    assert made == sorted(rt.unit_name(p, q) for p, q in rt.units(cfg, list(cfg["proposers"])))     # no turbo_t05 unit, no zero_shot in the 16-pools
    plan = json.loads((work / "plan" / "turbo_turbo_16__joined" / "img1.json").read_text())
    assert len(plan["candidates"]) == 12 and len(plan["seeds"]) == 1
    small = json.loads((work / "plan" / "turbo_turbo__joined" / "img1.json").read_text())
    assert small["candidates"] == plan["candidates"][:8] and small["seeds"][0] == plan["seeds"][0]


def test_render_batches_the_seeds_of_a_candidate(tmp_path, monkeypatch):
    """`render.batch` splits a candidate's seeds into groups (many seeds at once do not fit a T4); plans and shapes stay."""
    import promptrec.eval.metrics as metrics
    import promptrec.gen.pipelines as pipelines

    def run(root, batch):
        cfg, loads, sizes = rt.load_config(JOINED), [], []
        _fake_proposer(monkeypatch, loads)
        _root(root, cfg)

        class Recording(_FakeGenerator):
            def render_many(self, prompt, seeds):
                sizes.append(len(seeds))
                return super().render_many(prompt, seeds)

        monkeypatch.setattr(pipelines, "Generator", Recording)
        monkeypatch.setattr(pipelines, "load_generator_config", lambda path=None: {"sdxl_turbo": {}})
        monkeypatch.setattr(metrics, "ClipImageScorer", _FakeScorer)
        monkeypatch.setattr(metrics, "DinoImageScorer", _FakeScorer)
        monkeypatch.setattr(rt, "_sync", lambda: None)
        if batch is not None:
            cfg["render"]["batch"] = batch
        args = argparse.Namespace(root=str(root), device="cpu", shard=0, n_shards=1)
        rt.cmd_propose(cfg, args)
        rt.cmd_render(cfg, args)
        work = root / cfg["hub_prefix"]
        plans = {str(p.relative_to(work)): {k: v for k, v in json.loads(p.read_text()).items() if k in ("candidates", "seeds", "unit")}
                 for p in sorted((work / "plan").rglob("*.json"))}
        shapes = {str(p.relative_to(work)): np.load(p)["clip"].shape for p in sorted((work / "emb").rglob("*.npz"))}
        return cfg, sizes, plans, shapes

    cfg, sizes, plans, shapes = run(tmp_path / "whole", None)
    n_seeds = {pc["n_seeds"] for pc in cfg["pools"].values()}
    assert set(sizes) == n_seeds and max(n_seeds) > 1                 # not set: all seeds of a candidate at once
    _, sizes1, plans1, shapes1 = run(tmp_path / "single", 1)
    assert set(sizes1) == {1} and sum(sizes1) == sum(sizes)            # the same renders, one at a time
    assert plans1 == plans and shapes1 == shapes and plans
    assert rt.seed_batches([5, 6, 7, 8, 9], 2) == [[5, 6], [7, 8], [9]] and rt.seed_batches([5, 6, 7], None) == [[5, 6, 7]]
    for bad in (0, -1, 2.0, True, "4"):
        with pytest.raises(ValueError, match="render.batch"):
            rt.check_settings({**cfg, "render": {**cfg["render"], "batch": bad}})


# --------------------------------------------------------------------------
# search start with the joined pool, report and check on made-up files

def test_best_of_top_with_a_concat_proposer_and_a_16_by_1_pool(tmp_path):
    cfg = rt.load_config(JOINED)
    work, args = tmp_path / cfg["hub_prefix"], argparse.Namespace(root=str(tmp_path), device="cpu")
    unit = rt.unit_name("turbo_turbo_16", "joined")
    (work / "plan" / unit).mkdir(parents=True)
    (work / "emb" / unit).mkdir(parents=True)
    texts = [f"joined {k}" for k in range(16)]
    (work / "plan" / unit / "img0.json").write_text(json.dumps({"image_id": "img0", "candidates": texts}))
    t = np.eye(16)[0]
    closeness = np.linspace(0.1, 0.9, 16)[::-1]                    # render closeness: candidate 0 closest
    clip = (closeness[:, None] * t + np.sqrt(1 - closeness[:, None] ** 2) * np.eye(16)[1])[:, None, :]    # 16 candidates x 1 seed
    np.savez(work / "emb" / unit / "img0.npz", clip=clip, dino=clip, target_clip=t, target_dino=t)

    class Clip:                                                    # text closeness: candidates 15, 14, ... first
        def embed_text(self, xs):
            return np.array([[int(x.split()[1]) + 1.0, 20.0] + [0.0] * 14 for x in xs])

    start, stage = rt._search_start(args, cfg, "plus_joined_own", cfg["searches"]["plus_joined_own"], "img0", Clip())
    assert stage["indices"] == list(range(15, 7, -1)) and stage["pool"] == unit and stage["k"] == 8
    assert stage["scores"] == pytest.approx(list(closeness[15:7:-1])) and start == "joined 8" == stage["prompts"][stage["best"]]


def _fake_results(tmp_path, monkeypatch, cfg):
    root, work, rng = tmp_path, tmp_path / cfg["hub_prefix"], np.random.default_rng(0)
    ids = [f"img{i}" for i in range(8)]
    (root / cfg["sib"]["hub_prefix"]).mkdir(parents=True)
    (root / cfg["sib"]["hub_prefix"] / "images.json").write_text(json.dumps([{"image_id": i, "prompt": "p"} for i in ids]))
    level = {"zero_shot": 0.5, "joined": 0.7, "joined_raw": 0.6, "caption_twice": 0.55, "joined_other_image": 0.52}
    for pool, prop in rt.units(cfg, list(cfg["proposers"])):
        pc, name = cfg["pools"][pool], rt.unit_name(pool, prop)
        for i in ids:
            t = rng.normal(size=16)
            t /= np.linalg.norm(t)
            e = level[prop] * t + (1 - level[prop]) * rng.normal(size=(pc["n_candidates"], pc["n_seeds"], 16)) / 4
            for sub in ("emb", "plan"):
                (work / sub / name).mkdir(parents=True, exist_ok=True)
            np.savez(work / "emb" / name / f"{i}.npz", clip=e, dino=e, target_clip=t, target_dino=t)
            (work / "plan" / name / f"{i}.json").write_text(json.dumps({
                "image_id": i, "candidates": [f"c{k}" for k in range(pc["n_candidates"])], "seeds": list(range(pc["n_seeds"])),
                "blank": 0, "seconds": 10.0, "best": [0, 0], "generator": pc["render"], "target": pc["target"]}))
    for prop in ("turbo_t05", *[p for p in cfg["proposers"] if cfg["proposers"][p]["kind"] == "concat"]):
        (work / "candidates" / prop / "wild").mkdir(parents=True)
        (work / "candidates" / prop / "wild" / "img0.json").write_text("{}")
    fc = cfg["finals"]
    for path, top in (("sibling_test/search/own_sdxl_turbo", 0.5), ("pm_test/search", 0.5),
                      ("joined_test/search/plus_joined_own", 0.8), ("joined_test/search/plus_joined_wild", 0.6)):
        k = 8 if "plus" in path else 1
        for i in ids:
            (root / path).mkdir(parents=True, exist_ok=True)
            recs = [{"prompt": f"p{q}", "score": float(top * (q + k) / 100)} for q in range(101 - k)]
            d = {"image_id": i, "records": recs, "renders": len(recs), "seconds": 150.0, "parsed_share": 0.9}
            if k > 1:
                d["stage1"] = {"k": k, "prompts": [f"s{q}" for q in range(k)], "scores": [float(top * (q + 1) / 100) for q in range(k)], "best": k - 1}
            (root / path / f"{i}.json").write_text(json.dumps(d))
            if "plus" not in path:
                continue
            t = rng.normal(size=16)
            t /= np.linalg.norm(t)
            e = 0.6 * t + 0.4 * rng.normal(size=(fc["top"], fc["recheck_seeds"] + fc["eval_seeds"], 16)) / 4
            f = work / "final" / path.replace("/", "__")
            f.mkdir(parents=True, exist_ok=True)
            np.savez(f / f"{i}.npz", clip=e, dino=e, target_clip=t, target_dino=t)
            (f / f"{i}.json").write_text(json.dumps({"image_id": i, "prompts": ["a", "b", "c"], "search_scores": [top, top - 0.01, top - 0.02],
                                                     "recheck_seeds": list(range(fc["recheck_seeds"])), "eval_seeds": list(range(fc["eval_seeds"])),
                                                     "blank": 0}))
    monkeypatch.setattr(rt, "_boot", lambda: {"n_resamples": 200, "confidence": 0.95, "seed": 0})
    monkeypatch.setattr(rt, "_text_embed", lambda texts, cfg, device: np.random.default_rng(len(texts)).normal(size=(len(texts), 16)))
    return argparse.Namespace(root=str(root), device="cpu")


def test_joined_report_and_check_on_made_up_units(tmp_path, monkeypatch, capsys):
    cfg = rt.load_config(JOINED)
    args = _fake_results(tmp_path, monkeypatch, cfg)
    rt.cmd_report(cfg, args)
    out = capsys.readouterr().out
    rep = json.loads((tmp_path / cfg["hub_prefix"] / "report.json").read_text())
    assert set(rep["units"]) == {rt.unit_name(p, q) for p, q in rt.units(cfg, list(cfg["proposers"]))}
    assert set(rep["units"]["turbo_turbo_16__joined"]["curve"]) == {"1", "2", "4", "8", "16"}
    pairs = [k for k in rep["proposer"] if "__minus__" in k]
    assert len(pairs) == 2 * len(cfg["report"]["pairs"]) and not any(k.startswith(("turbo_turbo_16", "wild_turbo_16")) for k in rep["proposer"])
    assert rep["proposer"]["turbo_turbo__joined__minus__joined_other_image"]["8"]["low"] > 0
    held = {p["name"]: p["held"] for p in rep["predictions"]}
    assert "SKIPPED" not in out and all(held.values()), (held, out)                          # every prediction is judged; made to hold
    assert rep["traces"]["joined_test/search/plus_joined_own"]["curve"]["100"]["mean"] == pytest.approx(0.8)
    assert set(rep["finals"]) == {t["path"] for t in cfg["finals"]["traces"]}
    rt.cmd_check(cfg, args)
    assert "pilot check passed" in capsys.readouterr().out
