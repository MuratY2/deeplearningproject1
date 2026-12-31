"""Live demo (configs/live_demo.yaml): settings equal to the demo set's, and the run logic with fake models."""
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from promptrec.experiments import live_demo as ld
from promptrec.experiments import recreate_test as rt
from promptrec.seeds import derive_seed, load_seed_config

LIVE = "configs/live_demo.yaml"


def test_config_matches_the_demo_set():
    from promptrec.experiments.sibling_test import load_parts
    from promptrec.gen.pipelines import load_generator_config
    cfg, demo = ld.load_config(LIVE), rt.load_config("configs/demo_set.yaml")
    joined = rt.load_config("configs/joined_test.yaml")["proposers"]
    props = demo["proposers"]
    assert cfg["proposer"] == demo["source"]["proposer"] and cfg["promptminer"]["config"] == demo["source"]["promptminer"]["config"]
    assert cfg["captions"]["sampling"] == props["zero_shot"]["sampling"]
    t = props["turbo_t05"]
    assert (cfg["trained"]["repo"], cfg["trained"]["path"], cfg["trained"]["sampling"]) == (t["repo"], t["path"], t["sampling"])
    assert cfg["trained"]["sampling"] == joined["turbo_t05"]["sampling"] and cfg["trained"]["path"] == joined["turbo_t05"]["path"]
    j = props["joined"]
    assert [rt.part_spec(q) for q in j["parts"]] == [rt.part_spec({"from": "turbo_t05", "dedup": cfg["trained"]["dedup"]}), rt.part_spec("zero_shot")]
    assert cfg["joiner"] == j["joiner"] == joined["joined"]["joiner"]
    assert cfg["k"] == demo["searches"]["plus_joined"]["k"] and cfg["max_renders"] == demo["search_budget"]
    assert cfg["check"]["max_restart_gap"] == demo["check"]["max_restart_gap"]
    assert cfg["generator"] == "sdxl_lightning" and cfg["generator"] in load_generator_config()
    vlm, pm = load_parts(cfg)
    s = rt.sampling_of(vlm, cfg["trained"])
    assert (s["temperature"], s["n_sample"], s["n_candidates"]) == (0.5, 48, 16)
    assert rt.sampling_of(vlm, cfg["captions"])["temperature"] == 1.0
    m = pm["metrics"]["clip"]
    assert (cfg["clip"]["model"], cfg["clip"]["revision"], cfg["clip"]["dtype_cuda"]) == (m["model"], m["revision"], m["search_dtype"])
    assert cfg["seeds"]["config"] == "configs/seeds.yaml"
    used = {int(x) for other in Path("configs").glob("*.yaml") if other.name != Path(LIVE).name
            for x in re.findall(r"seed_index:\s*(\d+)", other.read_text())}
    own = [cfg["captions"]["seed_index"], cfg["trained"]["seed_index"]]
    assert len(set(own)) == 2 and not set(own) & used and 0 not in own      # 0 is the search seed's index


def test_merge_adapter_option_keeps_the_default():
    from promptrec.vlm.propose import Proposer, merges_adapter
    assert merges_adapter({}) is True and merges_adapter({"merge_adapter": True}) is True
    assert merges_adapter({"merge_adapter": False}) is False
    with pytest.raises(ValueError):
        merges_adapter({"merge_adapter": "no"})

    class Model:
        off = 0

        def disable_adapter(self):
            import contextlib
            type(self).off += 1
            return contextlib.nullcontext()

    p = Proposer.__new__(Proposer)
    p.model, p.has_adapter, p.merged = Model(), False, True
    with p.adapter_off():                       # no adapter: nothing to switch off
        pass
    p.has_adapter = True
    with pytest.raises(ValueError, match="merged"):
        p.adapter_off()
    p.merged = False
    with p.adapter_off():
        pass
    assert Model.off == 1


def test_small_helpers():
    a = Image.new("RGB", (6, 4), (1, 2, 3))
    assert ld.image_key(a, 16) == ld.image_key(a.copy(), 16) and len(ld.image_key(a, 16)) == 16
    assert ld.image_key(a, 16) != ld.image_key(Image.new("RGB", (4, 6), (1, 2, 3)), 16)     # same bytes, other shape
    assert ld.image_key(a.convert("RGBA"), 8) == ld.image_key(a, 8)
    assert ld.safe_name("my cat/1.png") == "my_cat_1.png"
    with pytest.raises(ValueError):
        ld.safe_name("..")
    assert ld.wrap("aa bb cc dd", 5) == ["aa bb", "cc dd"] and ld.wrap("abcdefgh x", 3) == ["abcdefgh", "x"]
    for bad in (2, 21, 2.5, True, "8"):
        with pytest.raises(ValueError):
            ld.check_renders(bad, 3, 20)
    assert ld.check_renders(3, 3, 20) == 3 and ld.check_renders(20, 3, 20) == 20


# --------------------------------------------------------------------------
# fakes: a render's red channel is its CLIP similarity to the input (red 255)

N = 10                      # candidates of each part


def caption(j):
    return f"c{j}"


def candidate(j):
    return f"t{j}, by bob, c{j}"


TEXT = {candidate(j): 0.05 * j for j in range(N)}                      # CLIP text order: candidate 9, 8, 7, ...
SCORE = {candidate(j): s for j, s in zip(range(N), (0.3, 0.2, 0.25, 0.4, 0.35, 0.5, 0.45, 0.6, 0.55, 0.65))}
SCORE.update({"m1": 0.7, "m2": 0.9, "m3": 0.8, "m4": 0.5})


class FakeProposer:
    made, calls, n_trained = 0, [], N

    def __init__(self, cfg, device="cpu"):
        type(self).made += 1
        self.cfg, self.device, self.off = dict(cfg), device, False
        assert cfg["merge_adapter"] is False and cfg["adapter"]["path"] == "predictor/turbo_small/adapter"

    def adapter_off(self):
        import contextlib

        @contextlib.contextmanager
        def ctx():
            self.off = True
            yield
            self.off = False
        return ctx()

    def sample(self, image, seed):
        c = self.cfg
        type(self).calls.append({"seed": seed, "adapter": not self.off, "temperature": c["temperature"], "n_candidates": c["n_candidates"]})
        texts = [caption(j) for j in range(N)] if self.off else [f"t{j}, by bob, by bob" for j in range(type(self).n_trained)]
        return texts, {"n_kept": len(texts)}


class FakeGenerator:
    made, calls, shift, seed_shift = 0, [], {}, {}            # seed_shift: {(prompt, seed): change of the score}

    def __init__(self, name, spec, device="cpu"):
        type(self).made += 1
        self.name = name

    def render(self, prompt, seed):
        type(self).calls.append((prompt, int(seed)))
        s = SCORE.get(prompt, 0.1) + type(self).shift.get(prompt, 0.0) + type(self).seed_shift.get((prompt, int(seed)), 0.0)
        a = np.zeros((8, 8, 3), dtype=np.uint8)
        a[..., 0], a[..., 1] = round(s * 255), np.arange(64).reshape(8, 8) * 4
        return Image.fromarray(a)


class FakeClip:
    def __init__(self, *a, **k):
        pass

    def embed(self, images):
        c = np.array([im.convert("RGB").getpixel((0, 0))[0] / 255 for im in images])
        return np.stack([c, np.sqrt(1 - c ** 2)], axis=1)

    def embed_text(self, texts):
        c = np.array([TEXT[t] for t in texts])
        return np.stack([c, np.sqrt(1 - c ** 2)], axis=1)


class FakeMutator:
    made = 0

    def __init__(self, cfg, device):
        type(self).made += 1


SEARCHES = []


def fake_phase2(image, base, seed_key, render_seed, cfg, seed_cfg, gen, clip, vlm, label=""):
    q = cfg["search"]["max_query"]
    SEARCHES.append({"base": base, "seed_key": seed_key, "render_seed": render_seed, "max_query": q, "vlm": vlm})
    prompts = [base] + [f"m{i}" for i in range(1, q)]
    records = [{"query": i + 1, "prompt": p, "score": float(clip.embed([gen.render(p, render_seed)])[0][0]), "parsed": True}
               for i, p in enumerate(prompts)]
    return {"base_prompt": base, "render_seed": render_seed, "records": records, "renders": q, "seconds": 0.0,
            "render_seconds": 0.0, "vlm_seconds": 0.0, "parsed_share": 1.0}


@pytest.fixture
def demo(tmp_path, monkeypatch):
    import promptrec.eval.metrics as metrics
    import promptrec.experiments.pm_test as pm_test
    import promptrec.gen.pipelines as pipelines
    import promptrec.vlm.propose as propose
    cfg = yaml.safe_load(open(LIVE))
    cfg.update(k=3, renders=3, max_renders=20, devices={"proposer": "cpu", "render": "cpu"})
    cfg["search"]["kind"] = "promptminer"      # these tests name the kind they test; the shipped default is checked apart
    cfg["sheet"].update(thumb=64, strip_thumb=32, pad=4)
    path = tmp_path / "live.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(propose, "Proposer", FakeProposer)
    monkeypatch.setattr(pipelines, "Generator", FakeGenerator)
    monkeypatch.setattr(metrics, "ClipImageScorer", FakeClip)
    monkeypatch.setattr(pm_test, "Qwen2VLMutator", FakeMutator)
    monkeypatch.setattr(pm_test, "phase2_search", fake_phase2)
    monkeypatch.setattr(rt, "adapter_info", lambda p: {"repo": p["repo"], "path": p["path"] + "/adapter", "revision": "abc123", "updates": 9})
    FakeProposer.made, FakeProposer.calls, FakeProposer.n_trained = 0, [], N
    FakeGenerator.made, FakeGenerator.calls, FakeGenerator.shift, FakeGenerator.seed_shift = 0, [], {}, {}
    FakeMutator.made = 0
    SEARCHES.clear()
    return ld.LiveDemo(path)


def _input():
    a = np.zeros((6, 10, 3), dtype=np.uint8)                # not square; red 255 = the "target" direction for the fake CLIP
    a[..., 0], a[..., 2] = 255, np.arange(60).reshape(6, 10)
    return Image.fromarray(a)


def test_run_without_search(demo, tmp_path):
    img, seed_cfg = _input(), load_seed_config()
    r = demo.run(img)
    key = ld.image_key(img, demo.cfg["seeds"]["key_chars"])
    assert r["image_key"] == key and r["renders"] == 3 and r["name"] == f"{key}_n3"
    seeds = r["seeds"]
    assert seeds == {"captions": derive_seed(seed_cfg, "search", key, demo.cfg["captions"]["seed_index"]),
                     "trained": derive_seed(seed_cfg, "search", key, demo.cfg["trained"]["seed_index"]),
                     "search": derive_seed(seed_cfg, "search", key, 0), "fresh": derive_seed(seed_cfg, "eval", key, 0)}
    assert len(set(seeds.values())) == 4
    # captions with the adapter off, trained prompts with it on, each with its own settings and seed
    assert FakeProposer.calls == [{"seed": seeds["captions"], "adapter": False, "temperature": 1.0, "n_candidates": 16},
                                  {"seed": seeds["trained"], "adapter": True, "temperature": 0.5, "n_candidates": 16}]
    assert r["trained_raw"][0] == "t0, by bob, by bob" and r["trained"][0] == "t0, by bob"
    assert r["candidates"] == [candidate(j) for j in range(N)]
    assert r["clip_text_order"] == list(range(N - 1, -1, -1))
    assert r["first"]["prompts"] == [candidate(9), candidate(8), candidate(7)]
    assert FakeGenerator.calls[:3] == [(candidate(j), seeds["search"]) for j in (9, 8, 7)]
    assert r["first"]["scores"] == pytest.approx([0.65, 0.55, 0.6], abs=0.003) and r["first"]["best"] == 0
    assert r["search"] is None and FakeMutator.made == 0 and not SEARCHES
    assert r["best"]["prompt"] == candidate(9) and r["best"]["seed"] == seeds["search"] and r["best"]["score"] == pytest.approx(0.65, abs=0.003)
    assert r["fresh"]["prompt"] == candidate(9) and r["fresh"]["seed"] == seeds["fresh"] and FakeGenerator.calls[3] == (candidate(9), seeds["fresh"])
    assert len(FakeGenerator.calls) == 4 == r["renders_made"]
    assert r["images"]["best"] is r["images"]["first"][0] and len(r["images"]["first"]) == 3
    assert set(r["seconds"]) == set(ld.STAGES) and r["seconds"]["search"] == 0.0
    assert r["models"]["adapter"]["revision"] == "abc123" and "mutator" not in r["models"]
    assert r["input_size"] == [10, 6]
    json.dumps(ld.json_part(r))                                 # everything but the images is JSON
    # the same image again (here from a file): the same key and seeds
    path = tmp_path / "cat.png"
    img.save(path)
    r2 = demo.run(str(path))
    assert r2["seeds"] == seeds and r2["name"] == "cat_n3" and r2["candidates"] == r["candidates"]
    assert FakeProposer.made == 1 and FakeGenerator.made == 1


def test_run_with_search(demo):
    img = _input()
    r = demo.run(img, renders=7, name="search")
    s = SEARCHES[0]
    assert s["max_query"] == 7 - (3 - 1) and s["base"] == candidate(9) and s["render_seed"] == r["seeds"]["search"]
    assert s["seed_key"] == f"{r['image_key']}#live" and isinstance(s["vlm"], FakeMutator) and FakeMutator.made == 1
    assert len(rt.trace_scores(r["search"])) == 7 and r["search"]["stage1"]["prompts"] == r["first"]["prompts"]
    assert rt.trace_prompts(r["search"]) == [candidate(9), candidate(8), candidate(7), "m1", "m2", "m3", "m4"]
    assert r["best"]["prompt"] == "m2" and r["best"]["score"] == pytest.approx(0.9, abs=0.003)
    assert r["best"]["score_rendered_again"] == pytest.approx(0.9, abs=0.003)
    assert r["fresh"]["prompt"] == "m2" and r["fresh"]["seed"] != r["best"]["seed"]
    assert FakeGenerator.calls[-2:] == [("m2", r["seeds"]["search"]), ("m2", r["seeds"]["fresh"])]
    assert r["renders_made"] == 3 + 5 + 2 == len(FakeGenerator.calls)
    assert r["models"]["mutator"]["model"] == "Qwen/Qwen2-VL-2B-Instruct"
    json.dumps(ld.json_part(r))
    r4 = demo.run(img, renders=4)                               # one guided query after the start: m1
    assert FakeMutator.made == 1 and SEARCHES[1]["max_query"] == 2 and r4["best"]["prompt"] == "m1"


def test_best_of_a_small_search_can_be_the_first_stage(demo):
    SCORE_M1 = SCORE["m1"]
    try:
        SCORE["m1"] = 0.2
        r = demo.run(_input(), renders=4)
    finally:
        SCORE["m1"] = SCORE_M1
    assert r["best"]["prompt"] == candidate(9) and r["best"]["score"] == pytest.approx(0.65, abs=0.003)


def test_score_mismatch_on_render_again_raises(demo):
    real = fake_phase2

    def lying(*a, **k):                                         # the search recorded m2 higher than it renders
        res = real(*a, **k)
        for rec in res["records"]:
            if rec["prompt"] == "m2":
                rec["score"] = 0.99
        return res
    import promptrec.experiments.pm_test as pm_test
    pm_test.phase2_search, keep = lying, pm_test.phase2_search
    try:
        with pytest.raises(RuntimeError, match="rendered again"):
            demo.run(_input(), renders=7)
    finally:
        pm_test.phase2_search = keep


def test_start_mismatch_raises(demo):
    FakeGenerator.shift = {}
    real = fake_phase2

    def moved(*a, **k):
        res = real(*a, **k)
        res["records"][0]["score"] += 0.2
        return res
    import promptrec.experiments.pm_test as pm_test
    pm_test.phase2_search, keep = moved, pm_test.phase2_search
    try:
        with pytest.raises(RuntimeError, match="start scores"):
            demo.run(_input(), renders=5)
    finally:
        pm_test.phase2_search = keep


def test_bad_renders_raise(demo):
    for bad in (2, 21, 2.5, True):
        with pytest.raises(ValueError):
            demo.run(_input(), renders=bad)
    assert not FakeProposer.calls                               # checked before any sampling


def test_sheet_and_save(demo, tmp_path):
    r = demo.run(_input(), renders=7, name="cat")
    sc = demo.cfg["sheet"]
    sheet = demo.sheet(r)
    assert sheet.width == max(3 * (sc["thumb"] + sc["pad"]) + sc["pad"], 3 * (sc["strip_thumb"] + sc["pad"]) + sc["pad"])
    assert sheet.height > sc["thumb"] + sc["strip_thumb"]
    folder = demo.save(r, tmp_path / "out")
    assert folder == tmp_path / "out" / "cat"
    assert sorted(p.name for p in folder.iterdir()) == ["best.png", "fresh.png", "input.png", "result.json", "sheet.png"]
    d = json.loads((folder / "result.json").read_text())
    assert d["best"]["prompt"] == "m2" and "images" not in d and d["search"]["stage1"]["k"] == 3
    assert Image.open(folder / "input.png").size == (10, 6)


def test_cli_runs_every_image(demo, tmp_path, monkeypatch, capsys):
    paths = []
    for i in range(2):
        p = tmp_path / f"im{i}.png"
        _input().rotate(90 * i, expand=True).save(p)
        paths.append(str(p))
    monkeypatch.setattr(ld, "LiveDemo", lambda path: demo)
    ld.main(["--config", LIVE, "--image", paths[0], "--image", paths[1], "--renders", "4", "--out", str(tmp_path / "o")])
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 2 and out[0].startswith("im0_n4: closest") and (tmp_path / "o" / "im1_n4" / "sheet.png").exists()


def test_missing_adapter_stops(demo, monkeypatch):
    monkeypatch.setattr(rt, "adapter_info", lambda p: None)
    with pytest.raises(RuntimeError, match="adapter is missing"):
        ld.LiveDemo(LIVE)


def test_large_inputs_are_scaled_down_first(demo):
    small = Image.new("RGB", (30, 20), (9, 9, 9))
    assert ld.fit_input(small, 30).size == (30, 20) and ld.fit_input(small.convert("RGBA"), 64).mode == "RGB"
    assert ld.fit_input(Image.new("RGB", (400, 100)), 64).size == (64, 16) and ld.fit_input(Image.new("RGB", (100, 400)), 64).size == (16, 64)
    assert ld.load_config(LIVE)["input_max_side"] == 1024           # the size of the demo set's targets
    demo.cfg["input_max_side"] = 5
    a = np.zeros((6, 10, 3), dtype=np.uint8)
    a[..., 0] = 255                                                 # stays the fake CLIP's target after scaling
    r = demo.run(Image.fromarray(a))
    assert r["input_size_given"] == [10, 6] and r["input_size"] == [5, 3] and r["images"]["input"].size == (5, 3)
    assert r["image_key"] == ld.image_key(ld.fit_input(Image.fromarray(a), 5), demo.cfg["seeds"]["key_chars"])


def test_push_uploads_the_saved_runs(demo, tmp_path, monkeypatch):
    import promptrec.hub as hub
    sent = {}
    monkeypatch.setattr(hub, "upload_folder_retrying", lambda cfg, **kw: sent.update(kw))
    where = demo.push(tmp_path / "out", message="two images")
    assert sent["folder_path"] == str(tmp_path / "out") and sent["path_in_repo"] == "live_demo" and sent["repo_type"] == "dataset"
    assert sent["repo_id"] == hub.repo_id(hub.load_hub_config(), "results") and where == f"{sent['repo_id']}/live_demo"
    assert sent["commit_message"] == "live_demo: two images"


def test_render_prompt_scores_against_the_prepared_input(demo, tmp_path):
    img, seed_cfg = _input(), load_seed_config()
    key = ld.image_key(img, demo.cfg["seeds"]["key_chars"])
    seed = derive_seed(seed_cfg, "eval", key, 1)
    out = demo.render_prompt(img, "m2", seed)
    assert FakeGenerator.calls == [("m2", seed)] and FakeGenerator.made == 1      # the run's generator, nothing loaded again
    assert out["score"] == pytest.approx(0.9, abs=0.003) and out["seed"] == seed and out["prompt"] == "m2"
    assert out["image_key"] == key and out["seconds"] >= 0 and out["image"].size == (8, 8)
    assert out["generator"] == {"name": "sdxl_lightning", "size": [demo.gen_spec["width"], demo.gen_spec["height"]]}
    assert not FakeProposer.calls                                   # no sampling
    path = tmp_path / "cat.png"                                     # a path works as in run
    img.save(path)
    assert demo.render_prompt(str(path), "m1", seed)["image_key"] == key
    # the same input preparation as run: scaled down first, so the key and the target are the scaled image's
    demo.cfg["input_max_side"] = 5
    a = np.zeros((6, 10, 3), dtype=np.uint8)
    a[..., 0] = 255
    out = demo.render_prompt(Image.fromarray(a), "m3", seed)
    assert out["image_key"] == demo.run(Image.fromarray(a))["image_key"] and out["score"] == pytest.approx(0.8, abs=0.003)


def test_render_prompt_refuses_bad_input(demo):
    for bad in ("", "   ", None):
        with pytest.raises(ValueError, match="empty"):
            demo.render_prompt(_input(), bad, 1)
    for bad in (-1, 1.5, True, "3"):
        with pytest.raises(ValueError, match="seed"):
            demo.render_prompt(_input(), "m1", bad)
    assert not FakeGenerator.calls


def test_join_candidates_reuses_trained_prompts():
    caps, tr = [f"c{j}" for j in range(5)], ["t0", "t1"]
    out, info = ld.join_candidates(tr, caps, ", ", reuse=True)
    assert out == ["t0, c0", "t1, c1", "t0, c2", "t1, c3", "t0, c4"] and len(set(out)) == 5
    assert info == {"trained": 2, "captions": 5, "reused": True, "captions_alone": False}
    out, info = ld.join_candidates([], caps, ", ", reuse=True)
    assert out == caps and info["captions_alone"] and not info["reused"]
    out, info = ld.join_candidates(tr, caps, ", ", reuse=False)             # the batch runs' rule: as many as the shorter list
    assert out == rt.concat_candidates([tr, caps], ", ") == ["t0, c0", "t1, c1"] and not info["reused"]
    full = [f"t{j}" for j in range(5)]
    out, info = ld.join_candidates(full, caps, ", ", reuse=True)            # enough trained prompts: nothing changes
    assert out == rt.concat_candidates([full, caps], ", ") and info == {"trained": 5, "captions": 5, "reused": False, "captions_alone": False}


def test_run_with_few_trained_prompts(demo, monkeypatch):
    """Fewer distinct trained prompts than first renders (2 of 150 images in notebook 19): the run still makes its
    renders, with the trained prompts used again in order; with none it runs on the captions alone."""
    assert demo.cfg["trained"]["reuse"] is True and demo.cfg["k"] == 3
    new = [f"t{j % 2}, by bob, c{j}" for j in range(N)] + [caption(j) for j in range(N)]    # texts the fake CLIP has to know
    for j, t in enumerate(new):
        monkeypatch.setitem(TEXT, t, 0.04 * (j % N))
    FakeProposer.n_trained = 2
    r = demo.run(_input())
    assert r["join"] == {"trained": 2, "captions": N, "reused": True, "captions_alone": False}
    assert r["candidates"] == [f"t{j % 2}, by bob, c{j}" for j in range(N)] and len(r["first"]["prompts"]) == 3
    assert r["renders_made"] == 4 and r["fresh"]["prompt"] in r["candidates"]
    json.dumps(ld.json_part(r))
    FakeProposer.n_trained = 0
    r = demo.run(_input())
    assert r["join"]["captions_alone"] and r["candidates"] == [caption(j) for j in range(N)] and len(r["first"]["prompts"]) == 3
    demo.cfg["trained"]["reuse"] = False                                    # without the rule such an image stops the run
    with pytest.raises(RuntimeError, match="only 0 candidates"):
        demo.run(_input())


# --------------------------------------------------------------------------
# the race as the search (search.kind or run(..., search_kind=...))

def test_search_block_equals_race_joined():
    cfg = ld.load_config(LIVE)
    joined = yaml.safe_load(open("configs/race_more.yaml"))["searches"]["race_joined"]
    assert cfg["search"]["kind"] == "race"                          # the method's second stage since the confirmation run (2026-12-19)
    assert cfg["search"]["rule"] == joined["rule"] and cfg["search"]["mean_pick_min_renders"] == joined["mean_pick_min_renders"]


@pytest.mark.parametrize("bad, match", [
    ({"kind": "grid"}, "search.kind"),
    ({"kind": None}, "search.kind"),
    ({"rule": {"name": "ucb"}}, "search.rule"),
    ({"rule": {"name": "nope"}}, "search.rule"),
    ({"rule": {"name": "grid", "bonus": 0.1}}, "search.rule"),
    ({"mean_pick_min_renders": 0}, "mean_pick_min_renders"),
    ({"mean_pick_min_renders": 1.5}, "mean_pick_min_renders"),
    ({"mean_pick_min_renders": True}, "mean_pick_min_renders"),
    ({"extra": 1}, "exactly the keys"),
    (None, "exactly the keys"),
])
def test_bad_search_block_stops_the_config(tmp_path, bad, match):
    cfg = yaml.safe_load(open(LIVE))
    if bad is None:
        del cfg["search"]
    else:
        cfg["search"].update(bad)
    path = tmp_path / "live.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=match):
        ld.load_config(path)


@pytest.fixture
def no_mutator(monkeypatch):
    """A race must never build PromptMiner's mutator nor call its search."""
    import promptrec.experiments.pm_test as pm_test

    def refuse(*a, **k):
        raise AssertionError("a race run touched PromptMiner")
    monkeypatch.setattr(pm_test, "Qwen2VLMutator", refuse)
    monkeypatch.setattr(pm_test, "phase2_search", refuse)


def test_race_at_k_equals_promptminer_at_k(demo, no_mutator):
    img = _input()
    pm = demo.run(img, renders=3, search_kind="promptminer")
    pm_calls = list(FakeGenerator.calls)
    FakeGenerator.calls.clear()
    rc = demo.run(img, renders=3, search_kind="race")
    assert FakeGenerator.calls == pm_calls                          # the same renders on the same seeds
    assert pm_calls[:3] == [(candidate(j), pm["seeds"]["search"]) for j in (9, 8, 7)]
    for part in ("first", "best", "fresh", "candidates", "clip_text_order", "renders_made", "models", "renders"):
        assert rc[part] == pm[part], part
    assert rc["search"] is None and pm["search"] is None
    assert (pm["search_kind"], rc["search_kind"]) == ("promptminer", "race")
    assert rc["fresh"]["pick"] == "closest_render" and rc["best"]["seed_index"] == 0
    assert rc["seeds"] == {**pm["seeds"], "search_seeds": [pm["seeds"]["search"]]}
    assert rc["name"] == pm["name"] + "_race"                       # saved runs of the two kinds stay apart
    assert rc["seconds"]["search"] == 0.0
    assert rc["images"]["best"] is rc["images"]["first"][0]


def _seed_shifts(demo, img, n):
    """Candidate 9 (first in CLIP-text order, 0.65 on every seed) scores 0.95 on search seed index 1 and 0.25 on
    every later one; so the closest render is on seed index 1 and the race's mean pick is another candidate."""
    key, seed_cfg = ld.image_key(img, demo.cfg["seeds"]["key_chars"]), load_seed_config()
    seed = lambda j: derive_seed(seed_cfg, "search", key, j)
    FakeGenerator.seed_shift = {(candidate(9), seed(1)): 0.3, **{(candidate(9), seed(j)): -0.4 for j in range(2, n)}}
    return key, seed


def test_race_beyond_the_candidates(demo, tmp_path, no_mutator):
    demo.cfg["max_renders"] = 40
    img, renders = _input(), 30                                     # 10 candidates: several seeds each
    key, seed = _seed_shifts(demo, img, renders)
    r = demo.run(img, renders=renders, search_kind="race")
    s = r["search"]
    assert r["search_kind"] == "race" and s["kind"] == "race" and s["start"] == "race"
    assert s["rule"] == demo.cfg["search"]["rule"] and s["n_candidates"] == N
    assert s["candidates"] == [candidate(j) for j in range(N - 1, -1, -1)]     # every candidate, CLIP-text order
    recs = s["records"]
    assert len(recs) == renders and len(rt.trace_scores(s)) == renders
    # each candidate's renders are on seed indices 0, 1, 2, ... in order; the seed of index j is derived as below
    for c in range(N):
        assert [x["seed_index"] for x in recs if x["candidate"] == c] == list(range(sum(x["candidate"] == c for x in recs)))
    assert all(x["seed"] == seed(x["seed_index"]) and x["prompt"] == s["candidates"][x["candidate"]] for x in recs)
    top = max(x["seed_index"] for x in recs)
    assert top >= 2 and r["seeds"]["search_seeds"] == [seed(j) for j in range(top + 1)]
    assert r["seeds"]["search_seeds"][0] == r["seeds"]["search"] == derive_seed(load_seed_config(), "search", key, 0)
    # the race is race.run_race with the rule on these scores; its first k records are the first renders
    table = lambda c, j: recs[[(x["candidate"], x["seed_index"]) for x in recs].index((c, j))]["score"]
    expect = rt.race.run_race(table, N, renders, demo.cfg["search"]["rule"])
    assert [(x["candidate"], x["seed_index"]) for x in recs] == [(x["candidate"], x["seed_index"]) for x in expect]
    assert [x["score"] for x in recs[:3]] == r["first"]["scores"] and r["first"]["prompts"] == s["candidates"][:3]
    assert r["first"]["seed"] == seed(0)
    # closest render: candidate 9 on seed index 1, rendered again on its own seed
    assert r["best"]["prompt"] == candidate(9) and r["best"]["seed_index"] == 1 and r["best"]["seed"] == seed(1)
    assert r["best"]["score"] == pytest.approx(0.95, abs=0.003) and r["best"]["score_rendered_again"] == pytest.approx(0.95, abs=0.003)
    assert (r["best"]["prompt"], r["best"]["score"]) == rt.best_at(s, renders) and rt.top_prompts(s, 1)[0][0] == candidate(9)
    assert s["returned"] == {k: r["best"][k] for k in ("prompt", "seed_index", "seed", "score")} | {"candidate": 0}
    # fresh: the mean pick (min 2 renders), not the closest render's prompt
    mp = rt.race.mean_pick(recs, demo.cfg["search"]["mean_pick_min_renders"])
    assert s["mean_pick"] == {"prompt": s["candidates"][mp["candidate"]], **mp} and mp["renders"] >= 2
    assert r["fresh"]["prompt"] == s["mean_pick"]["prompt"] == candidate(7) and r["fresh"]["pick"] == "mean_pick"
    assert r["fresh"]["seed"] == r["seeds"]["fresh"] and r["fresh"]["score"] == pytest.approx(0.6, abs=0.003)
    # renders: the race, the closest render again, the mean pick on the fresh seed; no mutator
    assert FakeGenerator.calls[-2:] == [(candidate(9), seed(1)), (candidate(7), r["seeds"]["fresh"])]
    assert r["renders_made"] == renders + 2 == len(FakeGenerator.calls)
    assert demo.mutator is None and "mutator" not in r["models"]
    assert set(r["seconds"]) == set(ld.STAGES) and r["name"] == f"{key}_n{renders}_race"
    json.dumps(ld.json_part(r))
    sheet = demo.sheet(r)
    assert sheet.height > demo.cfg["sheet"]["thumb"]
    folder = demo.save(r, tmp_path / "out")
    assert sorted(p.name for p in folder.iterdir()) == ["best.png", "fresh.png", "input.png", "result.json", "sheet.png"]
    d = json.loads((folder / "result.json").read_text())
    assert d["search"]["mean_pick"]["prompt"] == candidate(7) and d["best"]["seed_index"] == 1 and d["search_kind"] == "race"
    assert "race search" in ld.summary(r) and "mean pick" in ld.summary(r)


def test_race_within_the_candidates_returns_the_closest_render(demo, no_mutator):
    """More renders than k but no more than the candidates: every render on seed index 0, no candidate has 2 renders,
    so the mean pick falls back to all of them: the closest render's prompt."""
    r = demo.run(_input(), renders=7, search_kind="race")
    recs = r["search"]["records"]
    assert [x["candidate"] for x in recs] == list(range(7)) and {x["seed_index"] for x in recs} == {0}
    assert r["seeds"]["search_seeds"] == [r["seeds"]["search"]]
    assert r["fresh"]["pick"] == "mean_pick" and r["fresh"]["prompt"] == r["best"]["prompt"] == candidate(9)
    assert r["renders_made"] == 9 == len(FakeGenerator.calls)


def test_search_kind_override_both_ways(demo, monkeypatch):
    img = _input()
    r = demo.run(img, renders=5, search_kind="race")                # config: promptminer
    assert r["search_kind"] == "race" and FakeMutator.made == 0 and not SEARCHES and "mutator" not in r["models"]
    r = demo.run(img, renders=5)
    assert r["search_kind"] == "promptminer" and FakeMutator.made == 1 and len(SEARCHES) == 1 and "mutator" in r["models"]
    assert r["fresh"]["pick"] == "closest_render" and r["best"]["seed_index"] == 0
    demo.cfg["search"]["kind"] = "race"
    r = demo.run(img, renders=5)
    assert r["search_kind"] == "race" and len(SEARCHES) == 1
    r = demo.run(img, renders=5, search_kind="promptminer")
    assert r["search_kind"] == "promptminer" and len(SEARCHES) == 2
    for bad in ("grid", "Race", 1, ""):
        with pytest.raises(ValueError, match="search kind"):
            demo.run(img, renders=5, search_kind=bad)
    assert len(FakeProposer.calls) == 8                             # 4 runs; a bad kind stops before any sampling


def test_race_render_again_mismatch_raises(demo, no_mutator):
    img = _input()
    _, seed = _seed_shifts(demo, img, 20)
    real, seen = demo.gen.render, []

    def drifting(prompt, s):                                        # the closest render scores lower the second time
        seen.append((prompt, s))
        im = real(prompt, s)
        if (prompt, s) == (candidate(9), seed(1)) and seen.count((prompt, s)) == 2:
            im = real("m4", s)
        return im
    demo.gen.render = drifting
    with pytest.raises(RuntimeError, match="rendered again"):
        demo.run(img, renders=20, search_kind="race")


def test_cli_passes_the_search_kind(demo, tmp_path, monkeypatch, capsys):
    p = tmp_path / "im.png"
    _input().save(p)
    monkeypatch.setattr(ld, "LiveDemo", lambda path: demo)
    ld.main(["--config", LIVE, "--image", str(p), "--renders", "5", "--search-kind", "race", "--out", str(tmp_path / "o")])
    out = capsys.readouterr().out.strip()
    assert out.startswith("im_n5_race: closest") and "(race search)" in out and FakeMutator.made == 0
    assert json.loads((tmp_path / "o" / "im_n5_race" / "result.json").read_text())["search_kind"] == "race"
    with pytest.raises(SystemExit):
        ld.main(["--config", LIVE, "--image", str(p), "--search-kind", "grid", "--out", str(tmp_path / "o")])


# --------------------------------------------------------------------------
# progress steps (run(..., on_event=f)): the same run with or without f

def _same_runs(a, b):
    """Two results are the same apart from the seconds: every JSON value and every image's pixels."""
    ja, jb = ld.json_part(a), ld.json_part(b)
    ja.pop("seconds"), jb.pop("seconds")
    assert ja == jb
    for what in ("input", "best", "fresh"):
        assert a["images"][what].tobytes() == b["images"][what].tobytes(), what
    assert [x.tobytes() for x in a["images"]["first"]] == [x.tobytes() for x in b["images"]["first"]]


def _check_steps(steps, r):
    """The order and content of the progress steps of a run against its result."""
    kinds = [s["type"] for s in steps]
    k, renders = r["first"]["prompts"].__len__(), r["renders"]
    assert kinds[0] == "candidates" and kinds[-2:] == ["search_end", "final"]
    c = steps[0]
    assert c["candidates"] == [r["candidates"][i] for i in r["clip_text_order"]] and c["captions"] == r["captions"]
    assert c["trained"] == r["trained"] and (c["k"], c["renders"], c["search_kind"], c["name"], c["image_key"]) == (
        k, renders, r["search_kind"], r["name"], r["image_key"])
    rend = [s for s in steps if s["type"] == "render"]
    assert [s["number"] for s in rend] == list(range(1, renders + 1))      # every counted render once, in order
    scores = {s["number"]: s["score"] for s in rend if s["score"] is not None}
    for s in steps:
        if s["type"] == "scores":
            assert not set(s["numbers"]) & set(scores)
            scores.update(zip(s["numbers"], s["scores"]))
    trace = rt.trace_scores(r["search"]) if r["search"] else r["first"]["scores"]
    assert [scores[n] for n in range(1, renders + 1)] == trace
    assert all(s["image"].size == (8, 8) for s in rend)
    first = rend[:k]
    assert [s["prompt"] for s in first] == r["first"]["prompts"] and {s["seed"] for s in first} == {r["seeds"]["search"]}
    assert [s["candidate"] for s in first] == list(range(k)) and all(s["score"] is None for s in first)
    assert kinds.index("scores") == kinds.index("render") + k               # the first k are scored in one batch
    end, fin = steps[-2], steps[-1]
    assert {x: end["best"][x] for x in ("prompt", "seed", "seed_index", "score")} == {x: r["best"][x] for x in ("prompt", "seed", "seed_index", "score")}
    assert end["kind"] == r["search_kind"] and end["renders"] == renders
    assert fin["best"]["image"].tobytes() == r["images"]["best"].tobytes() and fin["fresh"]["image"] is r["images"]["fresh"]
    assert {x: fin["fresh"][x] for x in ("prompt", "pick", "seed", "score")} == {x: r["fresh"][x] for x in ("prompt", "pick", "seed", "score")}
    assert fin["best"]["score_rendered_again"] == r["best"]["score_rendered_again"]
    return rend, end


def test_progress_steps_do_not_change_a_race(demo, tmp_path, no_mutator):
    demo.cfg["max_renders"] = 40
    img, renders = _input(), 30
    _seed_shifts(demo, img, renders)
    plain = demo.run(img, renders=renders, search_kind="race")
    calls = list(FakeGenerator.calls)
    FakeGenerator.calls.clear()
    steps = []
    told = demo.run(img, renders=renders, search_kind="race", on_event=steps.append)
    assert FakeGenerator.calls == calls                                     # the same renders on the same seeds
    _same_runs(plain, told)
    a, b = demo.save(plain, tmp_path / "a"), demo.save(told, tmp_path / "b")
    for f in ("best.png", "fresh.png", "input.png", "sheet.png"):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
    ja, jb = json.loads((a / "result.json").read_text()), json.loads((b / "result.json").read_text())
    ja.pop("seconds"), jb.pop("seconds")
    assert ja == jb
    rend, end = _check_steps(steps, told)
    recs = told["search"]["records"]
    assert [(s["candidate"], s["seed_index"], s["seed"]) for s in rend] == [(x["candidate"], x["seed_index"], x["seed"]) for x in recs]
    assert all(s["score"] is not None for s in rend[3:])                    # race renders come with their score
    assert end["best"]["candidate"] == told["search"]["returned"]["candidate"] == 0
    assert end["mean_pick"] == told["search"]["mean_pick"] and end["mean_pick"]["prompt"] == told["fresh"]["prompt"]


def test_progress_steps_do_not_change_a_promptminer_run(demo):
    img = _input()
    plain = demo.run(img, renders=7)
    calls = list(FakeGenerator.calls)
    FakeGenerator.calls.clear()
    steps = []
    told = demo.run(img, renders=7, on_event=steps.append)
    assert FakeGenerator.calls == calls
    _same_runs(plain, told)
    rend, end = _check_steps(steps, told)
    assert [s["prompt"] for s in rend[3:]] == ["m1", "m2", "m3", "m4"] and all(s["candidate"] is None for s in rend[3:])
    assert all(s["score"] is None for s in rend) and [s["type"] for s in steps].count("scores") == 2
    assert end["mean_pick"] is None and end["best"]["prompt"] == "m2" and end["best"]["candidate"] is None
    assert isinstance(demo.gen, FakeGenerator)                              # the wrapper is only lent to the search


def test_progress_steps_with_the_first_renders_only(demo, no_mutator):
    for kind in ("race", "promptminer"):
        plain = demo.run(_input(), renders=3, search_kind=kind)
        steps = []
        told = demo.run(_input(), renders=3, search_kind=kind, on_event=steps.append)
        _same_runs(plain, told)
        rend, end = _check_steps(steps, told)
        assert len(rend) == 3 and end["mean_pick"] is None and end["best"]["candidate"] == 0


def test_a_failing_progress_callback_stops_the_run(demo):
    def broken(step):
        raise OSError("disk full")
    with pytest.raises(OSError, match="disk full"):
        demo.run(_input(), on_event=broken)
