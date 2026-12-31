import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from promptrec.experiments import seed_test
from promptrec.gen.pipelines import load_generator_config


def picture(rng: int) -> Image.Image:
    return Image.fromarray(np.random.default_rng(rng).integers(0, 255, (64, 64, 3), dtype=np.uint8))


def test_layout_is_1_for_the_same_picture_and_low_for_another():
    a = picture(0)
    assert seed_test.layout(a, a, 32) == pytest.approx(1.0)
    assert abs(seed_test.layout(a, picture(1), 32)) < 0.2
    assert seed_test.layout(a, Image.new("RGB", (64, 64), "red"), 32) == 0.0
    assert seed_test.psnr(a, a) > 90 > seed_test.psnr(a, picture(1))


def test_config_names_known_generators_that_differ_only_in_sampling():
    cfg, specs = yaml.safe_load(open(seed_test.CONFIG)), load_generator_config()
    a, b = (specs[g] for g in cfg["captions"]["generators"])
    assert {k for k in a if a[k] != b[k]} == {"steps", "scheduler"}


def test_every_prompt_starts_from_the_same_seed():
    torch = pytest.importorskip("torch")
    seen = []

    def pipe(prompt, generator, **_):
        seen.extend(zip(prompt, [torch.randn(3, generator=g).tolist() for g in generator]))
        return SimpleNamespace(images=list(prompt))
    gen = SimpleNamespace(spec={"steps": 1, "guidance": 7.0, "width": 64, "height": 64}, torch=torch, device="cpu", pipe=pipe)
    assert seed_test.render_prompts(gen, list("abcde"), 5, 2) == list("abcde")
    assert [p for p, _ in seen] == list("abcde") and len({json.dumps(z) for _, z in seen}) == 1


def test_inputs_are_checked_before_any_model_is_loaded(tmp_path):
    for d in ("captions", "images"):
        (tmp_path / d).mkdir()
    (tmp_path / "images.json").write_text(json.dumps([{"image_id": "a", "seed": 1}]))
    picture(0).save(tmp_path / "images" / "a.png")
    c = tmp_path / "captions" / "a.json"
    c.write_text(json.dumps({"candidates": [{"prompt": "a cat"}]}))
    with pytest.raises(ValueError):
        seed_test.load_inputs(tmp_path)
    c.write_text(json.dumps({"candidates": ["a cat"]}))
    assert seed_test.load_inputs(tmp_path)[1] == {"a": ["a cat"]}


def test_refining_keeps_the_best_prompt_and_shows_its_picture():
    value, seen = {"start": 1.0, "a": 0.5, "b": 1.4, "c": 1.2, "d": 1.3}, []

    def propose(k, prompt, picture):
        seen.append((prompt, picture))
        return [["a", "b"], ["c", "d"], []][k]
    r = seed_test.refine_one("start", 1.0, propose, lambda ts: ([value[t] for t in ts], [f"<{t}>" for t in ts]), 3)
    assert seen == [("start", "<start>"), ("b", "<b>"), ("b", "<b>")]
    assert (r["best"], r["best_score"], len(r["records"])) == ("b", 1.4, 4)


def test_refine_config_is_consistent():
    rc = yaml.safe_load(open(seed_test.CONFIG))["refine"]
    assert rc["vlm"]["n_candidates"] == rc["per_round"] <= rc["vlm"]["n_sample"]
    arms = {k: seed_test.arm_settings(rc["arms"], k) for k in rc["arms"]}
    assert all("{prompt}" in a["instruction"] and a["instruction"].format(prompt="x") for a in arms.values() if not a.get("extra"))
    assert arms["critic_trained"] == {**arms["critic"], "adapter": "adapters/critic"} and not arms["blind_trained"]["see_render"]


class Embeds:
    """Scores a picture by its mean colour: the closer to the original's, the higher the similarity."""

    def __init__(self, *_, **__):
        pass

    def embed(self, pictures):
        a = np.array([np.asarray(p, dtype=float).mean() for p in pictures]) / 255 * np.pi / 2
        return np.stack([np.cos(a), np.sin(a)], axis=1)

    def distance(self, a, b):
        return [abs(np.asarray(x, dtype=float).mean() - np.asarray(y, dtype=float).mean()) for x, y in zip(a, b)]


def flat(v: int) -> Image.Image:
    return Image.new("RGB", (64, 64), (v, v, v))


@pytest.fixture
def stubs(monkeypatch):
    """Generator, scorers and vision-language model without weights: the prompt "<n> ..." renders as brightness n."""
    from promptrec.eval import metrics
    from promptrec.gen import pipelines
    from promptrec.vlm import propose
    seen = SimpleNamespace(vlm=[], rendered=[])
    for name in ("ClipImageScorer", "DinoImageScorer", "DreamSimScorer", "LpipsScorer"):
        monkeypatch.setattr(metrics, name, Embeds)

    class Gen:
        def __init__(self, name, spec, device=None, share=None):
            self.name = name

    class Vlm:
        def __init__(self, cfg, device=None):
            pass

        def sample(self, image, seed, instruction):
            seen.vlm.append((image, instruction))
            return ["90 better", "250 worse"], {}

    def render(gen, prompts, seed, batch):
        seen.rendered += [(gen.name, p, seed) for p in prompts]
        return [flat(int(p.split()[0])) for p in prompts]
    monkeypatch.setattr(pipelines, "Generator", Gen)
    monkeypatch.setattr(propose, "Proposer", Vlm)
    monkeypatch.setattr(seed_test, "render_prompts", render)
    return seen


def test_scores_point_the_right_way(stubs):
    s = seed_test.Closeness(yaml.safe_load(open(seed_test.CONFIG)), "cpu")(flat(100), [flat(110), flat(240)])
    assert all(s[m][0] > s[m][1] for m in ("clip", "dino", "psnr")) and all(s[m][0] < s[m][1] for m in ("dreamsim", "lpips"))
    assert seed_test.total({"a": [1, 5], "b": [1, 2], "c": [99, 0]}, ["a", "b"]).tolist() == [2, 7]


def test_the_three_commands_on_one_picture(stubs, tmp_path):
    data, out = tmp_path / "in", tmp_path / "out"
    for d in ("captions", "images"):
        (data / d).mkdir(parents=True)
    (data / "images.json").write_text(json.dumps([{"image_id": "a", "seed": 7}]))
    (data / "captions" / "a.json").write_text(json.dumps({"candidates": ["20 far", "60 near", "255 farthest"]}))
    flat(100).save(data / "images" / "a.png")
    cfg = {**yaml.safe_load(open(seed_test.CONFIG)), "choose": ["dino"]}
    seed_test.cmd_captions(cfg, data, out, "cpu")
    for arm in ("critic", "blind"):
        stubs.vlm.clear()
        seed_test.cmd_refine(cfg, data, out, "cpu", arm)
        shown, text = stubs.vlm[0]
        assert "60 near" in text and text.count("{") == 0
        if arm == "critic":                                          # the original first, then our picture
            assert [int(np.asarray(im).mean()) for im in shown] == [100, 60]
        else:
            assert int(np.asarray(shown).mean()) == 100
        r = json.loads((out / "refine" / arm / "a.json").read_text())
        assert (r["start"], r["best"]) == ("60 near", "90 better")
    c = data / "captions" / "a.json"
    with pytest.raises(KeyError):
        seed_test.cmd_refine(cfg, data, out, "cpu", "more")
    c.write_text(json.dumps({**json.loads(c.read_text()), "extra": [f"{v} e" for v in (10, 20, 30, 40, 98, 50, 60, 70, *range(200, 208))]}))
    stubs.vlm.clear()
    seed_test.cmd_refine(cfg, data, out, "cpu", "more")
    r = json.loads((out / "refine" / "more" / "a.json").read_text())
    assert (r["best"], len(r["records"]), stubs.vlm) == ("98 e", 16, [])
    seed_test.cmd_judge(cfg, data, out, "cpu")
    j = json.loads((out / "judge" / "critic" / "a.json").read_text())
    assert j["prompts"] == ["60 near", "90 better"] and j["scores"]["dreamsim"][0] > j["scores"]["dreamsim"][1]
    assert {(g, s) for g, _, s in stubs.rendered} == {("sd14", 7), ("sd14_original", 7)}
    # a rerun does nothing; other captions are not mixed with the stored results
    n = len(stubs.rendered)
    for again in (lambda: seed_test.cmd_captions(cfg, data, out, "cpu"), lambda: seed_test.cmd_refine(cfg, data, out, "cpu", "blind"),
                  lambda: seed_test.cmd_judge(cfg, data, out, "cpu")):
        again()
    assert len(stubs.rendered) == n
    (data / "captions" / "a.json").write_text(json.dumps({"candidates": ["30 new"]}))
    with pytest.raises(SystemExit):
        seed_test.cmd_captions(cfg, data, out, "cpu")


def test_several_pictures_reach_the_model_in_order():
    from promptrec.vlm.propose import Proposer
    p = Proposer.__new__(Proposer)
    p.cfg, p.processor = {"instruction": "x"}, SimpleNamespace(apply_chat_template=lambda m, **_: m[0]["content"])
    c = p._inputs([flat(1), flat(2)], "compare")
    assert [x["type"] for x in c] == ["image", "image", "text"] and [x["image"].getpixel((0, 0))[0] for x in c[:2]] == [1, 2]
    assert [x["type"] for x in p._inputs(flat(3))] == ["image", "text"]


def test_every_way_of_choosing_takes_its_own_scores():
    ours = {"joined": {"clip": [1, 3, 2], "dino": [0, 0, 1], "layout": [0, 0, 1]}}
    pm = {"clip": [9, 9, 9, 9], "dino": [0, 5, 0, 6], "layout": [0, 0, 0, 0]}
    assert seed_test.picks(ours, pm, [1, 2, 4, 3], ["dino", "layout"], 2) == {
        "joined": ("joined", 2), "joined_clip": ("joined", 1), "joined_first": ("joined", 0),
        "pm": ("pm", 2), "pm_our_choice": ("pm", 3), "pm_short": ("pm", 1), "pm_short_our_choice": ("pm", 1)}


def test_compare_on_one_picture(stubs, tmp_path, monkeypatch):
    from promptrec.experiments import pm_test
    monkeypatch.setattr(pm_test, "Qwen2VLMutator", lambda cfg, device: None)
    asked = []

    def search(image, base, key, seed, cfg, seed_cfg, gen, clip, vlm):
        asked.append((base, key, seed))
        texts = [base, "80 a", "130 b"]
        for x in texts:
            gen.render(x, seed)
        return {"records": [{"prompt": x, "score": s} for x, s in zip(texts, (0.1, 0.2, 0.3))], "seconds": 1.0}
    monkeypatch.setattr(pm_test, "phase2_search", search)
    data, out = tmp_path / "in", tmp_path / "out"
    for d in ("captions", "images", "pm_base"):
        (data / d).mkdir(parents=True)
    (data / "images.json").write_text(json.dumps([{"image_id": "a", "seed": 7}]))
    sets = {"joined": ["60 x", "95 y"], "captions": ["70 z", "20 w"]}
    (data / "captions" / "a.json").write_text(json.dumps({"candidates": sets["joined"], "sets": sets}))
    (data / "pm_base" / "a.json").write_text(json.dumps({"base_prompt": "10 start"}))
    flat(100).save(data / "images" / "a.png")
    cfg = {**yaml.safe_load(open(seed_test.CONFIG)), "choose": ["dino"]}
    seed_test.cmd_compare(cfg, data, out, "cpu")
    r = json.loads((out / "compare" / "a.json").read_text())
    text = {k: r["prompts"][s][i] for k, (s, i) in r["picks"].items()}
    assert asked == [("10 start", "a", 7)]
    assert (text["joined"], text["captions"], text["pm"], text["pm_our_choice"]) == ("95 y", "70 z", "130 b", "80 a")
    assert r["final"]["joined"]["dreamsim"] < r["final"]["pm_our_choice"]["dreamsim"] < r["final"]["pm"]["dreamsim"]
    assert {(g, s) for g, _, s in stubs.rendered} == {("sd14", 7), ("sd14_original", 7)}
    n = len(stubs.rendered)
    seed_test.cmd_compare(cfg, data, out, "cpu")
    assert len(stubs.rendered) == n


def test_only_generators_with_the_same_weights_share_them():
    from promptrec.gen.pipelines import Generator
    specs = load_generator_config()
    pytest.importorskip("diffusers")
    with pytest.raises(ValueError):
        Generator("sd15", specs["sd15"], share=SimpleNamespace(name="sd14", spec=specs["sd14"]))


def _report_cfg():
    cfg = yaml.safe_load(open(seed_test.CONFIG))
    cfg["report"] |= {"metrics": ["dreamsim", "lpips"], "pairs": [[["found", "joined"], ["found", "pm"]], [["found", "pm"], ["other", "pm"]], [["found", "joined all"], ["found", "pm all"]]]}
    return cfg


def test_report_uses_every_image_a_pair_has(tmp_path):
    cfg = _report_cfg()
    (tmp_path / "images.json").write_text(json.dumps([{"image_id": i} for i in "abcd"]))
    for run, shift, have in (("found", 0.0, "abcd"), ("other", 0.5, "dba")):         # c is missing in one run
        for i in have:
            f = {w: {"dreamsim": ord(i) / 100 + s + shift, "lpips": 0.1} for w, s in (("joined", 0.0), ("pm", 0.2))}
            quick = {"joined": {"dreamsim": [0.1, 0.3], "lpips": [0.2, 0.2]}, "pm": {"dreamsim": [0.5, 0.7], "lpips": [0.3, 0.3]}}
            seed_test.write_json(tmp_path / f"out_{run}" / "compare" / f"{i}.json", {"final": f, "blank": {"x": False}, "seconds": {"pm": 2.0}, "search_scores": quick})
    with pytest.raises(SystemExit):         # the promised splits may not be dropped silently
        seed_test.cmd_report(cfg, tmp_path, tmp_path, "cpu")
    (tmp_path / "groups.json").write_text(json.dumps({"usual": ["a", "b"], "rest": ["c"]}))
    with pytest.raises(SystemExit):         # d is in no group
        seed_test.cmd_report(cfg, tmp_path, tmp_path, "cpu")
    (tmp_path / "groups.json").write_text(json.dumps({"usual": ["a", "b"], "rest": ["c", "d"]}))
    seed_test.cmd_report(cfg, tmp_path, tmp_path, "cpu")
    p = json.loads((tmp_path / "report.json").read_text())["pairs"]
    d = p["all"]["found joined - found pm"]["dreamsim"]
    assert d["mean"] == pytest.approx(-0.2) and d["a_lower"] == d["n"] == 4      # not cut to the images of the other run
    assert p["all"]["found joined all - found pm all"]["dreamsim"]["mean"] == pytest.approx(-0.4)
    e = p["all"]["found pm - other pm"]["dreamsim"]
    assert e["mean"] == pytest.approx(-0.5) and e["n"] == 3
    assert p["rest"]["found joined - found pm"]["dreamsim"]["n"] == 2 and "found pm - other pm" not in p["rest"]


def test_report_of_the_arms_follows_the_rule(tmp_path):
    cfg = _report_cfg()
    (tmp_path / "images.json").write_text(json.dumps([{"image_id": i} for i in "ab"]))
    (tmp_path / "groups.json").write_text(json.dumps({"x": ["a", "b"]}))
    end = {"critic_trained": 0.2, "blind_trained": 0.3, "more": 0.5}
    for arm, v in end.items():
        for i in "ab":
            seed_test.write_json(tmp_path / "judge" / arm / f"{i}.json", {"prompts": ["s", arm], "scores": {"dreamsim": [0.6, v], "lpips": [0.6, v]}})
    seed_test.cmd_report_arms(cfg, tmp_path, tmp_path, "cpu")
    p = json.loads((tmp_path / "report_arms.json").read_text())["pairs"]["all"]
    assert p["critic_trained - more"]["dreamsim"]["mean"] == pytest.approx(-0.3)
    assert p["critic_trained - start"]["lpips"]["mean"] == pytest.approx(-0.4)
    (tmp_path / "judge" / "more" / "b.json").unlink()
    with pytest.raises(SystemExit):
        seed_test.cmd_report_arms(cfg, tmp_path, tmp_path, "cpu")


def test_only_prompts_that_are_read_to_the_end_are_kept():
    tok = lambda text, truncation: SimpleNamespace(input_ids=[0, *text.split(), 1])         # noqa: E731
    assert seed_test.fitting(["a b", "a b c", "a"], tok, 4) == ["a b", "a"]


def _words_inputs(tmp_path, sets, again):
    data, out = tmp_path / "in", tmp_path / "out_words"
    for d in ("captions", "images"):
        (data / d).mkdir(parents=True)
    (data / "images.json").write_text(json.dumps([{"image_id": "a", "seed": 7}]))
    (data / "captions" / "a.json").write_text(json.dumps({"candidates": ["1 x"], "sets": sets, "again": again}))
    flat(100).save(data / "images" / "a.png")
    return data, out


def test_written_prompts_are_drawn_and_chosen_as_in_compare(stubs, tmp_path, monkeypatch):
    import transformers
    from promptrec.vlm import propose
    rounds, seeds = [["90 a", "90  A", "20 much too long to be read"], ["97 b", "30 c", "99 d"]], []

    class Writer:
        def __init__(self, cfg, device):
            assert cfg["instruction"] and cfg["n_sample"] == 16 and cfg["temperature"] == 1.0

        def sample(self, image, seed, instruction):
            seeds.append(seed)
            return rounds[len(seeds) - 1], {"n_sampled": 16}
    monkeypatch.setattr(propose, "Proposer", Writer)
    monkeypatch.setattr(transformers.CLIPTokenizer, "from_pretrained", lambda *a, **k: lambda t, truncation: SimpleNamespace(input_ids=[0, *t.split(), 1]))
    cfg = {**yaml.safe_load(open(seed_test.CONFIG)), "choose": ["dino"]}
    cfg["words"] = {**cfg["words"], "again": ["captions", "joined"], "write": {**cfg["words"]["write"], "n": 3, "longest": 5}}
    data, out = _words_inputs(tmp_path, {"trained": ["60 t", "85 t"], "unused": ["1 u"]}, {"captions": "70 c", "joined": "80 j"})
    with pytest.raises(FileNotFoundError):                             # the written set must be there first
        seed_test.cmd_words(cfg, data, out, "cpu")
    seed_test.cmd_write(cfg, data, out, "cpu")
    w = json.loads((out / "written" / "detailed" / "a.json").read_text())
    assert w["prompts"] == ["90 a", "97 b", "30 c"] and w["n_sampled"] == 32 and len(set(seeds)) == 2
    seed_test.cmd_words(cfg, data, out, "cpu")
    r = json.loads((out / "compare" / "a.json").read_text())
    text = {k: r["prompts"][s][i] for k, (s, i) in r["picks"].items()}
    assert (text["trained"], text["detailed"], text["captions_again"], text["joined_again"]) == ("85 t", "97 b", "70 c", "80 j")
    assert r["final"]["detailed"]["dreamsim"] < r["final"]["trained"]["dreamsim"] < r["final"]["joined_again"]["dreamsim"]
    quick = [p for g, p, s in stubs.rendered if g == "sd14"]
    assert quick == ["60 t", "85 t", "90 a", "97 b", "30 c"]           # the old choices are drawn with the final settings only
    assert {s for _, _, s in stubs.rendered} == {7} and sum(g == "sd14_original" for g, _, _ in stubs.rendered) == 4
    n = len(stubs.rendered)
    seed_test.cmd_write(cfg, data, out, "cpu")
    seed_test.cmd_words(cfg, data, out, "cpu")
    assert len(stubs.rendered) == n and len(seeds) == 2


def test_blind_sheets_show_what_the_key_says(tmp_path):
    cfg = yaml.safe_load(open(seed_test.CONFIG))
    s = cfg["sheets"] = {**cfg["sheets"], "side": 40, "gap": 4, "rows": 2, "quality": 100}
    ids, grey = list("abcde"), {"captions": 30, "joined": 80, "trained": 130, "detailed": 180}
    (tmp_path / "images").mkdir()
    (tmp_path / "images.json").write_text(json.dumps([{"image_id": i} for i in ids]))
    for i in ids:
        flat(230).save(tmp_path / "images" / f"{i}.png")
        for run, names in (("out_found", ("captions", "joined")), ("out_words", ("trained", "detailed"))):
            seed_test.write_json(tmp_path / run / "compare" / f"{i}.json", {"picks": {n: [n, 2] for n in names}})
            for n in names:
                d = tmp_path / run / "pictures" / "final" / i / n
                d.mkdir(parents=True)
                flat(grey[n]).save(d / "002.webp", quality=100)
    seed_test.cmd_sheets(cfg, tmp_path, tmp_path, "cpu")
    with open(tmp_path / "sheets" / "key.csv", newline="") as f:
        key = list(csv.reader(f))[1:]
    assert len(key) == 20 and len({tuple(k[2] for k in key if k[0] == str(n)) for n in range(1, 6)}) > 1       # the order changes from picture to picture
    names = {arm: name for arm, (_, name) in s["arms"].items()}
    for number, letter, arm in key:
        page, y = divmod(int(number) - 1, s["rows"])
        im = Image.open(tmp_path / "sheets" / f"sheet_{page + 1:02d}.jpg")
        at = lambda x: im.getpixel((s["gap"] + (40 + s["gap"]) * x + 20, s["gap"] + (40 + s["label"] + s["gap"]) * y + s["label"] + 20))[0]        # noqa: E731
        assert abs(at(1 + "ABCD".index(letter)) - grey[names[arm]]) <= 3 and abs(at(0) - 230) <= 3
    assert (tmp_path / "sheets" / "sheets.pdf").exists()
