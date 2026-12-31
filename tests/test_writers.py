import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from promptrec.data.diffusiondb import user_bucket
from promptrec.experiments import seed_test, writers


def test_config_changes_nothing_of_the_test_it_repeats():
    c, s = yaml.safe_load(open(writers.CONFIG)), yaml.safe_load(open(seed_test.CONFIG))
    d, control = c["draw"], yaml.safe_load(open("configs/word_match.yaml"))["controls"]["second_caption"]
    assert d["generator"] == s["words"]["generator"] and d["final"] == s["words"]["final"] and d["score_config"] == seed_test.CONFIG and c["choose"] == s["choose"]
    assert c["arms"]["second_caption"]["control"] == control
    fourth = ["whole"] * ("whole" in c["arms"])                                                    # the writer of whole prompts comes in only if its pilot passes
    assert [d["arm"] for d in c["report"]["decide"]] == ["joined", ["captions", "joined"], *fourth]
    assert [d["against"] for d in c["report"]["decide"]] == ["captions", ["captions", "second_caption"], *["captions" for _ in fourth]]
    assert c["report"]["pairs"][0] == ["joined", "captions"] and c["report"]["of"][0] == c["n"] == 16
    assert c["report"]["grade"][0] == "dreamsim" and not set(c["report"]["grade"][:3]) & set(c["choose"])
    drawn = {k for k, a in c["arms"].items() if a.get("draw", True)}
    assert drawn == {x for p in c["report"]["pairs"] for x in p} and "trained" not in drawn
    assert len({a["seed_index"] for a in c["arms"].values() if "seed_index" in a}) == 2 + len(fourth)


def test_one_picture_each_of_new_people_from_the_groups_set_aside():
    data = yaml.safe_load(open("configs/data.yaml"))
    n = data["split"]["n_user_buckets"]
    people = {"aside": [u for u in map(str, range(400)) if user_bucket(u, n) in (0, 1, 2)], "train": [u for u in map(str, range(400)) if user_bucket(u, n) > 2][:9]}
    busy = people["aside"][:15]                                                                   # as many pictures as the others together
    ok = {"part_id": 1, "seed": 5, "step": 50, "cfg": 7.0, "sampler": 8, "width": 512, "height": 512, "image_nsfw": 0.0, "prompt_nsfw": 0.0, "prompt": "a cat"}
    rows = [{**ok, "image_name": f"{g}{u}_{k}.png", "user_name": u} for g, us in people.items() for u in us for k in range(40 if u in busy else 2)]
    rows += [{**ok, "image_name": f"steps{u}.png", "user_name": u, "step": 20} for u in people["aside"]]
    everybody = len(people["aside"]) - 1
    c = {**yaml.safe_load(open(writers.CONFIG))["pictures"], "n": everybody}
    used = {f"aside{people['aside'][0]}_2"}
    got = writers.choose_pictures(pd.DataFrame(rows), c, data, used)
    who = [r["image_id"].split("_")[0].removeprefix("aside") for r in got]
    assert sorted(who) == sorted(people["aside"][1:]) and who != sorted(who)
    assert got == writers.choose_pictures(pd.DataFrame(rows[::-1]), c, data, used)                # the order of the table does not matter
    assert len({r["image_id"].split("_")[1] for r in got if r["image_id"].split("_")[0].removeprefix("aside") in busy}) > 5      # a random picture, not always the first
    assert sum(u in busy for u in who[:everybody // 2]) < 14                                      # people with many pictures do not come first
    with pytest.raises(SystemExit):
        writers.choose_pictures(pd.DataFrame(rows), {**c, "n": everybody + 1}, data, used)


def _scores(grey):
    d = [abs(g - 100) / 100 for g in grey]
    return {"dreamsim": d, "clip": [1 - x for x in d], "dino": [0.0] * len(d), "layout": [1 - x for x in d], "lpips": d}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Four pictures of brightness 100; the prompt "<n> ..." is drawn as brightness n, in full quality one step darker."""
    from promptrec.gen import pipelines
    from promptrec.vlm import propose
    cfg, ids, w = yaml.safe_load(open(writers.CONFIG)), list("dbca"), SimpleNamespace(made=[], drawn=[], full=[])
    cfg["n"], cfg["choose"], w.cfg = 4, ["layout"], cfg
    cfg["report"] |= {"grade": ["dreamsim", "clip"], "of": [4, 1], "decide": cfg["report"]["decide"][:2], "pairs": [p for p in cfg["report"]["pairs"] if "whole" not in p]}
    cfg["arms"].pop("whole", None)                                                               # the program is tested with the three arms it was written for
    (tmp_path / "writers" / "original").mkdir(parents=True)
    seed_test.write_json(tmp_path / "writers" / "rows.json", [{"image_id": i, "seed": k} for k, i in enumerate(ids)])
    for i in ids:
        Image.new("RGB", (8, 8), (100,) * 3).save(tmp_path / "writers" / "original" / f"{i}.png")

    class Writer:
        def __init__(self, vlm, device):
            self.kind = "trained" if "adapter" in vlm else "captions"
            w.made.append((self.kind, vlm["temperature"]))

        def sample(self, image, seed, instruction):
            assert np.asarray(image).mean() == 100
            return {"trained": ["90 t, 90 t, 90 t", "95 t"], "captions": ["60 c", "70 c", "20 c", "30 c"]}[self.kind], {}

    def render(gen, prompts, seed, batch):
        (w.full if gen == "sd14_original" else w.drawn).extend((seed, p) for p in prompts)
        return [Image.new("RGB", (8, 8), (int(p.split()[0]) - (gen == "sd14_original"),) * 3) for p in prompts]
    monkeypatch.setattr(propose, "Proposer", Writer)
    monkeypatch.setattr(pipelines, "Generator", lambda name, spec, device, share=None: name)
    monkeypatch.setattr(seed_test, "Closeness", lambda *a: lambda original, pictures: _scores([np.asarray(p).mean() for p in pictures]))
    monkeypatch.setattr(seed_test, "render_prompts", render)
    w.args, w.arms = SimpleNamespace(shard="1/2", device="cpu", message="x", stop_at=None), writers.Arms(cfg, tmp_path)
    return w


def test_writes_draws_and_reports_every_arm(world, tmp_path, capsys):
    t, a, w = world.arms, world.args, world
    assert [r["image_id"] for r in t.shard("1/2") + t.shard("2/2")] == ["d", "c", "b", "a"] and len(writers.Arms(w.cfg, tmp_path, 3).rows) == 3
    for a.shard in ("1/2", "2/2"):
        writers.cmd_write(t, a)
    assert w.made == [("captions", 1.0), ("trained", 0.5)] * 2
    assert t.prompts("trained", "a") == ["90 t", "95 t", "90 t", "95 t"]                         # repeated items removed, used again in order
    assert t.prompts("joined", "a") == ["90 t, 60 c", "95 t, 70 c", "90 t, 20 c", "95 t, 30 c"]
    assert t.prompts("second_caption", "a") == ["70 c, 60 c", "20 c, 70 c", "30 c, 20 c", "60 c, 30 c"]
    a.shard = "1/2"
    writers.cmd_draw(t, a)
    capsys.readouterr()
    writers.cmd_report(t, a)
    assert "2 of 4 pictures are finished" in capsys.readouterr().out and not (tmp_path / "writers" / "report.json").exists()      # no look at a part
    a.shard = "2/2"
    writers.cmd_draw(t, a)
    assert len(w.drawn) == 4 * 3 * 4 and {s for s, _ in w.drawn} == {0, 1, 2, 3} and not t.file("scores", "trained", "a").exists()
    assert sorted(set(w.full)) == sorted((s, p) for s in range(4) for p in ("70 c", "95 t, 70 c", "70 c, 60 c"))      # the closest of each arm once more
    x = json.loads(t.file("scores", "joined", "a").read_text())
    assert x["picked"] == 1 and x["scores"]["dreamsim"] == pytest.approx([.1, .05, .1, .05]) and x["final"]["dreamsim"] == pytest.approx(.06)
    assert {f.name for f in (tmp_path / "writers" / "pictures" / "joined").iterdir()} >= {"a_quick.webp", "a_final.webp"}
    n = len(w.drawn)
    writers.cmd_write(t, a), writers.cmd_draw(t, a)
    assert len(w.drawn) == n and len(w.made) == 4
    writers.cmd_report(t, a)
    r = json.loads((tmp_path / "writers" / "report.json").read_text())
    d = r["joined - captions"]["closest of 4, dreamsim"]
    assert d["mean"] == pytest.approx(0.05 - 0.30) and d["lower_on"] == d["n"] == 4
    assert r["joined - second_caption"]["final, dreamsim"]["mean"] == pytest.approx(0.06 - 0.31)
    assert r["joined - captions"]["returned, dreamsim"]["arm"] == pytest.approx(0.05)             # here the quick drawing is the closer one
    assert r["second_caption - captions"]["closest of 1, clip"]["mean"] == pytest.approx(0.45 - 0.45)
    first, second = r["decide"].values()
    assert first["mean"] == r["joined - captions"]["returned, dreamsim"]["mean"] and first["confidence"] == pytest.approx(0.975) and first["closer"]
    assert second["arm"] == pytest.approx(0.05) and second["against"] == pytest.approx(0.30)     # the best of 4 + 4 drawings: ours is 95, the captions' 70
    w.cfg["arms"]["trained"]["seed_index"] += 1                                                  # other settings are not mixed with finished work
    with pytest.raises(SystemExit):
        writers.cmd_write(writers.Arms(w.cfg, tmp_path), a)


def test_the_method_returns_the_closer_of_the_quick_and_the_final_drawing():
    q = {"picked": 1, "scores": {"dino": [.1, .6], "layout": [.2, .5], "dreamsim": [.9, .3]}, "final": {"dino": .7, "layout": .5, "dreamsim": .2}}
    assert writers.returned(q, ["dino", "layout"], "dreamsim") == .2
    q["final"]["dino"] = .5
    assert writers.returned(q, ["dino", "layout"], "dreamsim") == .3


def test_draw_stops_before_the_session_ends_and_goes_on_later(world, capsys):
    t, a, w = world.arms, world.args, world
    a.shard, a.stop_at = "1/1", 1.0                                                              # long over
    writers.cmd_write(t, a), writers.cmd_draw(t, a)
    assert not w.drawn and "stopped at 0/12" in capsys.readouterr().out
    a.stop_at = None
    writers.cmd_draw(t, a)
    assert len(w.drawn) == 4 * 3 * 4


def test_pull_does_not_go_on_when_the_hub_fails(monkeypatch, tmp_path):
    """Without a listing the Hub client returns the local folder without a word; the missing inputs must stop the run."""
    import huggingface_hub
    asked = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: asked.append(k["allow_patterns"]))
    with pytest.raises(FileNotFoundError):
        writers.cmd_pull(yaml.safe_load(open(writers.CONFIG)), tmp_path)
    assert asked == [["writers/in.tgz", "writers/prompts/*", "writers/scores/*"]]


def test_a_local_adapter_is_told_by_its_weights(tmp_path):
    from promptrec.experiments.writers import _weights
    f = tmp_path / "adapter_model.safetensors"
    f.write_bytes(b"first training")
    first = _weights({"dir": str(tmp_path)})
    f.write_bytes(b"second training")
    assert first != _weights({"dir": str(tmp_path)})
    assert _weights({}) == _weights({"repo": "checkpoints", "path": "p", "revision": "r"}) == []       # nothing changes for the running test's files
