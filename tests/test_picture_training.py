"""Training of picture tokens (promptrec.train.picture_tokens) on tiny random networks and pictures made by hand."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from diffusers import DPMSolverMultistepScheduler
from PIL import Image
from transformers import CLIPTextConfig, CLIPTextModel

from promptrec.data.diffusiondb import user_bucket
from promptrec.train import picture_tokens as T
from test_picture_tokens import tiny_unet, weights

SPLIT = {"n_user_buckets": 20, "val_buckets": [0], "test_buckets": [1], "own_test_buckets": [2]}


class Words:
    model_max_length = 12

    def __call__(self, texts, padding=None, max_length=12, truncation=True, return_tensors="pt"):
        ids = [[0] + [2 + sum(map(ord, w)) % 40 for w in t.split()][:max_length - 2] + [1] for t in texts]
        return SimpleNamespace(input_ids=torch.tensor([i + [1] * (max_length - len(i)) for i in ids]))


class TinyEye:
    def pixels(self, images):
        from transformers import CLIPImageProcessor
        return CLIPImageProcessor()(images=images, return_tensors="pt").pixel_values

    def features(self, pixels):                       # (n, 3, 224, 224) -> 27 "patches" of width 24
        return torch.nn.functional.adaptive_avg_pool2d(pixels.float(), (27, 8)).permute(0, 2, 1, 3).reshape(len(pixels), 27, 24)


def models():
    torch.manual_seed(0)
    unet = tiny_unet()
    text = CLIPTextModel(CLIPTextConfig(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                                        max_position_embeddings=12, bos_token_id=0, eos_token_id=1, pad_token_id=1))
    schedule = dict(DPMSolverMultistepScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear").config)
    return {"spec": {"guidance": 7.0, "scheduler": {"class": "DPMSolverMultistepScheduler"}}, "schedule": schedule,
            "unet": unet, "text": text, "tokenizer": Words(), "eye": TinyEye(), "weights": weights(unet)}


@pytest.fixture()
def cfg():
    c = yaml.safe_load(open("configs/picture_tokens.yaml"))
    c.update(latent=8, path_config={"power": [[50.0, 20.0, 5.0, 2.0, 1.0]] * 4, "power_scale": 20}, dtype={"cpu": "float32"},
             damage=[[{"blur": [0.5, 2.0]}], [{"jpeg": [20, 80]}]], held_out={"steps": 4, "batch": 2, "judge": False})
    c["replay"] = {"pictures": 5, "steps": 3, "batch": 2, "save_every": 1, "max_wrong": 1e9}
    c["train"].update(size=4, updates=6, warmup=2, damage_share=0.5, lr=1e-3)
    c["machine"] = {"workers": 0, "log_every": 2, "test_every": 2, "sizes": [{"gb": 30, "batch": 4, "checkpointing": False}, {"gb": 0, "batch": 2, "checkpointing": True}]}
    return c


@pytest.fixture()
def work(tmp_path):
    rng = np.random.default_rng(0)
    rows = [{"image_id": f"p{i}", "archive": 1, "seed": i, "prompt": f"a picture number {i}", "part": "held" if i == 5 else "train"} for i in range(6)]
    (tmp_path / "pictures").mkdir()
    for r in rows:
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(tmp_path / "pictures" / f"{r['image_id']}.png")
    (tmp_path / "rows.json").write_text(json.dumps({"made_from": "x", "rows": rows}))
    np.save(tmp_path / "latents.npy", rng.standard_normal((6, 4, 8, 8)).astype(np.float32))
    np.save(tmp_path / "noises.npy", rng.standard_normal((6, 4, 8, 8)).astype(np.float32))
    return tmp_path


@pytest.fixture()
def recorded(cfg, work):
    T.cmd_replay(cfg, work, SimpleNamespace(device="cpu"), models())
    return work


def _train(cfg, work, arm, name=None, seconds=0):
    T.cmd_train(cfg, work, SimpleNamespace(arm=arm, device="cpu", seconds=seconds), models())
    return torch.load(work / "arms" / arm / "state.pt")


def test_pictures_come_from_training_users_only():
    users = [f"user{i}" for i in range(300)]
    table = [{"image_name": f"{u}-{k}.png", "user_name": u, "part_id": k % 7, "seed": k, "prompt": "x", "width": 512, "height": 512, "step": 50 if k else 30,
              "cfg": 7.0, "sampler": 8, "image_nsfw": 0.1, "prompt_nsfw": 0.1} for u in users for k in range(4)]
    c = {"settings": {"width": 512, "height": 512, "step": 50, "cfg": 7.0, "sampler": 8}, "max_nsfw": 0.2, "n_pictures": 600, "n_held": 10, "exclude": {"user9-1"}}
    rows = T.choose_rows(table, c, SPLIT, np.random.default_rng(0))
    who = {r["image_id"]: r["image_id"].split("-")[0] for r in rows}
    assert all(user_bucket(u, 20) > 2 for u in who.values())
    held, train = [{who[r["image_id"]] for r in rows if r["part"] == part} for part in ("held", "train")]
    assert len(held) == 10 == sum(r["part"] == "held" for r in rows) and not held & train and 560 < len(rows) < 600      # one picture each, the others unused
    assert not any(r["image_id"].endswith("-0") or r["image_id"] == "user9-1" for r in rows)      # other settings, excluded
    with pytest.raises(ValueError):
        T.choose_rows(table, {**c, "n_pictures": 5000}, SPLIT, np.random.default_rng(0))


def test_pictures_to_test_on_are_one_each_of_people_never_used():
    users = [f"user{i}" for i in range(300)]
    table = [{"image_name": f"{u}-{k}.png", "user_name": u, "part_id": k % 7, "seed": k, "prompt": "x" if k != 3 else " ", "width": 512, "height": 512, "step": 50 if k else 30,
              "cfg": 7.0, "sampler": 8, "image_nsfw": 0.9 if k == 4 else 0.1, "prompt_nsfw": 0.1} for u in users + [None] for k in range(6)]
    c, t = {"settings": {"width": 512, "height": 512, "step": 50, "cfg": 7.0, "sampler": 8}, "max_nsfw": 0.2}, {"buckets": "own_test_buckets", "n": 8, "seed": 0}
    rows = T.choose_test(table, c, SPLIT, t)
    who = [r["image_id"].split("-")[0] for r in rows]
    assert len(rows) == 8 == len(set(who)) and all(user_bucket(u, 20) == 2 for u in who)
    assert {r["image_id"].split("-")[1] for r in rows} <= {"1", "2", "5"}                        # other settings, no prompt, not fit to be shown
    assert rows == T.choose_test(table[::-1], c, SPLIT, t) and rows != T.choose_test(table, c, SPLIT, {**t, "seed": 1})
    with pytest.raises(ValueError):
        T.choose_test(table, c, SPLIT, {**t, "n": 100})


def test_pictures_made_with_other_settings_and_nobody_twice():
    std = {"width": 512, "height": 512, "step": 50, "cfg": 7.0, "sampler": 8}
    kinds = [{}, {"step": 150}, {"cfg": 12.0}, {"height": 768}, {"height": 768, "cfg": 12.0}, {"sampler": 1}]
    users = [f"user{i}" for i in range(300)]
    table = [{"image_name": f"{u}-{k}.png", "user_name": u, "part_id": 1, "seed": k, "prompt": "x", "image_nsfw": 0.1, "prompt_nsfw": 0.1, **std, **kind}
             for u in users for k, kind in enumerate(kinds)]
    c, t = {"settings": std, "max_nsfw": 0.2}, {"buckets": "own_test_buckets", "n": 5, "seed": 1, "other_settings": True}
    first = T.choose_test(table, c, SPLIT, {"buckets": "own_test_buckets", "n": 5, "seed": 0})
    people = {r["image_id"].split("-")[0] for r in first}
    rows = T.choose_test(table, c, SPLIT, t, people)
    assert {r["image_id"].split("-")[1] for r in first} == {"0"} and all("settings" not in r for r in first)
    assert {r["image_id"].split("-")[1] for r in rows} <= {"1", "2", "5"}                        # as large, something else otherwise
    assert not people & {r["image_id"].split("-")[0] for r in rows} and len(rows) == 5
    assert all(r["settings"] == {**std, **kinds[int(r["image_id"].split("-")[1])]} for r in rows)


def test_every_picture_once_and_the_same_example_after_a_restart():
    e = [T.example(0, k, 10, 3, [150, 1000])[:2] for k in range(30)]
    assert all(sorted(j for j, _ in e[a:a + 10]) == list(range(10)) for a in (0, 10, 20)) and all(150 <= t < 1000 for _, t in e)
    assert [T.example(12, k, 10, 3, [150, 1000])[:2] for k in range(5)] == e[12:17]


def test_encoding(cfg, work, monkeypatch):
    from promptrec.gen import seed_search
    from promptrec.train.noise_reader import noise_of

    class Encoder:
        dtype = torch.float32

        def encode(self, x):
            assert x.min() >= -1 and x.max() <= 1
            return SimpleNamespace(latent_dist=SimpleNamespace(mean=torch.nn.functional.avg_pool2d(torch.cat([x, x[:, :1]], 1), 8)))
    monkeypatch.setattr(seed_search, "load_encoder", lambda c, device: Encoder())
    seeds = yaml.safe_load(open(cfg["seed_config"]))
    seeds["size"] = [64, 64]
    (work / "seeds.yaml").write_text(yaml.safe_dump(seeds))
    T.cmd_encode({**cfg, "seed_config": str(work / "seeds.yaml"), "encode": {"batch": 4, "workers": 0}}, work, SimpleNamespace(device="cpu"))
    z, e = [np.load(work / f"{n}.npy") for n in ("latents", "noises")]
    x = np.asarray(Image.open(work / "pictures" / "p5.png"), np.float32).transpose(2, 0, 1) / 127.5 - 1
    assert np.allclose(z[5, 0], x[0].reshape(8, 8, 8, 8).mean((1, 3)) * cfg["latent_scale"], atol=1e-6) and np.array_equal(e[3], noise_of(3, (4, 8, 8)))
    # other pictures in the same folder: encoded again
    rows = json.loads((work / "rows.json").read_text())
    rows["rows"] = rows["rows"][::-1]
    (work / "rows.json").write_text(json.dumps(rows))
    T.cmd_encode({**cfg, "seed_config": str(work / "seeds.yaml"), "encode": {"batch": 4, "workers": 0}}, work, SimpleNamespace(device="cpu"))
    assert np.array_equal(np.load(work / "latents.npy"), z[::-1])
    with pytest.raises(ValueError):
        T.Pixels([work / "pictures" / "p0.png"], [512, 512])[0]


def test_learning_rate():
    c = {"lr": 1.0, "warmup": 10, "updates": 100, "last_lr": 0.05}
    assert T.lr_at(0, c) == pytest.approx(0.1, abs=0.01) and T.lr_at(10, c) > 0.95 and T.lr_at(100, c) == pytest.approx(0.05)


def test_the_recorded_drawing_is_the_drawing_with_the_true_prompt(cfg, recorded):
    from promptrec.gen.picture_tokens import draw, new_scheduler
    tr, r = T.Trainer(cfg, "cpu", models()), json.loads((recorded / "replay.json").read_text())
    seen, answer, z, e = [np.load(recorded / f"{n}.npy").astype(np.float32) for n in ("replay_seen", "replay_answer", "latents", "noises")]
    assert r["rows"] == [0, 1, 2, 3, 4] and len(r["levels"]) == 3 and np.allclose(seen[:, 0], e[:5], atol=1e-3)
    text = tr.states(["a picture number 4"])
    end = draw(tr.unet, tr.net, new_scheduler(tr.spec, 3, tr.schedule), torch.tensor(e[4:5]), tr.empty, text, None, 1.0, cfg["true_guidance"])
    assert r["wrong"][4] == pytest.approx(float(((end[0].numpy() - z[4]) ** 2).mean() / z[4].var()), rel=1e-3)
    # a network that answers as recorded, without guidance, draws the same picture
    sched, x = new_scheduler(tr.spec, 3, tr.schedule), torch.tensor(e[4:5])
    for k, t in enumerate(sched.timesteps):
        assert torch.allclose(x, torch.tensor(seen[4, k][None]), atol=5e-3 * float(x.abs().max()))
        x = sched.step(torch.tensor(answer[4, k][None]), t, x).prev_sample
    assert torch.allclose(x, end, atol=5e-3 * float(end.abs().max()))


def test_a_recording_that_was_stopped_goes_on(cfg, work, recorded, monkeypatch):
    whole = {n: np.load(work / f"replay_{n}.npy") for n in ("seen", "answer")}
    wrong = json.loads((work / "replay.json").read_text())["wrong"]
    for f in work.glob("replay*"):
        f.unlink()
    real, n = T.write_json, []

    def stop(f, d):
        real(f, d)
        n.append(1)
        if len(n) == 1:
            raise KeyboardInterrupt
    monkeypatch.setattr(T, "write_json", stop)
    with pytest.raises(KeyboardInterrupt):
        T.cmd_replay(cfg, work, SimpleNamespace(device="cpu"), models())
    assert len(json.loads((work / "replay.json").read_text())["wrong"]) == 2
    with pytest.raises(SystemExit):
        T.Examples(cfg, work, cfg["arms"]["ours"], 0, 2)                    # not finished: no training on it
    T.cmd_replay(cfg, work, SimpleNamespace(device="cpu"), models())
    assert np.allclose(json.loads((work / "replay.json").read_text())["wrong"], wrong, rtol=1e-4)
    assert all(np.allclose(np.load(work / f"replay_{k}.npy"), v, atol=2e-3 * np.abs(v).max()) for k, v in whole.items())
    with pytest.raises(SystemExit):
        T.cmd_replay({**cfg, "true_guidance": 3.0}, work, SimpleNamespace(device="cpu"), models())


def test_every_step_of_every_drawing_once(cfg, recorded):
    d = T.Examples(cfg, recorded, cfg["arms"]["ours"], 0, 15)
    seen = np.load(recorded / "replay_seen.npy").astype(np.float32)
    at = [next((i, k) for i in range(5) for k in range(3) if np.array_equal(b["seen"], seen[i, k])) for b in (d[n] for n in range(15))]
    assert len(set(at)) == 15 and all(len({i for i, _ in at[a:a + 5]}) == 5 for a in (0, 5, 10))
    assert all(d[n]["t"] == d.replay["levels"][k] and d[n]["prompt"] == f"a picture number {i}" for n, (i, k) in enumerate(at))
    r = json.loads((recorded / "replay.json").read_text())
    few = T.Examples({**cfg, "replay": {**cfg["replay"], "max_wrong": sorted(r["wrong"])[1]}}, recorded, cfg["arms"]["ours"], 0, 4)
    assert len(few.index) == 2                                             # drawings that end elsewhere are not used


def test_the_goals(cfg, recorded, monkeypatch):
    work, tr = recorded, T.Trainer(cfg, "cpu", models())
    own, batches = {id(p) for p in tr.net.parameters()}, {}
    for name, arm in cfg["arms"].items():
        batch = batches[name] = next(iter(torch.utils.data.DataLoader(T.Examples(cfg, work, arm, 0, 2), batch_size=2)))
        loss = tr.loss(batch, arm)
        assert loss.shape == (2,) and (loss > 0).all()
        loss.mean().backward()
        assert all(p.grad is not None for p in tr.net.parameters())
        assert not any(p.grad is not None for p in (*tr.unet.parameters(), *tr.text.parameters()) if id(p) not in own)
        tr.net.zero_grad()
    batch = batches["guided_1e-4"]
    # a student that is told the true prompt and has its tokens switched off is right already
    x, t = tr.points(batch["z"], batch["e"], batch["t"], "prompt"), [int(v) for v in batch["t"]]
    tr.net.off()
    a = tr.answer(x, t, tr.states(list(batch["prompt"])))
    assert float(tr.error(a - a, t).sum()) == 0
    # one at a time gives the same numbers as together
    one = torch.cat([tr.answer(x[k:k + 1], t[k:k + 1], tr.states([batch["prompt"][k]])) for k in range(2)])
    assert torch.allclose(a, one, atol=1e-5)
    # the right answer costs nothing: the recorded one, or the noise that was put on the picture
    for name, right in (("ours", "answer"), ("other_noise", "e")):
        asked = []
        monkeypatch.setattr(tr, "answer", lambda x, t, states, scaled=False: asked.append((x, scaled)) or batches[name][right].float())
        assert float(tr.loss(batches[name], cfg["arms"][name]).sum()) == 0
        x, scaled = asked[-1]
        if name == "ours":
            assert scaled and torch.equal(x, batches[name]["seen"])
        else:
            s = torch.tensor([tr.path.sigma(int(v)) for v in batches[name]["t"]])[:, None, None, None]
            assert not scaled and torch.allclose(x, batches[name]["z"] + s * batches[name]["e"], atol=1e-4)


def test_the_size_of_the_machine_does_not_change_what_is_learned(cfg, work, recorded):
    a = _train(cfg, work, "ours")
    (work / "arms").rename(work / "arms_small")
    c = copy.deepcopy(cfg)
    c["machine"]["sizes"][0]["gb"] = 0
    assert T.machine(c["machine"], 16)["batch"] == 4 and T.machine(cfg["machine"], 16)["batch"] == 2 and T.machine(cfg["machine"], 40)["batch"] == 4
    b = _train(c, work, "ours")
    assert a["made_from"] == b["made_from"] and all(torch.allclose(p, q, atol=2e-4) for p, q in zip(a["average"], b["average"]))


def test_arms_differ_only_in_what_they_should(cfg, work):
    a, b = [T.Examples(cfg, work, {"noise": n, "goal": "noise"}, 0, 8) for n in ("read", "random")]
    for k in range(8):
        p, q = a[k], b[k]
        assert p["prompt"] == q["prompt"] and p["t"] == q["t"] and np.array_equal(p["pixels"], q["pixels"]) and np.array_equal(p["z"], q["z"])
        assert not np.array_equal(p["e"], q["e"])


def test_stopping_and_resuming_changes_nothing(cfg, work, recorded):
    whole = _train(cfg, work, "ours")
    assert whole["update"] == 6 and [h["update"] for h in whole["history"]] == [0, 2, 4, 6]
    (work / "arms").rename(work / "arms_whole")
    part = copy.deepcopy(cfg)
    T.cmd_train(part, work, SimpleNamespace(arm="ours", device="cpu", seconds=1e-9), models())        # stops after the first update
    first = torch.load(work / "arms" / "ours" / "state.pt")
    assert first["update"] == 1
    again = _train(cfg, work, "ours")
    assert again["update"] == 6
    assert all(torch.allclose(p, q, atol=1e-6) for p, q in zip(whole["average"], again["average"]))
    other = copy.deepcopy(cfg)
    other["train"]["lr"] = 5e-4
    with pytest.raises(SystemExit):
        _train(other, work, "ours")


def test_a_loss_that_is_not_finite_is_left_out(cfg, work, recorded, monkeypatch):
    real, n = T.Trainer.loss, []

    def sometimes(self, batch, arm):
        n.append(1)
        l = real(self, batch, arm)
        return l * float("nan") if len(n) in (2, 5) else l
    monkeypatch.setattr(T.Trainer, "loss", sometimes)
    s = _train(cfg, work, "ours")
    assert s["update"] == 6 and all(torch.isfinite(p).all() for p in s["average"])
    (work / "arms").rename(work / "arms_a")
    n.clear()
    with pytest.raises(SystemExit):
        _train({**cfg, "train": {**cfg["train"], "max_bad": 1}}, work, "ours")


def test_the_drawings_are_judged_against_the_originals(cfg, recorded, monkeypatch):
    from promptrec.eval import metrics
    from promptrec.gen import seed_search
    given = []

    class Dream:
        def __init__(self, device, **kw):
            pass

        def embed(self, pictures):
            given.append(pictures)
            v = np.stack([np.asarray(p, np.float32).mean((0, 1)) for p in pictures])
            return v / np.linalg.norm(v, axis=1, keepdims=True)
    monkeypatch.setattr(metrics, "DreamSimScorer", Dream)
    monkeypatch.setattr(seed_search, "load_encoder", lambda c, device: SimpleNamespace(
        dtype=torch.float32, decode=lambda x: SimpleNamespace(sample=x[:, :3].repeat_interleave(8, 2).repeat_interleave(8, 3))))
    T.cmd_train({**cfg, "held_out": {**cfg["held_out"], "judge": True}}, recorded, SimpleNamespace(arm="ours", device="cpu", seconds=0), models())
    h = json.loads((recorded / "arms" / "ours" / "history.json").read_text())["history"]
    assert len(h) == 4 and all(len(x["far"]) == 1 and 0 <= x["far"][0] <= 1 for x in h)
    assert np.array_equal(np.asarray(given[0][0]), np.asarray(Image.open(recorded / "pictures" / "p5.png"))) and given[0][1].size == (64, 64)


def test_the_right_answer_on_the_straight_way_gives_the_picture(cfg, work, monkeypatch):
    """A generator that gives the training goal at every point redraws the picture exactly, whatever its number of steps."""
    tr = T.Trainer(cfg, "cpu", models())
    z, e = [np.load(work / f"{n}.npy") for n in ("latents", "noises")]
    goal = tr.path.slope(torch.tensor(z[5:6]), torch.tensor(e[5:6]))
    monkeypatch.setattr(tr.unet, "forward", lambda x, t, states: SimpleNamespace(sample=goal))
    for steps in (4, 15):
        r = T.redraw(tr, work, {**cfg, "held_out": {"steps": steps, "batch": 2}}, 1.0)
        assert len(r["wrong"]) == 1 and r["wrong"][0] < 0.01 and r["like"][0] > 0.99
    # and the points of the training lie on that way: the picture and the noise at its two ends
    x = tr.points(torch.tensor(z[:2]), torch.tensor(e[:2]), [999, 0], "picture")
    assert torch.allclose(x[0], torch.tensor(e[0]) * tr.path.sigma(-1), atol=1e-4) and torch.allclose(x[1], torch.tensor(z[1]), atol=0.2)
