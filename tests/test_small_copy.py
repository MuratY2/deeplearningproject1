"""The original back from a small copy (promptrec.train.small_copy) on tiny random networks."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from promptrec.train import small_copy as C
from test_picture_training import cfg as base_fixture  # noqa: F401  (a fixture under another name)
from test_picture_training import models


class TinyVae:
    dtype = torch.float32

    def encode(self, x):
        return SimpleNamespace(latent_dist=SimpleNamespace(mean=torch.nn.functional.avg_pool2d(torch.cat([x, x[:, :1]], 1), 8)))

    def decode(self, z):
        return SimpleNamespace(sample=torch.nn.functional.interpolate(z[:, :3].clamp(-1, 1), scale_factor=8))


@pytest.fixture()
def cfg():
    c = yaml.safe_load(open("configs/small_copy.yaml"))
    c["copy"].update(side=[16, 24])
    c["test_copy"] = {"side": 16, "quality": 75}
    c["record"].update(batch=2, people=5)
    c["follow"].update(batch=2, save_every=1)
    c["network"]["rank"] = 2
    c["train"].update(size=4, micro=2, lr=1e-2, warmup=2, log_every=2, save_every=2, hold=1, hold_every=2)
    c["draw"] = {"batch": 2, "at_once": 3}
    c["words"].update(steps=0, number=2, use=2, batch=2)
    c["forecast"]["copies"] = {"grid": 16, "sides": [8, 16], "quality": [60, 95], "check": [16, 12, 8]}
    c["forecast"].update(held=1, few=5, encode=2, workers=0, log_every=1, width=8, widths=[1, 2], batch=2, warmup=2, check_every=20, lr=3e-3, bands=[0, 2, 6])
    c.update(enlarge="plain", block=2, steps=6)
    return c


@pytest.fixture()
def work(tmp_path):
    rows = [{"image_id": f"p{i}", "archive": 1, "seed": i, "prompt": f"a picture number {i}", "part": "held" if i == 5 else "train", "user": u} for i, u in enumerate([0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8])]
    (tmp_path / "rows.json").write_text(json.dumps({"made_from": "x", "rows": rows}))
    return tmp_path


def _args(**k):
    return SimpleNamespace(**{"device": "cpu", "room": 5, "until": 0, "total": 0, "show": False, "arm": None, "only": None, "noise": "seed", "seeds": None, "other_seed": 77, "weights": None, "start": None, "plain": False, "forecast": None, "recorded": None, "data": None, "adapter": None, **k})


def _sides(work, cfg):
    return C.by_people([r for r in json.loads((work / "rows.json").read_text())["rows"] if r["part"] == "train"], cfg)


def _writer(images, seed):
    return [[f"a picture of brightness {np.asarray(im).mean():.0f}, take {k}, seed {seed % 7}" for k in range(2)] for im in images]


def test_the_originals_steps_are_the_librarys():
    from diffusers import LMSDiscreteScheduler
    sched = LMSDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear")
    sched.set_timesteps(50)
    all_ = LMSDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear").alphas_cumprod
    t, s = C.originals_way(((1 - all_) / all_).sqrt().double(), 50)
    assert np.allclose(t, sched.timesteps.numpy(), atol=1e-3) and s[-1] == 0 and len(s) == 51
    assert np.allclose(s, sched.sigmas.numpy(), rtol=2e-3, atol=1e-6)        # the library interpolates the levels, k-diffusion their logarithms


def test_multistep_weights():
    s = [10.0, 6.0, 3.0, 1.0, 0.0]
    assert C.lms_weights(s, 0, 1) == pytest.approx([-4.0])
    for i, order in ((1, 2), (3, 4)):                     # a polynomial of lower degree than the order is integrated exactly
        for power in range(order):
            got = sum(w * s[i - j] ** power for j, w in enumerate(C.lms_weights(s, i, order)))
            assert got == pytest.approx((s[i + 1] ** (power + 1) - s[i] ** (power + 1)) / (power + 1), rel=1e-3)


def test_the_correction_learns_a_filter(tmp_path):
    g = torch.Generator().manual_seed(0)
    state, guess, copies, noise, before = (torch.randn(40, 4, 8, 8, generator=g) for _ in range(5))
    fix = C.Correction(1e-3, 8, "cpu")
    assert sum(int(m.sum()) for m in fix.rings) == 64 and len(fix.rings) == 5
    blur = lambda x: x + 0.5 * (x.roll(1, 2) + x.roll(-1, 2) + x.roll(1, 3) + x.roll(-1, 3))                       # noqa: E731
    ring = np.minimum(np.round(np.hypot(*np.meshgrid(np.fft.fftfreq(8) * 8, np.fft.fftfreq(8) * 8))), 4)
    even = lambda x: torch.fft.ifft2(torch.fft.fft2(x) * torch.from_numpy(1 / (1 + ring)).float()).real            # noqa: E731
    lack = even(0.3 * copies - 0.2 * noise) + 0.1 * before.flip(1)
    first, second = (C.at_hand([3.0, 2.0, 1.0], k, 0 * state, state, guess, copies, noise, before, None, None) for k in (0, 1))
    assert first.shape[1] == second.shape[1] == 32 and float(first[:, 16:].abs().max()) == 0 == float(second[:, 24:].abs().max())
    fix.fit(first[8:], torch.zeros_like(lack)[8:])
    fix.fit(second[8:], lack[8:])
    assert float(fix(0, first).abs().max()) < 1e-3 and torch.allclose(fix(1, second), lack, atol=2e-2)            # the first eight were not fitted on
    assert not torch.allclose(blur(copies), even(copies), atol=0.1)
    fix.save(tmp_path / "c.npz", {"update": 3})
    again, about = C.Correction.load(tmp_path / "c.npz", 8, "cpu")
    assert about["update"] == 3 and len(again.maps) == 2 and torch.equal(again(1, second), fix(1, second))


def test_every_example_once():
    assert sorted(C.visits(k, 12, 3) for k in range(12)) == list(range(12)) == sorted(C.visits(k, 12, 3) for k in range(12, 24))


def test_the_untrained_network_is_the_published_one_and_the_teacher_never_changes(cfg, base_fixture):
    net = C.Redrawer(cfg, base_fixture, "cpu", models())
    x, t = torch.randn(2, 4, 8, 8), [500, 40]
    im = [Image.fromarray(np.full((64, 64, 3), v, np.uint8)) for v in (30, 200)]
    tokens, copies = net.look(im), torch.randn(2, 4, 8, 8)
    with torch.no_grad():
        a = net.answer(x, t, tokens, copies)
        net.lora(False)
        net.t.net.use(tokens)
        assert torch.allclose(a, net.unet(x, torch.tensor(t), net.t.empty.expand(2, -1, -1)).sample, atol=1e-6)
        words = net.t.states(["a cat", "two dogs"])
        before = net.true_answer(x, 3.0, 700, words)
        for p in net.trained:
            p.add_(0.1 * torch.randn_like(p))
        assert torch.equal(net.true_answer(x, 3.0, 700, words), before)
        assert not torch.allclose(net.answer(x, t, tokens, copies), a, atol=1e-3)
        assert not torch.allclose(net.answer(x, t, tokens, copies), net.answer(x, t, tokens, copies + 1), atol=1e-4)
    n = sum(p.requires_grad for p in net.t.net.parameters())
    assert n == 0 and all(p.requires_grad and p.dtype == torch.float32 for p in net.trained)


def test_record_train_draw(cfg, base_fixture, work, tmp_path):
    C.cmd_record(cfg, base_fixture, work, _args(until=2), models(), TinyVae())
    C.cmd_record(cfg, base_fixture, work, _args(until=5), models(), TinyVae())
    rec, data = C.recorded(work)
    assert rec["done"] == 5 and data["seen"].shape == (5, 6, 4, 8, 8)
    # the states follow from the start noise and the recorded answers
    from promptrec.train.noise_reader import noise_of
    net = C.Redrawer(cfg, base_fixture, "cpu", models())
    s, answers = net.levels, []
    x = torch.from_numpy(noise_of(_sides(work, cfg)["record"][3]["seed"], (4, 8, 8)).astype(np.float32))[None] * s[0]
    for j in range(6):
        y = (x / (1 + s[j] ** 2) ** 0.5)[0].numpy()
        assert np.allclose(y, data["seen"][3, j], atol=5e-3 * np.abs(y).max())
        answers = [torch.from_numpy(data["answer"][3, j].astype(np.float32))[None]] + answers[:3]
        x = C.lms_step(x, answers, s, j)
    assert np.allclose(x[0].numpy(), data["end"][3], atol=5e-3 * float(x.abs().max())) and np.abs(data["copy"][3, 0] - data["copy"][3, 1]).max() > 0
    # training: resumed = in one go; the loss falls; other settings are refused
    for arm in ("known", "usual"):
        C.cmd_train(cfg, base_fixture, work, _args(arm=arm, until=2, total=40), models())
        C.cmd_train(cfg, base_fixture, work, _args(arm=arm, until=40, total=40), models())
        st = torch.load(work / "arms" / arm / "state.pt")
        log = [v for v in st["log"] if v[1] != "held"]
        assert st["update"] == 40 and len(log) == 20
        if arm == "known":
            assert np.mean([v[1] for v in log[-5:]]) < 0.8 * np.mean([v[1] for v in log[:3]]) and sum(v[1] == "held" for v in st["log"]) == 21
    with pytest.raises(SystemExit):
        C.cmd_train(cfg, base_fixture, work, _args(arm="known", until=50, total=50), models())
    # drawing from small copies
    d = tmp_path / "in"
    (d / "images").mkdir(parents=True)
    for i in range(3):
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(d / "images" / f"q{i}.png")
    (d / "seeds.json").write_text(json.dumps({f"q{i}": i for i in range(3)}))
    draw = lambda arm, name, **k: C.cmd_draw(cfg, base_fixture, work, _args(arm=arm, data=d, out=tmp_path / "out", name=name, **k), models(), TinyVae())      # noqa: E731
    draw("known", "known", plain=True)
    draw("known", "other", plain=True, noise="other")
    for arm in ("usual", "known"):                        # no mixing of pictures from other weights, with and without correction, under one name
        with pytest.raises((SystemExit, FileNotFoundError)):
            draw(arm, "known", plain=arm == "usual")
    C.cmd_follow(cfg, base_fixture, work, _args(arm="known", until=5), models())
    C.cmd_follow(cfg, base_fixture, work, _args(arm="untrained", until=5), models())
    draw("known", "corrected")
    draw("untrained", "untrained")
    with pytest.raises(SystemExit):
        draw("known", "known")
    a, b, c, u = [np.asarray(Image.open(tmp_path / "out" / n / "q1.png")) for n in ("known", "other", "corrected", "untrained")]
    assert a.shape == (64, 64, 3) and (a != b).any() and (a != c).any() and (u != c).any()
    with pytest.raises(SystemExit):
        C.cmd_train(cfg, base_fixture, work, _args(arm="untrained", until=1, total=1), models())


def test_copies_enlarged_in_another_way(cfg, base_fixture, work, monkeypatch):
    C.cmd_record(cfg, base_fixture, work, _args(until=4), models(), TinyVae())
    data = C.recorded(work)[1]
    before, seen = np.array(data["copy"]), np.array(data["seen"])
    cfg["enlarge"] = "real_esrgan"
    monkeypatch.setattr(C, "enlarger", lambda cfg, device: lambda im: Image.eval(im.resize((4 * im.width, 4 * im.height)), lambda v: 255 - v))
    for run in (lambda: C.cmd_record(cfg, base_fixture, work, _args(until=5), models(), TinyVae()),
                lambda: C.cmd_train(cfg, base_fixture, work, _args(arm="known", until=2, total=2), models())):
        with pytest.raises(SystemExit):
            run()
    C.cmd_copies(cfg, base_fixture, work, _args(), models(), TinyVae())
    state, data = C.recorded(work)
    assert state["enlarge"] == "real_esrgan" and "copies" not in state and np.array_equal(seen, data["seen"])
    assert np.corrcoef(before[:4, 0].ravel(), data["copy"][:4, 0].ravel())[0, 1] < -0.5          # the test's enlarger turns light into dark
    C.cmd_record(cfg, base_fixture, work, _args(until=5), models(), TinyVae())
    C.cmd_train(cfg, base_fixture, work, _args(arm="known", until=2, total=2), models())
    assert C.recorded(work)[0]["done"] == 5


def test_recordings_shared_for_another_width(cfg, base_fixture, work, tmp_path):
    """The drawings are the same files, the copies are new and as wide as the other settings say, the first folder stays as it was."""
    C.cmd_record(cfg, base_fixture, work, _args(until=4), models(), TinyVae())
    before = {n: np.array(v) for n, v in C.recorded(work)[1].items()}
    other, small = tmp_path / "other", {**cfg, "copy": {**cfg["copy"], "side": [8, 8]}}
    other.mkdir()
    C.cmd_share(small, base_fixture, other, _args(data=work))
    with pytest.raises(SystemExit):
        C.cmd_words(small, base_fixture, other, _args(until=4), _writer, TinyVae())                 # not before the copies are made
    C.cmd_copies(small, base_fixture, other, _args(), models(), TinyVae())
    (state, new), (old, data) = C.recorded(other), C.recorded(work)
    assert state["side"] == [8, 8] and old["side"] == [16, 24] and state["made_from"] != old["made_from"] and "recopied" in state
    assert (other / "record_seen.npy").is_symlink() and not (other / "record_copy.npy").is_symlink()
    assert all(np.array_equal(before[n], data[n]) for n in before) and all(np.array_equal(before[n], new[n]) for n in ("seen", "answer", "end"))
    pics = C.Pictures(base_fixture, "cpu", TinyVae())
    again = C.small_copy(pics.decode(torch.from_numpy(np.asarray(new["end"][3:4], np.float32)))[0], *C.kinds(small, 2, 2, True)[0][1])[1]
    assert np.allclose(pics.encode([again])[0].numpy(), new["copy"][3, 0], atol=2e-3) and not np.allclose(before["copy"][3, 0], new["copy"][3, 0], atol=1e-2)
    with pytest.raises(SystemExit):
        C.cmd_follow(cfg, base_fixture, other, _args(arm="untrained", until=4), models())            # settings of the other width
    C.cmd_follow(small, base_fixture, other, _args(arm="untrained", until=4), models())
    assert (other / "arms/untrained/correction.npz").exists() and not (work / "arms").exists()


def test_a_lost_machine_costs_little(cfg, base_fixture, work, tmp_path):
    """Packed blocks and averaged weights are enough to go on elsewhere."""
    names = lambda: [f.name for f in sorted((tmp_path / "blocks").iterdir())]                 # noqa: E731
    C.cmd_record(cfg, base_fixture, work, _args(until=2), models(), TinyVae())
    C.cmd_pack(cfg, base_fixture, work, _args(out=tmp_path / "blocks"))
    assert names() == ["block_00000.npz"]
    C.cmd_record(cfg, base_fixture, work, _args(until=5), models(), TinyVae())
    C.cmd_pack(cfg, base_fixture, work, _args(out=tmp_path / "blocks"))
    assert names() == ["block_00000.npz", "block_00002.npz"]                                  # five drawings, blocks of two
    C.cmd_train(cfg, base_fixture, work, _args(arm="known", until=2, total=4), models())
    new = tmp_path / "new"
    new.mkdir()
    (new / "rows.json").write_text((work / "rows.json").read_text())
    C.cmd_unpack(cfg, base_fixture, new, _args(data=tmp_path / "blocks"))
    C.cmd_unpack(cfg, base_fixture, new, _args(data=tmp_path / "blocks"))                               # a second time changes nothing
    C.cmd_record(cfg, base_fixture, new, _args(until=5), models(), TinyVae())
    a, b = C.recorded(work), C.recorded(new)
    assert a[0]["done"] == b[0]["done"] == 5 and all(np.array_equal(a[1][n][:4], b[1][n][:4]) for n in C.ARRAYS)
    old = torch.load(work / "arms/known/state.pt")
    torch.save({"average": [p.half() for p in old["average"]], **{k: old[k] for k in ("update", "made_from", "log")}}, tmp_path / "w.pt")
    C.cmd_train(cfg, base_fixture, new, _args(arm="known", until=3, total=4, weights=tmp_path / "w.pt"), models())
    C.cmd_train(cfg, base_fixture, new, _args(arm="known", until=4, total=4, weights=tmp_path / "w.pt"), models())      # now from its own state
    got = torch.load(new / "arms/known/state.pt")
    assert got["update"] == 4 and got["fresh"] == 2 and str(got["log"][:len(old["log"])]) == str(old["log"])         # as text: the tiny settings leave a nan
    far = sum(float((x - y).abs().sum()) for x, y in zip(got["average"], old["average"]))
    assert 0 < far < sum(float(x.abs().sum()) for x in old["average"])
    # weights of a network trained on other drawings: taken over as they are, then trained on here
    C.cmd_train(cfg, base_fixture, new, _args(arm="slow", until=0, total=4, start=tmp_path / "w.pt"), models())
    st = torch.load(new / "arms/slow/state.pt")
    assert st["update"] == 0 and st["begun"] == [old["made_from"], 2] and all(torch.allclose(x, y, atol=1e-3) for x, y in zip(st["average"], old["average"]))
    C.cmd_train(cfg, base_fixture, new, _args(arm="slow", until=2, total=4, start=tmp_path / "w.pt"), models())
    st = torch.load(new / "arms/slow/state.pt")
    assert st["update"] == 2 and st["begun"] == [old["made_from"], 2]
    (tmp_path / "blocks/block_00000.npz").unlink()
    with pytest.raises(SystemExit):
        third = tmp_path / "third"
        third.mkdir()
        C.cmd_unpack(cfg, base_fixture, third, _args(data=tmp_path / "blocks"))


def test_real_esrgan_makes_four_times_as_wide():
    from promptrec.gen.enlarge import RealESRGAN
    out = RealESRGAN(blocks=1).enlarge(Image.new("RGB", (12, 8), (10, 200, 90)))
    assert out.size == (48, 32)


@pytest.mark.parametrize("led, told", [(0, False), (2, False), (6, True)])
def test_follow_leads_back_to_the_recorded_drawings(cfg, base_fixture, work, monkeypatch, led, told):
    cfg["words"].update(steps=led)
    C.cmd_record(cfg, base_fixture, work, _args(until=5), models(), TinyVae())
    C.cmd_words(cfg, base_fixture, work, _args(), _writer, TinyVae())
    learn = lambda until: C.cmd_train({**cfg, "words": {**cfg["words"], "steps": min(led, 2)}}, base_fixture, work, _args(arm="known", until=until, total=8), models())          # noqa: E731
    learn(2)
    forecast = np.random.default_rng(3).normal(size=(5, 4, 8, 8)).astype(np.float32) if told else None
    if told:
        np.savez(work / "forecast_seen.npz", ids=np.array(list("43210")), latents=forecast[::-1], by="network 2", copies=C.copies_of(cfg, False))
    out, args = work / "arms" / "known", _args(arm="known", until=5, forecast="seen" if told else None)
    follow = lambda: C.cmd_follow(cfg, base_fixture, work, args, models())                    # noqa: E731
    real, calls = C.Correction.fit, []

    def broken(self, *a):                                                                      # the machine is lost after two steps
        if len(calls) == 2:
            raise KeyboardInterrupt
        calls.append(1)
        real(self, *a)
    follow()
    whole = {n: np.load(out / f"follow_{n}.npy").copy() for n in ("seen", "answer")}, C.Correction.load(out / "correction.npz", 8, "cpu")[0]
    (out / "follow.json").unlink()
    (out / "correction.npz").unlink()
    monkeypatch.setattr(C.Correction, "fit", broken)
    with pytest.raises(KeyboardInterrupt):
        follow()
    monkeypatch.setattr(C.Correction, "fit", real)
    assert not (out / "follow.json").exists() and (out / "follow_part.pt").exists()
    follow()
    seen, answer = (np.load(out / f"follow_{n}.npy") for n in ("seen", "answer"))
    fix, about = C.Correction.load(out / "correction.npz", 8, "cpu")
    assert np.allclose(seen, whole[0]["seen"], atol=2e-3) and all(torch.allclose(a, b, atol=1e-3) for a, b in zip(fix.maps, whole[1].maps)) and about["update"] == 2
    state = json.loads((out / "follow.json").read_text())
    assert state["n"] == 5 and len(fix.maps) == 6 and not (out / "follow_part.pt").exists()
    # the states written down are those of a drawing with the correction; their answers lead to the recorded guess
    rec, data = C.recorded(work)
    net = C.Redrawer(cfg, base_fixture, "cpu", models())
    C.load_average(net, torch.load(out / "state.pt"))
    on = lambda a: torch.from_numpy(np.asarray(a).astype(np.float32))                          # noqa: E731
    noise, words = on(data["seen"][:5, 0]) * (1 + net.levels[0] ** 2) ** 0.5 / net.levels[0], C.states_of(net, work / "words.json", list("01234")) if led else None
    draw = lambda fix: net.draw(noise, on(data["tokens"][:5, 0]), on(data["copy"][:5, 0]), words, fix, forecast=on(forecast) if told else None)               # noqa: E731
    passed, ask = [], net.lead
    monkeypatch.setattr(net, "lead", lambda x, k, *a: (passed.append((x / (1 + net.levels[k] ** 2) ** 0.5).numpy()), ask(x, k, *a))[1])
    end = draw(fix)
    assert all(m.shape == (5, 4, 32) for m in fix.maps) and about["words"] == [led, 2] and about["forecast"] == ("network 2" if told else None)
    seen_at, ask_fix = [], lambda k, h: (seen_at.append(h), fix(k, h))[1]
    draw(ask_fix)
    assert all(h.shape == (5, 32, 8, 8) and torch.allclose(h[:, 28:], on(forecast) if told else torch.zeros(())) for h in seen_at)
    assert len(passed) == 12 and all(np.allclose(p, seen[:, k], atol=3e-3 * np.abs(p).max()) for k, p in enumerate(passed[:6])) and end.shape == (5, 4, 8, 8)
    for k, s in enumerate(net.levels[:-1]):
        guess = lambda x, d: np.float64(x) * (1 + s ** 2) ** 0.5 - s * np.float64(d)           # noqa: E731
        assert np.allclose(guess(seen[:, k], answer[:, k]), guess(data["seen"][:, k], data["answer"][:, k]), atol=0.02 * (1 + s))
    # the drawings that were fitted on end closer to the recorded ones than without the correction
    fix.maps = [0 * m for m in fix.maps]
    bare = draw(fix)
    assert torch.allclose(bare, draw(None), atol=1e-4)
    far = lambda x: float(((x - on(data["end"][:5]))[1:] ** 2).mean())                         # noqa: E731
    assert far(end) < far(bare)
    # the next updates use both kinds of states, then the correction is out of date
    before = seen.copy()
    learn(8)
    follow()
    assert json.loads((out / "follow.json").read_text())["update"] == 8 and (np.abs(np.load(out / "follow_seen.npy") - before).max() > 0) == (led < 6)      # where words lead every step our network says nothing
    follow()                                                                                   # nothing to do
    with pytest.raises(SystemExit):                                                            # only held-out drawings
        C.cmd_follow(cfg, base_fixture, work, _args(arm="known", until=1), models())


def test_control_from_another_noise(cfg, base_fixture, work, tmp_path):
    """The control has a correction of its own: every drawing starts from another noise and is led to the same end."""
    from promptrec.train.noise_reader import noise_of
    cfg["words"]["steps"] = 6
    C.cmd_record(cfg, base_fixture, work, _args(until=5), models(), TinyVae())
    C.cmd_words(cfg, base_fixture, work, _args(), _writer, TinyVae())
    C.cmd_follow(cfg, base_fixture, work, _args(arm="untrained", until=5), models())
    own, other = work / "arms" / "untrained", work / "arms" / "untrained_other_noise"
    before = (own / "correction.npz").read_bytes()
    assert not other.exists()
    C.cmd_follow(cfg, base_fixture, work, _args(arm="untrained", until=5, noise="other"), models())
    assert (own / "correction.npz").read_bytes() == before and (other / "correction.npz").exists()
    rec, data = C.recorded(work)
    levels, seen, answer = C.Redrawer(cfg, base_fixture, "cpu", models()).levels, np.load(other / "follow_seen.npy"), np.load(other / "follow_answer.npy")
    for k in range(5):                                                                         # noises of five other seeds, none of them the one `draw` uses
        assert np.allclose(np.float64(seen[k, 0]) * (1 + levels[0] ** 2) ** 0.5 / levels[0], noise_of(77 + 1 + k, (4, 8, 8)), atol=5e-3)
    for k, s in enumerate(levels[:-1]):                                                        # the answers still lead to the recorded guess of the finished picture
        guess = lambda x, d: np.float64(x) * (1 + s ** 2) ** 0.5 - s * np.float64(d)           # noqa: E731
        assert np.allclose(guess(seen[:, k], answer[:, k]), guess(data["seen"][:, k], data["answer"][:, k]), atol=0.02 * (1 + s))
    # drawn with it, not with the correction for the right noise; forecasts that saw the right noise are refused
    d = tmp_path / "in"
    (d / "images").mkdir(parents=True)
    Image.fromarray(np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(d / "images" / "q1.png")
    (d / "seeds.json").write_text('{"q1": 5}')
    C.cmd_words(cfg, base_fixture, work, _args(data=d), _writer, TinyVae())
    draw = lambda name, **k: C.cmd_draw(cfg, base_fixture, work, _args(arm="untrained", data=d, out=tmp_path / "out", name=name, **k), models(), TinyVae())      # noqa: E731
    draw("right")
    draw("wrong", noise="other")
    assert not np.array_equal(*[np.asarray(Image.open(tmp_path / "out" / n / "q1.png")) for n in ("right", "wrong")])
    for run in (lambda: draw("leak", noise="other", forecast="seen"), lambda: C.cmd_follow(cfg, base_fixture, work, _args(arm="untrained", until=5, noise="other", forecast="seen"), models())):
        with pytest.raises(SystemExit, match="right noise"):
            run()


def test_nobody_is_on_two_sides(cfg):
    """Recordings, set-aside pictures and pictures to learn from belong to different people; a held-out drawing's owner gives no other."""
    rng = np.random.default_rng(0)
    rows = [{"image_id": f"i{k}", "user": int(u)} for k, u in enumerate(rng.integers(0, 40, 300))]
    cfg["record"]["people"], cfg["forecast"]["held"], cfg["train"]["hold"] = 10, 9, 3
    s = C.by_people(rows, cfg)
    who = {n: {r["user"] for r in v} for n, v in s.items()}
    assert len(who["record"]) == 10 and not who["record"] & who["aside"] and not who["record"] & who["learn"] and not who["aside"] & who["learn"]
    assert len({r["user"] for r in s["record"][:10]}) == 10 and len(s["aside"]) == 9 and len(s["learn"]) > 100
    assert not {r["user"] for r in s["record"][:3]} & {r["user"] for r in s["record"][3:]} and len({r["image_id"] for r in s["record"]}) == len(s["record"]) > 40
    assert C.by_people(rows, cfg) == s and [r["image_id"] for r in s["learn"]] == [r["image_id"] for r in rows if r["user"] in who["learn"]]
    with pytest.raises(SystemExit, match="whose"):
        C.by_people([{"image_id": "x"}], cfg)


def test_words_lead_the_first_steps(cfg, base_fixture, work, tmp_path):
    """Prompts read from the copies lead as the plain generator's guided answers for them, averaged; our network leads the rest."""
    cfg["words"]["steps"] = 2
    C.cmd_record(cfg, base_fixture, work, _args(until=5), models(), TinyVae())
    C.cmd_words(cfg, base_fixture, work, _args(until=3), _writer, TinyVae())
    C.cmd_words(cfg, base_fixture, work, _args(), _writer, TinyVae())
    told = json.loads((work / "words.json").read_text())["prompts"]
    assert sorted(told) == list("01234") and all(len(v) == 2 for v in told.values()) and len({v[0] for v in told.values()}) > 1
    net = C.Redrawer(cfg, base_fixture, "cpu", models())
    words = C.states_of(net, work / "words.json", ["0", "3", "4"])
    x, tokens, copies = torch.randn(3, 4, 8, 8) * 5, torch.from_numpy(np.float32(C.recorded(work)[1]["tokens"][:3, 0])), torch.randn(3, 4, 8, 8)
    with torch.no_grad():
        one = [net.true_answer(x[[i]], net.levels[1], net.steps[1], net.t.states([told[k][j]]))[0] for i, k in enumerate("034") for j in range(2)]
    lead, push = net.lead(x, 1, tokens, copies, words)
    assert torch.allclose(lead, torch.stack(one).unflatten(0, (3, 2)).mean(1), atol=1e-4) and push.shape == lead.shape
    ours, push = net.lead(x, 2, tokens, copies, words)
    assert torch.allclose(ours, net.answer(x / (1 + net.levels[2] ** 2) ** 0.5, net.steps[2], tokens, copies), atol=1e-5) and push is None
    # training leaves the steps to the words that they lead; a drawing needs prompts for its pictures, read from their small copies
    C.cmd_train(cfg, base_fixture, work, _args(arm="known", until=2, total=2), models())
    C.cmd_follow(cfg, base_fixture, work, _args(arm="known", until=5), models())
    d = tmp_path / "in"
    (d / "images").mkdir(parents=True)
    for i in range(4):
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(d / "images" / f"q{i}.png")
    (d / "seeds.json").write_text(json.dumps({f"q{i}": i for i in range(4)}))
    args = _args(arm="known", data=d, out=tmp_path / "out", name="led")
    with pytest.raises(FileNotFoundError):
        C.cmd_draw(cfg, base_fixture, work, args, models(), TinyVae())
    C.cmd_words(cfg, base_fixture, work, _args(data=d), _writer)
    C.cmd_draw(cfg, base_fixture, work, args, models(), TinyVae())
    assert len(list((tmp_path / "out/led").glob("*.png"))) == 4
    cfg["words"]["use"] = 1                                                                    # a correction fitted with two prompts is refused
    with pytest.raises(SystemExit):
        C.cmd_draw(cfg, base_fixture, work, _args(arm="known", data=d, out=tmp_path / "out", name="else"), models(), TinyVae())


def test_with_the_true_answers_the_drawing_is_the_true_drawing(cfg, base_fixture):
    """The sampler of `draw`: led by the true words in all steps it gives k-diffusion's linear multistep drawing."""
    from diffusers import LMSDiscreteScheduler
    net = C.Redrawer({**cfg, "steps": 8, "words": {**cfg["words"], "steps": 8}}, base_fixture, "cpu", models())
    words, e = net.t.states(["a cat"]), torch.randn(1, 4, 8, 8)

    def answer(seen, step):
        with torch.no_grad():
            net.lora(False)
            net.t.net.off()
            u, d = net.unet(torch.cat([seen, seen]), torch.tensor(step), torch.cat([net.t.empty, words])).sample.chunk(2)
        return u + 7 * (d - u)
    z = net.draw(e, None, None, words[None])
    sched = LMSDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear")
    sched.set_timesteps(8)
    x = e * sched.sigmas[0]
    for t in sched.timesteps:
        x = sched.step(answer(sched.scale_model_input(x, t), float(t)), t, x).prev_sample
    assert torch.allclose(x, z, atol=0.05 * float(z.std()))


def test_network_2_forecasts(cfg, base_fixture, work, tmp_path):
    """Data only of people whose prompts are not recorded, copies of the set-aside pictures in fixed sizes, training resumed = in one go, forecasts for recorded drawings from the very copies that were recorded."""
    from promptrec.train import forecast as F
    from promptrec.train.noise_reader import noise_of
    rng = np.random.default_rng(0)
    (work / "pictures").mkdir()
    for i in range(12):
        Image.fromarray(np.kron(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8), np.ones((8, 8, 1), dtype=np.uint8))).save(work / "pictures" / f"p{i}.png")
    cfg["copy"].update(side=[16, 16])
    sides = _sides(work, cfg)
    ids = [r["image_id"] for r in F.chosen(work, cfg, 2)]
    assert ids == [sides["aside"][0]["image_id"], *[r["image_id"] for r in sides["learn"][:2]]] and len(set(ids)) == 3
    F.cmd_copies(cfg, base_fixture, work, _args(until=2), TinyVae())
    n, s, w = (np.load(work / f"forecast_{m}.npy") for m in ("noises", "copies", "sides"))
    assert n.shape == (3, 4, 8, 8) and s.shape == (3, 3, 16, 16, 3) and np.allclose(n[0], noise_of(int(ids[0][1:]), (4, 8, 8)), atol=1e-3)
    assert w[0].tolist() == [16, 12, 8] and (w[:, 0] == 16).all() and (w[1:, 1:] >= 8).all() and (w[1:, 1:] <= 16).all()
    one = Image.open(work / f"pictures/{ids[0]}.png")
    small = np.asarray(F.on_grid(C.found(one, 8, 100), 16), int)                                    # the copy in the data is this one up to its JPEG quality
    assert np.abs(small - s[0, 2]).mean() < 25 and np.abs(small - s[1, 2]).mean() > 40
    F.cmd_train(cfg, base_fixture, work, _args(arm="reader", until=10, total=10))                   # needs no latents
    with pytest.raises(FileNotFoundError):
        F.cmd_train(cfg, base_fixture, work, _args(arm="seen", until=10, total=10))
    F.cmd_latents(cfg, base_fixture, work, _args(until=2), TinyVae())
    z = np.load(work / "forecast_latents.npy")
    assert z.shape == n.shape and np.allclose(z[1], C.Pictures(base_fixture, "cpu", TinyVae()).encode([Image.open(work / f"pictures/{ids[1]}.png")])[0].numpy(), atol=2e-3)
    for make in (F.cmd_copies, F.cmd_latents):
        with pytest.raises(SystemExit):
            make(cfg, base_fixture, work, _args(until=1), TinyVae())
    for until in (20, 40):
        F.cmd_train(cfg, base_fixture, work, _args(arm="seen", until=until, total=40))
    one = torch.load(work / "forecast_seen.pt")
    (work / "forecast_seen.pt").unlink()
    F.cmd_train(cfg, base_fixture, work, _args(arm="seen", until=40, total=40))
    two = torch.load(work / "forecast_seen.pt")
    assert one["update"] == two["update"] == 40 and one["log"][1]["loss"] < one["log"][0]["loss"] and all(torch.allclose(a, b, atol=2e-2) for a, b in zip(one["average"], two["average"]))
    F.cmd_train(cfg, base_fixture, work, _args(arm="blind", until=20, total=20))
    top = torch.load(work / "forecast_seen.best")                                                  # the check that did best is kept beside the last one
    assert top["update"] == F.best_check(two["log"], F.arm_of(cfg, "seen")) and F.load(cfg, base_fixture, work / "forecast_seen.best", "cpu")[1] == C.fingerprint(top["made_from"], top["update"])
    some = [{"update": u, "aside": {16: [9.0, v], 8: [9.0, 1.0]}} for u, v in ((1, 3.0), (2, 2.0), (3, 2.5))]
    assert F.best_check(some, {"goal": "picture"}) == 2 and F.best_check(some, {"goal": "noise"}) == 1
    # recorded drawings
    C.cmd_record(cfg, base_fixture, work, _args(until=5), models(), TinyVae())
    F.cmd_tell(cfg, base_fixture, work, _args(arm="seen", recorded=work), TinyVae())
    told, by = C.forecasts(work, "seen", ["3", "0"], "cpu", C.copies_of(cfg, False))
    with pytest.raises(SystemExit, match="told from copies"):                                        # not to be used for copies of another width
        C.forecasts(work, "seen", ["3", "0"], "cpu", C.copies_of(cfg, True))
    net, by2 = F.load(cfg, base_fixture, work / "forecast_seen.pt", "cpu")
    rec, data = C.recorded(work)
    pics = C.Pictures(base_fixture, "cpu", TinyVae())
    copies = [C.small_copy(pics.decode(torch.from_numpy(data["end"][i:i + 1].astype(np.float32)))[0], *C.kinds(cfg, i // 2 * 2, 2)[0][i % 2]) for i in (3, 0)]
    assert np.allclose(np.stack([pics.encode([c[1]])[0].numpy() for c in copies]), data["copy"][[3, 0], 0], atol=2e-3)                       # the copies that were recorded
    rows = sides["record"]
    with torch.no_grad():
        want = net.tell(torch.from_numpy(np.stack([np.asarray(c[0]) for c in copies])), torch.tensor([16, 16]), torch.from_numpy(np.stack([noise_of(rows[i]["seed"], (4, 8, 8)) for i in (3, 0)]).astype(np.float32)))
    assert by == by2 and torch.allclose(told, want, atol=5e-3)
    # pictures of a folder: the noise of the seed for `seen`, none for `blind` and `reader`, which take every picture there is
    d = tmp_path / "in"
    (d / "images").mkdir(parents=True)
    for m in "qr":
        Image.open(work / "pictures/p0.png").save(d / f"images/{m}.png")
    out = {}
    for seed in (1, 2):
        (d / "seeds.json").write_text(json.dumps({"q": seed}))
        for arm in ("seen", "blind", "reader"):
            F.cmd_tell(cfg, base_fixture, work, _args(arm=arm, data=d))
            out[arm, seed] = C.forecasts(d, arm, ["q"], "cpu", C.copies_of(cfg, True))[0]
    assert not torch.equal(out["seen", 1], out["seen", 2]) and torch.equal(out["blind", 1], out["blind", 2]) and out["seen", 1].shape == (1, 4, 8, 8)
    assert set(np.load(d / "forecast_reader.npz")["ids"]) == {"q", "r"} and out["reader", 1].std() > 0
    assert C.forecasts(d, None, ["q"], "cpu", "") == (None, None)


def test_scores_are_those_of_the_seed_search():
    """Against wrong noise standard normal, whatever the weights; the true noise stands out, and the fewest cells are the ones of which the network says most."""
    from promptrec.train.forecast import scores
    g = torch.Generator().manual_seed(0)
    noise, wrong = torch.randn(400, 4, 8, 8, generator=g), torch.randn(400, 4, 8, 8, generator=g)
    told = 0.3 * noise + 0.3 * torch.randn(400, 4, 8, 8, generator=g)
    for k in (None, 48):
        s = scores(told, wrong, k)
        assert abs(float(s.mean())) < 0.2 and 0.85 < float(s.std()) < 1.15 and float(scores(told, noise, k).median()) > 3
    a, b = torch.zeros(1, 4, 8, 8), torch.zeros(1, 4, 8, 8)
    a[0, 0, 0, :3], b[0, 0, 0, :3] = torch.tensor([3.0, -2.0, 0.1]), torch.tensor([1.0, 1.0, 5.0])
    assert abs(float(scores(a, b, 2)) - (3 - 2) / 13 ** 0.5) < 1e-6


def test_seeds_from_what_the_reader_told(cfg, tmp_path):
    """The right seed out of a small range, by the second try where the first one loses it; no seed for a picture without a trace; goes on after a stop."""
    from promptrec.train import forecast as F
    from promptrec.train.noise_reader import noise_of
    rng, size = np.random.default_rng(0), (4, 64, 64)
    settings = yaml.safe_load(open("configs/seed_search.yaml"))
    (tmp_path / "search.yaml").write_text(yaml.safe_dump({**settings, "seeds": [0, 4096]}))
    told = np.stack([0.1 * noise_of(77, size) + 0.1 * rng.standard_normal(size), 0.1 * noise_of(4000, size) + 0.1 * rng.standard_normal(size), 0.1 * rng.standard_normal(size)]).astype(np.float32)
    k = np.argmax(np.abs(noise_of(4000, size)))
    told[1].flat[k] = -5 * np.sign(noise_of(4000, size).flat[k])                                     # its strongest cell is wrong: the first try, which looks at it alone, fails
    np.savez(tmp_path / "forecast_reader.npz", ids=np.array(["a", "b", "c"]), latents=told, by="x", copies="16 wide")
    (tmp_path / "seeds_read.json").write_text('{"c": 5}')                                            # left by an older reader
    cfg["forecast"]["search"] = {"settings": str(tmp_path / "search.yaml"), "tries": [[[1, 0.0], [1024, 5.0]], [[8192, 5.0]]]}
    F.cmd_seeds(cfg, None, None, _args(data=tmp_path))
    done = json.loads((tmp_path / "seeds_search.json").read_text())
    assert done["reader"] == {"by": "x", "copies": "16 wide"}
    done = done["pictures"]
    assert json.loads((tmp_path / "seeds_read.json").read_text()) == {"a": 77, "b": 4000} and [done[i]["tries"] for i in "abc"] == [1, 2, 2] and done["c"]["seed"] is None
    (tmp_path / "seeds_read.json").unlink()
    F.cmd_seeds(cfg, None, None, _args(data=tmp_path))
    assert json.loads((tmp_path / "seeds_read.json").read_text()) == {"a": 77, "b": 4000}
    np.savez(tmp_path / "forecast_reader.npz", ids=np.array(["a", "b", "c"]), latents=told[[2, 1, 0]], by="x", copies="16 wide")     # answers from other copies by the same network
    with pytest.raises(SystemExit):
        F.cmd_seeds(cfg, None, None, _args(data=tmp_path))


def test_settings_that_take_over_others(tmp_path):
    (tmp_path / "a.yaml").write_text("x: {y: 1, z: [1, 2]}\nw: 3\n")
    (tmp_path / "b.yaml").write_text(f"like: {tmp_path}/a.yaml\nx: {{z: [5]}}\n")
    assert C.load_config(tmp_path / "b.yaml") == {"x": {"y": 1, "z": [5]}, "w": 3}
    one, two = C.load_config("configs/small_copy.yaml"), C.load_config("configs/small_copy_64.yaml")
    assert two["test_copy"] == {"side": 64, "quality": 75} and two["copy"]["side"] == [64, 64] and {k for k in one if one[k] != two[k]} == {"copy", "test_copy"}
