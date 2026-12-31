import json
import os

import numpy as np
import pytest
import torch
import yaml

from promptrec.train import prefer as P
from promptrec.train.lora import IGNORE, answer_nll

CFG = yaml.safe_load(open(P.CONFIG))


def _rows(n, part):
    return [{"image_id": f"{part}{k:04d}", "part": part, "seed": k, "prompt": "x"} for k in range(n)]


def test_parts_never_overlap_and_grading_is_not_the_reward():
    c = {"n_train": 5, "n_check": 2, "n_test": 3}
    p = P.parts(_rows(8, "train") + _rows(4, "val"), c)
    assert [len(p[k]) for k in ("train", "check", "test")] == [5, 2, 3]
    assert not {r["image_id"] for r in p["train"]} & {r["image_id"] for r in p["check"] + p["test"]}
    p = P.parts(_rows(8, "train") + _rows(2, "val"), c)         # test pictures: the validation rows, then unused training rows
    assert [r["image_id"] for r in p["test"]] == ["val0000", "val0001", "train0007"]
    with pytest.raises(ValueError):
        P.parts(_rows(7, "train") + _rows(2, "val"), c)
    assert CFG["test"]["grade"][0] not in CFG["pairs"]["reward"] and CFG["pairs"]["reward"] == CFG["test"]["choose"]
    src = yaml.safe_load(open(CFG["pictures"]["config"]))["source"]
    assert CFG["pictures"]["n_train"] + CFG["pictures"]["n_check"] + CFG["pictures"]["n_test"] <= src["n_train"] + src["n_val"]
    assert 2 * CFG["pairs"]["per_picture"] == CFG["writer"]["n"]


def test_pairs_put_the_closer_prompt_first_and_drop_small_gaps():
    r = np.array([.1, .9, .5, .4])
    assert P.make_pairs(list("abcd"), r, 2, .05) == [("b", "d", pytest.approx(.5)), ("c", "a", pytest.approx(.4))]
    assert P.make_pairs(list("abcd"), r, 2, .45) == [("b", "d", pytest.approx(.5))]
    assert P.reward({"dino": [1., 2.], "layout": [3., 0.], "dreamsim": [9., 9.]}, ["dino", "layout"]).tolist() == [4., 2.]


def test_shards_share_the_calls_and_leave_nothing_out():
    rows = _rows(11, "train")
    whole, parts = P.shard_of(rows, 4, "1/1"), [P.shard_of(rows, 4, f"{i}/2") for i in (1, 2)]
    assert [len(g) for g in whole] == [4, 4, 3] and sorted(map(str, parts[0] + parts[1])) == sorted(map(str, whole))
    with pytest.raises(ValueError):
        P.shard_of(rows, 4, "0/2")


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.e, self.lm_head = torch.nn.Embedding(11, 6), torch.nn.Linear(6, 11)

    def model(self, input_ids, attention_mask):
        return type("O", (), {"last_hidden_state": self.e(input_ids).cumsum(1)})


def test_log_probability_per_row_adds_up_and_ignores_padding():
    torch.manual_seed(0)
    m, ids = _Tiny(), torch.randint(1, 11, (2, 7))
    labels = ids.clone()
    labels[0, :3], labels[1, :2], labels[1, 5:] = IGNORE, IGNORE, IGNORE
    b = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}
    lp = P.row_logps(m, b, False)
    assert lp.sum().item() == pytest.approx(-answer_nll(m, b, False)[0].item(), abs=1e-4)
    one = {k: v[1:, :5] for k, v in b.items()}
    assert lp[1].item() == pytest.approx(P.row_logps(m, one, False)[0].item(), abs=1e-4)


def test_loss_starts_at_log_2_and_a_step_moves_towards_the_closer_prompt():
    same = torch.tensor([-5., -7.])
    loss, margin = P.dpo_loss(same, same, .1)
    assert loss.item() == pytest.approx(np.log(2)) and margin.item() == 0
    policy = same.clone().requires_grad_()
    P.dpo_loss(policy, same, .1)[0].backward()
    assert policy.grad[0] < 0 < policy.grad[1]          # descent raises the closer prompt and lowers the other


def test_report_keeps_by_reward_and_grades_by_dreamsim():
    q = lambda d, s: {"dino": d, "layout": [0., 0., 0.], "dreamsim": s}
    c = {"choose": ["dino", "layout"], "grade": ["dreamsim"], "of": [2, 1], "bootstrap": CFG["test"]["bootstrap"]}
    one = q([.1, .9, .5], [.2, .6, .4])                     # pairs keep .9, .5, .9 -> .6, .4, .6
    assert P.closest_of(one, c["choose"], "dreamsim", 2) == pytest.approx((.6 + .6 + .4) / 3)
    assert P.closest_of(one, c["choose"], "dreamsim", 1) == pytest.approx(.4) and P.closest_of(one, c["choose"], "dreamsim", 3) == .6
    r = P.test_report([one] * 3, [q([.1, .9, .5], [.1, .1, .1])] * 3, c)["closest of 2, dreamsim"]
    assert r["after"] == pytest.approx(.1) and r["diff"]["high"] < 0 and r["lower_on"] == 3


def test_gate_counts_pictures_not_pairs():
    x = lambda i, m: {"image_id": i, "margin": m, "closer": m, "other": 0.}
    g = P.gate_result([x("a", 1.)] * 9 + [x("b", -1.), x("c", -1.)], CFG["train"]["gate"])
    assert g["pictures"] == 3 and g["favours_closer"]["mean"] == pytest.approx(1 / 3) and not g["passed"]
    assert P.gate_result([x(str(k), 1.) for k in range(5)], CFG["train"]["gate"])["passed"]


@pytest.mark.skipif(not os.environ.get("PROMPTREC_NET_TESTS"), reason="downloads a tiny model; set PROMPTREC_NET_TESTS=1")
def test_every_step_runs_on_a_tiny_model(tmp_path, monkeypatch):
    """write, draw (a stand-in for Stable Diffusion), pairs, train (cut, resumed, one row at a time), gate and the test report."""
    from PIL import Image
    from promptrec.experiments import seed_test
    from promptrec.gen import pipelines
    from promptrec.train.lora import image_path
    rng, src = np.random.default_rng(0), tmp_path / "corrector_pairs"
    rows = _rows(46, "train") + _rows(4, "val")
    for r in rows:
        f = image_path(src / "original", r["image_id"], 2, "webp")
        f.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(f)
    (src / "rows.json").write_text(json.dumps(rows))
    cfg = P.merge(CFG, CFG["pilot"])
    cfg["writer"] = {**cfg["writer"], "vlm": {"model": "tiny-random/qwen3-vl", "revision": "main", "dtype": "float32", "max_new_tokens": 6}}
    f = tmp_path / "c.yaml"
    f.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(pipelines, "Generator", lambda *a, **k: None)
    monkeypatch.setattr(seed_test, "render_prompts", lambda gen, ps, seed, batch: [Image.new("RGB", (64, 64), (len(p) % 256, 9, 9)) for p in ps])
    monkeypatch.setattr(seed_test, "Closeness", lambda *a: lambda im, ps: {m: [float(p.getpixel((0, 0))[0]) / 50 for p in ps] for m in ("clip", "dino", "dreamsim", "lpips", "layout")})

    def run(*args):
        monkeypatch.setattr("sys.argv", ["prefer", *args, "--config", str(f), "--root", str(tmp_path), "--device", "cpu", "--pilot"])
        P.main()
    run("write", "--set", "train", "--shard", "2/2")
    run("write", "--set", "train", "--shard", "1/2")
    run("draw", "--set", "train")
    run("pairs")
    run("train", "--max-updates", "3")
    run("train")
    d = tmp_path / "prefer_pilot"
    log = [json.loads(x) for x in (d / "run" / "log.jsonl").read_text().splitlines()]
    assert [x["update"] for x in log] == list(range(1, len(log) + 1)) and log[0]["loss"] == pytest.approx(np.log(2), abs=1e-3)
    run("gate")
    for s in ("base", "after"):
        run("write", "--set", s)
        run("draw", "--set", s)
    run("report")
    assert json.loads((d / "report.json").read_text())["closest of 4, dreamsim"]["n"] == 4 and len(list((d / "pictures" / "after").rglob("*.webp"))) == 32


@pytest.mark.skipif(not os.environ.get("PROMPTREC_NET_TESTS"), reason="downloads a tiny model; set PROMPTREC_NET_TESTS=1")
def test_one_row_at_a_time_gives_the_same_gradient():
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from promptrec.train.lora import Batcher, enable_checkpointing, load_base
    vlm = {**yaml.safe_load(open(CFG["writer"]["vlm_config"]))["vlm"], "model": "tiny-random/qwen3-vl", "revision": "main", "dtype": "float32"}
    processor, base = load_base(vlm, "cpu")
    enable_checkpointing(base)
    lc = CFG["train"]["lora"]
    model = get_peft_model(base, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], target_modules=lc["target_modules"]))
    for n, p in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=.05)
    model.train()
    items = [{"image": Image.new("RGB", (64, 64), "red"), "prompt": t} for t in ("a red wall, oil painting", "blue")]
    out = []
    for single in (False, True):
        model.zero_grad()
        loss = P._step(model, Batcher(processor, vlm, 20), items, "cpu", False, .1, torch.amp.GradScaler("cuda", enabled=False), .5, single)
        out.append((loss, torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad]).clone()))
    assert out[0][0] == pytest.approx(out[1][0], abs=1e-5) and out[0][1].abs().max() > 0
    assert torch.allclose(out[0][1], out[1][1], rtol=1e-3, atol=1e-6)
