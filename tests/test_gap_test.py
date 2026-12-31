import os

import numpy as np
import pandas as pd
import pytest

from promptrec.experiments.gap_test import (check_seeds, comparisons, load_config, render_plan,
                                            summarize, table_lines)
from promptrec.gen.pipelines import is_blank, load_generator_config, validate_spec
from promptrec.seeds import load_seed_config

PROMPTS = [{"image_id": f"img{i}", "prompt": f"prompt {i}"} for i in range(5)]
BOOT = {"n_resamples": 200, "confidence": 0.95, "seed": 0}


def test_generator_config_is_pinned_and_complete():
    gens = load_generator_config()
    assert {"sd15", "sdxl", "sdxl_turbo"} <= set(gens)
    assert gens["sdxl_turbo"]["role"] == "standin"


def test_validate_spec_rejects_short_revision():
    spec = dict(load_generator_config()["sd15"], revision="main")
    with pytest.raises(ValueError):
        validate_spec("x", spec)


def test_gap_config_refers_to_known_generators():
    cfg, gens = load_config(), load_generator_config()
    assert all(gens[f]["role"] == "family" for f in cfg["families"])
    assert gens[cfg["standin"]]["role"] == "standin"
    assert cfg["n_eval_seeds"] >= 2  # needed for the seed-noise floor


def test_render_plan_family_has_target_standin_has_not():
    seeds = load_seed_config()
    fam = render_plan(PROMPTS, "sd15", "family", 2, seeds)
    std = render_plan(PROMPTS, "sdxl_turbo", "standin", 2, seeds)
    assert len(fam) == 15 and len(std) == 10
    assert {r["tag"] for r in fam} == {"target", "eval0", "eval1"}
    assert {r["tag"] for r in std} == {"eval0", "eval1"}


def test_eval_seeds_are_shared_across_generators_and_differ_from_targets():
    seeds = load_seed_config()
    a = {(r["image_id"], r["tag"]): r["seed"] for r in render_plan(PROMPTS, "sd15", "family", 2, seeds)}
    b = {(r["image_id"], r["tag"]): r["seed"] for r in render_plan(PROMPTS, "sdxl", "family", 2, seeds)}
    c = {(r["image_id"], r["tag"]): r["seed"] for r in render_plan(PROMPTS, "sdxl_turbo", "standin", 2, seeds)}
    for key, s in c.items():
        assert a[key] == b[key] == s            # paired: same eval seed for every generator
    targets = {s for (i, t), s in a.items() if t == "target"}
    assert not targets & set(c.values())
    check_seeds(PROMPTS, 2, seeds)


def test_comparisons_cover_true_standin_wrong_and_noise():
    comps = comparisons(["sd15", "sdxl"], "sdxl_turbo", 2)
    names = {(c["target_family"], c["comparison"]) for c in comps}
    assert ("sd15", "true") in names and ("sd15", "standin") in names
    assert ("sd15", "wrong:sdxl") in names and ("sdxl", "wrong:sd15") in names
    assert ("sdxl", "seed_noise") in names
    assert all(c["a"] == (c["target_family"], "target") for c in comps if c["comparison"] != "seed_noise")


def test_summarize_gap_sign():
    rows = []
    for i in range(20):
        for k in range(2):
            rows.append({"image_id": f"i{i}", "target_family": "sd15", "comparison": "true", "k": k,
                         "clip": 0.9, "lpips": 0.3})
            rows.append({"image_id": f"i{i}", "target_family": "sd15", "comparison": "standin", "k": k,
                         "clip": 0.8, "lpips": 0.5})
    out = summarize(pd.DataFrame(rows), BOOT)["sd15"]["metrics"]
    assert out["clip"]["gaps"]["true_minus_standin"]["mean"] == pytest.approx(0.1)
    assert out["lpips"]["gaps"]["true_minus_standin"]["mean"] == pytest.approx(0.2)  # distance: sign flipped
    assert out["clip"]["gaps"]["true_minus_standin"]["true_closer_fraction"] == 1.0


def test_table_lines_lists_every_comparison():
    rows = []
    for i in range(10):
        for comp, v in (("true", 0.9), ("standin", 0.8), ("wrong:sdxl", 0.7), ("seed_noise", 0.9)):
            rows.append({"image_id": f"i{i}", "target_family": "sd15", "comparison": comp, "k": 0, "clip": v})
    text = "\n".join(table_lines(summarize(pd.DataFrame(rows), BOOT)))
    assert "means: target | metric | true | standin | wrong:sdxl | seed_noise" in text
    assert "sd15 | clip | wrong:sdxl | +0.2000" in text and "sd15 | clip | standin | +0.1000" in text


def test_is_blank():
    from PIL import Image
    assert is_blank(Image.new("RGB", (8, 8)))
    noise = Image.fromarray(np.random.default_rng(0).integers(0, 255, (8, 8, 3), dtype=np.uint8))
    assert not is_blank(noise)


@pytest.mark.skipif(os.environ.get("PROMPTREC_NET_TESTS") != "1",
                    reason="downloads a tiny model; set PROMPTREC_NET_TESTS=1")
def test_generator_renders_with_tiny_pipeline():
    pytest.importorskip("diffusers")
    from promptrec.gen.pipelines import Generator
    spec = {"role": "family", "model": "hf-internal-testing/tiny-stable-diffusion-torch",
            "revision": "a88cdfbd91f96ec7f61eb7484b652ff0f4ee701d", "dtype": "float32",
            "disable_safety_checker": True, "width": 64, "height": 64, "steps": 2, "guidance": 7.5,
            "scheduler": {"class": "DPMSolverMultistepScheduler", "kwargs": {}}}
    gen = Generator("tiny", spec, device="cpu")
    a, b = gen.render("a cat", 1), gen.render("a cat", 1)
    assert a.size == (64, 64)
    assert np.array_equal(np.asarray(a), np.asarray(b))      # same seed, same image
    assert not np.array_equal(np.asarray(a), np.asarray(gen.render("a cat", 2)))


def test_unet_block_must_be_complete_and_pinned():
    spec = load_generator_config()["sdxl_lightning"]
    assert spec["unet"]["file"] == f"sdxl_lightning_{spec['steps']}step_unet.safetensors"      # the file must match the steps
    assert spec["guidance"] == 0.0 and spec["scheduler"]["kwargs"] == {"timestep_spacing": "trailing"}
    with pytest.raises(ValueError, match="commit sha"):
        validate_spec("x", dict(spec, unet=dict(spec["unet"], revision="main")))
    with pytest.raises(ValueError, match="unet needs"):
        validate_spec("x", dict(spec, unet={"model": "a", "revision": spec["unet"]["revision"]}))


@pytest.mark.skipif(os.environ.get("PROMPTREC_NET_TESTS") != "1",
                    reason="downloads a tiny model; set PROMPTREC_NET_TESTS=1")
def test_generator_takes_the_unet_weights_of_the_named_file(tmp_path, monkeypatch):
    pytest.importorskip("diffusers")
    import huggingface_hub
    import torch
    from diffusers import UNet2DConditionModel
    from safetensors.torch import save_file
    from promptrec.gen.pipelines import Generator
    model, rev = "hf-internal-testing/tiny-stable-diffusion-torch", "a88cdfbd91f96ec7f61eb7484b652ff0f4ee701d"
    torch.manual_seed(0)
    other = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(model, subfolder="unet", revision=rev))
    save_file(other.state_dict(), str(tmp_path / "unet.safetensors"))       # a UNet with other (random) weights
    asked = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, file, revision: asked.append((repo, file, revision)) or str(tmp_path / "unet.safetensors"))
    base = {"role": "family", "model": model, "revision": rev, "dtype": "float32", "disable_safety_checker": True,
            "width": 64, "height": 64, "steps": 2, "guidance": 0.0, "scheduler": None}
    spec = dict(base, unet={"model": "someone/unet", "revision": "0" * 40, "file": "unet.safetensors"})
    gen = Generator("tiny", spec, device="cpu")
    assert asked == [("someone/unet", "unet.safetensors", "0" * 40)]
    got = gen.pipe.unet.state_dict()
    assert all(torch.equal(got[k], v) for k, v in other.state_dict().items())
    assert not np.array_equal(np.asarray(gen.render("a cat", 1)), np.asarray(Generator("tiny", base, device="cpu").render("a cat", 1)))


def test_seed_flip_fraction_counts_sign_changes_between_seeds():
    from promptrec.experiments.gap_test import seed_flip_fraction
    rows = []
    for i in range(4):
        for k in range(2):
            flip = i < 1 and k == 1  # prompt i0: true is closer on seed 0, farther on seed 1
            rows.append({"image_id": f"i{i}", "comparison": "true", "k": k, "clip": 0.7 if flip else 0.9})
            rows.append({"image_id": f"i{i}", "comparison": "standin", "k": k, "clip": 0.8})
    assert seed_flip_fraction(pd.DataFrame(rows), "standin", "clip", 1) == pytest.approx(0.25)


def test_validate_scores_rejects_missing_rows_and_metrics():
    from promptrec.experiments.gap_test import comparisons, load_config, validate_scores
    cfg = load_config()
    n = len(comparisons(cfg["families"], cfg["standin"], cfg["n_eval_seeds"]))
    full = pd.DataFrame({m: np.ones(2 * n) for m in ("clip", "dino", "dreamsim", "lpips")})
    validate_scores(full, cfg, n_prompts=2)
    with pytest.raises(SystemExit):
        validate_scores(full.iloc[:-1], cfg, n_prompts=2)
    with pytest.raises(SystemExit):
        validate_scores(full.drop(columns=["dreamsim"]), cfg, n_prompts=2)
