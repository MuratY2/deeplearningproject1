"""New words learned at a known start noise (promptrec.gen.known_noise), on a tiny random network."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers import DPMSolverMultistepScheduler, UNet2DConditionModel
from transformers import CLIPTextConfig, CLIPTextModel

from promptrec.gen.known_noise import KnownNoise, blur, power_map, visible_share

CFG = {"dtype": {"cpu": "float32"}, "latent": 8, "power": [[50.0, 20.0, 5.0, 2.0, 1.0]] * 4, "power_scale": 20, "init_seed": 0, "init_noise": 1e-3,
       "steps": 6, "min_sigma": 1.5, "adam": {"betas": [0.8, 0.95], "loss_scale": 1024.0, "min_loss_scale": 1.0}}
SPEC = {"guidance": 7.0, "scheduler": {"class": "DPMSolverMultistepScheduler"}}


class Words:
    """Two special tokens and one token per word, like CLIP's tokenizer."""
    model_max_length, pad_token_id = 12, 1

    def __call__(self, text, truncation=False, max_length=None, add_special_tokens=True):
        ids = [2 + sum(map(ord, w)) % 40 for w in text.replace(",", " , ").split()]
        ids = [0] + ids[:max_length - 2 if truncation else None] + [1] if add_special_tokens else ids
        return SimpleNamespace(input_ids=ids)


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, layers_per_block=1, block_out_channels=(16, 32), norm_num_groups=8,
                                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                                cross_attention_dim=16, attention_head_dim=4)
    text = CLIPTextModel(CLIPTextConfig(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                                        max_position_embeddings=12, bos_token_id=0, eos_token_id=1, pad_token_id=1))
    schedule = dict(DPMSolverMultistepScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear").config)
    return KnownNoise(SPEC, CFG, "cpu", {"unet": unet, "text": text, "tokenizer": Words(), "scheduler_config": schedule})


def _noise(seed):
    return torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(seed))


def test_share_of_a_difference_that_shows():
    p = power_map(CFG["power"], 8)
    assert p.shape == (4, 8, 8) and p[0, 0, 0] == 50 and p[0, 4, 4] == 1       # frequency 0 first, far frequencies share the last entry
    assert torch.allclose(visible_share(0.0, p), torch.ones_like(p)) and (visible_share(14.6, p) < visible_share(2.0, p)).all()
    x = _noise(1)
    assert torch.allclose(blur(x, torch.ones(4, 8, 8)), x, atol=1e-5)
    assert float(blur(x, visible_share(14.6, p)).norm()) < float(x.norm())


def test_new_words_stand_in_front_of_the_prompt(net):
    v = net.start_words(3)
    assert v.shape == (3, 16)
    a, b = net.states("a red house"), net.states("a red house", v)
    assert a.shape == b.shape == (1, 12, 16)
    assert torch.allclose(a[:, 0], b[:, 0])                    # the text encoder only looks back: the first state never changes
    assert not torch.allclose(a[:, 1], b[:, 1])
    ids = net.tokenizer("a red house , , ,").input_ids         # same as writing the words in front by hand
    table = net.text.get_input_embeddings().weight
    c = net.states("a red house", table[ids[4:7]])
    assert torch.allclose(c, net.states(", , , a red house"), atol=1e-5)
    long = net.states("w " * 30, v)                             # a long prompt loses its end, not the new words
    assert long.shape == (1, 12, 16)
    assert torch.allclose(net.states("a red house"), a)        # nothing stays behind


def test_path_of_an_unmoved_picture_is_our_own_path(net):
    e = _noise(2)
    with torch.no_grad():
        points, end = net.draw(net.states("a red house"), e)
    assert len(points) == CFG["steps"]
    aims = net.aims(points, end, end, e)                       # the original is our own drawing: nothing to move
    assert 0 < len(aims) < CFG["steps"]                        # only the steps with much noise
    for p, (x, _, _) in zip(aims, points):
        assert torch.allclose(p["x"], x, atol=1e-3)
        with torch.no_grad():
            push = net.guidance * (net.predict(p["x"], p["t"], net.states("a red house")) - p["u"])
        assert torch.allclose(push, p["push"], atol=1e-2)      # and our prompt explains the whole push


def test_learning_explains_more_and_leaves_the_network_alone(net):
    e = _noise(3)
    with torch.no_grad():
        z = net.draw(net.states("green sea at night"), e)[1]
    before = [p.clone() for p in net.unet.parameters()]
    r = net.learn("a red house", z, e, rounds=2, steps=24, lr=0.05, n_words=4)
    assert [x["words"] is None for x in r] == [True, False, False] and r[1]["words"].shape == (4, 16)
    k = len(net.aims(*net.draw(net.states("a red house"), e), z, e))
    assert np.mean(r[1]["losses"][-k:]) < np.mean(r[1]["losses"][:k])
    d = [float((x["end"] - z).norm()) for x in r]
    assert min(d[1:]) < d[0]                                   # the drawing comes closer
    assert all(torch.equal(a, b) for a, b in zip(before, net.unet.parameters())) and all(p.grad is None for p in net.unet.parameters())


def test_the_rival_uses_random_noise_and_is_repeatable(net):
    z, v = _noise(4), net.start_words(2)
    a = net.fit_anywhere("a red house", v, z, 6, 0.01, seed=1)
    b = net.fit_anywhere("a red house", v, z, 6, 0.01, seed=1)
    c = net.fit_anywhere("a red house", v, z, 6, 0.01, seed=2)
    assert torch.equal(a[0], b[0]) and a[1] == b[1] and a[1] != c[1] and len(a[1]) == 6
    assert not torch.equal(a[0], v)
