"""Picture tokens (promptrec.gen.picture_tokens) on a tiny random network."""
import pytest
import torch
from diffusers import UNet2DConditionModel

from promptrec.gen.picture_tokens import Path, PictureTokens, cross_attentions, network_input

W = 16                                                        # width of the text states of the tiny generator


def tiny_unet():
    torch.manual_seed(0)
    return UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, layers_per_block=1, block_out_channels=(16, 32), norm_num_groups=8,
                                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                                cross_attention_dim=W, attention_head_dim=4).eval()


def weights(unet, seen=24, hidden=16, n=5):
    """A file like IP-Adapter-plus's, small. The matrices fit the generator's own ones."""
    g, w = torch.Generator().manual_seed(1), {}
    r = lambda *s: torch.randn(*s, generator=g) * 0.1        # noqa: E731
    w.update({"image_proj.latents": r(1, n, hidden), "image_proj.proj_in.weight": r(hidden, seen), "image_proj.proj_in.bias": r(hidden),
              "image_proj.proj_out.weight": r(W, hidden), "image_proj.proj_out.bias": r(W), "image_proj.norm_out.weight": torch.ones(W), "image_proj.norm_out.bias": torch.zeros(W)})
    for b in range(4):
        a, f = f"image_proj.layers.{b}.0.", f"image_proj.layers.{b}.1."
        for m in ("norm1", "norm2"):
            w[a + m + ".weight"], w[a + m + ".bias"] = torch.ones(hidden), torch.zeros(hidden)
        w[a + "to_q.weight"], w[a + "to_kv.weight"], w[a + "to_out.weight"] = r(64, hidden), r(128, hidden), r(hidden, 64)
        w[f + "0.weight"], w[f + "0.bias"], w[f + "1.weight"], w[f + "3.weight"] = torch.ones(hidden), torch.zeros(hidden), r(4 * hidden, hidden), r(hidden, 4 * hidden)
    for i, name in enumerate(cross_attentions(unet)):
        out = unet.get_submodule(name.removesuffix(".processor")).to_k.weight.shape[0]
        w[f"ip_adapter.{2 * i + 1}.to_k_ip.weight"], w[f"ip_adapter.{2 * i + 1}.to_v_ip.weight"] = r(out, W), r(out, W)
    return w


@pytest.fixture()
def pair():
    unet = tiny_unet()
    x, c, f = torch.randn(2, 4, 8, 8), torch.randn(2, 6, W), torch.randn(2, 9, 24)
    plain = unet(x, 300, c).sample.detach()
    return unet, PictureTokens.published(unet, weights(unet)), x, c, f, plain


def test_switched_off_the_generator_is_unchanged(pair):
    unet, pt, x, c, f, plain = pair
    assert torch.allclose(unet(x, 300, c).sample, plain, atol=1e-6)
    tokens = pt.look(f)
    assert tokens.shape == (2, 5, W)
    pt.use(tokens)
    assert not torch.allclose(unet(x, 300, c).sample, plain, atol=1e-3)
    pt.use(tokens, 0.0)
    assert torch.allclose(unet(x, 300, c).sample, plain, atol=1e-6)
    pt.off()
    assert torch.allclose(unet(x, 300, c).sample, plain, atol=1e-6)


def test_same_numbers_as_the_published_code(pair):
    unet, pt, x, c, f, _ = pair
    pt.use(pt.look(f))
    ours = unet(x, 300, c).sample
    ref, w = tiny_unet(), weights(tiny_unet())
    part = lambda p: {k.removeprefix(p): v for k, v in w.items() if k.startswith(p)}                     # noqa: E731
    ref._load_ip_adapter_weights([{"image_proj": part("image_proj."), "ip_adapter": part("ip_adapter.")}])
    theirs = ref(x, 300, c, added_cond_kwargs={"image_embeds": [f[:, None]]}).sample
    assert torch.allclose(ours, theirs, atol=1e-5)


def test_only_our_part_learns(pair):
    unet, pt, x, c, f, plain = pair
    own = {id(p) for p in pt.parameters()}
    assert all(p.requires_grad for p in pt.parameters()) and not any(p.requires_grad for p in unet.parameters() if id(p) not in own)
    opt, first = torch.optim.Adam(pt.parameters(), lr=3e-3), None
    goal = plain + 0.05 * torch.randn_like(plain)
    for _ in range(30):
        pt.use(pt.look(f))
        loss = ((unet(x, 300, c).sample - goal) ** 2).mean()
        first = first if first is not None else float(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < 0.7 * first
    pt.off()
    assert torch.allclose(unet(x, 300, c).sample, plain, atol=1e-6)         # the generator itself did not move


def test_wrong_number_of_matrices():
    unet = tiny_unet()
    w = weights(unet)
    pt = PictureTokens.published(unet, w)
    with pytest.raises(ValueError):
        PictureTokens(tiny_unet(), pt.look, [(a.key, a.value) for a in pt.attention][:-1])


def test_path_starts_at_the_noise_and_ends_at_the_picture():
    p = Path([[50.0, 20.0, 5.0, 2.0, 1.0]] * 4, 8, 20.0, (0.00085, 0.012), 1000, "cpu")
    z, e = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
    assert p.sigma(-1) == pytest.approx(14.61, abs=0.01) and p.sigma(0) == pytest.approx(0.0292, abs=1e-3)
    assert torch.allclose(p.point(z, e, p.sigma(-1)), p.sigma(-1) * e, atol=1e-4)
    assert torch.allclose(p.point(z, e, 1e-4), z, atol=2e-2)
    g = [float(p.gain(p.sigma(t)).mean()) for t in (999, 700, 400, 100, 0)]
    assert g == sorted(g) and 0 <= g[0] + 1e-6 and g[-1] < 1
    assert network_input(torch.ones(1), 0.0) == 1
    w = p.weight(500, 50, 7.0)
    assert w.shape == (4, 8, 8) and (w > 0).all() and w[0, 0, 0] > w[0, 4, 4]     # coarse errors reach the final picture, fine ones at high noise do not


def test_path_solves_its_equation():
    """dx/ds = (x - G(s) z) / s, checked by small steps."""
    p = Path([[50.0, 20.0, 5.0, 2.0, 1.0]] * 4, 8, 20.0, (0.00085, 0.012), 1000, "cpu")
    from promptrec.gen.known_noise import blur
    z, e = torch.randn(1, 4, 8, 8, dtype=torch.float64), torch.randn(1, 4, 8, 8, dtype=torch.float64)
    p.power = p.power.double()
    for s in (8.0, 2.0, 0.5):
        h = 1e-4 * s
        slope = (p.point(z, e, s + h) - p.point(z, e, s - h)) / (2 * h)
        want = (p.point(z, e, s) - blur(z, p.power / (p.power + s * s))) / s
        assert torch.allclose(slope, want, rtol=1e-4, atol=1e-5)
