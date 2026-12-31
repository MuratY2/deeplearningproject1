import shutil

import numpy as np
import pytest
import yaml

from promptrec.gen import seed_search
from promptrec.gen.cuda_noise import cuda_randn

CFG = yaml.safe_load(open(seed_search.DEFAULT_CONFIG))
on_gpu = pytest.param(True, marks=pytest.mark.skipif(not seed_search.fastest(CFG).get("on_gpu"), reason="no graphics card or no compiler for it"))
needs_gcc = pytest.mark.skipif(shutil.which(CFG["compiler"][0]) is None, reason="no C compiler")


def planted(seed: int, share: float, rng: int = 0) -> np.ndarray:
    """A latent whose correlation with the seed's GPU noise is `share`."""
    other = np.random.default_rng(rng).standard_normal((4, 64, 64))
    return share * cuda_randn(seed, (4, 64, 64)) + np.sqrt(1 - share ** 2) * other


def test_weights_are_the_largest_cells_of_the_scaled_latent():
    z = np.random.default_rng(1).standard_normal((4, 64, 64)) * np.array([1, 5, 1, 1])[:, None, None] + 3
    i, w = seed_search.weights(z, 128)
    assert len(set(i.tolist())) == 128 and (np.diff(np.abs(w)) <= 0).all()
    x = ((z - z.mean(axis=(1, 2), keepdims=True)) / z.std(axis=(1, 2), keepdims=True)).ravel()
    assert np.allclose(x[i], w, atol=1e-5) and np.abs(x).max() == pytest.approx(abs(w[0]), abs=1e-5)


def test_constant_latent_and_bad_ranges_are_refused():
    with pytest.raises(ValueError):
        seed_search.weights(np.zeros((4, 64, 64)), 128)
    with pytest.raises(ValueError):
        seed_search.search(planted(1, 0.5), CFG, [0, 2 ** 32 + 1])


@needs_gcc
@pytest.mark.parametrize("gpu", [False, on_gpu])
@pytest.mark.parametrize("seed", [0, 511, 512, 1000, 3_000_000_123, 2 ** 32 - 1])
def test_finds_a_planted_seed_and_scores_it_as_numpy_does(seed, gpu):
    z = planted(seed, 0.45)                       # the share seen on DiffusionDB pictures
    r = seed_search.search(z, {**CFG, "on_gpu": gpu}, [max(0, seed - 60_000), seed + 1])      # the seed is the last one of the range
    i, w = seed_search.weights(z, CFG["stages"][-1][0])
    assert r["seed"] == seed
    assert r["top"][0][1] == pytest.approx(float(w @ cuda_randn(seed, (16384,))[i] / np.linalg.norm(w)), abs=0.03)


@needs_gcc
def test_says_not_found_when_the_seed_is_not_there():
    r = seed_search.search(planted(5_000_000, 0.7), CFG, [0, 200_000])
    assert r["seed"] is None and all(x < CFG["min_score"] for _, x in r["top"])


def test_stages_must_grow():
    with pytest.raises(ValueError):
        seed_search.search(planted(1, 0.5), {**CFG, "stages": [[16, 1.0], [8, 2.0]]}, [0, 1024])


@needs_gcc
@pytest.mark.parametrize("gpu", [False, on_gpu])
def test_a_stage_drops_the_seed_exactly_when_its_score_is_below_the_cut(gpu):
    seed, z = 70_000, planted(70_000, 0.45)
    i, w = seed_search.weights(z, 1024)
    score = float(w[:16] @ cuda_randn(seed, (16384,))[i[:16]] / np.linalg.norm(w[:16]))
    for cut, found in ((score - 0.1, True), (score + 0.1, False)):
        r = seed_search.search_once(z, {**CFG, "on_gpu": gpu}, [[16, cut], [1024, 4.0]], [60_000, 80_000])
        assert (r["seed"] == seed) is found


@needs_gcc
def test_a_seed_lost_in_the_early_stages_is_found_by_the_retry():
    z, blocked = planted(70_000, 0.45), {**CFG, "stages": [[8, 30.0], [1024, 4.0]]}
    assert seed_search.search(z, {**blocked, "retry_stages": None}, [60_000, 80_000])["seed"] is None
    r = seed_search.search(z, blocked, [60_000, 80_000])
    assert r["seed"] == 70_000 and r["retried"]


def test_a_rerun_keeps_results_but_never_mixes_settings_or_pictures(tmp_path, monkeypatch):
    from PIL import Image
    calls = []
    monkeypatch.setattr(seed_search, "search", lambda z, cfg: calls.append(z) or {"seed": z})

    def encode(im):
        if im.size != (8, 8):
            raise ValueError("wrong size")
        return im.getpixel((0, 0))
    paths = [tmp_path / "a" / "p.png", tmp_path / "wide.png", tmp_path / "b" / "p.png"]
    for p, size, v in zip(paths, ((8, 8), (9, 8), (8, 8)), (1, 2, 3)):
        p.parent.mkdir(exist_ok=True)
        Image.new("L", size, v).save(p)
    out = tmp_path / "seeds.json"
    r = seed_search.run(paths, CFG, out, encode)
    assert [r[str(p)]["seed"] for p in paths] == [1, None, 3] and "error" in r[str(paths[1])]      # same names, both searched
    seed_search.run(paths, CFG, out, encode)
    assert calls == [1, 3]
    with pytest.raises(SystemExit):
        seed_search.run(paths, {**CFG, "min_score": 9}, out, encode)
    Image.new("L", (8, 8), 7).save(paths[0])
    with pytest.raises(SystemExit):
        seed_search.run(paths, CFG, out, encode)
