import pytest

from promptrec.seeds import assert_disjoint, derive_seed, load_seed_config, seeds_for

CFG = {"base": 0, "purposes": ["input", "search", "eval"]}


def test_deterministic_and_in_range():
    s = derive_seed(CFG, "eval", "img1", 3)
    assert s == derive_seed(CFG, "eval", "img1", 3)
    assert 0 <= s < 2**63


def test_purposes_images_indices_differ():
    ids = [f"img{i}" for i in range(200)]
    sets = {p: [s for i in ids for s in seeds_for(CFG, p, i, 8)] for p in CFG["purposes"]}
    assert_disjoint(**sets)
    for p, seeds in sets.items():
        assert len(set(seeds)) == len(seeds), p


def test_eval_seeds_do_not_depend_on_anything_but_image_and_index():
    # the signature has no method argument: same image + index -> same seed for every method
    assert seeds_for(CFG, "eval", "x", 4) == seeds_for(dict(CFG), "eval", "x", 4)


def test_assert_disjoint_detects_overlap():
    with pytest.raises(AssertionError):
        assert_disjoint(input=[1, 2], eval=[2, 3])


def test_rejects_unknown_purpose_and_negative_index():
    with pytest.raises(ValueError):
        derive_seed(CFG, "train", "x")
    with pytest.raises(ValueError):
        derive_seed(CFG, "eval", "x", -1)


def test_committed_config():
    cfg = load_seed_config()
    assert set(cfg["purposes"]) == {"input", "search", "eval"}
