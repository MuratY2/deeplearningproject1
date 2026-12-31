import io
import zipfile

import pandas as pd
import pytest
import yaml

from promptrec.data.diffusiondb import _role_table
from promptrec.data.same_seed import COLS, Zip, label_rows, picture_file, select

CFG = yaml.safe_load(open("configs/same_seed.yaml"))
DATA = yaml.safe_load(open("configs/data.yaml"))


def row(name, prompt, user="u1", seed=7, **kw):
    return {"image_name": name, "prompt": prompt, "part_id": 1, "seed": seed, "step": 50, "cfg": 7.0, "sampler": 8, "width": 512, "height": 512,
            "user_name": user, "image_nsfw": 0.0, "prompt_nsfw": 0.0, "timestamp": pd.Timestamp("2022-08-14"), **kw}


def test_select_keeps_only_other_prompts_of_the_same_user_and_seed():
    meta = pd.DataFrame([
        row("a", "a cat"), row("b", "a dog"), row("c", "A  Cat"),                    # c repeats a's prompt
        row("d", "a bird", user="u2"),                                               # alone: other user
        row("e", "a fish", seed=8), row("f", "a cow", seed=8, step=30),              # e alone once f's other settings are dropped
        row("g", "x", user=None, seed=9), row("h", "y", user=None, seed=9),          # unknown users are not one user
        row("i", "bad", image_nsfw=0.9)])
    x = select(meta, CFG, DATA)
    assert sorted(x.image_name) == ["a", "b"] and x.group.nunique() == 1
    assert list(x.columns) == COLS                                                   # no user ids
    assert set(x.split) == {_role_table(pd.Series(["u1"]), DATA["split"])[0]}


def test_select_caps_large_groups():
    n = CFG["filter"]["max_per_group"]
    meta = pd.DataFrame([row(f"{k:03d}", f"prompt {k}") for k in range(n + 9)] + [row("z1", "p", seed=1), row("z2", "q", seed=1)])
    assert sorted(select(meta, CFG, DATA).groupby("group").size()) == [2, n]


@pytest.mark.parametrize("method", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_zip_reads_single_files_by_ranges(method):
    b = io.BytesIO()
    want = {"one.png": bytes(range(256)) * 20, "two.png": b"tiny"}
    with zipfile.ZipFile(b, "w", method) as z:
        for name, data in want.items():
            z.writestr(name, data)
    b, calls = b.getvalue(), []

    def get(first, last):
        calls.append((first, last))
        return b[first:] if last is None else b[first:last + 1]
    z = Zip(get)
    assert {name: z.read(name) for name in want} == want
    assert all(last is None or last - first < 7000 for first, last in calls)


def table():
    x = [("train", 0, "a1", "a cat"), ("train", 0, "a2", "a dog"), ("train", 0, "a3", "a cow"), ("train", 0, "a4", "a pig"), ("train", 0, "a5", "a hen"),
         ("train", 1, "b1", "x"), ("train", 1, "b2", "y"), ("validation", 2, "c1", "u"), ("validation", 2, "c2", "v {odd}"), ("test", 3, "d1", "p"), ("test", 3, "d2", "q")]
    return pd.DataFrame([{"split": s, "group": g, "image_name": n + ".png", "prompt": p} for s, g, n, p in x])


def test_labels_ask_for_the_target_and_show_the_control_the_same_rows_without_the_reference():
    a, b = label_rows(table(), CFG, "same_noise"), label_rows(table(), CFG, "no_reference")
    assert [(r["image_id"], r["part"], r["prompt"]) for r in a] == [(r["image_id"], r["part"], r["prompt"]) for r in b]
    assert sum(r["part"] == "train" for r in a) == 5 * CFG["labels"]["per_target"] + 2 and sum(r["part"] == "val" for r in a) == 2
    prompt = dict(zip(table().image_name.str[:-4], table().prompt))
    for r, c in zip(a, b):
        target, ref = r["image_id"].split("_")
        assert target != ref and target[0] == ref[0]                                                       # same group
        assert r["prompt"] == prompt[target] and prompt[ref] in r["instruction"] and prompt[ref] in c["instruction"]
        assert r["pictures"] == [f"pictures/{ref}/{ref}.jpg", f"pictures/{target}/{target}.jpg"]            # reference first, target second
        assert c["pictures"] == [f"pictures/{target}/{target}.jpg"]
    assert not any(r["image_id"].startswith("d") for r in a)                                               # test users are never trained on


def test_the_trainer_reads_the_rows(tmp_path):
    from PIL import Image

    from promptrec.train.lora import LabelSet, labels_fingerprint
    rows = label_rows(table(), CFG, "same_noise")
    for k, n in enumerate(table().image_name):
        f = tmp_path / picture_file(n)
        f.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (20 * k, 0, 0)).save(f)
    x = LabelSet(rows, tmp_path / "images", "prompt")[0]
    assert len(x["image"]) == 2 and x["image"][0].size == (8, 8) and x["prompt"] == rows[0]["prompt"] and x["instruction"] == rows[0]["instruction"]
    other = [dict(r, pictures=r["pictures"][::-1]) for r in rows]
    assert labels_fingerprint(rows, "prompt", "part") != labels_fingerprint(other, "prompt", "part")
