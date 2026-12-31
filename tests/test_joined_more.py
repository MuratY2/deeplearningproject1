"""The adopted method on the 150 new originals (configs/joined_more.yaml): the images, captions and settings of
notebook 13, the trained prompts and the join of the joined-prompt test, and captions read from another run's folder."""
import argparse
import json
import re
from pathlib import Path

from promptrec.experiments import recreate_test as rt

JMORE, MORE, JOINED = "configs/joined_more.yaml", "configs/recreate_more.yaml", "configs/joined_test.yaml"


def test_joined_more_config_is_consistent():
    cfg, more, joined = rt.load_config(JMORE), rt.load_config(MORE), rt.load_config(JOINED)
    assert cfg["hub_prefix"] != more["hub_prefix"] and cfg["sib"]["hub_prefix"] == more["hub_prefix"]       # own work folder, notebook 13's images
    assert cfg["source"]["images"] == more["source"]["images"] and cfg["sib"]["targets"] == {"generators": []}
    for key in ("proposer", "promptminer"):
        assert cfg["source"][key] == more["source"][key]
    props = cfg["proposers"]
    assert props["zero_shot"] == {"kind": "stored", "path": f"{more['hub_prefix']}/candidates/zero_shot"} and "zero_shot" in more["proposers"]
    for key in ("kind", "repo", "path", "sampling"):
        assert props["turbo_t05"][key] == joined["proposers"]["turbo_t05"][key]
    assert props["joined"] == joined["proposers"]["joined"]
    used = {int(x) for other in Path("configs").glob("*.yaml") if other.name != Path(JMORE).name
            for x in re.findall(r"seed_index:\s*(\d+)", other.read_text())}
    assert props["turbo_t05"]["seed_index"] not in used                                                    # no sampling seed shared with another config
    assert cfg["pools"]["wild_turbo"] == joined["pools"]["wild_turbo"] | {"proposers": ["zero_shot", "joined"]}
    assert cfg["pools"]["wild_turbo_16"] == joined["pools"]["wild_turbo_16"]
    assert cfg["searches"] == {"plus_joined": joined["searches"]["plus_joined_wild"]} and cfg["search_budget"] == more["search_budget"]
    assert cfg["seeds"] == more["seeds"] and cfg["metrics"] == more["metrics"] and cfg["check"] == more["check"]
    for key in ("top", "recheck_seeds", "eval_seeds"):
        assert cfg["finals"][key] == more["finals"][key]
    own = [f"{cfg['hub_prefix']}/search/{n}" for n in cfg["searches"]]
    earlier = [f"{more['hub_prefix']}/search/{n}" for n in more["searches"]]
    assert [t["path"] for t in cfg["finals"]["traces"]] == own
    listed = [p for v in cfg["report"]["promptminer"].values() for p in v]
    assert listed == earlier + own
    names = [p["name"] for p in cfg["predictions"]]
    assert len(names) == len(set(names)) == 4
    for p in cfg["predictions"]:
        for side in (p["a"], p["b"]):
            if "pool" in side:
                pc = cfg["pools"][side["pool"]]
                assert rt.allowed(cfg, side["pool"], side["proposer"]) and p["n"] <= pc["n_candidates"] * pc["n_seeds"]
            else:
                assert side["trace"] in listed and p["n"] <= cfg["search_budget"]


def test_captions_are_read_from_the_other_runs_folder(tmp_path, monkeypatch):
    import huggingface_hub
    cfg = rt.load_config(JMORE)
    args = argparse.Namespace(root=str(tmp_path))
    f = rt._candidate_file(args, cfg, "zero_shot", "wild", "img0")
    assert f == tmp_path / "recreate_more" / "candidates" / "zero_shot" / "wild" / "img0.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"candidates": [{"idx": 0, "text": "a caption"}, {"idx": 1, "text": "another"}]}))
    assert rt._candidates(args, cfg, "zero_shot", "wild", "img0") == ["a caption", "another"]
    assert rt._candidate_file(args, cfg, "joined", "wild", "img0") == tmp_path / "joined_more" / "candidates" / "joined" / "wild" / "img0.json"
    assert "zero_shot" in rt.available(args, cfg)
    main = rt.load_config()                                    # a stored proposer without a path reads the earlier tests' files, as before
    assert rt._candidate_file(args, main, "zero_shot", "wild", "img0") == tmp_path / "rank_test" / "candidates" / "img0.json"
    assert rt._candidate_file(args, main, "zero_shot", "sdxl_turbo", "img0") == tmp_path / "sibling_test" / "candidates" / "sdxl_turbo" / "img0.json"
    asked = {}
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: asked.update(kw))
    rt.cmd_pull(cfg, args)
    pats = asked["allow_patterns"]
    assert "recreate_more/candidates/zero_shot/**" in pats and "joined_more/**" in pats and "recreate_more/search/**" in pats
    assert "recreate_more/images/*" in pats and "sibling_test/images.json" in pats
