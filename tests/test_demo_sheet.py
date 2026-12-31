import json

import numpy as np
import yaml
from PIL import Image

from promptrec.experiments import demo_sheet as ds


def test_config_names_a_target_first():
    cfg = yaml.safe_load(open(ds.CONFIG))
    for sheet in cfg["sheets"].values():
        assert sheet["columns"][0]["label"] == "target" and all("{id}" in c["file"] for c in sheet["columns"])
        assert len({c["label"] for c in sheet["columns"]}) == len(sheet["columns"])


def test_sheet_is_written_and_missing_columns_are_left_out(tmp_path, monkeypatch, capsys):
    cfg = yaml.safe_load(open(ds.CONFIG))
    cfg.update(n_images=2, thumb=32)
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    ids = ["a", "b"]
    (tmp_path / "sibling_test").mkdir()
    (tmp_path / "sibling_test" / "images.json").write_text(json.dumps([{"image_id": i} for i in ids]))
    for c in cfg["sheets"]["turbo"]["columns"]:
        if "trained" in c["label"]:
            continue                                   # the trained predictor's files are not there
        for i in ids:
            p = tmp_path / c["file"].format(id=i)
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), "red").save(p)
    monkeypatch.setattr(ds, "similarities", lambda images, cfg, device: np.full((len(images), len(images[0])), 0.5))
    ds.main(["--config", str(tmp_path / "cfg.yaml"), "--root", str(tmp_path)])
    out = capsys.readouterr().out
    assert "trained, 1 render" in out and "family: skipped" in out
    sheet = Image.open(tmp_path / "demo" / "turbo.png")
    assert sheet.width == 5 * (32 + 6) + 6            # 7 columns minus the 2 trained ones
