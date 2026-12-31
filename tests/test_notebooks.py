"""Every notebook must start with the shared bootstrap cell, unchanged."""
import json
from pathlib import Path

import pytest

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
BOOTSTRAP = (NB_DIR / "bootstrap.py").read_text().rstrip("\n")
NOTEBOOKS = sorted(NB_DIR.glob("*.ipynb"))


def test_bootstrap_compiles():
    compile(BOOTSTRAP, "bootstrap.py", "exec")


def test_there_are_notebooks():
    assert NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_first_code_cell_is_bootstrap(path):
    nb = json.loads(path.read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code, f"{path.name} has no code cells"
    first = "".join(code[0]["source"]).rstrip("\n")
    assert first == BOOTSTRAP, f"{path.name}: first code cell differs from notebooks/bootstrap.py"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_versioned(path):
    """File <name>_vX.Y.Z.ipynb, title ending in (vX.Y.Z), second code cell sets and prints VERSION."""
    import re
    m = re.fullmatch(r"\d\d_[a-z0-9_]+_v(\d+\.\d+\.\d+)\.ipynb", path.name)
    assert m, f"{path.name}: name must be NN_<name>_vX.Y.Z.ipynb"
    ver = m.group(1)
    nb = json.loads(path.read_text())
    title = "".join(nb["cells"][0]["source"]).split("\n", 1)[0]
    assert nb["cells"][0]["cell_type"] == "markdown" and title.endswith(f"(v{ver})"), f"{path.name}: title {title!r}"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    second = "".join(code[1]["source"])
    assert second.startswith(f'VERSION = "{ver}"\nprint("notebook version", VERSION)\n'), path.name
