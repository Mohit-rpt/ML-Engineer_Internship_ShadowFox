"""Validate notebook structure and compile every Python cell, without executing models."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
files = sorted(ROOT.glob("Task-*/*.ipynb"))
assert len(files) == 3, f"Expected exactly three task notebooks; found {len(files)}"
for path in files:
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["cells"]
    count = 0
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{path.name}:cell-{i}", "exec")
            count += 1
    print(f"PASS {path.relative_to(ROOT)} — {count} Python cells")
