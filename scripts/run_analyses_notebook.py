"""Run the real-results Checkpoint 5 notebook with this environment's local kernel."""

import json
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from execute_notebooks import kernel_command

root = Path(__file__).resolve().parents[1]
if not (root / "results/checkpoint5/verification.json").is_file():
    raise SystemExit("Execute python -m src.analyses first.")
location = root / ".checkpoint5/jupyter"
spec = location / "kernels/checkpoint5-local"
spec.mkdir(parents=True, exist_ok=True)
(spec / "kernel.json").write_text(json.dumps({"argv": kernel_command(),
    "display_name": "Checkpoint 5 local", "language": "python"}), encoding="utf-8")
os.environ["JUPYTER_PATH"] = str(location) + os.pathsep + os.environ.get("JUPYTER_PATH", "")
os.environ["JUPYTER_RUNTIME_DIR"] = str(location / "runtime")
(location / "runtime").mkdir(parents=True, exist_ok=True)
path = root / "notebooks/04_analyses.ipynb"
notebook = nbformat.read(path, as_version=4)
try:
    NotebookClient(notebook, timeout=600, kernel_name="checkpoint5-local",
        resources={"metadata": {"path": str(root / "notebooks")}}).execute()
finally:
    nbformat.write(notebook, path)
print(f"Executed {path}")
