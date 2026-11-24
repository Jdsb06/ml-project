"""Execute the notebook using this Python environment, without a global kernel install."""

import json
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
for filename in ("train.parquet", "test.parquet"):
    if not (root / "data/processed" / filename).is_file():
        raise SystemExit(f"Missing data/processed/{filename}. Supply the real Checkpoint 1 data; see README.md.")
kernel_root = root / ".benchmark_runs" / "jupyter"
kernel_dir = kernel_root / "kernels" / "loan-default-local"
kernel_dir.mkdir(parents=True, exist_ok=True)
(kernel_dir / "kernel.json").write_text(json.dumps({
    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    "display_name": "Loan default (local environment)", "language": "python",
}), encoding="utf-8")
os.environ["JUPYTER_PATH"] = str(kernel_root) + os.pathsep + os.environ.get("JUPYTER_PATH", "")
os.environ["JUPYTER_RUNTIME_DIR"] = str(kernel_root / "runtime")
Path(os.environ["JUPYTER_RUNTIME_DIR"]).mkdir(parents=True, exist_ok=True)
path = root / "notebooks/03_benchmarking.ipynb"
notebook = nbformat.read(path, as_version=4)
client = NotebookClient(notebook, timeout=20_000, kernel_name="loan-default-local",
                        resources={"metadata": {"path": str(root / "notebooks")}})
try:
    client.execute()
finally:
    nbformat.write(notebook, path)
print(f"Executed {path}")
