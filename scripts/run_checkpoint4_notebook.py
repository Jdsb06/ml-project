"""Execute the cached-results Checkpoint 4 notebook using the current environment."""

import json
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
if not (root / "results/checkpoint4/inference_verification.json").is_file():
    raise SystemExit("Finish python -m src.checkpoint4 and python -m src.checkpoint4_report first.")
kernels = root / ".checkpoint4/jupyter"
spec = kernels / "kernels/checkpoint4-local"
spec.mkdir(parents=True, exist_ok=True)
(spec / "kernel.json").write_text(json.dumps({
    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    "display_name": "Checkpoint 4 local", "language": "python",
}), encoding="utf-8")
os.environ["JUPYTER_PATH"] = str(kernels) + os.pathsep + os.environ.get("JUPYTER_PATH", "")
os.environ["JUPYTER_RUNTIME_DIR"] = str(kernels / "runtime")
(kernels / "runtime").mkdir(parents=True, exist_ok=True)
path = root / "notebooks/03b_hyperparameter_tuning.ipynb"
notebook = nbformat.read(path, as_version=4)
try:
    NotebookClient(notebook, timeout=600, kernel_name="checkpoint4-local",
                   resources={"metadata": {"path": str(root / "notebooks")}}).execute()
finally:
    nbformat.write(notebook, path)
print(f"Executed {path}")
from datetime import datetime, timezone
from src.tune import atomic_json

timing_path = root / "results/checkpoint4/experiment_timing.json"
timing = json.loads(timing_path.read_text())
finished = datetime.now(timezone.utc)
timing.update(finished_utc=finished.isoformat(),
              wall_seconds=(finished - datetime.fromisoformat(timing["started_utc"])).total_seconds())
atomic_json(timing_path, timing)
