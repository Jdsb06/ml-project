"""Final suite evidence for research publication; no training or test-driven selection."""

import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .benchmark import _sha256
from .temporal import ROOT
from .tune import atomic_json


def run_audit(out=ROOT / "results/checkpoint4"):
    out = Path(out)
    run = json.loads((out / "run.json").read_text())
    if _sha256(ROOT / "results/metrics.csv") != run["baseline_metrics_sha256"]:
        raise ValueError("The preserved baseline summary changed during the experiment.")
    log = ROOT / ".benchmark_runs/checkpoint4-audit.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([sys.executable, "-m", "pytest", "-q",
                             "--basetemp=.benchmark_runs/checkpoint4-audit"], cwd=ROOT,
                            capture_output=True, text=True)
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    counts = {name: 0 for name in ("passed", "failed", "skipped", "errors")}
    for number, name in re.findall(r"(\d+)\s+(passed|failed|skipped|errors?)\b", result.stdout):
        counts["errors" if name in {"error", "errors"} else name] = int(number)
    atomic_json(out / "testing_evidence.json", {"status": "passed" if result.returncode == 0 else "failed",
        "counts": counts, "existing_preflight_tests": 32, "command": "python -m pytest -q",
        "log": log.relative_to(ROOT).as_posix(), "timestamp_utc": datetime.now(timezone.utc).isoformat()})
    if result.returncode:
        raise RuntimeError(f"Final tests failed; inspect {log}.")
    subprocess.run([sys.executable, "-m", "pip", "check"], cwd=ROOT, check=True)
    timing_path = out / "experiment_timing.json"
    timing = json.loads(timing_path.read_text())
    finished = datetime.now(timezone.utc)
    timing.update(experiments_finished_utc=finished.isoformat(),
                  experiment_wall_seconds=(finished - datetime.fromisoformat(timing["started_utc"])).total_seconds())
    atomic_json(timing_path, timing)
    return counts
