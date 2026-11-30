"""Seeded, resumable temporal search using the existing pipeline registry."""

import argparse
import gc
import hashlib
import json
import platform
import subprocess
import sys
import traceback
import warnings
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.model_selection import ParameterSampler
from threadpoolctl import threadpool_limits

from .benchmark import PACKAGES, _fit, _sha256, validate_frame
from .evaluate import evaluate
from .models import MODEL_NAMES, MODEL_REGISTRY
from .temporal import ROOT, development_partitions
from .tree_pruning import decision_tree_trials


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temp.replace(path)


def atomic_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def positive_probability(model, X):
    classes = np.asarray(model.classes_)
    where = np.flatnonzero(classes == 1)
    if len(where) != 1:
        raise ValueError("Expected exactly one positive class labelled 1.")
    p = np.asarray(model.predict_proba(X))[:, where[0]]
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid default probabilities.")
    return p


def search_space(name, ratio):
    forest = {"n_estimators": [100, 200], "max_depth": [8, 12, 16, 24],
              "min_samples_leaf": [5, 10, 25], "min_samples_split": [5, 10, 25],
              "max_features": ["sqrt", "log2", 0.3],
              "class_weight": ["balanced", "balanced_subsample"]}
    logistic = {"C": loguniform(0.001, 100), "class_weight": [None, "balanced"]}
    spaces = {
        "decision_tree": {"max_depth": [3, 5, 7, 10, 15, 20, None],
            "min_samples_split": [10, 25, 50, 100, 200], "min_samples_leaf": [5, 10, 25, 50, 100],
            "criterion": ["gini", "entropy"], "max_features": [None, "sqrt", "log2"],
            "class_weight": [None, "balanced"]},
        "random_forest": forest,
        "adaboost": {"n_estimators": [50, 100, 150], "learning_rate": [0.05, 0.1, 0.3, 0.5, 1.0],
                     "estimator__max_depth": [1, 2, 3]},
        "gradient_boosting": {"n_estimators": [100, 150], "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [2, 3, 4], "min_samples_leaf": [25, 50, 100],
            "subsample": [0.6, 0.8, 1.0], "max_features": ["sqrt", 0.5, None]},
        "xgboost": {"n_estimators": [200, 400, 600], "max_depth": [3, 4, 6],
            "learning_rate": [0.03, 0.05, 0.1, 0.15], "subsample": [0.6, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 5, 10, 15],
            "gamma": [0, 1, 3], "reg_alpha": [0, 1, 3], "reg_lambda": [0.5, 1, 5, 10],
            "scale_pos_weight": [1, ratio]},
        "lightgbm": {"n_estimators": [200, 400, 600], "num_leaves": [15, 31, 63],
            "max_depth": [-1, 6, 8, 12], "learning_rate": [0.03, 0.05, 0.1],
            "min_child_samples": [20, 50, 100, 200], "subsample": [0.6, 0.8, 1.0],
            "subsample_freq": [1], "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_alpha": [0, 1, 3], "reg_lambda": [0, 1, 5], "scale_pos_weight": [1, ratio]},
        "catboost": {"iterations": [200, 400, 600], "depth": [4, 6, 8],
            "learning_rate": [0.03, 0.05, 0.1], "l2_leaf_reg": [1, 3, 5, 10],
            "random_strength": [0, 1, 3], "auto_class_weights": ["None", "Balanced"]},
        "logistic_baseline": logistic, "pca_logistic": logistic,
        "pca_random_forest": forest,
    }
    result = {"estimator__" + k: v for k, v in spaces[name].items()}
    if name.startswith("pca_"):
        result["pca__n_components"] = [0.9, 0.95, 0.99]
    return result


def configurations(name, y, count, seed=42):
    if count < 2:
        raise ValueError("A genuine search needs at least two configurations.")
    ratio = float((np.asarray(y) == 0).sum() / (np.asarray(y) == 1).sum())
    candidates = [{}] + list(ParameterSampler(search_space(name, ratio), n_iter=count - 1, random_state=seed))
    # Normalize NumPy scalar parameters into portable JSON values.
    return json.loads(json.dumps(candidates, default=lambda x: x.item()))


def run_search(data_dir=ROOT / "data/processed", out=ROOT / "results/checkpoint4", *,
               mode="standard", trials=None, names=MODEL_NAMES, jobs=4, seed=42):
    import importlib.metadata

    data_dir, out = Path(data_dir), Path(out)
    count = {"smoke": 3, "standard": 10, "full": 25}[mode] if trials is None else trials
    if count < 2 or jobs < 1:
        raise ValueError("Use at least two configurations and at least one estimator thread.")
    train = pd.read_parquet(data_dir / "train.parquet")
    validate_frame(train, "development training")
    split_only = {"row_hash", "issue_month"}.intersection(train.columns)
    if split_only:
        raise ValueError(f"Keep split-only metadata outside the predictor file: {sorted(split_only)}")
    parts = development_partitions(train, pd.read_parquet(data_dir / "issue_months.parquet"))
    fit, validation = parts["fit"], parts["validation"]
    candidates_by_name = {
        name: decision_tree_trials(fit, count) if name == "decision_tree"
        else configurations(name, fit.target, count, seed)
        for name in names
    }
    baseline_hash = _sha256(ROOT / "results/metrics.csv")
    key = {"train": _sha256(data_dir / "train.parquet"), "months": _sha256(data_dir / "issue_months.parquet"),
           "seed": seed, "mode": mode, "trials": count,
           "sources": {f: _sha256(ROOT / f) for f in (
               "src/models.py", "src/features.py", "src/tune.py", "src/temporal.py", "src/tree_pruning.py",
           )}}
    run_id = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    path = out / "tuning_trials.csv"
    existing = pd.read_csv(path).to_dict("records") if path.exists() else []
    if existing:
        previous = json.loads((out / "run.json").read_text(encoding="utf-8"))
        old = previous["configuration"]
        if any(old[k] != key[k] for k in ("train", "months", "seed", "mode", "trials")):
            raise ValueError("Incompatible existing search data/budget: choose another output directory.")
        for source in ("src/models.py", "src/features.py", "src/temporal.py", "src/tree_pruning.py"):
            if old["sources"].get(source) != key["sources"][source]:
                raise ValueError("Estimator/preprocessing/split source changed; choose another output directory.")
        for row in existing:
            if row["model"] not in names:
                continue
            expected = candidates_by_name[row["model"]][int(row["trial"])]
            if json.loads(row["parameters"]) != expected:
                raise ValueError("A previously attempted configuration changed; use another output directory.")
        # Workflow-only fixes may resume when actual prior configurations and data
        # match exactly. Preserve their experiment IDs and every completed record.
        run_id = existing[0]["run_id"]
    done = {(row["model"], int(row["trial"])) for row in existing}
    all_rows = existing
    out.mkdir(parents=True, exist_ok=True)
    timing_path = out / "experiment_timing.json"
    if not timing_path.exists():
        from datetime import datetime, timezone

        atomic_json(timing_path, {"started_utc": datetime.now(timezone.utc).isoformat(),
            "basis": "First search invocation; wall time includes pauses/resume and verification.", "finished_utc": None})
    summary_path = out / "tuning_summary.csv"
    summaries = pd.read_csv(summary_path).to_dict("records") if summary_path.exists() else []
    best_path = out / "best_params.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else {}
    started = perf_counter()
    split_summary = {}
    from .temporal import row_hashes

    for name, frame in parts.items():
        hashes = row_hashes(frame)
        split_summary[name] = {"rows": len(frame), "positive": int(frame.target.sum()),
            "negative": int((frame.target == 0).sum()), "default_rate": float(frame.target.mean()),
            "first_year": int(frame.issue_year.min()), "last_year": int(frame.issue_year.max()),
            "row_hash_sha256": hashlib.sha256(hashes.tobytes()).hexdigest()}
    atomic_json(out / "split_summary.json", split_summary)
    atomic_json(out / "run.json", {"run_id": run_id, "configuration": key, "initial_commit": subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(),
        "versions": {p: importlib.metadata.version(p) for p in PACKAGES},
        "python": sys.version, "platform": platform.platform(), "jobs": jobs,
        "baseline_metrics_sha256": baseline_hash})
    for name in names:
        candidates = candidates_by_name[name]
        for index, params in enumerate(candidates):
            if (name, index) in done:
                continue
            print(f"Tuning {name}: trial {index + 1}/{count}", flush=True)
            row = {"run_id": run_id, "model": name, "trial": index, "parameters": json.dumps(params, sort_keys=True),
                   "seed": seed, "train_rows": len(fit), "validation_rows": len(validation),
                   "status": "failed", "roc_auc": None, "pr_auc": None, "fit_seconds": None,
                   "predict_seconds": None, "error": "", "warnings": ""}
            begin = perf_counter()
            try:
                with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=jobs):
                    warnings.simplefilter("always")
                    pipeline = MODEL_REGISTRY[name](fit.target, n_jobs=jobs).set_params(**params)
                    row["fit_seconds"] = _fit(pipeline, name, fit)
                    stamp = perf_counter()
                    p = positive_probability(pipeline, validation.drop(columns="target"))
                    row["predict_seconds"] = perf_counter() - stamp
                    metrics = evaluate(validation.target, p)
                    row.update(roc_auc=metrics["roc_auc"], pr_auc=metrics["pr_auc"])
                    if metrics["roc_auc"] > 0.85:
                        raise ValueError("Validation AUC above 0.85 requires leakage investigation.")
                    row.update(roc_auc=metrics["roc_auc"], pr_auc=metrics["pr_auc"], status="complete",
                               warnings=" | ".join(sorted({str(w.message) for w in caught})))
                    del pipeline, p
            except Exception:
                row["error"] = traceback.format_exc()
            row["elapsed_seconds"] = perf_counter() - begin
            all_rows.append(row)
            atomic_csv(path, pd.DataFrame(all_rows))
            atomic_json(out / "tuning_failures.json", [r for r in all_rows if r["status"] != "complete"])
            if row["roc_auc"] is not None and row["roc_auc"] > 0.85:
                raise RuntimeError("Search stopped for leakage review; measured scores are preserved in the trial log.")
            gc.collect()
            print(f"  {row['status']} AUC={row['roc_auc']} elapsed={row['elapsed_seconds']:.1f}s", flush=True)
        rows = [r for r in all_rows if r["model"] == name and r["status"] == "complete"]
        if not rows:
            raise RuntimeError(f"No successful trials for {name}.")
        chosen = max(rows, key=lambda r: (r["roc_auc"], r["pr_auc"], -r["trial"]))
        best[name] = json.loads(chosen["parameters"])
        summaries = [r for r in summaries if r["model"] != name]
        summaries.append({"model": name, "attempted": len(candidates), "successful": len(rows),
                          "best_trial": chosen["trial"], "roc_auc": chosen["roc_auc"], "pr_auc": chosen["pr_auc"],
                          "parameters": chosen["parameters"], "train_rows": len(fit),
                          "elapsed_seconds": sum(r["elapsed_seconds"] for r in all_rows if r["model"] == name)})
        atomic_csv(out / "tuning_summary.csv", pd.DataFrame(summaries))
        atomic_json(out / "best_params.json", best)
    atomic_json(out / "runtime_summary.json", {"this_invocation_seconds": perf_counter() - started,
                "recorded_trial_seconds": sum(r["elapsed_seconds"] for r in all_rows),
                "mode": mode, "trials_per_model": count, "run_id": run_id})
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "standard", "full"], default="standard")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    output = args.output or ROOT / "results" / ("checkpoint4_smoke" if args.mode == "smoke" else "checkpoint4")
    run_search(args.data_dir, output, mode=args.mode, trials=args.trials, names=args.models, jobs=args.jobs, seed=args.seed)
