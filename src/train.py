"""Prepare final benchmark artifacts and score tables for the cost notebook and app."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .benchmark import _sha256
from .data import SEED, row_hashes, time_split
from .evaluate import METRIC_NAMES, append_metrics, evaluate
from .features import linear_preprocessor, tree_preprocessor
from .models import MODEL_NAMES
from .temporal import development_partitions

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_YEAR = 2016
LEAKAGE_ALERT_AUC = 0.85


def model_specs(jobs):
    """Declare the fixed benchmark settings and the preprocessing each model needs."""
    return [
        ("logistic", "Logistic regression", "linear", [
            ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]),
        ("pca_logistic", "PCA + logistic regression", "linear", [
            ("pca", PCA(n_components=0.90, svd_solver="full", random_state=SEED)),
            ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]),
        ("decision_tree", "Decision tree", "tree", [
            ("model", DecisionTreeClassifier(max_depth=6, min_samples_leaf=100, random_state=SEED)),
        ]),
        ("random_forest", "Random forest", "tree", [
            ("model", RandomForestClassifier(
                n_estimators=100, max_depth=12, min_samples_leaf=25, n_jobs=jobs, random_state=SEED,
            )),
        ]),
        ("adaboost", "AdaBoost", "tree", [
            ("model", AdaBoostClassifier(n_estimators=75, learning_rate=0.5, random_state=SEED)),
        ]),
        ("gradient_boosting", "Gradient boosting", "tree", [
            ("model", GradientBoostingClassifier(
                n_estimators=100, max_depth=2, subsample=0.65, max_features=0.65, random_state=SEED,
            )),
        ]),
        ("xgboost", "XGBoost", "tree", [
            ("model", XGBClassifier(
                n_estimators=180, max_depth=4, learning_rate=0.05, tree_method="hist",
                subsample=0.85, colsample_bytree=0.85, n_jobs=jobs, random_state=SEED,
            )),
        ]),
        ("lightgbm", "LightGBM (extra)", "tree", [
            ("model", LGBMClassifier(
                n_estimators=180, num_leaves=15, learning_rate=0.05, colsample_bytree=0.85,
                verbosity=-1, n_jobs=jobs, random_state=SEED,
            )),
        ]),
        ("catboost", "CatBoost (extra)", "tree", [
            ("model", CatBoostClassifier(
                iterations=220, depth=5, learning_rate=0.05, thread_count=jobs, random_seed=SEED,
                verbose=False, allow_writing_files=False,
            )),
        ]),
    ]


def load_cohorts(root=ROOT):
    """Read the fixed split and hold out its last training year for policy selection."""
    processed = root / "data" / "processed"
    train = pd.read_parquet(processed / "train.parquet")
    test = pd.read_parquet(processed / "test.parquet")
    fit, validation = time_split(train, cutoff_year=VALIDATION_YEAR - 1)
    if not validation["issue_year"].eq(VALIDATION_YEAR).all() or not test["issue_year"].gt(VALIDATION_YEAR).all():
        raise ValueError("Regenerate the fixed splits with python -m src.data before fitting.")
    if any(part["target"].nunique() != 2 for part in (fit, validation, test)):
        raise ValueError("Fit, validation, and test must each contain both target classes.")
    return fit, validation, test


def train_models(root=ROOT, jobs=2):
    """Reproduce the historical fixed-model Checkpoint 6 experiment."""
    fit, validation, test = load_cohorts(root)
    x_fit, y_fit = fit.drop(columns="target"), fit["target"]
    x_validation, x_test = (part.drop(columns="target") for part in (validation, test))
    scores = {name: part[["target", "grade"]].copy() for name, part in
              (("validation", validation), ("test", test))}
    model_dir = root / "models"
    results_dir = root / "results"
    model_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    specs = model_specs(jobs)
    registry = {
        "fit_through_year": VALIDATION_YEAR - 1,
        "validation_year": VALIDATION_YEAR,
        "models": {},
    }

    with TemporaryDirectory(prefix=".training-", dir=model_dir) as stage_name:
        stage = Path(stage_name)
        for kind, builder in (("linear", linear_preprocessor), ("tree", tree_preprocessor)):
            started = perf_counter()
            preprocessor = builder()
            x_encoded = preprocessor.fit_transform(x_fit)
            prep_seconds = perf_counter() - started

            for model_id, label, required_prep, steps in specs:
                if required_prep != kind:
                    continue
                estimator = Pipeline(steps)
                started = perf_counter()
                estimator.fit(x_encoded, y_fit)
                train_seconds = prep_seconds + perf_counter() - started
                pipeline = Pipeline([("preprocess", preprocessor), *estimator.steps])

                val_probabilities = pipeline.predict_proba(x_validation)[:, 1]
                started = perf_counter()
                test_probabilities = pipeline.predict_proba(x_test)[:, 1]
                inference_seconds = perf_counter() - started
                val_metrics = evaluate(validation["target"], val_probabilities)
                test_metrics = evaluate(test["target"], test_probabilities)
                if max(val_metrics["roc_auc"], test_metrics["roc_auc"]) > LEAKAGE_ALERT_AUC:
                    raise RuntimeError(f"{label} exceeded ROC-AUC {LEAKAGE_ALERT_AUC}. Audit feature timing before continuing.")

                file = f"{model_id}.joblib"
                joblib.dump(pipeline, stage / file, compress=3)
                scores["validation"][model_id] = val_probabilities
                scores["test"][model_id] = test_probabilities
                registry["models"][model_id] = {
                    "label": label, "file": file, "validation_roc_auc": val_metrics["roc_auc"],
                    "test_metrics": test_metrics,
                    "train_seconds": train_seconds, "inference_seconds": inference_seconds,
                }
                print(f"{label:29s} validation ROC-AUC {val_metrics['roc_auc']:.4f} "
                      f"| test ROC-AUC {test_metrics['roc_auc']:.4f}", flush=True)
            del x_encoded

        ranking = sorted(registry["models"], key=lambda key: -registry["models"][key]["validation_roc_auc"])
        registry["default_model"] = ranking[0]
        # Write only complete scoring runs. The registry is the last file published.
        for name, frame in scores.items():
            frame.to_parquet(stage / f"{name}_scores.parquet", index=False)
        (stage / "app_model_registry.json").write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
        for model_id, model in registry["models"].items():
            (stage / model["file"]).replace(model_dir / model["file"])
        for name in scores:
            (stage / f"{name}_scores.parquet").replace(results_dir / f"{name}_scores.parquet")
        app_metrics_path = results_dir / "app_metrics.csv"
        if app_metrics_path.exists():
            app_metrics_path.unlink()
        for model_id, model in registry["models"].items():
            append_metrics(model_id, model["test_metrics"], model["train_seconds"],
                           model["inference_seconds"], app_metrics_path)
        (stage / "app_model_registry.json").replace(model_dir / "app_model_registry.json")
    return registry


def _aligned_probabilities(path, hashes, target):
    with np.load(path) as stored:
        if not np.array_equal(stored["row_hash"], hashes) or not np.array_equal(stored["y_true"], target):
            raise ValueError(f"Saved scores do not match the current ordered cohort: {path}")
        return stored["probabilities"]


def publish_final_models(root=ROOT, checkpoint=None):
    """Project the canonical registry and its frozen scores into the app's input files."""
    root = Path(root)
    model_dir, results_dir = root / "models", root / "results"
    checkpoint = Path(checkpoint) if checkpoint is not None else results_dir / "checkpoint4"
    canonical = json.loads((model_dir / "model_registry.json").read_text(encoding="utf-8"))
    ids = {entry["model_id"] for entry in canonical["models"]}
    if len(ids) != len(MODEL_NAMES) + 10 or not set(MODEL_NAMES).issubset(ids):
        raise ValueError("Complete the final benchmark before publishing the app registry.")
    data_dir = root / "data/processed"
    train, test = (pd.read_parquet(data_dir / f"{part}.parquet") for part in ("train", "test"))
    selection = development_partitions(train, pd.read_parquet(data_dir / "issue_months.parquet"))["selection"]
    selection_hash, test_hash = row_hashes(selection), row_hashes(test)
    records = {}
    validation_scores, test_scores = {}, {}
    for entry in canonical["models"]:
        model_id = entry["model_id"]
        artifact = root / entry["artifact_path"]
        if artifact.stat().st_size != entry["model_bytes"] or _sha256(artifact) != entry["artifact_sha256"]:
            raise ValueError(f"Benchmark artifact file does not match the registry: {model_id}")
        validation = entry["validation_metrics"]
        final = entry["test_metrics"]
        predictions = checkpoint / "predictions"
        validation_scores[model_id] = _aligned_probabilities(
            predictions / f"{validation['model_id']}.development.npz", selection_hash, selection.target,
        )
        test_scores[model_id] = _aligned_probabilities(
            predictions / f"{model_id}.test.npz", test_hash, test.target,
        )
        measured = evaluate(test.target, test_scores[model_id])
        if not all(np.isclose(measured[key], final[key], atol=1e-10, rtol=0) for key in METRIC_NAMES):
            raise ValueError(f"Saved predictions do not reproduce benchmark metrics: {model_id}")
        validation_auc = evaluate(selection.target, validation_scores[model_id])["roc_auc"]
        if not np.isclose(validation_auc, validation["roc_auc"], atol=1e-10, rtol=0):
            raise ValueError(f"Saved development predictions disagree with the registry: {model_id}")
        records[model_id] = {
            "file": artifact.relative_to(model_dir).as_posix(), "label": entry["display_name"],
            "source_model": entry["source_model"], "artifact_sha256": entry["artifact_sha256"],
            "validation_roc_auc": validation_auc, "test_metrics": measured,
            "train_seconds": final["fit_seconds"], "inference_seconds": final["inference_seconds"],
            "threshold_transfer": entry["experiment"] == "tuned",
            "calibration_method": entry["calibration_method"],
        }
    registry = {
        "models": records, "default_model": canonical["selected_model"],
        "fit_through_year": 2015, "validation_year": 2016, "validation_label": "July–December 2016",
    }
    if registry["default_model"] not in records:
        raise ValueError("Complete the final benchmark before publishing the app registry.")
    with TemporaryDirectory(prefix=".training-", dir=model_dir) as staging:
        stage = Path(staging)
        for name, frame, scores in (("validation", selection, validation_scores), ("test", test, test_scores)):
            combined = frame[["target", "grade"]].assign(**scores)
            combined.to_parquet(stage / f"{name}_scores.parquet", index=False)
        registry_name = "app_model_registry.json"
        (stage / registry_name).write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
        for model_id, model in records.items():
            append_metrics(model_id, model["test_metrics"], model["train_seconds"],
                           model["inference_seconds"], stage / "app_metrics.csv")
        for name in ("validation_scores.parquet", "test_scores.parquet", "app_metrics.csv"):
            (stage / name).replace(results_dir / name)
        (stage / registry_name).replace(model_dir / registry_name)
    print(f"Published {len(records)} final benchmark artifacts for the app. Default: {registry['default_model']}")
    return registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2, help="Worker threads per model")
    parser.add_argument("--checkpoint", type=Path, help="Directory for the final benchmark results")
    parser.add_argument("--legacy-fixed-models", action="store_true", help="Reproduce the Checkpoint 6 fixed-model run")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least one")
    with threadpool_limits(limits=args.jobs):
        if args.legacy_fixed_models:
            train_models(jobs=args.jobs)
        else:
            publish_final_models(checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
