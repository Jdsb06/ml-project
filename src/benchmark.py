"""Reproducible chronological benchmark; run with ``python -m src.benchmark``.

Each model runs in a separate process so a slow fit can actually be stopped.
All predictive metrics and threshold selection live in src.evaluate.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from .data import SEED, _excluded, make_sample
from .evaluate import (
    METRIC_NAMES, append_metrics, classification_curves, evaluate,
    f1_optimal_threshold, threshold_report,
)
from .models import FAMILIES, MODEL_NAMES, MODEL_REGISTRY

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = (
    "numpy", "scipy", "pandas", "scikit-learn", "xgboost", "lightgbm", "catboost",
    "joblib", "pyarrow", "matplotlib", "nbclient", "nbformat", "ipykernel",
)


def validate_frame(frame, name):
    required = {"target", "issue_year"}
    if not required.issubset(frame):
        raise ValueError(f"{name} must contain {sorted(required)}.")
    if frame[list(required)].isna().any().any() or set(frame.target.unique()) != {0, 1}:
        raise ValueError(f"{name} needs nonmissing years and both binary outcomes.")
    years = pd.to_numeric(frame.issue_year, errors="raise")
    if not np.isfinite(years).all() or not (years == years.astype(int)).all():
        raise ValueError(f"{name} has invalid issue years.")
    excluded = [c for c in frame if _excluded(c) or c in {"loan_status", "issue_d"}]
    if excluded:
        raise ValueError(f"{name} contains excluded source fields: {excluded}")


def validation_split(train):
    """Use <=2014 for threshold-model fitting, 2015–2016 for validation."""
    validate_frame(train, "train")
    if not train.issue_year.le(2016).all():
        raise ValueError("Training data must contain only loans issued through 2016.")
    early = train.loc[train.issue_year.le(2014)].copy()
    validation = train.loc[train.issue_year.between(2015, 2016)].copy()
    for frame, name in ((early, "sub-train <=2014"), (validation, "validation 2015–2016")):
        validate_frame(frame, name)
    return early, validation


def assert_complete(metrics, expected=MODEL_NAMES):
    """Fail loudly on missing, duplicate, nonfinite, or suspicious results."""
    if metrics.model.duplicated().any() or set(metrics.model) != set(expected):
        raise AssertionError("metrics.csv must have exactly one row for each requested model.")
    metric_columns = list(METRIC_NAMES) + ["f1_opt", "precision_opt", "recall_opt"]
    values = metrics[metric_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise AssertionError("Metrics must be finite values in [0, 1].")
    if (metrics.roc_auc > 0.85).any():
        raise AssertionError("Test ROC-AUC exceeds 0.85; investigate leakage before continuing.")


def _fit(pipeline, name, frame):
    kwargs = {}
    if name in {"adaboost", "gradient_boosting"}:
        kwargs["estimator__sample_weight"] = compute_sample_weight("balanced", frame.target)
    started = perf_counter()
    pipeline.fit(frame.drop(columns="target"), frame.target, **kwargs)
    return perf_counter() - started


def run_worker(name, train_path, test_path, destination, *, sample_rows=0, n_jobs=4):
    """Fit a threshold model, freeze its threshold, and refit on the train set."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(train_path)
    early, validation = validation_split(train)
    original_train_rows, original_early_rows = len(train), len(early)
    if sample_rows:
        early = make_sample(early, sample_rows)
        train = make_sample(train, sample_rows)

    with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=n_jobs):
        warnings.simplefilter("always")
        print(f"{name}: fitting threshold model on {len(early):,} rows", flush=True)
        threshold_model = MODEL_REGISTRY[name](early.target, n_jobs=n_jobs)
        validation_fit_seconds = _fit(threshold_model, name, early)
        started = perf_counter()
        validation_probabilities = threshold_model.predict_proba(validation.drop(columns="target"))[:, 1]
        validation_predict_seconds = perf_counter() - started
        threshold = f1_optimal_threshold(validation.target, validation_probabilities)
        validation_metrics = evaluate(validation.target, validation_probabilities, threshold)
        del threshold_model

        print(f"{name}: refitting final pipeline on {len(train):,} rows", flush=True)
        pipeline = MODEL_REGISTRY[name](train.target, n_jobs=n_jobs)
        fit_seconds = _fit(pipeline, name, train)
        # Only after threshold selection and final fit do we load/predict test data.
        test = pd.read_parquet(test_path)
        validate_frame(test, "test")
        if not test.issue_year.gt(2016).all():
            raise ValueError("Test data must contain only loans issued after 2016.")
        if set(train.columns) != set(test.columns):
            raise ValueError("Train and test schemas differ.")
        started = perf_counter()
        probabilities = pipeline.predict_proba(test.drop(columns="target"))[:, 1]
        predict_seconds = perf_counter() - started
        default = threshold_report(test.target, probabilities, 0.5)
        optimal = threshold_report(test.target, probabilities, threshold)
        train_metrics = evaluate(train.target, pipeline.predict_proba(train.drop(columns="target"))[:, 1])
        if default["roc_auc"] > 0.85:
            from .audit import single_feature_auc

            single_feature_auc(
                test.drop(columns="target"), test.target,
                X_train=train.drop(columns="target"), y_train=train.target,
            ).to_csv(destination / "leakage_candidates.csv", index=False)
            raise AssertionError(
                f"{name}: test AUC {default['roc_auc']:.6f} exceeds 0.85. "
                f"Stopped for leakage review; see {destination / 'leakage_candidates.csv'}."
            )
        model_path = destination / f"{name}.joblib"
        joblib.dump(pipeline, model_path, compress=3)

    prep = pipeline.named_steps["preprocessor"]
    pca = pipeline.named_steps.get("pca")
    warning_messages = sorted({f"{type(w.message).__name__}: {w.message}" for w in captured})
    row = {
        "model": name, "train_seconds": fit_seconds, "inference_seconds": predict_seconds,
        **{key: default[key] for key in METRIC_NAMES},
        "family": FAMILIES[name], "is_reference_baseline": name == "logistic_baseline",
        "threshold_default": 0.5, "threshold_opt": threshold,
        **{f"{key}_opt": optimal[key] for key in ("f1", "precision", "recall")},
        **{f"{key}_{suffix}": report[key]
           for suffix, report in (("default", default), ("opt", optimal))
           for key in ("tn", "fp", "fn", "tp")},
        "train_roc_auc": train_metrics["roc_auc"],
        "train_test_auc_gap": train_metrics["roc_auc"] - default["roc_auc"],
        "validation_roc_auc": validation_metrics["roc_auc"],
        "validation_f1_opt": validation_metrics["f1"],
        "validation_fit_seconds": validation_fit_seconds,
        "validation_predict_seconds": validation_predict_seconds,
        "total_fit_seconds": validation_fit_seconds + fit_seconds,
        "model_bytes": model_path.stat().st_size,
        "train_rows": len(train), "available_train_rows": original_train_rows,
        "subtrain_rows": len(early), "available_subtrain_rows": original_early_rows,
        "validation_rows": len(validation), "test_rows": len(test),
        "subsampled": len(train) < original_train_rows or len(early) < original_early_rows,
        "encoded_features": len(prep.get_feature_names_out()),
        "pca_components": int(pca.n_components_) if pca else 0,
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()) if pca else 0.0,
        "warnings": " | ".join(warning_messages),
        "convergence_warning": any(issubclass(w.category, ConvergenceWarning) for w in captured),
    }
    (destination / "row.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    (destination / "parameters.json").write_text(
        json.dumps(pipeline.get_params(deep=True), default=str, indent=2), encoding="utf-8",
    )
    np.savez_compressed(destination / "predictions.npz", y_true=test.target.to_numpy(), probabilities=probabilities)
    print(f"{name}: test ROC-AUC={default['roc_auc']:.4f}, fit={fit_seconds:.1f}s", flush=True)
    return row


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _markdown_table(frame):
    """Small Markdown table without an extra tabulate dependency."""
    formatted = frame.copy()
    for column in formatted.select_dtypes(include="float"):
        formatted[column] = formatted[column].map(lambda value: f"{value:.4f}")
    return "\n".join([
        "| " + " | ".join(formatted.columns) + " |",
        "| " + " | ".join("---" for _ in formatted.columns) + " |",
        *["| " + " | ".join(map(str, row)) + " |" for row in formatted.itertuples(index=False, name=None)],
    ])


def write_interpretation(metrics, path):
    """Generate family paragraphs from actual results, including negative findings."""
    rows = metrics.set_index("model")
    sections = ["# Checkpoint 3: model benchmarking", "", "All values below come from this run.", ""]
    if "decision_tree" in rows.index:
        r = rows.loc["decision_tree"]
        sections += [
            f"**Decision Tree.** Test ROC-AUC is {r.roc_auc:.4f}, versus training ROC-AUC "
            f"{r.train_roc_auc:.4f} (gap {r.train_test_auc_gap:+.4f}). A positive gap is consistent "
            "with overfitting and cohort shift, rather than proving either cause alone. Depth 8 "
            "and a minimum of 50 samples per leaf constrain this interpretable baseline.", "",
        ]
    if "random_forest" in rows.index:
        r = rows.loc["random_forest"]
        comparison = ""
        if "decision_tree" in rows.index:
            comparison = f" Its AUC difference from the single tree is {r.roc_auc - rows.loc['decision_tree'].roc_auc:+.4f}."
        sections += [
            f"**Random Forest.** Test ROC-AUC is {r.roc_auc:.4f}, PR-AUC {r.pr_auc:.4f}, "
            f"and the train/test AUC gap is {r.train_test_auc_gap:+.4f}.{comparison} Averaging "
            "trees reduces variance, while balanced bootstrap weights emphasize defaults. "
            f"The final fit takes {r.train_seconds:.2f} seconds and the saved pipeline uses {r.model_bytes / 2**20:.2f} MiB.", "",
        ]
    boosting = metrics.loc[metrics.family.eq("Boosting")].sort_values("roc_auc", ascending=False)
    if len(boosting):
        best = boosting.iloc[0]
        comparison = ""
        if "random_forest" in rows.index:
            comparison = f" Its AUC difference from Random Forest is {best.roc_auc - rows.loc['random_forest'].roc_auc:+.4f}."
        details = "; ".join(f"{r.model}: {r.roc_auc:.4f}" for r in boosting.itertuples())
        sections += [
            f"**Boosting.** Test ROC-AUCs are {details}. The strongest boosting result is "
            f"{best.model} ({best.roc_auc:.4f}).{comparison} Sequential corrections can capture "
            "nonlinear risk interactions efficiently; the measured differences determine whether "
            "that advantage materializes here. AdaBoost reweights errors; sklearn Gradient Boosting, "
            "XGBoost, LightGBM and CatBoost fit additive loss-reducing trees. All receive imbalance "
            "weights; CatBoost uses the shared encoded features for comparability rather than its native category handling.", "",
        ]
    pca_rows = metrics.loc[metrics.family.eq("PCA")]
    if len(pca_rows):
        details = []
        for r in pca_rows.itertuples():
            base = "logistic_baseline" if r.model == "pca_logistic" else "random_forest"
            difference = f", AUC change {r.roc_auc - rows.loc[base].roc_auc:+.4f} versus {base}" if base in rows.index else ""
            details.append(
                f"{r.model} retains {r.pca_components}/{r.encoded_features} components/features "
                f"({r.pca_explained_variance:.2%} variance), AUC {r.roc_auc:.4f}{difference}"
            )
        sections += [
            "**PCA.** " + "; ".join(details) + ". PCA preserves variance rather than default separation, "
            "so removing low-variance directions can remove useful signal. Rotations may also make "
            "axis-aligned tree splits less effective. Numeric values are scaled; dummy variables and "
            "frequency encodings retain the Checkpoint 2 scales. The transforms add fit cost and make "
            "individual components harder to explain.", "",
        ]
    if "logistic_baseline" in rows.index:
        r = rows.loc["logistic_baseline"]
        sections += [
            f"**Reference Logistic Regression.** The scaled linear baseline has test ROC-AUC "
            f"{r.roc_auc:.4f}, PR-AUC {r.pr_auc:.4f}, and Brier score {r.brier:.4f}. "
            "It provides a simple reference for nonlinear ensembles and the PCA comparison; "
            "it is not counted as a required rubric model.", "",
        ]
    sections += [
        "Thresholds maximize F1 on 2015–2016 predictions from a pipeline fitted through 2014. "
        "Those thresholds are frozen before refitting on all training years through 2016. "
        "A refit may change probability calibration, so the chosen threshold need not maximize "
        "F1 for the refitted model. Neither test labels nor test metrics select thresholds or hyperparameters.", "",
        "PR-AUC means average precision. Class 1 is default. Brier is lower-is-better. "
        "Class weighting can distort probability calibration; compare Brier as well as ranking scores. "
        "These resolved-loan cohorts have different outcome observation windows; results do not establish "
        "production performance on all issued loans.", "",
        "## Runtime and warnings", "",
    ]
    for r in metrics.itertuples():
        sections.append(
            f"- {r.model}: final fit {r.train_seconds:.2f}s; validation fit {r.validation_fit_seconds:.2f}s; "
            f"test prediction {r.inference_seconds:.2f}s; pipeline {r.model_bytes / 2**20:.2f} MiB; "
            f"training rows {r.train_rows}/{r.available_train_rows}; subsampled={r.subsampled}; "
            f"timed-out attempt cost {r.timeout_seconds:.2f}s. Warnings: {r.warnings or 'none'}."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sections) + "\n", encoding="utf-8")


def write_figures(metrics, predictions, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    ordered = metrics.sort_values("roc_auc", ascending=False)
    columns = ["model", *METRIC_NAMES, "f1_opt", "train_seconds", "inference_seconds", "model_bytes"]
    comparison = ordered[columns]
    comparison.to_csv(output_dir / "comparison.csv", index=False)
    (output_dir / "comparison.md").write_text(_markdown_table(comparison) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(14, 5.5))
    x = np.arange(len(ordered))
    for offset, (column, label) in enumerate((("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC (AP)"), ("f1_opt", "F1 at validation threshold"))):
        ax.bar(x + (offset - 1) * 0.25, ordered[column], width=0.25, label=label)
    ax.set(xticks=x, xticklabels=ordered.model, ylim=(0, 1), ylabel="Test score", title="Loan default benchmark · chronological test after 2016")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.14))
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    for kind in ("roc", "pr"):
        fig, ax = plt.subplots(figsize=(10, 7))
        for r in ordered.itertuples():
            with np.load(predictions[r.model]) as saved:
                y, scores = saved["y_true"], saved["probabilities"]
            curves = classification_curves(y, scores)
            x_key, y_key = ("fpr", "tpr") if kind == "roc" else ("recall", "precision")
            score = r.roc_auc if kind == "roc" else r.pr_auc
            ax.plot(curves[x_key], curves[y_key], label=f"{r.model} ({score:.4f})", linewidth=1.6)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random ranking")
            ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves · test after 2016")
        else:
            ax.axhline(np.mean(y), color="black", linestyle="--", alpha=0.5, label=f"Test prevalence ({np.mean(y):.4f})")
            ax.set(xlabel="Recall (default)", ylabel="Precision (default)", title="Precision–recall curves · test after 2016 (legend: AP)")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(output_dir / f"{kind}_curves.png", dpi=170, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(len(ordered), 2, figsize=(8, 2.5 * len(ordered)), squeeze=False)
    for row, r in enumerate(ordered.itertuples()):
        for col, suffix in enumerate(("default", "opt")):
            matrix = np.array([[getattr(r, f"tn_{suffix}"), getattr(r, f"fp_{suffix}")],
                               [getattr(r, f"fn_{suffix}"), getattr(r, f"tp_{suffix}")]])
            ax = axes[row, col]
            ax.imshow(matrix, cmap="Blues")
            for (i, j), count in np.ndenumerate(matrix):
                ax.text(j, i, f"{count:,}", ha="center", va="center", color="white" if count > matrix.max() / 2 else "black")
            threshold = 0.5 if suffix == "default" else r.threshold_opt
            ax.set(title=f"{r.model} · t={threshold:.4f}", xticks=[0, 1], yticks=[0, 1],
                   xticklabels=["Paid", "Default"], yticklabels=["Paid", "Default"], xlabel="Predicted", ylabel="Actual")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    cells = comparison.copy()
    cells["model_MiB"] = cells.pop("model_bytes") / 2**20
    for c in cells.select_dtypes(include="float"):
        cells[c] = cells[c].map(lambda v: f"{v:.4f}")
    fig, ax = plt.subplots(figsize=(19, max(3, 0.45 * (len(cells) + 2))))
    ax.axis("off")
    table = ax.table(cellText=cells.values, colLabels=cells.columns, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.7)
    table.auto_set_column_width(list(range(len(cells.columns))))
    fig.savefig(output_dir / "comparison_table.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_benchmark(data_dir=ROOT / "data/processed", output_root=ROOT, *, full_data=False,
                  max_seconds=900, quick_rows=50_000, n_jobs=4, model_names=MODEL_NAMES):
    """Run all models, then publish a complete metric CSV and reproducibility record.

    `full_data=True` disables per-model fallback. Increase `max_seconds` for
    Checkpoint 4 if full-data fitting exceeds the quick-v1 budget.
    """
    data_dir, output_root = Path(data_dir).resolve(), Path(output_root).resolve()
    model_names = tuple(model_names)
    if not model_names or len(set(model_names)) != len(model_names) or not set(model_names).issubset(MODEL_NAMES):
        raise ValueError("Supply distinct registered model names.")
    if min(max_seconds, quick_rows, n_jobs) <= 0:
        raise ValueError("Runtime, sample size and worker threads must be positive.")
    train_path, test_path = data_dir / "train.parquet", data_dir / "test.parquet"
    for path in (train_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Supply the real Checkpoint 1 Parquet files or run "
                "python -m src.data --raw data/raw/accepted_2007_to_2018Q4.csv --out data/processed/sample.parquet. "
                "No benchmark results have been fabricated."
            )
    train = pd.read_parquet(train_path)
    early, validation = validation_split(train)
    run_base = output_root / ".benchmark_runs"
    run_base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run_", dir=run_base))
    started = perf_counter()
    manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED,
        "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
        "cpu_count": os.cpu_count(), "threads_per_model": n_jobs,
        "versions": {package: importlib.metadata.version(package) for package in PACKAGES},
        "data": {"train": {"path": str(train_path), "sha256": _sha256(train_path)},
                 "test": {"path": str(test_path), "sha256": _sha256(test_path)}},
        "train_rows": len(train), "subtrain_rows": len(early), "validation_rows": len(validation),
        "protocol": "fit <=2014; choose F1 threshold on 2015–2016; refit <=2016; report >2016 once",
        "full_data": full_data, "max_seconds_per_attempt": max_seconds, "fallback_rows": quick_rows,
        "models": list(model_names), "status": "running", "work_directory": str(work),
        "source_sha256": {f"src/{p.name}": _sha256(p) for p in (ROOT / "src").glob("*.py")},
    }
    preparation = data_dir / "dataset_manifest.json"
    if preparation.is_file():
        manifest["dataset_preparation"] = json.loads(preparation.read_text(encoding="utf-8"))
    del train, early, validation
    manifest_path = work / "run.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rows, prediction_paths = [], {}
    try:
        for name in model_names:
            timed_out_seconds = 0.0
            attempts = [0] if full_data else [0, quick_rows]
            for sample_rows in attempts:
                dest = work / name / ("full" if sample_rows == 0 else "fallback")
                dest.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, "-m", "src.benchmark", "--worker", name,
                           "--data-dir", str(data_dir), "--destination", str(dest),
                           "--sample-rows", str(sample_rows), "--n-jobs", str(n_jobs)]
                env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONHASHSEED": str(SEED),
                       "OMP_NUM_THREADS": str(n_jobs), "OPENBLAS_NUM_THREADS": str(n_jobs),
                       "MKL_NUM_THREADS": str(n_jobs), "MPLCONFIGDIR": str(work / "matplotlib")}
                label = "all training rows" if not sample_rows else f"fallback cap {sample_rows:,}"
                print(f"Starting {name} ({label}); log: {dest / 'worker.log'}", flush=True)
                attempt_start = perf_counter()
                with (dest / "worker.log").open("w", encoding="utf-8") as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    try:
                        process.wait(timeout=max_seconds)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                        timed_out_seconds += perf_counter() - attempt_start
                        if full_data or sample_rows:
                            raise TimeoutError(f"{name} exceeded {max_seconds}s. See {dest / 'worker.log'}.")
                        print(f"{name} exceeded {max_seconds}s; retrying ONLY this model with a training cap.", flush=True)
                        continue
                    except BaseException:
                        process.kill()
                        process.wait()
                        raise
                if process.returncode:
                    raise RuntimeError(f"{name} failed. Inspect {dest / 'worker.log'}:\n{(dest / 'worker.log').read_text(encoding='utf-8')[-6000:]}")
                row = json.loads((dest / "row.json").read_text(encoding="utf-8"))
                row.update(timeout_seconds=timed_out_seconds, attempt_wall_seconds=perf_counter() - attempt_start)
                row["total_model_wall_seconds"] = row["attempt_wall_seconds"] + timed_out_seconds
                rows.append(row)
                prediction_paths[name] = dest / "predictions.npz"
                print(f"Finished {name}: AUC {row['roc_auc']:.4f}; final fit {row['train_seconds']:.2f}s; subsampled={row['subsampled']}", flush=True)
                break

        metrics = pd.DataFrame(rows)
        assert_complete(metrics, model_names)
        pending_csv = work / "metrics.csv"
        standard = {"model", "train_seconds", "inference_seconds", *METRIC_NAMES}
        for row in rows:
            append_metrics(row["model"], row, row["train_seconds"], row["inference_seconds"],
                           pending_csv, extra={k: v for k, v in row.items() if k not in standard})
        # Build every deliverable before replacing the published summary.
        publish = work / "publish"
        figures = publish / "figures/benchmark"
        write_figures(metrics, prediction_paths, figures)
        write_interpretation(metrics, publish / "docs/BENCHMARK.md")
        results = publish / "results"
        results.mkdir(parents=True, exist_ok=True)
        published = output_root / "results/metrics.csv"
        if published.exists():
            backup = work / "previous_metrics.csv"
            backup.write_bytes(published.read_bytes())
        # Retain fitted pipelines and exact predictions for efficiency/explainability work.
        artifacts = publish / "models/benchmark"
        artifacts.mkdir(parents=True, exist_ok=True)
        saved_predictions = results / "predictions"
        saved_predictions.mkdir(parents=True, exist_ok=True)
        import shutil

        for name in model_names:
            dest = prediction_paths[name].parent
            shutil.copy2(dest / f"{name}.joblib", artifacts / f"{name}.joblib")
            shutil.copy2(dest / "parameters.json", artifacts / f"{name}.parameters.json")
            shutil.copy2(dest / "predictions.npz", saved_predictions / f"{name}.npz")
        manifest.update(status="complete", elapsed_seconds=perf_counter() - started,
                        finished_utc=datetime.now(timezone.utc).isoformat(), rows=rows,
                        parameters={name: json.loads((prediction_paths[name].parent / "parameters.json").read_text(encoding="utf-8"))
                                    for name in model_names})
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (results / "benchmark_run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
        (results / "benchmark_environment.txt").write_text(freeze.stdout, encoding="utf-8")
        for source in publish.rglob("*"):
            if source.is_file():
                target = output_root / source.relative_to(publish)
                target.parent.mkdir(parents=True, exist_ok=True)
                source.replace(target)
        # The complete CSV is the final publication step, after every artifact exists.
        published.parent.mkdir(parents=True, exist_ok=True)
        pending_csv.replace(published)
        return pd.read_csv(published)
    except BaseException as error:
        manifest.update(status="failed", error=str(error), completed_rows=rows)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--full-data", action="store_true", help="Disable timeout subsampling for Checkpoint 4")
    parser.add_argument("--max-seconds", type=float, default=900)
    parser.add_argument("--quick-rows", type=int, default=50_000)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--worker", choices=MODEL_NAMES, help=argparse.SUPPRESS)
    parser.add_argument("--destination", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--sample-rows", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(args.worker, args.data_dir / "train.parquet", args.data_dir / "test.parquet",
                   args.destination, sample_rows=args.sample_rows, n_jobs=args.n_jobs)
    else:
        metrics = run_benchmark(args.data_dir, args.output_root, full_data=args.full_data,
                                max_seconds=args.max_seconds, quick_rows=args.quick_rows, n_jobs=args.n_jobs)
        print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
