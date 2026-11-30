"""Synthetic checks test behavior; they never publish project benchmark results."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.benchmark import assert_complete, run_worker, validation_split
from src.evaluate import append_metrics, evaluate, f1_optimal_threshold, threshold_report
from src.models import MODEL_NAMES, MODEL_REGISTRY


@pytest.fixture
def chronological_loans():
    rng = np.random.RandomState(42)
    n = 500
    return pd.DataFrame({
        "issue_year": np.repeat([2013, 2014, 2015, 2016, 2017], n // 5),
        # Outcomes are deliberately independent of inputs, for a leakage-safe smoke test.
        "target": np.tile([0, 0, 0, 1, 1], n // 5),
        "loan_amnt": rng.uniform(1000, 35000, n),
        "annual_inc": rng.lognormal(11, 0.5, n),
        "dti": rng.uniform(0, 40, n),
        "int_rate": rng.uniform(6, 26, n),
        "term": rng.choice(["36 months", "60 months"], n),
        "home_ownership": rng.choice(["RENT", "OWN", "MORTGAGE"], n),
        "zip_code": rng.choice(["001xx", "002xx", "003xx"], n),
        "earliest_cr_line": rng.choice(["Jan-1990", "Jun-2002", "May-2005"], n),
    })


def test_time_validation_is_disjoint_and_early_only(chronological_loans):
    train = chronological_loans.query("issue_year <= 2016")
    early, validation = validation_split(train)
    assert early.issue_year.max() <= 2014
    assert validation.issue_year.min() == 2015
    assert validation.issue_year.max() == 2016
    assert early.index.intersection(validation.index).empty
    assert len(early) + len(validation) == len(train)
    with pytest.raises(ValueError, match="through 2016"):
        validation_split(chronological_loans)
    with pytest.raises(ValueError, match="excluded source"):
        validation_split(train.assign(recoveries=1))


def test_validation_threshold_matches_exhaustive_shared_f1():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.05, 0.4, 0.35, 0.8, 0.5, 0.7])
    threshold = f1_optimal_threshold(y, p)
    candidates = [(evaluate(y, p, t)["f1"], t) for t in np.unique(p)]
    assert threshold == max(candidates)[1]
    report = threshold_report(y, p, threshold)
    assert sum(report[key] for key in ("tn", "fp", "fn", "tp")) == len(y)
    with pytest.raises(ValueError, match="finite"):
        f1_optimal_threshold(y, [np.nan] * len(y))


def test_csv_schema_mismatch_does_not_corrupt_previous_rows(tmp_path):
    path = tmp_path / "metrics.csv"
    metrics = evaluate([0, 1], [0.2, 0.8])
    append_metrics("first", metrics, 1, 1, path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="schema"):
        append_metrics("second", metrics, 1, 1, path, extra={"model_bytes": 123})
    assert path.read_bytes() == before


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_fits_serializes_and_reports_real_metrics(name, chronological_loans, tmp_path):
    train = chronological_loans.query("issue_year <= 2016")
    test = chronological_loans.query("issue_year > 2016")
    train_path, test_path = tmp_path / "train.parquet", tmp_path / "test.parquet"
    train.to_parquet(train_path, index=False)
    test.to_parquet(test_path, index=False)
    dest = tmp_path / name
    row = run_worker(name, train_path, test_path, dest, n_jobs=1)
    assert row["train_rows"] == len(train)
    assert row["subtrain_rows"] == 200 and row["validation_rows"] == 200
    assert not row["subsampled"]
    assert row["model_bytes"] == (dest / f"{name}.joblib").stat().st_size
    pipeline = joblib.load(dest / f"{name}.joblib")
    with np.load(dest / "predictions.npz") as saved:
        np.testing.assert_allclose(
            pipeline.predict_proba(test.drop(columns="target"))[:, 1], saved["probabilities"],
        )
        report = evaluate(saved["y_true"], saved["probabilities"])
        for key, value in report.items():
            assert row[key] == pytest.approx(value)
    assert 0 <= row["roc_auc"] <= 0.85
    for suffix in ("default", "opt"):
        assert sum(row[f"{key}_{suffix}"] for key in ("tn", "fp", "fn", "tp")) == len(test)
    # Recreate threshold independently using ONLY chronological training partitions.
    early, validation = validation_split(train)
    threshold_model = MODEL_REGISTRY[name](early.target, n_jobs=1)
    from src.benchmark import _fit

    _fit(threshold_model, name, early)
    expected = f1_optimal_threshold(
        validation.target, threshold_model.predict_proba(validation.drop(columns="target"))[:, 1],
    )
    assert row["threshold_opt"] == expected
    assert json.loads((dest / "row.json").read_text())["model"] == name
    if name.startswith("pca_"):
        assert row["pca_components"] <= row["encoded_features"]
        assert 0.95 <= row["pca_explained_variance"] <= 1.000001


def test_complete_metrics_rejects_leakage_duplicates_and_missing_models():
    metrics = pd.DataFrame([
        {"model": name, **{key: 0.5 for key in (
            "roc_auc", "pr_auc", "f1", "precision", "recall", "ks", "brier",
            "f1_opt", "precision_opt", "recall_opt",
        )}}
        for name in MODEL_NAMES
    ])
    assert_complete(metrics)
    with pytest.raises(AssertionError, match="one row"):
        assert_complete(metrics.iloc[:-1])
    with pytest.raises(AssertionError, match="one row"):
        assert_complete(pd.concat([metrics, metrics.iloc[:1]]))
    metrics.loc[0, "roc_auc"] = 0.9
    with pytest.raises(AssertionError, match="leakage"):
        assert_complete(metrics)


def test_real_results_complete_when_data_has_been_benchmarked():
    path = Path(__file__).resolve().parents[1] / "results/metrics.csv"
    if not path.exists():
        pytest.skip("Real loan data has not yet been benchmarked; no fabricated result file.")
    assert_complete(pd.read_csv(path))


def test_real_csv_matches_retained_test_predictions():
    """Catch stale/misaligned summaries by recomputing scores from saved probabilities."""
    root = Path(__file__).resolve().parents[1]
    run = root / ".benchmark_runs/baseline-replay"
    if not (run / "results/predictions").is_dir():
        run = root
    summary = run / "results/metrics.csv"
    if not summary.is_file() or not (run / "results/predictions").is_dir():
        pytest.skip("Run the benchmark notebook to generate a local summary and matching predictions.")
    metrics = pd.read_csv(summary)
    assert_complete(metrics)
    expected_labels = pd.read_parquet(root / "data/processed/test.parquet", columns=["target"]).target.to_numpy()
    for r in metrics.itertuples():
        with np.load(run / "results/predictions" / f"{r.model}.npz") as saved:
            np.testing.assert_array_equal(saved["y_true"], expected_labels)
            for suffix, threshold in (("default", 0.5), ("opt", r.threshold_opt)):
                actual = threshold_report(saved["y_true"], saved["probabilities"], threshold)
                for key in ("f1", "precision", "recall"):
                    column = key if suffix == "default" else f"{key}_opt"
                    assert getattr(r, column) == pytest.approx(actual[key], abs=1e-12)
                for key in ("tn", "fp", "fn", "tp"):
                    assert getattr(r, f"{key}_{suffix}") == actual[key]
            for key in ("roc_auc", "pr_auc", "ks", "brier"):
                assert getattr(r, key) == pytest.approx(actual[key], abs=1e-12)
        assert (run / "models/benchmark" / f"{r.model}.joblib").stat().st_size == r.model_bytes


def test_notebook_end_to_end_on_explicitly_synthetic_data(chronological_loans, tmp_path, monkeypatch):
    """Execute every notebook cell and all ten workers in a temporary output root."""
    import os
    import nbformat
    from nbclient import NotebookClient
    from scripts.execute_notebooks import kernel_command

    root = Path(__file__).resolve().parents[1]
    data = tmp_path / "synthetic_inputs"
    output = tmp_path / "synthetic_outputs"
    data.mkdir()
    chronological_loans.query("issue_year <= 2016").to_parquet(data / "train.parquet", index=False)
    chronological_loans.query("issue_year > 2016").to_parquet(data / "test.parquet", index=False)
    kernels = tmp_path / "jupyter" / "kernels" / "synthetic-smoke"
    kernels.mkdir(parents=True)
    (kernels / "kernel.json").write_text(json.dumps({
        "argv": kernel_command(),
        "display_name": "Synthetic smoke only", "language": "python",
    }))
    monkeypatch.setenv("JUPYTER_PATH", str(kernels.parents[1]) + os.pathsep + os.environ.get("JUPYTER_PATH", ""))
    monkeypatch.setenv("JUPYTER_RUNTIME_DIR", str(tmp_path / "runtime"))
    (tmp_path / "runtime").mkdir()
    notebook = nbformat.read(root / "notebooks/03_benchmarking.ipynb", as_version=4)
    config = next(cell for cell in notebook.cells if cell.cell_type == "code")
    config.source = config.source.replace('DATA_DIR = ROOT / "data/processed"', f"DATA_DIR = Path({str(data)!r})")
    config.source = config.source.replace('OUTPUT_ROOT = ROOT / ".benchmark_runs" / "baseline-replay"',
                                          f"OUTPUT_ROOT = Path({str(output)!r})")
    config.source = config.source.replace("N_JOBS = 4", "N_JOBS = 1")
    NotebookClient(notebook, timeout=240, kernel_name="synthetic-smoke",
                   resources={"metadata": {"path": str(root / "notebooks")}}).execute()
    nbformat.write(notebook, tmp_path / "SYNTHETIC_ONLY_smoke.ipynb")
    metrics = pd.read_csv(output / "results/metrics.csv")
    assert_complete(metrics)
    assert len(metrics) == 10
    for filename in ("comparison.png", "comparison_table.png", "confusion_matrices.png", "roc_curves.png", "pr_curves.png"):
        assert (output / "figures/benchmark" / filename).stat().st_size > 1000
    assert "**Boosting.**" in (output / "docs/BENCHMARK.md").read_text()


def test_timeout_retries_only_affected_model(chronological_loans, tmp_path, monkeypatch):
    import subprocess

    from src.benchmark import run_benchmark

    data = tmp_path / "inputs"
    data.mkdir()
    chronological_loans.query("issue_year <= 2016").to_parquet(data / "train.parquet", index=False)
    chronological_loans.query("issue_year > 2016").to_parquet(data / "test.parquet", index=False)
    real_popen = subprocess.Popen
    attempts = []

    class SimulatedTimeout:
        returncode = None

        def wait(self, timeout=None):
            if self.returncode is None:
                raise subprocess.TimeoutExpired("synthetic timeout", timeout)
            return self.returncode

        def kill(self):
            self.returncode = -9

    def popen(command, **kwargs):
        if "--worker" in command:
            attempts.append(command[command.index("--sample-rows") + 1])
            if len(attempts) == 1:
                return SimulatedTimeout()
        return real_popen(command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    metrics = run_benchmark(data, tmp_path / "outputs", model_names=("decision_tree",),
                            quick_rows=125, n_jobs=1, max_seconds=60)
    assert attempts == ["0", "125"]
    assert metrics.iloc[0].subsampled
    assert metrics.iloc[0].train_rows == 125
    assert metrics.iloc[0].available_train_rows == 400
    assert metrics.iloc[0].validation_rows == 200
    assert metrics.iloc[0].test_rows == 100
