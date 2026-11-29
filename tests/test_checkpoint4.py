import json

import numpy as np
import pandas as pd
import pytest

from src.models import MODEL_NAMES, MODEL_REGISTRY
from src.temporal import development_partitions, row_hashes
from src.tune import configurations, positive_probability, search_space


def test_temporal_partitions_separate_calibration_and_selection():
    frame = pd.DataFrame({"issue_year": np.repeat([2014, 2015, 2016], 8),
                          "target": np.tile([0, 1], 12), "loan_amnt": np.arange(24)})
    months = pd.DataFrame({"row_hash": row_hashes(frame.iloc[16:]), "issue_month": [1]*4 + [8]*4})
    parts = development_partitions(frame, months)
    assert [len(p) for p in parts.values()] == [8, 8, 4, 4]
    assert len(set().union(*(set(p.index) for p in parts.values()))) == len(frame)
    with pytest.raises(ValueError, match="Missing 2016"):
        development_partitions(frame, months.iloc[:1])


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_randomized_spaces_are_valid_and_reproducible(name):
    labels = [0, 0, 0, 1]
    assert configurations(name, labels, 3) == configurations(name, labels, 3)
    pipeline = MODEL_REGISTRY[name](labels, n_jobs=1)
    import inspect

    allowed = set(pipeline.get_params(deep=True))
    # CatBoost exposes only explicitly supplied parameters in get_params;
    # its constructor signature also declares the supported default parameters.
    allowed.update("estimator__" + p for p in inspect.signature(type(pipeline.named_steps["estimator"]).__init__).parameters)
    assert set(search_space(name, 3)).issubset(allowed)
    for params in configurations(name, labels, 3):
        pipeline.set_params(**params)
        json.dumps(params)


def test_positive_probability_uses_class_order():
    class Reverse:
        classes_ = np.array([1, 0])

        def predict_proba(self, X):
            return np.array([[0.7, 0.3]])

    np.testing.assert_array_equal(positive_probability(Reverse(), [1]), [0.7])


@pytest.mark.parametrize("method", ["uncalibrated", "sigmoid", "isotonic"])
def test_calibration_maps_do_not_refit_base_and_round_trip(method, tmp_path):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from src.calibration import CalibratedPipeline

    rng = np.random.RandomState(42)
    X = rng.normal(size=(120, 3))
    y = (X[:, 0] + rng.normal(size=120) > 0).astype(int)
    base = LogisticRegression(random_state=42).fit(X[:40], y[:40])
    coefficients = base.coef_.copy()
    calibrated = CalibratedPipeline(base, method).fit_calibrator(X[40:80], y[40:80])
    np.testing.assert_array_equal(base.coef_, coefficients)
    p = calibrated.predict_proba(X[80:])
    assert p.shape == (40, 2) and np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()
    path = tmp_path / "calibrated.joblib"
    joblib.dump(calibrated, path)
    np.testing.assert_allclose(joblib.load(path).predict_proba(X[80:]), p)


def test_equal_width_ece_handles_extreme_probabilities():
    from src.evaluate import probability_diagnostics

    metrics, bins = probability_diagnostics([0, 1], [0, 1])
    assert metrics["ece"] == 0
    assert sum(b["count"] for b in bins) == 2
    assert bins[-1]["bin"] == 9
    with pytest.raises(ValueError, match="positive integer"):
        probability_diagnostics([0, 1], [0, 1], bins=0)


def test_invalid_search_budget_fails_before_data_loading(tmp_path):
    from src.tune import run_search

    with pytest.raises(ValueError, match="at least two"):
        run_search(tmp_path / "missing-data", tmp_path / "output", trials=0)
    with pytest.raises(ValueError, match="one estimator"):
        run_search(tmp_path / "missing-data", tmp_path / "output", jobs=0)


@pytest.mark.parametrize("mode,trials", [("smoke", 3), ("standard", 2)])
def test_smoke_or_undersized_search_cannot_publish_final_research(tmp_path, mode, trials):
    from src.checkpoint4 import final_experiments

    out = tmp_path / "results"
    out.mkdir()
    (out / "run.json").write_text(json.dumps({"configuration": {"mode": mode, "trials": trials}}))
    with pytest.raises(ValueError, match="at least ten"):
        final_experiments(tmp_path / "missing-data", out)


def test_raw_contract_rejects_absent_critical_and_bad_numeric_inputs():
    from src.model_loading import RawPredictor

    schema = {"required_columns": ["loan_amnt"], "columns": {"loan_amnt": {"kind": "numeric"}}}
    model = RawPredictor(None, schema)
    with pytest.raises(ValueError, match="Missing required"):
        model.validate(pd.DataFrame({"unrelated": [1]}))
    with pytest.raises(ValueError, match="numeric"):
        model.validate(pd.DataFrame({"loan_amnt": ["bad"]}))
    with pytest.raises(ValueError, match="positive"):
        model.validate(pd.DataFrame({"loan_amnt": [-1]}))
    with pytest.raises(ValueError, match="Outcome"):
        model.validate(pd.DataFrame({"loan_amnt": [1], "target": [1]}))


def test_complete_raw_pipeline_handles_optional_missing_and_unseen_categories():
    from src.checkpoint4 import input_schema
    from src.model_loading import RawPredictor
    from src.benchmark import _fit

    frame = pd.DataFrame({"issue_year": [2014]*20, "target": [0, 1]*10,
        "loan_amnt": np.arange(1000, 1020), "annual_inc": np.arange(50000, 50020),
        "int_rate": np.arange(5, 25), "term": ["36 months", "60 months"]*10,
        "earliest_cr_line": ["Jan-1990"]*20, "grade": ["A", "B"]*10,
        "dti": np.arange(20, dtype=float), "home_ownership": ["OWN", "RENT"]*10})
    pipeline = MODEL_REGISTRY["decision_tree"](frame.target, n_jobs=1)
    _fit(pipeline, "decision_tree", frame)
    model = RawPredictor(pipeline, input_schema(frame))
    X = frame.drop(columns="target").iloc[:2].copy()
    X["dti"] = pd.array([pd.NA, pd.NA], dtype="Float64")
    X["home_ownership"] = "UNSEEN"
    assert np.isfinite(model.predict_proba(X)).all()
    with pytest.raises(ValueError, match="offer-stage"):
        model.predict_proba(X.assign(grade=""))
    with pytest.raises(ValueError, match="valid grade"):
        model.predict_proba(X.assign(grade="Z"))


def test_smoke_search_and_resume_do_not_touch_test_data(tmp_path, monkeypatch):
    from src.tune import run_search

    rng = np.random.RandomState(42)
    n = 600
    frame = pd.DataFrame({"issue_year": np.repeat([2014, 2015, 2016], 200),
        "target": np.tile([0, 0, 0, 1], 150), "loan_amnt": rng.uniform(1000, 20000, n),
        "annual_inc": rng.lognormal(11, .5, n), "dti": rng.uniform(1, 40, n)})
    data, out = tmp_path / "data", tmp_path / "synthetic_results"
    data.mkdir()
    frame.to_parquet(data / "train.parquet", index=False)
    pd.DataFrame({"row_hash": row_hashes(frame.iloc[400:]), "issue_month": [1]*100 + [8]*100}).to_parquet(data / "issue_months.parquet", index=False)
    read = pd.read_parquet
    def guarded(path, *args, **kwargs):
        assert "test.parquet" not in str(path)
        return read(path, *args, **kwargs)
    monkeypatch.setattr(pd, "read_parquet", guarded)
    best = run_search(data, out, mode="smoke", trials=2, jobs=1)
    assert set(best) == set(MODEL_NAMES)
    before = (out / "tuning_trials.csv").read_bytes()
    run_search(data, out, mode="smoke", trials=2, jobs=1)
    assert (out / "tuning_trials.csv").read_bytes() == before
    trials = pd.read_csv(out / "tuning_trials.csv")
    assert len(trials) == 20 and trials.status.eq("complete").all()


def test_pca_workflow_skips_impossible_components_and_never_reads_test(tmp_path, monkeypatch):
    import src.pca_experiments as module

    rng = np.random.RandomState(42)
    frame = pd.DataFrame({"issue_year": np.repeat([2014, 2015, 2016], 100),
        "target": np.tile([0, 0, 0, 1], 75), "loan_amnt": rng.uniform(1000, 20000, 300),
        "annual_inc": rng.lognormal(11, .5, 300), "dti": rng.uniform(1, 40, 300)})
    data, out = tmp_path / "data", tmp_path / "results"
    data.mkdir(); out.mkdir()
    frame.to_parquet(data / "train.parquet", index=False)
    pd.DataFrame({"row_hash": row_hashes(frame.iloc[200:]), "issue_month": [1]*50 + [8]*50}).to_parquet(data / "issue_months.parquet", index=False)
    (out / "best_params.json").write_text(json.dumps({"pca_logistic": {}, "pca_random_forest": {}, "decision_tree": {}}))
    pd.DataFrame([{"model": "decision_tree", "roc_auc": .6, "pr_auc": .4}]).to_csv(out / "tuning_summary.csv", index=False)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    reader = pd.read_parquet
    def guarded(path, *args, **kwargs):
        assert "test.parquet" not in str(path)
        return reader(path, *args, **kwargs)
    monkeypatch.setattr(pd, "read_parquet", guarded)
    module.run_pca(data, out, jobs=1)
    rows = pd.read_csv(out / "pca_experiments.csv")
    assert rows.status.eq("skipped").any()
    assert rows.loc[rows.status.eq("skipped"), "error"].notna().all()
    complete = rows.loc[rows.status.eq("complete")]
    assert complete.components.le(complete.encoded_features).all()
    assert np.isfinite(complete.variance).all()
    assert complete.variance.between(0, 1.00001).all()
    summary = json.loads((out / "pca_summary.json").read_text())
    n = summary["variance_components"]
    assert n["0.9"] <= n["0.95"] <= n["0.99"]


def test_final_registry_checksums_and_independent_inference_when_available():
    from src.temporal import ROOT
    from src.benchmark import _sha256

    registry_path = ROOT / "models/model_registry.json"
    if not registry_path.exists():
        pytest.skip("Run and verify real final experiments first.")
    registry = json.loads(registry_path.read_text())
    checks = json.loads((ROOT / "results/checkpoint4/inference_verification.json").read_text())
    assert set(MODEL_NAMES).issubset({m["model_id"] for m in registry["models"]})
    assert {m["model_id"] for m in registry["models"]} == {c["model_id"] for c in checks}
    assert all(c["status"] == "passed" and c["rows"] >= 5 for c in checks)
    for entry in registry["models"]:
        artifact = ROOT / entry["artifact_path"]
        if not artifact.exists():
            pytest.skip("Local final model artifacts must be transferred or reproduced.")
        assert _sha256(artifact) == entry["artifact_sha256"]


def test_synthetic_final_selection_persistence_and_fresh_processes(tmp_path, monkeypatch):
    import src.checkpoint4 as module
    from src.evaluate import evaluate
    from src.tune import atomic_json

    rng = np.random.RandomState(42)
    frame = pd.DataFrame({"issue_year": np.repeat([2014, 2015, 2016, 2017], 100),
        "target": np.tile([0, 0, 0, 1], 100), "loan_amnt": rng.uniform(1000, 20000, 400),
        "annual_inc": rng.lognormal(11, .5, 400), "dti": rng.uniform(1, 40, 400)})
    data, out = tmp_path / "data", tmp_path / "results/checkpoint4"
    data.mkdir(); out.mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/DATA_DICTIONARY.md").write_text("Synthetic fixture fields only.")
    train, test = frame.query("issue_year <= 2016"), frame.query("issue_year > 2016")
    train.to_parquet(data / "train.parquet", index=False)
    test.to_parquet(data / "test.parquet", index=False)
    pd.DataFrame({"row_hash": row_hashes(train.iloc[200:]), "issue_month": [1]*50 + [8]*50}).to_parquet(data / "issue_months.parquet", index=False)
    atomic_json(out / "best_params.json", {name: {} for name in MODEL_NAMES})
    # This is a controlled unit-test selection fixture, never a research result.
    pd.DataFrame([{"model": name, "roc_auc": .65, "pr_auc": .3} for name in MODEL_NAMES]).to_csv(out / "tuning_summary.csv", index=False)
    atomic_json(out / "pca_summary.json", {"additional_model": "decision_tree", "chosen": {
        name: {"setting": "0.95", "validation_roc_auc": .6, "validation_pr_auc": .3}
        for name in ("pca_logistic", "pca_random_forest", "decision_tree")}})
    atomic_json(out / "run.json", {"run_id": "synthetic-unit-fixture", "versions": {}})
    metrics = evaluate(test.target, np.repeat(.25, len(test)))
    baseline = pd.DataFrame([{"model": name, **metrics, "train_seconds": 0., "inference_seconds": 0.,
                             "model_bytes": 0, "train_rows": len(train)} for name in MODEL_NAMES])
    baseline.to_csv(tmp_path / "results/metrics.csv", index=False)
    before = (tmp_path / "results/metrics.csv").read_bytes()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    rows = module.final_experiments(data, out, jobs=1)
    assert len(rows) == 20
    assert sum(r["selected_deployment_model"] for r in rows) == 1
    module.verify_all(out)
    checks = json.loads((out / "inference_verification.json").read_text())
    assert len(checks) == 20 and all(c["status"] == "passed" for c in checks)
    assert (tmp_path / "results/metrics.csv").read_bytes() == before
    for row in rows:
        if row["calibration"] != "uncalibrated" or row["experiment"] == "calibration_reference":
            assert row["fit_rows"] == 200
        else:
            assert row["fit_rows"] == 300
