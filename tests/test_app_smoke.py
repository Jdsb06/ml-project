"""Smoke-test the app against the real registered benchmark artifacts."""

import json
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.demo import RATIOS, validation_summary
from app.utils import ROOT, input_defaults, load_pipeline, offer_bounds, predict_default, prepare_rows, read_registry, score_batch
from src.cost import best_threshold, cost_curve
from src.train import load_cohorts


def test_summary_preserves_exact_optima_and_grid_counts():
    target = np.array([0, 1, 1, 0, 1, 0, 1])
    scores = np.array([1.0, 1.0, 0.12125, 0.112, 0.112, 0.1, 0.0])
    summary = validation_summary(target, scores)
    thresholds = np.asarray(summary["threshold"])
    decline = scores[:, None] >= thresholds
    np.testing.assert_array_equal(summary["fp"], decline[target == 0].sum(axis=0))
    np.testing.assert_array_equal(summary["fn"], (~decline[target == 1]).sum(axis=0))
    for ratio in RATIOS:
        assert summary["optimum"][str(ratio)] == best_threshold(cost_curve(target, scores, ratio))


def test_zip_only_demo_and_stale_score_regression():
    if not (ROOT / "models" / "app_model_registry.json").is_file():
        pytest.skip("Extract the published model ZIP to test the public app.")
    if (ROOT / "data" / "processed" / "train.parquet").is_file() and all(
        (ROOT / "results" / f"{name}_scores.parquet").is_file() for name in ("validation", "test")
    ):
        pytest.skip("Run this test in the ZIP-only checkout to exercise the aggregate app inputs.")
    app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=60).run()
    assert not app.exception and not app.error
    assert len(app.tabs) == 6
    assert next(metric.value for metric in app.metric if metric.label == "Validation optimum") == "7.379%"
    app.slider(key="cost_ratio").set_value(5).run()
    assert next(metric.value for metric in app.metric if metric.label == "Validation optimum") == "13.959%"

    next(button for button in app.button if button.label == "Score loan").click().run()
    assert any(metric.label == "Default probability" for metric in app.metric)
    app.button(key="calculate_shap").click().run()
    assert not app.exception and not app.error
    assert app.session_state["loan_explanation"][0] == "lightgbm__sigmoid"
    dti = next(field for field in app.number_input if field.label == "Debt-to-income ratio (%)")
    dti.set_value(999.0).run()
    assert not any(metric.label == "Default probability" for metric in app.metric)
    next(button for button in app.button if button.label == "Score loan").click().run()
    assert not app.exception and "dti" in app.error[0].value
    assert not any(metric.label == "Default probability" for metric in app.metric)


@pytest.fixture(scope="module")
def artifacts():
    required = [
        ROOT / "models" / "app_model_registry.json",
        ROOT / "data" / "processed" / "train.parquet",
        ROOT / "data" / "processed" / "test.parquet",
        ROOT / "results" / "validation_scores.parquet",
        ROOT / "results" / "test_scores.parquet",
    ]
    if not all(path.exists() for path in required):
        pytest.skip("Run python -m src.train to generate the app artifacts.")
    registry = read_registry()
    fit, validation, test = load_cohorts()
    return registry, fit, validation, test


def test_every_pipeline_matches_direct_and_benchmark_scores(artifacts):
    registry, fit, _, test = artifacts
    test_scores = pd.read_parquet(ROOT / "results" / "test_scores.parquet")
    raw = test.drop(columns="target").iloc[:3]
    defaults, fields, choices = input_defaults(fit)
    form_row = prepare_rows(pd.DataFrame([{"loan_amnt": 12_000, "fico": 690, "int_rate": "12.5%"}]),
                            defaults, fields, choices)

    for model_id, model in registry["models"].items():
        pipeline = load_pipeline(model["file"])
        direct = pipeline.predict_proba(form_row)[:, 1]
        np.testing.assert_allclose(predict_default(pipeline, form_row), direct, atol=1e-12, rtol=0)
        assert np.isfinite(direct).all() and ((0 <= direct) & (direct <= 1)).all()
        np.testing.assert_allclose(predict_default(pipeline, raw), test_scores[model_id].iloc[:3], atol=1e-7)


def test_batch_scores_raw_csv_rows(artifacts):
    registry, fit, *_ = artifacts
    pipeline = load_pipeline(registry["models"][registry["default_model"]]["file"])
    defaults, fields, choices = input_defaults(fit)
    csv = BytesIO(b"loan_amnt,term,annual_inc,grade\n5000,36,70000,A\n18000,60 months,65000,C\n")
    upload = pd.read_csv(csv)
    raw = prepare_rows(upload, defaults, fields, choices)
    scored = score_batch(pipeline, upload, 0.1, defaults, fields, choices)
    np.testing.assert_allclose(scored["default_probability"], pipeline.predict_proba(raw)[:, 1], atol=1e-12, rtol=0)
    assert scored["loan_amnt"].tolist() == upload["loan_amnt"].tolist()
    assert scored["decision"].tolist() == np.where(scored["default_probability"] >= 0.1, "Decline", "Approve").tolist()
    with pytest.raises(ValueError, match="annual_inc"):
        score_batch(pipeline, upload.assign(annual_inc=-1), 0.1, defaults, fields, choices)


def test_app_registry_uses_canonical_benchmark_artifacts(artifacts):
    registry, *_ = artifacts
    if "validation_label" not in registry:
        pytest.skip("Generate the audit app registry from the final benchmark with python -m src.train.")
    benchmark = json.loads((ROOT / "models/model_registry.json").read_text())
    assert registry["default_model"] == benchmark["selected_model"]
    assert set(registry["models"]) == {entry["model_id"] for entry in benchmark["models"]}
    for entry in benchmark["models"]:
        record = registry["models"][entry["model_id"]]
        assert "models/" + record["file"] == entry["artifact_path"]
        assert record["artifact_sha256"] == entry["artifact_sha256"]
        assert record["test_metrics"]["roc_auc"] == pytest.approx(entry["test_metrics"]["roc_auc"])


def test_form_and_batch_input_range_validation(artifacts):
    _, fit, *_ = artifacts
    defaults, fields, choices = input_defaults(fit)
    bounds = offer_bounds(fit)
    loan = pd.DataFrame([{"loan_amnt": "", "dti": 0}])
    accepted = prepare_rows(loan, defaults, fields, choices, bounds)
    assert accepted.iloc[0].loan_amnt == defaults.loan_amnt
    assert accepted.iloc[0].dti == 0
    for field, value in (("loan_amnt", 1_000_000), ("annual_inc", -1), ("dti", 999)):
        with pytest.raises(ValueError, match=field):
            prepare_rows(loan.assign(**{field: value}), defaults, fields, choices, bounds)
    with pytest.raises(ValueError, match="recognized input column"):
        prepare_rows(pd.DataFrame({"loan_mant": [5000]}), defaults, fields, choices, bounds)


def test_streamlit_tabs_and_single_offer(artifacts):
    registry, *_ = artifacts
    app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=45).run()
    assert not app.exception and not app.error
    assert [tab.label for tab in app.tabs] == [
        "Predict", "Explain", "Cost & Threshold", "Benchmark", "Data Insights", "Batch",
    ]
    assert len(app.get("arrow_vega_lite_chart")) == 4
    app.button[0].click().run()
    assert not app.exception and not app.error
    row = app.session_state["loan_row"]
    validation = pd.read_parquet(ROOT / "results/validation_scores.parquet")
    choices = [registry["default_model"], "decision_tree", "pca_logistic"]
    for model_id in choices:
        app.selectbox(key="prediction_model").select(model_id).run()
        assert not app.exception and not app.error
        pipeline = load_pipeline(registry["models"][model_id]["file"])
        direct = pipeline.predict_proba(row)[0, 1]
        probability = next(metric.value for metric in app.metric if metric.label == "Default probability")
        assert probability == f"{direct:.2%}"
        optimum = best_threshold(cost_curve(validation.target, validation[model_id], 10))
        threshold = next(metric.value for metric in app.metric if metric.label == "Validation optimum")
        assert threshold == f"{optimum:.3%}"
    app.selectbox(key="prediction_model").select(registry["default_model"]).run()
    app.checkbox(key="compare_offer").check().run()
    comparison = next(widget for widget in app.selectbox if widget.label == "Comparison model")
    compared = [registry["default_model"], comparison.value]
    expected = [f"{load_pipeline(registry['models'][key]['file']).predict_proba(row)[0, 1]:.2%}"
                for key in compared]
    table = next(frame.value for frame in app.dataframe if "Default probability" in frame.value)
    assert table["Default probability"].tolist() == expected
    app.checkbox(key="use_cost_optimum").uncheck().run()
    app.slider(key=f"threshold_{registry['default_model']}").set_value(0.0).run()
    assert next(metric.value for metric in app.metric if metric.label == "Decision") == "Decline"
    app.slider(key="cost_ratio").set_value(5).run()
    assert app.slider(key=f"threshold_{registry['default_model']}").value == 0.0
    optimum = best_threshold(cost_curve(validation.target, validation[registry["default_model"]], 5))
    threshold = next(metric.value for metric in app.metric if metric.label == "Validation optimum")
    assert threshold == f"{optimum:.3%}"


def test_streamlit_can_explain_every_final_artifact(artifacts):
    registry, *_ = artifacts
    if "validation_label" not in registry:
        pytest.skip("Generate the audit app registry from the final benchmark with python -m src.train.")
    app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=90).run()
    next(button for button in app.button if button.label == "Score loan").click().run()
    for model_id in registry["models"]:
        app.selectbox(key="prediction_model").select(model_id).run()
        next(button for button in app.button if button.label == "Calculate SHAP").click().run()
        assert not app.exception and not app.error, model_id
        stored_model, explanation = app.session_state["loan_explanation"]
        assert stored_model == model_id
        pipeline = load_pipeline(registry["models"][model_id]["file"])
        expected = pipeline.predict_proba(app.session_state["loan_row"])[0, 1]
        assert explanation.base_values + explanation.values.sum() == pytest.approx(expected, abs=1e-6)


def test_streamlit_batch_download_matches_pipeline(artifacts, monkeypatch):
    upload = BytesIO(b"loan_amnt,term,annual_inc,grade\n5000,36,70000,A\n18000,60 months,65000,C\n")

    def uploaded_file(*args, **kwargs):
        upload.seek(0)
        upload.file_id = "batch-smoke"
        return upload

    download = Mock(wraps=st.download_button)
    monkeypatch.setattr(st, "file_uploader", uploaded_file)
    monkeypatch.setattr(st, "download_button", download)
    app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=45).run()
    next(button for button in app.button if button.label == "Score CSV").click().run()
    assert not app.exception and not app.error
    assert app.success[0].value == "Scored 2 loan rows."
    args = next(call.args for call in download.call_args_list if call.args[0] == "Download predictions")
    assert args[2:] == ("loan_predictions.csv", "text/csv")
    output = pd.read_csv(BytesIO(args[1].encode()))
    _, results = app.session_state["batch_results"]
    pd.testing.assert_frame_equal(output, results)
