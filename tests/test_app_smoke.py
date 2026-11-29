"""Smoke-test the app against the real registered benchmark artifacts."""

from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.utils import ROOT, input_defaults, load_pipeline, predict_default, prepare_rows, read_registry, score_batch
from src.train import load_cohorts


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
    pipeline = load_pipeline(registry["models"][registry["default_model"]]["file"])
    direct = pipeline.predict_proba(row)[0, 1]
    probability = next(metric.value for metric in app.metric if metric.label == "Default probability")
    assert probability == f"{direct:.2%}"
    app.checkbox[0].uncheck().run()
    app.slider(key=f"threshold_{registry['default_model']}").set_value(0.0).run()
    assert next(metric.value for metric in app.metric if metric.label == "Decision") == "Decline"
    app.slider(key="cost_ratio").set_value(5).run()
    assert app.slider(key=f"threshold_{registry['default_model']}").value == 0.0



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
