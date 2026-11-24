import numpy as np
import pandas as pd
import pytest

from src.evaluate import append_metrics, evaluate
from src.features import build_preprocessor


def test_preprocessor_uses_train_medians_flags_and_categories():
    train = pd.DataFrame({
        "loan_amnt": [10.0, np.nan, 30.0],
        "annual_inc": [10.0, 20.0, 30.0],
        "grade": pd.Series(["B", pd.NA, "C"], dtype="string"),
        "verification_status_joint": pd.Series([pd.NA, pd.NA, pd.NA], dtype="string"),
    })
    preprocessor = build_preprocessor(train)
    preprocessor.fit(train)
    assert preprocessor.get_feature_names_out().tolist() == [
        "numeric__loan_amnt", "numeric__annual_inc", "missing__missingindicator_loan_amnt",
        "categorical__grade_B", "categorical__grade_C", "categorical__grade_Unknown",
        "categorical__verification_status_joint_Unknown",
    ]
    holdout = pd.DataFrame({
        "loan_amnt": [np.nan, 25.0],
        "annual_inc": [np.nan, 30.0],
        "grade": pd.Series([pd.NA, "D"], dtype="string"),
        "verification_status_joint": pd.Series([pd.NA, "Verified"], dtype="string"),
    })
    np.testing.assert_allclose(
        preprocessor.transform(holdout),
        [[20, 20, 1, 0, 0, 1, 1], [25, 30, 0, 0, 0, 0, 0]],
    )


def test_metrics_default_class_and_append(tmp_path):
    labels = [0, 0, 1, 1]
    probabilities = [0.1, 0.4, 0.35, 0.8]
    metrics = evaluate(labels, probabilities)
    assert metrics == pytest.approx({
        "roc_auc": 0.75, "pr_auc": 5 / 6, "f1": 2 / 3,
        "precision": 1, "recall": 0.5, "ks": 0.5, "brier": 0.158125,
    })
    assert evaluate(labels, probabilities, threshold=0.35)["recall"] == 1
    assert evaluate([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])["ks"] == 1

    path = tmp_path / "results" / "metrics.csv"
    append_metrics("first", metrics, 3.0, 0.2, path)
    append_metrics("second", metrics, 1.0, 0.1, path)
    logged = pd.read_csv(path)
    assert logged["model"].tolist() == ["first", "second"]
    assert logged["train_seconds"].tolist() == [3.0, 1.0]
    assert logged["inference_seconds"].tolist() == [0.2, 0.1]
