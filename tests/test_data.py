import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import data as data_module
from src.data import load_raw, make_sample, stratified_split, time_split


@pytest.fixture
def raw_csv(tmp_path):
    data = pd.DataFrame({
        "loan_status": [
            "Fully Paid", "Charged Off", "Default", "Current", "Late (31-120 days)",
            "In Grace Period", "Does not meet the credit policy. Status:Fully Paid", None,
        ],
        "issue_d": ["Jan-2016", "Feb-2017", "Mar-2018", None, None, None, None, None],
        "loan_amnt": [1_000, 2_000, 3_000, 4_000, 5_000, 6_000, 7_000, 8_000],
        "int_rate": ["10.5%", "12.1", None, None, None, None, None, None],
        "grade": "B",
        "sub_grade": "B2",
        "funded_amnt": 1_000,
        "installment": 40,
        "id": 1,
        "member_id": 2,
        "url": "example",
        "desc": "example",
        "title": "example",
        "emp_title": "example",
        "total_pymnt": 33,
        "last_fico_range_high": 652,
        "debt_settlement_flag": "N",
        "debt_settlement_flag_date": "Apr-2018",
        "pymnt_plan": "n",
        "hardship_example": 50,
        "settlement_example": 500,
        "deferral_term": 2,
        "payment_plan_start_date": "Apr-2018",
        "orig_projected_additional_accrued_interest": 10,
    })
    path = tmp_path / "raw.csv"
    data.to_csv(path, index=False)
    return path


@pytest.fixture
def loan_pool():
    strata = {
        (0, 2015): 71, (1, 2015): 11, (0, 2016): 54, (1, 2016): 23,
        (0, 2017): 100, (1, 2017): 25, (0, 2018): 44, (1, 2018): 13,
    }
    frame = pd.DataFrame(
        [(target, year) for (target, year), count in strata.items() for _ in range(count)],
        columns=["target", "issue_year"],
    )
    return frame.assign(row_id=frame.index)


def test_load_raw_creates_target_and_year(raw_csv):
    frame = load_raw(raw_csv)
    assert frame["target"].tolist() == [0, 1, 1]
    assert frame["issue_year"].tolist() == [2016, 2017, 2018]
    assert frame["loan_amnt"].tolist() == [1_000, 2_000, 3_000]
    assert frame["int_rate"].iloc[:2].tolist() == [10.5, 12.1]
    assert pd.isna(frame["int_rate"].iloc[2])


def test_load_raw_excludes_leakage_identifiers_and_label_sources(raw_csv):
    assert set(load_raw(raw_csv).columns) == {
        "target", "issue_year", "loan_amnt", "int_rate", "grade", "sub_grade",
        "funded_amnt", "installment",
    }


def test_load_raw_accepts_gzip_without_decompression(raw_csv, tmp_path):
    import gzip

    compressed = tmp_path / "accepted.csv.gz"
    with gzip.open(compressed, "wb") as destination:
        destination.write(raw_csv.read_bytes())
    pd.testing.assert_frame_equal(load_raw(raw_csv), load_raw(compressed))


def test_resolved_cache_preserves_sample_and_avoids_reparsing(raw_csv, tmp_path, monkeypatch):
    expected = make_sample(load_raw(raw_csv), 2)
    cache = tmp_path / "cached"
    sample, counts, source = data_module._sample_cached(raw_csv, cache, 2)
    assert sample.pop("issue_month").tolist() == [year - 2015 for year in sample.issue_year]
    pd.testing.assert_frame_equal(sample, expected)
    assert counts.rows.sum() == 3

    def fail_to_parse(*args):
        pytest.fail("A warm cache must not parse or hash the input again")

    monkeypatch.setattr(data_module, "_resolved_batches", fail_to_parse)
    monkeypatch.setattr(data_module, "_file_sha256", fail_to_parse)
    reused, _, reused_source = data_module._sample_cached(raw_csv, cache, 2)
    pd.testing.assert_frame_equal(reused.drop(columns="issue_month"), expected)
    assert reused_source == source


def test_make_sample_preserves_class_and_year_proportions(loan_pool):
    n = 113
    sample = make_sample(loan_pool, n)
    assert len(sample) == n
    assert sample["row_id"].is_unique
    assert abs(sample["target"].mean() - loan_pool["target"].mean()) < 0.01
    strata = ["target", "issue_year"]
    actual = sample.groupby(strata).size()
    expected = loan_pool.groupby(strata).size() * n / len(loan_pool)
    assert ((actual - expected).abs() < 1).all()
    pd.testing.assert_frame_equal(sample, make_sample(loan_pool, n))
    assert len(make_sample(loan_pool, len(loan_pool) + 1)) == len(loan_pool)


def test_time_split_respects_inclusive_cutoff(loan_pool):
    train, test = time_split(loan_pool)
    assert train["issue_year"].max() == 2016
    assert test["issue_year"].min() == 2017
    assert set(train["row_id"]).isdisjoint(test["row_id"])
    assert len(train) + len(test) == len(loan_pool)


def test_stratified_split_preserves_class_ratio(loan_pool):
    train, test = stratified_split(loan_pool)
    assert len(test) == 69
    assert abs(train["target"].mean() - test["target"].mean()) < 0.01
    assert set(train["row_id"]).isdisjoint(test["row_id"])
    assert len(train) + len(test) == len(loan_pool)


@pytest.mark.parametrize("skip_baseline", [False, True])
def test_cli_writes_parquets_notes_and_baseline(tmp_path, loan_pool, skip_baseline):
    rng = np.random.RandomState(42)
    n = len(loan_pool)
    features = pd.DataFrame(
        rng.normal(size=(n, 50)), columns=[f"test_feature_{i}" for i in range(50)]
    )
    features.loc[:39, "test_feature_0"] = np.nan
    features["grade"] = ["B" if i % 2 else None for i in range(n)]
    features["loan_status"] = loan_pool["target"].map({0: "Fully Paid", 1: "Charged Off"})
    features["issue_d"] = "Mar-" + loan_pool["issue_year"].astype(str)
    features["recoveries"] = loan_pool["target"] * 500
    features.to_csv(tmp_path / "raw.csv", index=False)

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable, "-m", "src.data", "--raw", "raw.csv",
            "--out", "processed/sample.parquet", "--sample-size", "200",
            *(["--skip-baseline"] if skip_baseline else []),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        check=True,
    )
    sample, train, test = (
        pd.read_parquet(tmp_path / "processed" / f"{name}.parquet")
        for name in ("sample", "train", "test")
    )
    assert len(sample) == len(train) + len(test) == 200
    assert train["issue_year"].max() == 2016 < test["issue_year"].min()
    assert "recoveries" not in sample
    notes = (tmp_path / "docs" / "MISSINGNESS_NOTES.md").read_text()
    assert notes.count("| `") == 20
    assert f"| `grade` | {sample['grade'].isna().mean():.2%} |" in notes
    assert "Remaining predictors: 51 | excluded columns remaining: 0" in result.stdout
    if skip_baseline:
        assert not (tmp_path / "results" / "metrics.csv").exists()
        assert "Logistic regression test ROC-AUC:" not in result.stdout
    else:
        metrics = pd.read_csv(tmp_path / "results" / "metrics.csv")
        assert metrics.loc[0, "model"] == "checkpoint1_logistic"
        assert 0 <= metrics.loc[0, "roc_auc"] <= 1
        assert "Logistic regression test ROC-AUC:" in result.stdout
    import json

    manifest = json.loads((tmp_path / "processed/dataset_manifest.json").read_text())
    assert manifest["skip_checkpoint1_baseline"] == skip_baseline
    assert manifest["partitions"]["sample"]["rows"] == 200
    assert len(manifest["raw_sha256"]) == 64
