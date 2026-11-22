import numpy as np
import pandas as pd
import pytest

from src.features import get_feature_names, linear_preprocessor, tree_preprocessor


@pytest.fixture
def training_loans():
    return pd.DataFrame({
        "loan_amnt": [float(amount) for amount in range(1, 19)] + [np.nan, np.nan],
        "dti": [float(dti) for dti in range(1, 20)] + [np.nan],
        "term": [" 36 months", "60 months"] * 10,
        "emp_length": ["< 1 year", "10+ years", "2 years", None] * 5,
        "earliest_cr_line": ["May-2000", "Dec-2003"] * 10,
        "issue_year": [2016] * 20,
        "fico_range_low": [640, 700] * 10,
        "fico_range_high": [644, 704] * 10,
        "annual_inc": [20_000, 100_000] * 10,
        "grade": ["A", "C", "B", None] * 5,
        "sub_grade": ["A1", "C4", None, None] * 5,
        "zip_code": ["001xx"] * 15 + ["005xx"] * 5,
        "addr_state": ["CA"] * 14 + ["TX"] * 6,
        "home_ownership": ["OWN", "RENT", "RENT", None] * 5,
        "funded_amnt": np.arange(20),
        "policy_code": 1,
        "sec_app_open_acc": np.nan,
    })


def test_engineered_values_and_source_exclusions(training_loans):
    tree = tree_preprocessor().fit(training_loans)
    engineered = tree.named_steps["engineer"].transform(training_loans)
    assert engineered["term_months"].iloc[:2].tolist() == [36, 60]
    assert engineered["emp_length_years"].iloc[:3].tolist() == [0, 10, 2]
    assert pd.isna(engineered["emp_length_years"].iloc[3])
    assert engineered["credit_history_years"].iloc[:2].tolist() == [16, 13]
    assert engineered["fico_average"].iloc[:2].tolist() == [642, 702]
    assert engineered["log_annual_inc"].iloc[0] == pytest.approx(np.log1p(20_000))
    assert engineered["risk_grade_ordinal"].iloc[:3].tolist() == [0, 13, 7]
    assert pd.isna(engineered["risk_grade_ordinal"].iloc[3])
    assert set(tree.named_steps["engineer"].dropped_columns_) == {
        "funded_amnt", "policy_code", "sec_app_open_acc",
    }
    assert not {"issue_year", "fico_range_low", "grade", "sub_grade"}.intersection(engineered)


@pytest.mark.parametrize("builder", [tree_preprocessor, linear_preprocessor])
def test_schema_finite_and_unseen_categories(training_loans, builder):
    prep = builder()
    train = prep.fit_transform(training_loans)
    holdout = pd.DataFrame({
        "loan_amnt": [np.nan, 10_000], "dti": [np.nan, 400], "zip_code": ["001xx", "999xx"],
        "addr_state": ["CA", "DC"], "home_ownership": [None, "UNSEEN"],
        "issue_year": [2018, 2018], "sec_app_open_acc": [12, 13], "policy_code": [2, 3],
    })
    test = prep.transform(holdout)
    names = get_feature_names(prep)
    assert train.shape[1] == test.shape[1] == len(names) == len(set(names))
    assert train.dtype == test.dtype == np.float32
    assert np.isfinite(train).all() and np.isfinite(test).all()
    assert test[:, names.index("frequency__zip_code")].tolist() == pytest.approx([0.75, 0])
    assert test[:, names.index("frequency__addr_state")].tolist() == pytest.approx([0.7, 0])
    home_indices = [i for i, name in enumerate(names) if name.startswith("categorical__home_ownership_")]
    assert sum(test[0, home_indices]) == 1
    assert sum(test[1, home_indices]) == 0
    assert test[:, names.index("missing__missingindicator_loan_amnt")].tolist() == [1, 0]
    assert "missing__missingindicator_dti" not in names  # Exactly 5% missing in training.
    assert np.allclose(prep.transform(holdout.iloc[::-1]), test[::-1])


def test_imputation_and_scaling_are_fitted_on_training_only(training_loans):
    tree = tree_preprocessor()
    linear = linear_preprocessor()
    tree_train = tree.fit_transform(training_loans)
    linear_train = linear.fit_transform(training_loans)
    names = get_feature_names(tree)
    assert names == get_feature_names(linear)
    amount = names.index("numeric__loan_amnt")
    holdout = pd.DataFrame({"loan_amnt": [np.nan, 100_000]})
    assert tree.transform(holdout)[0, amount] == 9.5
    assert tree_train[0, amount] == 1
    assert linear.transform(holdout)[0, amount] == pytest.approx(0)
    assert linear_train[:, amount].mean() == pytest.approx(0, abs=1e-6)
    assert linear_train[:, amount].std() == pytest.approx(1)
