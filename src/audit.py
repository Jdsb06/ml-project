"""Shared descriptive audits used in the EDA and preprocessing notebooks."""

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from .data import IDENTIFIER_COLUMNS, LEAK_COLUMNS
from .evaluate import roc_auc


def raw_exclusion_reason(column: str) -> str:
    """Describe each source column excluded by Checkpoint 1."""
    if column == "loan_status":
        return "Outcome source used only to build the target"
    if column == "issue_d":
        return "Origination date used only to derive issue year"
    if column in IDENTIFIER_COLUMNS:
        return "Identifier or free text that can identify individual records"
    if column.startswith("hardship_") or column in {
        "deferral_term", "payment_plan_start_date", "orig_projected_additional_accrued_interest",
    }:
        return "Hardship or deferral information recorded during servicing"
    if column.startswith(("settlement_", "debt_settlement_flag")):
        return "Debt settlement information recorded after origination"
    if column.startswith(("last_credit_", "last_fico_")):
        return "Credit pull or refreshed score recorded after origination"
    if column in LEAK_COLUMNS:
        return "Repayment, outstanding balance, or collection information from servicing"
    raise ValueError(f"Missing an exclusion reason for {column!r}.")


def missingness_audit(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Compare missing/present default rates and adjust Fisher p-values by Holm."""
    if not X.index.equals(y.index):
        raise ValueError("Predictors and outcomes must have the same index.")

    missing = X.isna()
    counts = missing.sum()
    defaults = missing.loc[y.eq(1)].sum()
    observed = len(y) - counts
    observed_defaults = y.sum() - defaults
    table = pd.DataFrame({
        "missing_n": counts,
        "present_n": observed,
        "missing_default_rate": defaults / counts.replace(0, np.nan),
        "present_default_rate": observed_defaults / observed.replace(0, np.nan),
        "missing_pct": counts / len(y) * 100,
    })
    table["gap_pp"] = 100 * (table["missing_default_rate"] - table["present_default_rate"])
    p_values = {
        column: fisher_exact([
            [defaults[column], counts[column] - defaults[column]],
            [observed_defaults[column], observed[column] - observed_defaults[column]],
        ]).pvalue
        for column in X.columns if counts[column] and observed[column]
    }
    ordered = pd.Series(p_values, dtype=float).sort_values()
    table["holm_p"] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    return table.sort_values("missing_pct", ascending=False, kind="stable")


def _category_scores(X_train: pd.Series, y_train: pd.Series, X_eval: pd.Series) -> pd.Series:
    """Fit smoothed default rates for the categorical audit only."""
    labels = X_train.astype("string").fillna("<missing>")
    rates = y_train.groupby(labels).agg(["sum", "size"])
    prior = y_train.mean()
    smoothed = (rates["sum"] + 20 * prior) / (rates["size"] + 20)
    return X_eval.astype("string").fillna("<missing>").map(smoothed).fillna(prior)


def single_feature_auc(
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    *,
    X_train: pd.DataFrame | None = None,
    y_train: pd.Series | None = None,
) -> pd.DataFrame:
    """Screen features with direction-independent AUC on the evaluation rows.

    Raw numeric scores use the training median for missing values. Raw category
    scores use smoothed training rates. Transformed inputs need no fitted scores.
    """
    if not X_eval.index.equals(y_eval.index) or y_eval.nunique() != 2:
        raise ValueError("Supply aligned evaluation predictors and both target classes.")
    if X_train is not None and (y_train is None or not X_train.index.equals(y_train.index)):
        raise ValueError("Supply aligned training predictors and targets for the raw audit.")

    rows = []
    for column, values in X_eval.items():
        if X_train is None:
            scores = values
        elif pd.api.types.is_numeric_dtype(values):
            observed = X_train[column].dropna()
            median = observed.median() if len(observed) else 0
            scores = values.fillna(median)
        else:
            scores = _category_scores(X_train[column], y_train, values)
        auc = roc_auc(y_eval, scores)
        rows.append((column, max(auc, 1 - auc)))

    table = pd.DataFrame(rows, columns=["feature", "auc"]).set_index("feature")
    table["flag_over_0_75"] = table["auc"].gt(0.75)
    return table.sort_values("auc", ascending=False, kind="stable")
