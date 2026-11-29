"""Reusable explanations in final default-probability units, including calibration,
and local SHAP explanations for saved LendingClub pipelines.

Grouped Monte Carlo Shapley uses complete random feature-order paths. Each path
telescopes from the mean background prediction to the row prediction, making
additivity testable. It is an approximate marginal explanation, not a causal one.
"""

import numpy as np
import pandas as pd

from .data import SEED
from .features import get_feature_names
from .tune import positive_probability


def feature_groups(X, active=None):
    """Keep derived duplicates together; credit age uses origination context only."""
    paired = {"risk_grade": ["grade", "sub_grade"],
              "fico": ["fico_range_low", "fico_range_high"],
              "credit_history": ["earliest_cr_line", "issue_year"]}
    engineered = {"risk_grade": "risk_grade_ordinal", "fico": "fico_average",
                  "credit_history": "credit_history_years", "annual_inc": "log_annual_inc",
                  "term": "term_months", "emp_length": "emp_length_years"}
    groups, used = {}, set()
    for name, columns in paired.items():
        available = [c for c in columns if c in X]
        if available and (active is None or engineered[name] in active):
            groups[name] = available
        used.update(available)
    for c in X:
        if c not in used and (active is None or engineered.get(c, c) in active):
            groups[c] = [c]
    return groups


def explain(model, row, *, background=None, groups=None, n_permutations=8, seed=42,
            batch_size=4096):
    """Explain one raw row; return additive group contributions and diagnostics.

Pass a small representative *training* background for research/UI comparisons.
Without one, use the schema's synthetic training median/mode reference. All
contributions are changes in the final probability, never unlabelled log-odds.
The caller controls display and must not treat hypothetical changes as advice.
"""
    row = pd.DataFrame([row]) if isinstance(row, (dict, pd.Series)) else pd.DataFrame(row)
    if len(row) != 1:
        raise ValueError("explain requires exactly one borrower row.")
    if n_permutations < 2:
        raise ValueError("Use at least two random-order paths.")
    reference = "representative training rows"
    if background is None:
        if not hasattr(model, "schema"):
            raise ValueError("Supply background rows or a model with a saved input schema.")
        background = pd.DataFrame([{c: spec["training_default"] for c, spec in model.schema["columns"].items()}])
        if "sub_grade" in background and "grade" in background:
            background["grade"] = background.sub_grade.astype("string").str[0]
        reference = "synthetic training marginal median/mode reference"
    background = pd.DataFrame(background).reindex(columns=row.columns).reset_index(drop=True)
    if background.empty:
        raise ValueError("Background must contain at least one row.")
    groups = groups or feature_groups(row)
    columns = [c for cols in groups.values() for c in cols]
    if len(set(columns)) != len(columns) or not set(columns).issubset(row.columns):
        raise ValueError("Feature groups must be disjoint raw-column subsets.")
    rng = np.random.RandomState(seed)
    names = list(groups)
    orders, blocks = [], []
    for _ in range(n_permutations):
        order = rng.permutation(len(names))
        orders.append(order)
        current = background.copy()
        blocks.append(current.copy())
        for index in order:
            cols = groups[names[index]]
            for c in cols:
                current[c] = row.iloc[0][c]
            blocks.append(current.copy())
    queries = pd.concat(blocks, ignore_index=True)
    scores = np.concatenate([positive_probability(model, queries.iloc[i:i + batch_size])
                             for i in range(0, len(queries), batch_size)])
    means = scores.reshape(n_permutations, len(names) + 1, len(background)).mean(axis=2)
    paths = np.zeros((n_permutations, len(names)))
    for i, order in enumerate(orders):
        paths[i, order] = np.diff(means[i])
    p = float(positive_probability(model, row)[0])
    baseline = float(means[:, 0].mean())
    values = paths.mean(axis=0)
    residual = float(p - baseline - values.sum())
    if abs(residual) > 1e-6:
        raise ValueError("Explanation is not additive; groups may omit an active model input.")
    return {"probability": p, "base_value": baseline,
            "contributions": dict(zip(names, values.tolist())),
            "path_std": dict(zip(names, paths.std(axis=0, ddof=1).tolist())),
            "additivity_residual": residual, "method": "grouped random-order marginal Shapley",
            "n_permutations": n_permutations, "background_rows": len(background),
            "reference": reference, "seed": seed,
            "limitation": "Monte Carlo attribution; correlated-field hybrids may be unrealistic; not causal."}


def explain_prediction(pipeline, row, background):
    """Explain one default probability relative to encoded training reference loans."""
    import shap

    if len(row) != 1 or background.empty:
        raise ValueError("Provide one raw loan and a nonempty training background.")
    preprocess = pipeline.named_steps["preprocess"]
    estimator = pipeline[1:]  # Keep PCA inside the explained prediction function.
    positive_column = list(pipeline.classes_).index(1)
    encoded_row = preprocess.transform(row)
    encoded_background = preprocess.transform(background)
    names = [name.split("__", 1)[-1] for name in get_feature_names(preprocess)]

    def default_probability(encoded):
        return estimator.predict_proba(encoded)[:, positive_column]

    explainer = shap.Explainer(
        default_probability, encoded_background, algorithm="permutation",
        feature_names=names, seed=SEED,
    )
    evaluations = 2 * (2 * encoded_row.shape[1] + 1)
    explanation = explainer(encoded_row, max_evals=evaluations, silent=True)[0]
    if not np.isclose(explanation.base_values + explanation.values.sum(),
                      default_probability(encoded_row)[0], atol=1e-6):
        raise RuntimeError("SHAP contributions do not reconcile to the model probability.")
    return explanation
