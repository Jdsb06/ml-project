"""Validation-tuned policies for the positive class, default."""

import numpy as np
import pandas as pd

from .evaluate import decision_counts, f1_optimal_threshold, threshold_counts

BASE_RATIO = 10
SENSITIVITY_RATIOS = (1, 3, 5, 10, 20)
GRADES = tuple("ABCDEFG")


def decline_at(probabilities, threshold):
    """Decline loans scoring at or above the default-probability threshold."""
    if not 0 <= threshold <= 1:
        raise ValueError("The default-probability threshold must be between 0 and 1.")
    return np.asarray(probabilities) >= threshold


def cost_totals(false_negatives, false_positives, ratio=BASE_RATIO):
    """Price a missed default at ratio units and a rejected paid loan at one unit."""
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("The cost ratio must be positive and finite.")
    return ratio * false_negatives + false_positives


def cost_curve(y_true, probabilities, ratio=BASE_RATIO):
    """Estimate historical portfolio cost at every distinct score boundary."""
    thresholds, fp, tp = threshold_counts(y_true, probabilities)
    return pd.DataFrame({
        "threshold": thresholds,
        "cost": cost_totals(np.sum(y_true) - tp, fp, ratio),
    })


def best_threshold(curve):
    """Minimize cost and approve more loans on ties."""
    return float(curve.loc[curve["cost"].idxmin(), "threshold"])


def policy_metrics(y_true, decline, ratio=BASE_RATIO):
    """Report empirical cost and volume for a binary decline policy."""
    tn, fp, fn, tp = decision_counts(y_true, decline)
    approved = tn + fn
    total_cost = cost_totals(fn, fp, ratio)
    approve_all_cost = cost_totals(fn + tp, 0, ratio)
    return {
        "total_cost": total_cost,
        "approval_rate": approved / len(y_true),
        "approved_default_rate": fn / approved if approved else np.nan,
        "savings": approve_all_cost - total_cost,
        "savings_rate": 1 - total_cost / approve_all_cost if approve_all_cost else np.nan,
    }


def _grade_declines(grades, accepted_grades):
    return ~grades.astype("string").str.strip().str.upper().isin(accepted_grades)


def compare_policies(validation, test, model_id, ratio=BASE_RATIO):
    """Select all tuned policies on validation and score the fixed policies on test."""
    val_y = validation["target"]
    test_y = test["target"]
    val_scores = validation[model_id]
    test_scores = test[model_id]
    cost_at = best_threshold(cost_curve(val_y, val_scores, ratio))
    f1_at = f1_optimal_threshold(val_y, val_scores)
    # Compare all monotone rules. Descending grade coverage breaks ties toward more approvals.
    grade_options = [GRADES[:n] for n in range(len(GRADES), -1, -1)]
    accepted = min(grade_options, key=lambda grades: policy_metrics(
        val_y, _grade_declines(validation["grade"], grades), ratio,
    )["total_cost"])
    grade_rule = f"A–{accepted[-1]}" if len(accepted) > 1 else "".join(accepted) or "None"
    policies = [
        ("Approve all", "All", np.zeros(len(test), dtype=bool)),
        ("Decline all", "None", np.ones(len(test), dtype=bool)),
        ("Default threshold", 0.5, decline_at(test_scores, 0.5)),
        ("F1-optimal threshold", f1_at, decline_at(test_scores, f1_at)),
        ("Cost-optimal threshold", cost_at, decline_at(test_scores, cost_at)),
        ("Grade-based policy", grade_rule, _grade_declines(test["grade"], accepted)),
    ]
    return pd.DataFrame([
        {"policy": name, "approval_rule": rule, **policy_metrics(test_y, decline, ratio)}
        for name, rule, decline in policies
    ]).set_index("policy")


def sensitivity_table(validation, test, model_ids, ratios=SENSITIVITY_RATIOS):
    """Retune cost on validation per model and ratio, then measure on the holdout."""
    rows = []
    for model_id in model_ids:
        counts = threshold_counts(validation["target"], validation[model_id])
        thresholds, fp, tp = counts
        fn = validation["target"].sum() - tp
        for ratio in ratios:
            threshold = float(thresholds[np.argmin(cost_totals(fn, fp, ratio))])
            decline = decline_at(test[model_id], threshold)
            rows.append({
                "model": model_id, "ratio": ratio, "threshold": threshold,
                **policy_metrics(test["target"], decline, ratio),
            })
    return pd.DataFrame(rows)
