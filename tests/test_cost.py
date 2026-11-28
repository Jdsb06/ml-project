import numpy as np
import pytest

from src.cost import best_threshold, cost_curve, decline_at, policy_metrics
from src.evaluate import evaluate, f1_optimal_threshold


def test_threshold_curve_respects_tied_scores_and_endpoints():
    target = np.array([0, 1, 0, 1, 1])
    scores = np.array([0.0, 0.35, 0.35, 0.8, 1.0])
    curve = cost_curve(target, scores, ratio=3)
    assert curve["threshold"].tolist() == [1.0, 0.8, 0.35, 0.0]
    for row in curve.itertuples(index=False):
        decision = decline_at(scores, row.threshold)
        assert row.cost == policy_metrics(target, decision, 3)["total_cost"]
    assert best_threshold(curve) == 0.35
    best_f1 = evaluate(target, scores, threshold=f1_optimal_threshold(target, scores))["f1"]
    assert best_f1 == max(evaluate(target, scores, t)["f1"] for t in curve["threshold"])


def test_policy_metrics_no_approvals_and_approve_all():
    target = [0, 1]
    assert np.isnan(policy_metrics(target, [True, True])["approved_default_rate"])
    assert policy_metrics(target, [False, False]) == pytest.approx({
        "total_cost": 10, "approval_rate": 1, "approved_default_rate": 0.5,
        "savings": 0, "savings_rate": 0,
    })
