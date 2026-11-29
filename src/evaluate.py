"""Shared default-class metrics and benchmarking log."""

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    precision_recall_curve,
    recall_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)

METRIC_NAMES = ("roc_auc", "pr_auc", "f1", "precision", "recall", "ks", "brier")


def roc_auc(y_true, y_score) -> float:
    """Compute ROC-AUC from probabilities or any continuous ranking score."""
    return float(roc_auc_score(y_true, y_score))


def _check_scores(y_true, y_proba):
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)
    if y_true.ndim != 1 or y_proba.shape != y_true.shape:
        raise ValueError("Provide matching one-dimensional labels and default probabilities.")
    if not np.array_equal(np.unique(y_true), [0, 1]):
        raise ValueError("Labels must contain both classes, 0 (paid) and 1 (default).")
    if not np.isfinite(y_proba).all() or ((y_proba < 0) | (y_proba > 1)).any():
        raise ValueError("Default probabilities must be finite and between 0 and 1.")
    return y_true, y_proba


def evaluate(y_true, y_proba, threshold: float = 0.5) -> dict[str, float]:
    """Evaluate binary labels and the predicted probability of default (class 1).

    PR-AUC uses average precision. KS is the maximum absolute gap between TPR and FPR.
    Both outcome classes must be present to calculate ROC-AUC and KS.
    """
    y_true, y_proba = _check_scores(y_true, y_proba)
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    y_pred = y_proba >= threshold
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    return {
        "roc_auc": roc_auc(y_true, y_proba),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "ks": float(np.max(np.abs(tpr - fpr))),
        "brier": float(brier_score_loss(y_true, y_proba)),
    }


def ranking_curves(y_true, y_proba):
    """Return ROC and precision-recall coordinates for the default class."""
    y_true, y_proba = _check_scores(y_true, y_proba)
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    return (fpr, tpr), (recall, precision)


def decision_counts(y_true, decline):
    """Return TN, FP, FN and TP for a policy where decline is the positive decision."""
    return confusion_matrix(y_true, decline, labels=[0, 1]).ravel()


def threshold_counts(y_true, y_proba):
    """Return thresholds in descending order with exact FP and TP counts.

    The endpoints are included, and score ties always receive the same decision.
    """
    y_true, y_proba = _check_scores(y_true, y_proba)
    fpr, tpr, thresholds = roc_curve(y_true, y_proba, drop_intermediate=False)
    thresholds[0] = 1.0  # Infinity from ROC represents zero declines.
    if thresholds[0] == thresholds[1]:  # A score of exactly 1 must be declined at 1.
        thresholds, fpr, tpr = thresholds[1:], fpr[1:], tpr[1:]
    if thresholds[-1] > 0:
        thresholds, fpr, tpr = np.append(thresholds, 0), np.append(fpr, 1), np.append(tpr, 1)
    positives = int(y_true.sum())
    return thresholds, np.rint(fpr * (len(y_true) - positives)).astype(int), np.rint(tpr * positives).astype(int)


def f1_optimal_threshold(y_true, y_proba):
    """Maximize default-class F1 and prefer the higher threshold on ties."""
    thresholds, fp, tp = threshold_counts(y_true, y_proba)
    f1 = 2 * tp / (tp + fp + np.sum(y_true))
    return float(thresholds[np.argmax(f1)])


def append_metrics(
    model_name: str,
    metrics: dict[str, float],
    train_seconds: float,
    inference_seconds: float,
    path: str | Path = "results/metrics.csv",
    *,
    extra: dict | None = None,
) -> None:
    """Append one result, with elapsed training and inference times in seconds."""
    row = {
        "model": model_name,
        "train_seconds": train_seconds,
        "inference_seconds": inference_seconds,
        **{name: metrics[name] for name in METRIC_NAMES},
    }
    if extra:
        if set(extra).intersection(row):
            raise ValueError("Extra fields must not overwrite shared metric fields.")
        row.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open(newline="", encoding="utf-8") as file:
            if next(csv.reader(file)) != list(row):
                raise ValueError("Metric CSV schema differs; use a separate results file.")
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def f1_optimal_threshold(y_validation, probabilities) -> float:
    """Maximize validation F1, breaking ties by choosing the largest threshold.

    Call with a chronological validation partition, never with test outcomes.
    The terminal PR point has no threshold and is omitted.
    """
    evaluate(y_validation, probabilities)  # Shared validation of labels/probabilities.
    precision, recall, thresholds = precision_recall_curve(y_validation, probabilities)
    denominator = precision[:-1] + recall[:-1]
    scores = np.divide(
        2 * precision[:-1] * recall[:-1], denominator,
        out=np.zeros_like(denominator), where=denominator > 0,
    )
    return float(thresholds[np.flatnonzero(scores == scores.max())[-1]])


def threshold_report(y_true, probabilities, threshold) -> dict:
    """Shared classification metrics and confusion counts at a fixed threshold."""
    metrics = evaluate(y_true, probabilities, threshold)
    tn, fp, fn, tp = confusion_matrix(
        y_true, np.asarray(probabilities) >= threshold, labels=[0, 1],
    ).ravel()
    return {**metrics, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def classification_curves(y_true, probabilities) -> dict:
    """Return ROC and PR coordinates for plotting, keeping evaluation centralized."""
    evaluate(y_true, probabilities)
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    return {"fpr": fpr, "tpr": tpr, "precision": precision, "recall": recall}


def probability_diagnostics(y_true, probabilities, bins=10):
    """Equal-width ECE on [0,1], weighted by bin counts; empty bins contribute zero."""
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("Calibration bin count must be a positive integer.")
    result = evaluate(y_true, probabilities)
    y = np.asarray(y_true)
    p = np.asarray(probabilities)
    index = np.minimum((p * bins).astype(int), bins - 1)
    reliability = []
    ece = 0.0
    for i in range(bins):
        mask = index == i
        if not mask.any():
            continue
        predicted, observed = float(p[mask].mean()), float(y[mask].mean())
        ece += mask.mean() * abs(predicted - observed)
        reliability.append({"bin": i, "count": int(mask.sum()), "mean_probability": predicted,
                            "default_frequency": observed})
    return {**result, "log_loss": float(log_loss(y, p, labels=[0, 1])), "ece": float(ece)}, reliability
