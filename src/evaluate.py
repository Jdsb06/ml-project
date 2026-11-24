"""Shared default-class metrics and benchmarking log."""

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

METRIC_NAMES = ("roc_auc", "pr_auc", "f1", "precision", "recall", "ks", "brier")


def roc_auc(y_true, y_score) -> float:
    """Compute ROC-AUC from probabilities or any continuous ranking score."""
    return float(roc_auc_score(y_true, y_score))


def evaluate(y_true, y_proba, threshold: float = 0.5) -> dict[str, float]:
    """Evaluate binary labels and the predicted probability of default (class 1).

    PR-AUC uses average precision. KS is the maximum absolute gap between TPR and FPR.
    Both outcome classes must be present to calculate ROC-AUC and KS.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)
    if y_true.ndim != 1 or y_proba.shape != y_true.shape:
        raise ValueError("Provide matching one-dimensional labels and default probabilities.")
    if not np.array_equal(np.unique(y_true), [0, 1]):
        raise ValueError("Labels must contain both classes, 0 (paid) and 1 (default).")
    if not np.isfinite(y_proba).all() or ((y_proba < 0) | (y_proba > 1)).any():
        raise ValueError("Default probabilities must be finite and between 0 and 1.")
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


def append_metrics(
    model_name: str,
    metrics: dict[str, float],
    train_seconds: float,
    inference_seconds: float,
    path: str | Path = "results/metrics.csv",
) -> None:
    """Append one result, with elapsed training and inference times in seconds."""
    row = {
        "model": model_name,
        "train_seconds": train_seconds,
        "inference_seconds": inference_seconds,
        **{name: metrics[name] for name in METRIC_NAMES},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
