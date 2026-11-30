"""Summarize the frozen cohorts for the app's public, row-free demo."""

import gzip
import json

import numpy as np
import pandas as pd

from app.utils import ROOT, input_defaults, offer_bounds
from src.cost import cost_totals
from src.evaluate import ranking_curves, threshold_counts

DEMO_PATH = ROOT / "app" / "demo_inputs.json.gz"
RATIOS = range(1, 21)
THRESHOLD_STEP = 0.001


def sample_positions(total, maximum):
    return np.linspace(0, total - 1, min(total, maximum), dtype=int)


def validation_summary(target, scores):
    """Keep exact costs at slider positions and exact optima for all supported ratios."""
    thresholds, false_positives, true_positives = threshold_counts(target, scores)
    defaults = int(np.sum(target))
    false_negatives = defaults - true_positives
    optimum = {
        str(ratio): float(thresholds[np.argmin(cost_totals(false_negatives, false_positives, ratio))])
        for ratio in RATIOS
    }
    manual = np.arange(1001) / 1000
    grid = np.union1d(manual, list(optimum.values()))
    # Count all scores at or above each grid threshold, including ties.
    positions = np.searchsorted(-thresholds, -grid, side="right") - 1
    return {
        "defaults": defaults,
        "threshold": grid.tolist(),
        "fp": false_positives[positions].tolist(),
        "fn": false_negatives[positions].tolist(),
        "optimum": optimum,
    }


def ranking_summary(target, scores):
    """Return sampled coordinates for the charts. Reported metrics use all test rows."""
    curves = {}
    for name, (x, y) in zip(("roc", "pr"), ranking_curves(target, scores), strict=True):
        indices = sample_positions(len(x), 400)
        curves[name] = np.column_stack((x[indices], y[indices])).round(7).tolist()
    return curves


def summarize_demo(registry, fit, validation, test):
    defaults, numeric, choices = input_defaults(fit)
    models = registry["models"]
    return {
        "fit_through_year": registry["fit_through_year"],
        "validation_label": registry["validation_label"],
        "validation_rows": len(validation),
        "test_rows": len(test),
        "test_default_rate": float(test["target"].mean()),
        "form": {
            "defaults": {key: None if pd.isna(value) else value for key, value in defaults.items()},
            "numeric": numeric,
            "choices": choices,
            "bounds": offer_bounds(fit),
        },
        "model_hashes": {key: record["artifact_sha256"] for key, record in models.items()},
        "validation": {key: validation_summary(validation["target"], validation[key]) for key in models},
        "ranking": {key: ranking_summary(test["target"], test[key]) for key in models},
    }


def read_demo(path, registry):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        demo = json.load(handle)
    hashes = {key: record["artifact_sha256"] for key, record in registry["models"].items()}
    if (demo["model_hashes"] != hashes or demo["fit_through_year"] != registry["fit_through_year"]
            or demo["validation_label"] != registry.get("validation_label")):
        raise ValueError("The demo summaries do not match this model bundle. Use the published ZIP or run the research replay.")
    return demo
