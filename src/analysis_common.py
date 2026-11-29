"""Shared, auditable inputs and plotting conventions for Checkpoint 5."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .benchmark import _sha256
from .calibration import CalibratedPipeline
from .model_loading import RawPredictor
from .temporal import ROOT, row_hashes
from .tune import atomic_csv, atomic_json, positive_probability

OUT = ROOT / "results/checkpoint5"
DPI = 170
SEED = 42
JOBS = 4


def registry():
    return json.loads((ROOT / "models/model_registry.json").read_text())


def frames():
    return tuple(pd.read_parquet(ROOT / f"data/processed/{name}.parquet") for name in ("train", "test"))


def sample_indices(y, n, seed=SEED):
    y = np.asarray(y)
    if n >= len(y):
        return np.arange(len(y))
    chosen, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    return np.sort(chosen)


def unwrap(model):
    """Keep the scoring wrapper, optional calibration map and fitted pipeline distinct."""
    current = model.base_pipeline if isinstance(model, RawPredictor) else model
    mapping = current if isinstance(current, CalibratedPipeline) else None
    pipeline = current.base_pipeline if mapping is not None else current
    return pipeline, mapping


def predictions(entry, test):
    path = ROOT / f"results/checkpoint4/predictions/{entry['model_id']}.test.npz"
    with np.load(path) as saved:
        assert np.array_equal(saved["row_hash"], row_hashes(test)), path
        assert np.array_equal(saved["y_true"], test.target), path
        p = saved["probabilities"].copy()
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    return p


def savefig(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def grid(n, *, cols=4, width=4.2, height=3.5):
    fig, axes = plt.subplots(int(np.ceil(n / cols)), cols,
                             figsize=(cols * width, int(np.ceil(n / cols)) * height), squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes


def finish(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def fingerprint():
    baseline = (ROOT / "results/metrics.csv").read_bytes().replace(b"\r\n", b"\n")
    return {"registry": _sha256(ROOT / "models/model_registry.json"),
            "train": _sha256(ROOT / "data/processed/train.parquet"),
            "test": _sha256(ROOT / "data/processed/test.parquet"),
            "baseline_metrics": hashlib.sha256(baseline).hexdigest()}


def assert_identity(path, config):
    if path.exists():
        previous = json.loads(path.read_text())
        if previous != config:
            raise ValueError(f"Incompatible analysis cache at {path}; archive it before changing the experiment.")
    else:
        atomic_json(path, config)


def pareto_mask(cost, score):
    """Maximize score, minimize cost; exact duplicates remain on the frontier."""
    cost, score = np.asarray(cost), np.asarray(score)
    return np.array([not np.any((cost <= c) & (score >= s) & ((cost < c) | (score > s)))
                     for c, s in zip(cost, score)])
