"""Three fresh full-protocol fits and warmed end-to-end inference for every artifact.

Each repeat runs in a fresh process. Peak RSS includes interpreter/data/model memory,
is sampled every 20 ms, and is not an allocation profiler. Calibrated repeats refit
the base through 2015 and fit their mapping on independent 2016 H1 rows.
"""

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from .analysis_common import (ROOT, OUT, JOBS, SEED, registry, frames, sample_indices,
    unwrap, savefig, finish, fingerprint, assert_identity, pareto_mask, plt)
from .benchmark import _fit, _sha256
from .calibration import CalibratedPipeline
from .model_loading import load_model, RawPredictor
from .temporal import development_partitions
from .tune import atomic_csv, atomic_json


def complexity(pipeline):
    est = pipeline.named_steps["estimator"]
    name = type(est).__name__
    result = {"estimator": name, "trees": 0, "nodes": None, "observed_max_depth": None,
              "linear_coefficients": None, "configured_depth": est.get_params().get("max_depth", est.get_params().get("depth")),
              "pca_components": getattr(pipeline.named_steps.get("pca"), "n_components_", None)}
    if hasattr(est, "tree_"):
        result.update(trees=1, nodes=int(est.tree_.node_count), observed_max_depth=int(est.tree_.max_depth))
    elif hasattr(est, "estimators_"):
        trees = np.asarray(est.estimators_, dtype=object).ravel()
        if len(trees) and hasattr(trees[0], "tree_"):
            result.update(trees=len(trees), nodes=sum(int(t.tree_.node_count) for t in trees),
                          observed_max_depth=max(int(t.tree_.max_depth) for t in trees))
    elif name == "XGBClassifier":
        table = est.get_booster().trees_to_dataframe()
        result.update(trees=int(table.Tree.nunique()), nodes=len(table))
    elif name == "LGBMClassifier":
        info = est.booster_.dump_model()["tree_info"]
        result.update(trees=len(info), nodes=sum(2 * t["num_leaves"] - 1 for t in info))
    elif name == "CatBoostClassifier":
        leaves = est.get_tree_leaf_counts()
        result.update(trees=int(est.tree_count_), nodes=int(sum(2 * leaves - 1)),
                      observed_max_depth=int(np.log2(leaves).max()))
    if hasattr(est, "coef_"):
        result["linear_coefficients"] = int(est.coef_.size + est.intercept_.size)
    return result


def worker(model_id, repeat, destination):
    train, _ = frames()
    entry = next(e for e in registry()["models"] if e["model_id"] == model_id)
    original = load_model(model_id)
    pipeline, old_map = unwrap(original)
    pipeline = clone(pipeline)
    through2015 = "__" in model_id
    fit = train.loc[train.issue_year.le(2015)] if through2015 else train
    if entry["calibration_method"] != "uncalibrated":
        parts = development_partitions(train, pd.read_parquet(ROOT / "data/processed/issue_months.parquet"))
        calibration = parts["calibration"]
        del parts
    gc.collect()
    before = psutil.Process().memory_info().rss
    with threadpool_limits(limits=JOBS):
        fit_seconds = _fit(pipeline, entry["source_model"], fit)
        map_seconds = 0.0
        if entry["calibration_method"] != "uncalibrated":
            mapped = CalibratedPipeline(pipeline, entry["calibration_method"])
            started = perf_counter()
            mapped.fit_calibrator(calibration.drop(columns="target"), calibration.target)
            map_seconds = perf_counter() - started
            fitted = RawPredictor(mapped, original.schema)
        else:
            fitted = RawPredictor(pipeline, original.schema)
    # Verify the repeated fit without using test labels or changing saved models.
    check = fitted.predict_proba(fit.drop(columns="target").iloc[:5])[:, 1]
    assert np.isfinite(check).all()
    memory = psutil.Process().memory_info()
    # Windows venv python.exe can be a redirector: query the actual worker itself.
    own_peak = int(getattr(memory, "peak_wset", memory.rss))
    atomic_json(Path(destination), {"model_id": model_id, "repeat": repeat,
        "fit_seconds": fit_seconds + map_seconds, "base_fit_seconds": fit_seconds,
        "calibration_fit_seconds": map_seconds, "fit_rows": len(fit), "seed": SEED,
        "baseline_rss_bytes": before, "worker_peak_rss_bytes": own_peak,
        "threads": JOBS, **complexity(pipeline)})


def run(repeats=3):
    folder = OUT / "analysis_C"
    folder.mkdir(parents=True, exist_ok=True)
    cache = ROOT / ".checkpoint5/efficiency"
    cache.mkdir(parents=True, exist_ok=True)
    config = {**fingerprint(), "repeats": repeats, "jobs": JOBS, "seed": SEED,
              "source": _sha256(Path(__file__)), "common_source": _sha256(ROOT / "src/analysis_common.py")}
    assert_identity(folder / "run.json", config)
    rows = []
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = str(JOBS)
    for entry in registry()["models"]:
        model_id = entry["model_id"]
        for repeat in range(repeats):
            path = cache / f"{model_id}.{repeat}.json"
            if not path.exists():
                print(f"Efficiency fit {model_id} repeat {repeat + 1}/{repeats}", flush=True)
                with (cache / f"{model_id}.{repeat}.log").open("w", encoding="utf-8") as log:
                    process = subprocess.Popen([sys.executable, "-m", "src.analysis_C", "--worker", model_id,
                        "--repeat", str(repeat), "--destination", str(path)], cwd=ROOT, env=env,
                        stdout=log, stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                    monitor, peak = psutil.Process(process.pid), 0
                    while process.poll() is None:
                        try:
                            processes = [monitor, *monitor.children(recursive=True)]
                            total = 0
                            for child in processes:
                                try:
                                    total += child.memory_info().rss
                                except psutil.NoSuchProcess:
                                    pass
                            peak = max(peak, total)
                        except psutil.NoSuchProcess:
                            pass
                        time.sleep(.02)
                    if process.returncode:
                        raise RuntimeError(f"Efficiency fit failed; see {log.name}")
                value = json.loads(path.read_text())
                peak = max(peak, value["worker_peak_rss_bytes"])
                value.update(peak_process_rss_bytes=peak,
                             rss_increase_over_fit_baseline_bytes=max(0, peak - value["baseline_rss_bytes"]))
                atomic_json(path, value)
            value = json.loads(path.read_text())
            if "peak_process_rss_bytes" not in value:
                raise ValueError(f"Incomplete memory monitor result: {path}")
            rows.append(value)
            atomic_csv(folder / "training_repeats.csv", pd.DataFrame(rows))
    # No competing fits/explanations run during the inference benchmark.
    _, test = frames()
    X = test.drop(columns="target")
    batches = [sample_indices(test.target, 1000, SEED + i) for i in range(10)]
    single = sample_indices(test.target, 100)
    timings, timing_rows = [], []
    final = pd.read_csv(ROOT / "results/checkpoint4/final_metrics.csv").set_index("model_id")
    for entry in registry()["models"]:
        model_id = entry["model_id"]
        model = load_model(model_id)
        with threadpool_limits(limits=JOBS):
            model.predict_proba(X.iloc[batches[0]])  # warm-up excluded
            batch_times, single_times = [], []
            for i, indices in enumerate(batches):
                sample = X.iloc[indices]
                start = perf_counter(); model.predict_proba(sample); seconds = perf_counter() - start
                batch_times.append(seconds)
                timing_rows.append({"model_id": model_id, "kind": "batch_1000", "repeat": i, "rows": 1000, "seconds": seconds})
            for i, index in enumerate(single):
                sample = X.iloc[[index]]
                start = perf_counter(); model.predict_proba(sample); seconds = perf_counter() - start
                single_times.append(seconds)
                timing_rows.append({"model_id": model_id, "kind": "single", "repeat": i, "rows": 1, "seconds": seconds})
        group = pd.DataFrame([r for r in rows if r["model_id"] == model_id])
        timings.append({"model_id": model_id, "roc_auc": float(final.loc[model_id, "roc_auc"]),
            "fit_mean_seconds": group.fit_seconds.mean(), "fit_std_seconds": group.fit_seconds.std(ddof=1),
            "fit_repeats": len(group), "fit_rows": int(group.fit_rows.iloc[0]),
            "batch_1000_mean_ms": 1000 * np.mean(batch_times), "batch_1000_std_ms": 1000 * np.std(batch_times, ddof=1),
            "single_mean_ms": 1000 * np.mean(single_times), "single_std_ms": 1000 * np.std(single_times, ddof=1),
            "single_p95_ms": 1000 * np.quantile(single_times, .95),
            "peak_rss_mean_MiB": group.peak_process_rss_bytes.mean() / 2**20,
            "peak_rss_max_MiB": group.peak_process_rss_bytes.max() / 2**20,
            "model_MB": entry["model_bytes"] / 1e6,
            **{k: group.iloc[0][k] for k in ("estimator", "trees", "nodes", "observed_max_depth", "configured_depth", "linear_coefficients", "pca_components")}})
        del model
        gc.collect()
        print(f"Efficiency inference complete: {model_id}", flush=True)
    table = pd.DataFrame(timings)
    for cost in ("fit_mean_seconds", "batch_1000_mean_ms", "single_mean_ms", "model_MB"):
        table[f"pareto_{cost}"] = pareto_mask(table[cost], table.roc_auc)
    atomic_csv(folder / "inference_repeats.csv", pd.DataFrame(timing_rows))
    atomic_csv(folder / "efficiency.csv", table)
    figures = ROOT / "figures/analysis_C"
    for cost, unit in (("fit_mean_seconds", "Mean full-protocol fit (seconds)"),
                       ("batch_1000_mean_ms", "End-to-end prediction of 1,000 rows (ms)"),
                       ("single_mean_ms", "End-to-end single-row prediction (ms)"),
                       ("model_MB", "Compressed pipeline size (MB, decimal)")):
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.scatter(table[cost], table.roc_auc, s=45, label="Final artifacts")
        front = table.loc[table[f"pareto_{cost}"]].sort_values(cost)
        ax.plot(front[cost], front.roc_auc, "o--", c="crimson", label="Pareto frontier")
        for _, r in table.iterrows():
            ax.annotate(r.model_id, (r[cost], r.roc_auc), xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.set(xscale="log", xlabel=unit, ylabel="Frozen held-out ROC-AUC", title="Performance–cost trade-off · all 20 final artifacts")
        ax.legend(); savefig(fig, figures / f"auc_vs_{cost}.png")
    for column, label, error in (("fit_mean_seconds", "Full-protocol fit time (seconds)", "fit_std_seconds"),
                                  ("single_mean_ms", "End-to-end single-row latency (ms)", "single_std_ms"),
                                  ("peak_rss_mean_MiB", "Whole-worker peak resident memory (MiB)", None)):
        fig, ax = plt.subplots(figsize=(13, 8))
        ax.barh(table.model_id, table[column], xerr=table[error] if error else None)
        ax.set(xlabel=label, title="Measured model efficiency" + (" · mean ± sample SD" if error else " · sampled RSS, not isolated allocations"))
        savefig(fig, figures / f"{column}.png")
    fastest = table.sort_values("single_mean_ms").iloc[0]
    best = table.sort_values("roc_auc", ascending=False).iloc[0]
    near = table.loc[table.roc_auc.ge(best.roc_auc - .01)].sort_values("single_mean_ms").iloc[0]
    finish(folder / "findings.md", f"""# Findings and conclusions — Analysis C

1. The fastest measured single-row artifact is **{fastest.model_id}**, {fastest.single_mean_ms:.2f} ± {fastest.single_std_ms:.2f} ms, with test AUC {fastest.roc_auc:.4f}. This includes input validation, feature engineering, preprocessing and prediction; a warmed model is already in memory.
2. The highest AUC is **{best.model_id}**, {best.roc_auc:.4f}; among artifacts within 0.01 AUC of it, the lowest measured single-row mean is **{near.model_id}**, {near.single_mean_ms:.2f} ms. This is a post-hoc descriptive latency option, not a change to the frozen deployment selection.
3. Training cost is measured using three fresh full-protocol fits per artifact. The slowest mean is {table.loc[table.fit_mean_seconds.idxmax(), 'model_id']} at {table.fit_mean_seconds.max():.2f} s. PCA can add preprocessing cost and rotate useful tree split directions, so fewer columns need not mean faster fitting.

Use the Pareto plots to choose a cost constraint, rather than dividing AUC by time: AUC has a chance baseline and is not a ratio-scale benefit. Calibrated bases and their references use 153,604 rows through 2015, while full uncalibrated models use 208,070 rows through 2016. Compare these training budgets explicitly. All repetitions use seed 42, four CPU threads and fresh worker processes, sequentially, without simultaneous analysis computation. SD measures machine/runtime variation, not predictive uncertainty. Peak RSS is the maximum sampled whole-process RSS (20 ms interval), including interpreter, inputs and loaded reference model; short peaks can be missed. Tree/node and coefficient counts describe different structures and are not equivalent parameter counts. No deployment model, threshold or hyperparameter was changed using these test comparisons.
""")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--destination")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.repeat, args.destination)
    else:
        run()
