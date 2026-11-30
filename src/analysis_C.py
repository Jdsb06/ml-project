"""Three fresh full-protocol fits and warmed end-to-end inference for every artifact.

Each repeat runs in a fresh process. OS peak RSS includes interpreter/data/model
memory and is not an allocation profiler. Calibrated repeats refit
the base through 2015 and fit their mapping on independent 2016 H1 rows.
"""

import argparse
import gc
import json
import os
import platform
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

from .analysis_common import (ROOT, OUT, SEED, registry, frames, sample_indices,
    unwrap, savefig, finish, fingerprint, assert_identity, pareto_mask, plt)
from .benchmark import _fit, _sha256
from .calibration import CalibratedPipeline
from .model_loading import load_model, RawPredictor
from .temporal import development_partitions
from .tune import atomic_csv, atomic_json

TIMING_THREADS = 2


def complexity(pipeline):
    est = pipeline.named_steps["estimator"]
    name = type(est).__name__
    result = {"estimator": name, "trees": 0, "nodes": None, "leaves": None, "observed_max_depth": None,
              "linear_coefficients": None, "configured_depth": est.get_params().get("max_depth", est.get_params().get("depth")),
              "pca_components": getattr(pipeline.named_steps.get("pca"), "n_components_", None)}
    if hasattr(est, "tree_"):
        result.update(trees=1, nodes=int(est.tree_.node_count), leaves=est.get_n_leaves(),
                      observed_max_depth=int(est.tree_.max_depth))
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
    with threadpool_limits(limits=TIMING_THREADS):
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
    if os.name == "nt":
        own_peak = int(memory.peak_wset)
    else:
        import resource
        own_peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
    atomic_json(Path(destination), {"model_id": model_id, "repeat": repeat,
        "fit_seconds": fit_seconds + map_seconds, "base_fit_seconds": fit_seconds,
        "calibration_fit_seconds": map_seconds, "fit_rows": len(fit), "seed": SEED,
        "baseline_rss_bytes": before, "worker_peak_rss_bytes": own_peak,
        "threads": TIMING_THREADS, **complexity(pipeline)})


def run(repeats=3):
    folder = OUT / "analysis_C"
    folder.mkdir(parents=True, exist_ok=True)
    cache = ROOT / ".checkpoint5/efficiency"
    cache.mkdir(parents=True, exist_ok=True)
    config = {**fingerprint(), "repeats": repeats, "jobs": TIMING_THREADS, "seed": SEED,
              "source": _sha256(Path(__file__)), "common_source": _sha256(ROOT / "src/analysis_common.py")}
    assert_identity(folder / "run.json", config)
    hardware = OUT / "hardware.json"
    if not hardware.exists():
        cpu = platform.processor()
        cpuinfo = Path("/proc/cpuinfo")
        if not cpu and cpuinfo.is_file():
            cpu = next((line.partition(":")[2].strip() for line in cpuinfo.read_text().splitlines()
                        if line.startswith("model name")), platform.machine())
        memory = psutil.virtual_memory()
        atomic_json(hardware, {"platform": platform.platform(), "python": platform.python_version(),
            "cpu": cpu or platform.machine(), "logical_cpus": psutil.cpu_count(), "threads_per_fit": TIMING_THREADS,
            "ram_bytes": memory.total, "available_ram_bytes_at_start": memory.available,
            "estimator_device": "CPU"})
    rows = []
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = str(TIMING_THREADS)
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
                    # OS worker high-water marks avoid active polling overhead and
                    # Windows venv redirector accounting errors.
                    process.wait()
                    if process.returncode:
                        raise RuntimeError(f"Efficiency fit failed; see {log.name}")
                value = json.loads(path.read_text())
                peak = value["worker_peak_rss_bytes"]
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
        with threadpool_limits(limits=TIMING_THREADS):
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
            **{k: group.iloc[0][k] for k in ("estimator", "trees", "nodes", "leaves", "observed_max_depth", "configured_depth", "linear_coefficients", "pca_components")}})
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
        ax.set(xlabel=label, title="Measured model efficiency" + (" · mean ± sample SD" if error else " · OS worker peak RSS, not isolated allocations"))
        savefig(fig, figures / f"{column}.png")
    fastest = table.sort_values("single_mean_ms").iloc[0]
    best = table.sort_values("roc_auc", ascending=False).iloc[0]
    near = table.loc[table.roc_auc.ge(best.roc_auc - .01)].sort_values("single_mean_ms").iloc[0]
    fit_sizes = ", ".join(f"{count:,}" for count in sorted(table.fit_rows.unique()))
    finish(folder / "findings.md", f"""# Findings and conclusions — Analysis C

1. The fastest measured single-row artifact is **{fastest.model_id}**, {fastest.single_mean_ms:.2f} ± {fastest.single_std_ms:.2f} ms, with test AUC {fastest.roc_auc:.4f}. This includes input validation, feature engineering, preprocessing and prediction; a warmed model is already in memory.
2. The highest AUC is **{best.model_id}**, {best.roc_auc:.4f}; among artifacts within 0.01 AUC of it, the lowest measured single-row mean is **{near.model_id}**, {near.single_mean_ms:.2f} ms. This is a post-hoc descriptive latency option, not a change to the frozen deployment selection.
3. Training cost is measured using three fresh full-protocol fits per artifact. The slowest mean is {table.loc[table.fit_mean_seconds.idxmax(), 'model_id']} at {table.fit_mean_seconds.max():.2f} s. PCA can add preprocessing cost and rotate useful tree split directions, so fewer columns need not mean faster fitting.

Compare the Pareto frontier at the latency or memory budget relevant to the deployment. AUC has a chance baseline, so dividing it by time obscures the trade-off. The experiments use {fit_sizes} training rows depending on the artifact. Calibrated bases and their references are fitted through 2015, and full refits are fitted through 2016. Repetitions use seed 42, {TIMING_THREADS} configured CPU threads and sequential fresh worker processes. SD measures variation across timing repeats. Peak RSS includes the interpreter, model and inputs in the worker. The tree, leaf, node and coefficient counts describe distinct structures. These results were produced after freezing model selection and thresholds.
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
