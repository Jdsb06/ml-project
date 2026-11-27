"""Validation-only dimensionality study; test reporting follows frozen selection."""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .benchmark import _fit, _sha256
from .evaluate import evaluate
from .features import linear_preprocessor
from .models import MODEL_NAMES, MODEL_REGISTRY
from .temporal import ROOT, development_partitions
from .tune import atomic_csv, atomic_json, positive_probability


def run_pca(data_dir=ROOT / "data/processed", out=ROOT / "results/checkpoint4", jobs=4):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out, data_dir = Path(out), Path(data_dir)
    train = pd.read_parquet(data_dir / "train.parquet")
    parts = development_partitions(train, pd.read_parquet(data_dir / "issue_months.parquet"))
    fit, val = parts["fit"], parts["validation"]
    best = json.loads((out / "best_params.json").read_text())
    identity = {"train_sha256": _sha256(data_dir / "train.parquet"), "best_parameters": best,
                "implementation_sha256": _sha256(Path(__file__))}
    identity_path = out / "pca_run.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Incompatible PCA cache; archive the prior PCA experiment before explicit retraining.")
    atomic_json(identity_path, identity)
    tuning = pd.read_csv(out / "tuning_summary.csv")
    eligible = tuning.loc[tuning.model.isin(MODEL_NAMES[:7])]
    if eligible.empty:
        raise ValueError("Finish at least one tree/boosting search before the additional PCA comparison.")
    major = eligible.sort_values(["roc_auc", "pr_auc"], ascending=False).iloc[0].model
    names = list(dict.fromkeys(["pca_logistic", "pca_random_forest", major]))
    figures = ROOT / "figures/checkpoint4/pca"
    figures.mkdir(parents=True, exist_ok=True)
    cache = ROOT / ".checkpoint4/pca"
    cache.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=jobs):
        prep = linear_preprocessor()
        matrix = prep.fit_transform(fit.drop(columns="target"), fit.target)
        full = PCA(svd_solver="full", random_state=42).fit(matrix)
    variance = full.explained_variance_ratio_
    cumulative = np.cumsum(variance)
    dimensions = {str(v): int(np.searchsorted(cumulative, v) + 1) for v in (0.9, 0.95, 0.99)}
    atomic_json(out / "pca_variance.json", {"features": matrix.shape[1], "components": dimensions,
                "individual": variance.tolist(), "cumulative": cumulative.tolist(),
                "dense_matrix_bytes": matrix.nbytes, "train_rows": len(fit)})
    for values, filename, title, ylabel in (
        (variance, "scree", "Individual explained variance · fit through 2014", "Explained variance ratio"),
        (cumulative, "cumulative_variance", "Cumulative explained variance · fit through 2014", "Cumulative variance ratio"),
    ):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(np.arange(1, len(values) + 1), values)
        ax.set(xlabel="Principal component", ylabel=ylabel, title=title)
        ax.grid(alpha=0.2)
        fig.tight_layout(); fig.savefig(figures / f"{filename}.png", dpi=160); plt.close(fig)
    # Visualization only: deterministic stratified row selection; PCA fit remains on full fit rows.
    from sklearn.model_selection import train_test_split

    indices, _ = train_test_split(np.arange(len(fit)), train_size=min(4000, len(fit) - 2),
                                  stratify=fit.target, random_state=42)
    projected = full.transform(matrix[indices])[:, :3]
    for dims in (2, 3):
        fig = plt.figure(figsize=(9, 6))
        ax = fig.add_subplot(111, projection="3d" if dims == 3 else None)
        for label, title in ((0, "Fully paid"), (1, "Default")):
            mask = fit.target.to_numpy()[indices] == label
            ax.scatter(*[projected[mask, i] for i in range(dims)], s=5, alpha=0.35, label=title)
        ax.set(xlabel="PC1", ylabel="PC2", title=f"{dims}D training PCA projection · stratified n={len(indices):,}, seed 42")
        if dims == 3:
            ax.set_zlabel("PC3")
        ax.legend(); fig.tight_layout(); fig.savefig(figures / f"projection_{dims}d.png", dpi=160); plt.close(fig)
    del matrix, full, prep
    gc.collect()
    path = out / "pca_experiments.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    completed = {(r["model"], r["setting"]) for r in rows}
    settings = [2, 5, 10, 20, 50, 0.9, 0.95, 0.99, "original"]
    for name in names:
        for setting in settings:
            label = str(setting)
            if (name, label) in completed:
                continue
            if isinstance(setting, int) and setting > len(variance):
                rows.append({"model": name, "setting": label, "status": "skipped",
                             "error": f"{setting} components exceed fitted rank/dimensions {len(variance)}"})
                atomic_csv(path, pd.DataFrame(rows))
                continue
            print(f"PCA experiment {name}: {label}", flush=True)
            pipeline = MODEL_REGISTRY[name](fit.target, n_jobs=jobs).set_params(**best[name])
            estimator = pipeline.named_steps["estimator"]
            steps = [("preprocessor", linear_preprocessor())]
            if setting != "original":
                steps.append(("pca", PCA(n_components=setting, svd_solver="full", random_state=42)))
            steps.append(("estimator", estimator))
            pipeline = Pipeline(steps)
            with threadpool_limits(limits=jobs):
                elapsed = _fit(pipeline, name, fit)
                stamp = perf_counter()
                p = positive_probability(pipeline, val.drop(columns="target"))
                inference = perf_counter() - stamp
                metrics = evaluate(val.target, p)
            encoded = len(pipeline.named_steps["preprocessor"].get_feature_names_out())
            pc = pipeline.named_steps.get("pca")
            artifact = cache / f"{name}_{label}.joblib"
            joblib.dump(pipeline, artifact, compress=3)
            rows.append({"model": name, "setting": label, "status": "complete", "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"], "components": int(pc.n_components_) if pc else encoded,
                "encoded_features": encoded, "variance": float(pc.explained_variance_ratio_.sum()) if pc else 1.,
                "reduction_pct": 100 * (1 - (pc.n_components_ if pc else encoded) / encoded),
                "fit_seconds": elapsed, "inference_seconds": inference, "model_bytes": artifact.stat().st_size,
                "train_rows": len(fit), "validation_rows": len(val), "error": ""})
            atomic_csv(path, pd.DataFrame(rows))
            del pipeline, estimator, p
            gc.collect()
    results = pd.DataFrame(rows).loc[lambda frame: frame.status.eq("complete")]
    chosen = {}
    for name in names:
        candidates = results.loc[results.model.eq(name) & ~results.setting.eq("original")]
        r = candidates.sort_values(["roc_auc", "pr_auc"], ascending=False).iloc[0]
        chosen[name] = {"setting": r.setting, "validation_roc_auc": r.roc_auc, "validation_pr_auc": r.pr_auc}
    atomic_json(out / "pca_summary.json", {"chosen": chosen, "variance_components": dimensions,
                "original_fit_features": len(variance), "visualization_rows": len(indices),
                "selection_partition": "2015", "additional_model": major,
                "train_sha256": _sha256(data_dir / "train.parquet")})
    for metric, ylabel in (("roc_auc", "Validation ROC-AUC"), ("pr_auc", "Validation average precision"),
                           ("fit_seconds", "Fit seconds"), ("inference_seconds", "Prediction seconds")):
        fig, ax = plt.subplots(figsize=(10, 6))
        for name in names:
            subset = results.loc[results.model.eq(name)].sort_values("components")
            ax.plot(subset.components, subset[metric], "o-", label=name)
        ax.set(xlabel="Components / original dimensions", ylabel=ylabel, title=f"PCA dimensionality study · {ylabel}")
        ax.legend(); ax.grid(alpha=0.2); fig.tight_layout()
        fig.savefig(figures / f"{metric}_by_components.png", dpi=160); plt.close(fig)
    return chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/checkpoint4")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    run_pca(args.data_dir, args.output, args.jobs)
