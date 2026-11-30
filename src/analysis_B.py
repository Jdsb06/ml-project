"""Data and frozen-prediction visualization for every Checkpoint 4 artifact."""

import argparse
import gc
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import precision_recall_curve, roc_curve, silhouette_score
from threadpoolctl import threadpool_limits

from .analysis_common import (ROOT, OUT, SEED, JOBS, registry, frames, sample_indices,
    unwrap, predictions, savefig, finish, fingerprint, assert_identity, plt)
from .benchmark import _sha256
from .evaluate import evaluate
from .model_loading import load_model
from .tune import atomic_csv, atomic_json


def decile_table(y, probabilities, bins=10):
    """Equal-count risk bins; random seeded tie ordering avoids source-order bias."""
    y, p = np.asarray(y), np.asarray(probabilities)
    if len(y) != len(p) or len(y) < bins:
        raise ValueError("Supply matching arrays with at least one row per decile.")
    order = np.lexsort((np.random.RandomState(SEED).permutation(len(y)), -p))
    ranked = pd.DataFrame({"y": y[order], "p": p[order],
                           "decile": np.arange(len(y)) * bins // len(y) + 1})
    table = ranked.groupby("decile").agg(rows=("y", "size"), defaults=("y", "sum"),
                                         mean_probability=("p", "mean"), actual_rate=("y", "mean"))
    table["lift"] = table.actual_rate / y.mean()
    table["population_fraction"] = table.rows.cumsum() / len(y)
    table["cumulative_gain"] = table.defaults.cumsum() / y.sum()
    return table.reset_index()


def grouped_rates(frame, column, p=None):
    table = pd.DataFrame({"group": frame[column].astype("string").fillna("Unknown"),
                          "actual": frame.target.to_numpy()})
    if p is not None:
        table["predicted"] = p
    aggs = {"rows": ("actual", "size"), "defaults": ("actual", "sum"), "actual_rate": ("actual", "mean")}
    if p is not None:
        aggs["predicted_rate"] = ("predicted", "mean")
    result = table.groupby("group", dropna=False).agg(**aggs).reset_index()
    # Wilson 95% intervals describe binomial sampling variation, not temporal bias.
    n, rate, z = result.rows, result.actual_rate, 1.96
    center = (rate + z*z / (2*n)) / (1 + z*z/n)
    half = z * np.sqrt(rate*(1-rate)/n + z*z/(4*n*n)) / (1 + z*z/n)
    result["actual_low"], result["actual_high"] = center - half, center + half
    return result


def _rate_plot(ax, table, title, prediction=False):
    x = np.arange(len(table))
    ax.errorbar(x, table.actual_rate, yerr=[table.actual_rate-table.actual_low, table.actual_high-table.actual_rate],
                fmt="o-", capsize=2, label="Observed · Wilson 95%")
    if prediction:
        ax.plot(x, table.predicted_rate, "s--", label="Mean predicted")
    ax.set(xticks=x, xticklabels=table.group, ylabel="Default probability / observed rate", title=title)
    ax.tick_params(axis="x", rotation=35)
    ax.legend(fontsize=7)


def data_views(train, test, folder, figures, projection_rows=10000):
    # Concatenate only EDA columns; a second full 107-column frame wastes RAM.
    eda_columns = ["target", "grade", "term", "purpose", "issue_year", "int_rate", "dti",
                   "annual_inc", "loan_amnt", "fico_range_low", "revol_util", "open_acc",
                   "total_acc", "revol_bal", "delinq_2yrs", "inq_last_6mths"]
    sample = pd.concat([train[eda_columns], test[eda_columns]], ignore_index=True)
    balance = pd.DataFrame([{"partition": name, "rows": len(f), "defaults": int(f.target.sum()),
                            "non_defaults": int((f.target == 0).sum()), "default_rate": float(f.target.mean())}
                           for name, f in (("train", train), ("test", test))])
    atomic_csv(folder / "class_balance.csv", balance)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(balance.partition, balance.non_defaults, label="Fully Paid (0)")
    ax.bar(balance.partition, balance.defaults, bottom=balance.non_defaults, label="Default (1)")
    for i, r in balance.iterrows():
        ax.text(i, r.rows, f"{r.default_rate:.1%} default", ha="center", va="bottom")
    ax.set(ylabel="Loans", title="Class balance · original chronological split")
    ax.legend(); savefig(fig, figures / "class_balance.png")
    features = ["int_rate", "dti", "annual_inc", "loan_amnt", "fico_range_low", "revol_util"]
    units = {"int_rate": "Interest rate (%)", "dti": "Debt-to-income ratio (%)",
             "annual_inc": "Annual income (USD)", "loan_amnt": "Loan amount (USD)",
             "fico_range_low": "FICO lower-end score", "revol_util": "Revolving utilization (%)"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    distribution_rows = []
    for c, ax in zip(features, axes.ravel()):
        lo, hi = pd.to_numeric(train[c], errors="coerce").quantile([.01, .99])
        values = []
        for label in (0, 1):
            all_values = pd.to_numeric(sample.loc[sample.target.eq(label), c], errors="coerce").dropna()
            distribution_rows.append({"feature": c, "target": label, "observed": len(all_values),
                                      "median": all_values.median(), "q25": all_values.quantile(.25),
                                      "q75": all_values.quantile(.75), "display_low": lo, "display_high": hi})
            shown = all_values.clip(lo, hi)
            values.append(shown.sample(min(10000, len(shown)), random_state=SEED).to_numpy())
        ax.violinplot(values, positions=[0, 1], showmedians=True)
        ax.set(xticks=[0, 1], xticklabels=["Paid", "Default"], ylabel=units[c],
               title=f"{c} · display clipped to train 1st–99th percentiles")
    savefig(fig, figures / "feature_distributions.png")
    atomic_csv(folder / "feature_distribution_summary.csv", pd.DataFrame(distribution_rows))
    for c in ("grade", "term", "purpose", "issue_year"):
        table = grouped_rates(sample, c)
        atomic_csv(folder / f"data_rates_by_{c}.csv", table)
        fig, ax = plt.subplots(figsize=(12 if c in {"purpose", "issue_year"} else 8, 5))
        _rate_plot(ax, table, f"Resolved-loan default rate by {c} · all {len(sample):,} sampled loans")
        savefig(fig, figures / f"default_rate_by_{c}.png")
    corr_cols = features + ["open_acc", "total_acc", "revol_bal", "delinq_2yrs", "inq_last_6mths", "target"]
    corr = sample[corr_cols].corr(method="spearman")
    atomic_csv(folder / "feature_spearman.csv", corr.rename_axis("feature").reset_index())
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set(xticks=np.arange(len(corr)), yticks=np.arange(len(corr)), xticklabels=corr.columns,
           yticklabels=corr.index, title="Spearman feature correlations · full sampled data")
    plt.setp(ax.get_xticklabels(), rotation=55, ha="right")
    fig.colorbar(image, ax=ax, label="Spearman correlation"); savefig(fig, figures / "correlation_heatmap.png")
    # Existing scaling is learned on training rows only; PCA below also fits train only.
    model = load_model("logistic_baseline")
    pipeline, _ = unwrap(model)
    prep = pipeline.named_steps["preprocessor"]
    train_ids = sample_indices(train.target, 20000)
    visual_ids = sample_indices(sample.target, projection_rows)
    with threadpool_limits(limits=JOBS):
        fit_z = prep.transform(train.iloc[train_ids].drop(columns="target"))
        visual_raw = pd.concat([train.iloc[visual_ids[visual_ids < len(train)]],
                                test.iloc[visual_ids[visual_ids >= len(train)] - len(train)]], ignore_index=True)
        visual_z = prep.transform(visual_raw.drop(columns="target"))
        # The encoded matrix is tall and narrow. Factor its covariance to avoid
        # the full SciPy SVD that crashed on the Linux benchmark environment.
        pca = PCA(n_components=min(50, *fit_z.shape), svd_solver="covariance_eigh").fit(fit_z)
        coordinates = pca.transform(visual_z)
        tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", max_iter=1000,
                    random_state=SEED, n_jobs=JOBS)
        embedded = tsne.fit_transform(coordinates)
    labels = sample.target.iloc[visual_ids].to_numpy()
    metadata = {"visualization_rows": len(visual_ids), "sampling": "target-stratified, seed 42, combined train/test",
        "preprocessor": "frozen training-fitted scaled Logistic Regression preprocessor",
        "pca_fit_rows": len(train_ids), "pca_fit_scope": "training only, target-stratified seed 42",
        "pca_components_before_tsne": pca.n_components_, "pca_solver": pca.svd_solver,
        "pc1_pc2_variance": pca.explained_variance_ratio_[:2].tolist(),
        "tsne_perplexity": 30, "tsne_iterations": 1000, "tsne_kl_divergence": float(tsne.kl_divergence_),
        "silhouette_PCA2": float(silhouette_score(coordinates[:, :2], labels, sample_size=2000, random_state=SEED)),
        "silhouette_TSNE2": float(silhouette_score(embedded, labels, sample_size=2000, random_state=SEED)),
        "note": "t-SNE is a transductive descriptive embedding, not a classifier or evidence of generalization."}
    atomic_json(folder / "projection_method.json", metadata)
    for name, xy in (("pca_2d", coordinates[:, :2]), ("tsne_2d", embedded)):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for label, color in ((0, "steelblue"), (1, "darkorange")):
            axes[0].scatter(xy[labels == label, 0], xy[labels == label, 1], s=4, alpha=.25,
                            c=color, label="Paid" if label == 0 else "Default", rasterized=True)
        axes[0].legend(); axes[0].set(title=f"{name} · {len(labels):,} target-stratified loans, seed 42",
                                    xlabel="Component 1", ylabel="Component 2")
        scatter = axes[1].hexbin(xy[:, 0], xy[:, 1], C=labels, gridsize=35, reduce_C_function=np.mean,
                                mincnt=10, cmap="viridis", vmin=0, vmax=1)
        axes[1].set(title="Local default fraction · bins with ≥10 loans", xlabel="Component 1", ylabel="Component 2")
        fig.colorbar(scatter, ax=axes[1], label="Observed default fraction")
        savefig(fig, figures / f"{name}.png")
    del model, fit_z, visual_z, visual_raw, coordinates, embedded
    gc.collect()


def run(projection_rows=10000):
    folder, figures = OUT / "analysis_B", ROOT / "figures/analysis_B"
    folder.mkdir(parents=True, exist_ok=True)
    assert_identity(folder / "run.json", {**fingerprint(), "projection_rows": projection_rows, "seed": SEED,
                                         "source": _sha256(__file__)})
    train, test = frames()
    data_views(train, test, folder, figures, projection_rows)
    metrics, deciles, rate_rows, calibration_rows, probability_rows = [], [], [], [], []
    fig_roc, ax_roc = plt.subplots(figsize=(13, 8))
    fig_pr, ax_pr = plt.subplots(figsize=(13, 8))
    fig_gain, ax_gain = plt.subplots(figsize=(13, 8))
    for index, entry in enumerate(registry()["models"]):
        name, threshold = entry["model_id"], entry["threshold"]
        p, y = predictions(entry, test), test.target.to_numpy()
        scores = evaluate(y, p, threshold)
        metrics.append({"model_id": name, "threshold": threshold, **scores})
        probability_rows.append({"model_id": name, "mean_probability": float(p.mean()),
            "actual_default_rate": float(y.mean()), "paid_median": float(np.median(p[y == 0])),
            "default_median": float(np.median(p[y == 1])),
            "paid_q10": float(np.quantile(p[y == 0], .1)), "paid_q90": float(np.quantile(p[y == 0], .9)),
            "default_q10": float(np.quantile(p[y == 1], .1)), "default_q90": float(np.quantile(p[y == 1], .9))})
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        color = plt.get_cmap("tab20")(index)
        ax_roc.plot(fpr, tpr, color=color, label=f"{name} ({scores['roc_auc']:.3f})")
        ax_pr.plot(recall, precision, color=color, label=f"{name} ({scores['pr_auc']:.3f})")
        decile = decile_table(y, p)
        ax_gain.plot(np.r_[0, decile.population_fraction], np.r_[0, decile.cumulative_gain],
                     color=color, label=name)
        deciles.append(decile.assign(model_id=name))
        grade, year = grouped_rates(test, "grade", p), grouped_rates(test, "issue_year", p)
        rate_rows.extend([grade.assign(model_id=name, feature="grade"), year.assign(model_id=name, feature="issue_year")])
        calibration = pd.DataFrame({"p": p, "y": y, "bin": np.minimum((p * 10).astype(int), 9)})
        calibration = calibration.groupby("bin").agg(rows=("y", "size"), actual_rate=("y", "mean"), predicted_rate=("p", "mean")).reset_index()
        calibration_rows.append(calibration.assign(model_id=name))
        fig, axes = plt.subplots(3, 2, figsize=(13, 14))
        hist, cal, cm, lift, ga, ya = axes.ravel()
        for label, color in ((0, "steelblue"), (1, "darkorange")):
            hist.hist(p[y == label], bins=np.linspace(0, 1, 31), density=True, histtype="step", linewidth=2,
                      color=color, label="Paid" if label == 0 else "Default")
        hist.axvline(threshold, c="black", ls=":", label=f"Frozen threshold {threshold:.3f}")
        hist.set(xlabel="Predicted default probability", ylabel="Within-class density", title="Probability separation")
        hist.legend(fontsize=8)
        cal.plot([0, 1], [0, 1], "k:")
        cal.plot(calibration.predicted_rate, calibration.actual_rate, "o-")
        cal.set(xlabel="Mean predicted probability", ylabel="Observed default fraction", title="Calibration · ten fixed probability bins", xlim=(0, 1), ylim=(0, 1))
        pred = p >= threshold
        matrix = np.array([[(~pred & (y == 0)).sum(), (pred & (y == 0)).sum()],
                           [(~pred & (y == 1)).sum(), (pred & (y == 1)).sum()]])
        cm.imshow(matrix, cmap="Blues")
        for a in range(2):
            for b in range(2):
                cm.text(b, a, f"{matrix[a,b]:,}", ha="center", va="center", color="white" if matrix[a,b] > matrix.max()/2 else "black")
        cm.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Paid", "Default"], yticklabels=["Paid", "Default"],
               xlabel="Predicted", ylabel="Actual", title=f"Confusion matrix · threshold {threshold:.4f}")
        lift.plot(np.r_[0, decile.population_fraction], np.r_[0, decile.cumulative_gain], "o-", label="Cumulative gain")
        lift.plot([0, 1], [0, 1], "k:", label="Random ranking")
        lift.set(xlabel="Highest-risk population fraction", ylabel="Fraction of all defaults captured", title="Gain and decile lift")
        twin = lift.twinx(); twin.plot(decile.population_fraction, decile.lift, "s--", color="darkorange")
        twin.set_ylabel("Decile lift (orange)"); lift.legend(fontsize=8, loc="lower right")
        _rate_plot(ga, grade, "Test default rates by grade", prediction=True)
        _rate_plot(ya, year, "Test default rates by issue year", prediction=True)
        fig.suptitle(f"{name} · fixed 41,930-row test set", fontsize=15)
        savefig(fig, figures / "models" / f"{name}.png")
        print(f"Prediction visualization: {name}", flush=True)
    ax_roc.plot([0, 1], [0, 1], "k:")
    ax_roc.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Frozen test ROC curves · all 20 final artifacts")
    ax_pr.axhline(test.target.mean(), c="black", ls=":", label=f"Prevalence {test.target.mean():.3f}")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Frozen test PR curves · legend gives average precision")
    ax_gain.plot([0, 1], [0, 1], "k:", label="Random ranking")
    ax_gain.set(xlabel="Highest-risk population fraction", ylabel="Fraction of defaults captured",
                title="Cumulative gains · all 20 frozen final artifacts")
    for fig, ax, name in ((fig_roc, ax_roc, "roc_all_models"), (fig_pr, ax_pr, "pr_all_models"),
                           (fig_gain, ax_gain, "gains_all_models")):
        ax.legend(loc="center left", bbox_to_anchor=(1, .5), fontsize=8)
        savefig(fig, figures / f"{name}.png")
    atomic_csv(folder / "prediction_metrics.csv", pd.DataFrame(metrics))
    atomic_csv(folder / "decile_default_rates.csv", pd.concat(deciles, ignore_index=True))
    atomic_csv(folder / "predicted_actual_group_rates.csv", pd.concat(rate_rows, ignore_index=True))
    atomic_csv(folder / "calibration_bins.csv", pd.concat(calibration_rows, ignore_index=True))
    probability_summary = pd.DataFrame(probability_rows)
    atomic_csv(folder / "probability_summary.csv", probability_summary)
    first_decile = pd.concat(deciles).loc[lambda f: f.decile.eq(1)].sort_values("lift")
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.barh(first_decile.model_id, first_decile.lift)
    ax.axvline(1, c="black", ls=":")
    ax.set(xlabel="Top risk decile default rate / full test default rate",
           title="First-decile lift · equal-count bins, seeded tie ordering")
    savefig(fig, figures / "top_decile_lift.png")
    best = pd.DataFrame(metrics).sort_values("roc_auc", ascending=False).iloc[0]
    best_distribution = probability_summary.set_index("model_id").loc[best.model_id]
    best_brier = pd.DataFrame(metrics).sort_values("brier").iloc[0]
    worst_brier = pd.DataFrame(metrics).sort_values("brier", ascending=False).iloc[0]
    all_deciles = pd.concat(deciles)
    top = all_deciles.loc[all_deciles.decile.eq(1)].sort_values("lift", ascending=False).iloc[0]
    grade = grouped_rates(pd.concat([train[["grade", "target"]], test[["grade", "target"]]]), "grade")
    projection = json.loads((folder / "projection_method.json").read_text())
    finish(folder / "findings.md", f"""# Findings and conclusions — Analysis B

1. Classes overlap substantially: the {projection['visualization_rows']:,}-loan stratified embedding has class-label silhouette {projection['silhouette_PCA2']:.4f} in PCA2 and {projection['silhouette_TSNE2']:.4f} in t-SNE2. Grade A/G observed default rates in the sampled resolved loans are {grade.set_index('group').loc['A','actual_rate']:.1%}/{grade.set_index('group').loc['G','actual_rate']:.1%}.
2. The strongest full-test rank separation is {best.model_id}, AUC {best.roc_auc:.4f}, AP {best.pr_auc:.4f}. Its paid/default probability medians are {best_distribution.paid_median:.3f}/{best_distribution.default_median:.3f}; their central 80% intervals are [{best_distribution.paid_q10:.3f}, {best_distribution.paid_q90:.3f}] and [{best_distribution.default_q10:.3f}, {best_distribution.default_q90:.3f}], showing substantial overlap. The highest first-decile lift is {top.model_id}: {top.lift:.2f}× prevalence, capturing {top.cumulative_gain:.1%} of defaults in {top.population_fraction:.1%} of loans. All models use the same test rows and frozen development thresholds.
3. Ranking quality and probability calibration differ: the lowest test Brier is {best_brier.model_id} ({best_brier.brier:.4f}), compared with {worst_brier.model_id} ({worst_brier.brier:.4f}) at the other end. Weighted models can achieve high recall at 0.5 while overstating default probabilities. The fixed-bin reliability and grade/year predicted-versus-observed plots locate these discrepancies; frozen-threshold confusion matrices expose false positives and false negatives. Exact rates, counts and deciles are saved beside the figures; small groups should be read with their Wilson intervals.

Data distributions use the original sample. Displayed violin tails are clipped at training-derived 1st/99th percentiles, while the summary CSV retains unclipped quartiles. Each violin uses at most 10,000 observed values per class, sampled at seed 42. PCA uses eigendecomposition of the covariance matrix on {projection['pca_fit_rows']:,} stratified training rows after frozen training-only scaling. The projections show a separate {projection['visualization_rows']:,}-row target-stratified sample from combined train/test. t-SNE can create apparent clusters or distort distances, so a single seed and perplexity provide descriptive evidence. Model and threshold selection were frozen before these visualizations. Feature correlations and the accepted/resolved-loan maturity bias limit causal interpretation.
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection-rows", type=int, default=10000)
    run(parser.parse_args().projection_rows)
