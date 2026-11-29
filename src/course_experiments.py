"""Reproduce the lecture's pruning and bagging-versus-boosting comparisons."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .data import SEED, make_sample
from .evaluate import evaluate, roc_auc
from .features import tree_preprocessor
from .temporal import ROOT
from .tree_pruning import build_tree, pruning_candidates

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def encoded_partitions(train, *others):
    processor = tree_preprocessor()
    fit = processor.fit_transform(train.drop(columns="target"))
    return fit, *(processor.transform(frame.drop(columns="target")) for frame in others)


def pruning_experiment(train, test, results, figures, count):
    fit = train.loc[train.issue_year.le(2014)]
    validation = train.loc[train.issue_year.eq(2015)]
    x_fit, x_val = encoded_partitions(fit, validation)
    x_train, x_test = encoded_partitions(train, test)
    criteria = ("entropy", "gini")
    paths, trials, scores = [], [], []
    for criterion in criteria:
        path, candidates = pruning_candidates(x_fit, fit.target, count, criterion)
        paths.append(pd.DataFrame({
            "criterion": criterion, "alpha": path.ccp_alphas, "leaf_impurity": path.impurities,
        }))
        candidate_scores = []
        for alpha in candidates:
            tree = build_tree(criterion, alpha).fit(x_fit, fit.target)
            valid = evaluate(validation.target, tree.predict_proba(x_val)[:, 1])
            candidate_scores.append({
                "criterion": criterion, "alpha": alpha,
                "fit_roc_auc": roc_auc(fit.target, tree.predict_proba(x_fit)[:, 1]),
                "validation_roc_auc": valid["roc_auc"], "validation_pr_auc": valid["pr_auc"],
                "leaves": tree.get_n_leaves(), "depth": tree.get_depth(),
                "fit_rows": len(fit), "validation_rows": len(validation),
            })
        selected = max(candidate_scores, key=lambda row: (
            row["validation_roc_auc"], row["validation_pr_auc"], -row["alpha"],
        ))
        trials.extend({**row, "selected": row is selected} for row in candidate_scores)
        for setting, alpha in (("unpruned", 0.0), ("validation_selected", selected["alpha"])):
            tree = build_tree(criterion, alpha).fit(x_train, train.target)
            held_out = evaluate(test.target, tree.predict_proba(x_test)[:, 1])
            scores.append({
                "criterion": criterion, "setting": setting, "alpha": alpha,
                "train_roc_auc": roc_auc(train.target, tree.predict_proba(x_train)[:, 1]),
                **{f"test_{name}": value for name, value in held_out.items()},
                "leaves": tree.get_n_leaves(), "depth": tree.get_depth(),
                "train_rows": len(train), "test_rows": len(test),
            })

    path_table = pd.concat(paths, ignore_index=True)
    trial_table = pd.DataFrame(trials)
    path_table.to_csv(results / "pruning_path.csv", index=False)
    trial_table.to_csv(results / "pruning_validation.csv", index=False)
    pd.DataFrame(scores).to_csv(results / "pruning_test.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for criterion, group in path_table.groupby("criterion", sort=False):
        axes[0].plot(group.alpha, group.leaf_impurity, label=criterion.title())
    for criterion, group in trial_table.groupby("criterion", sort=False):
        line, = axes[1].plot(group.alpha, group.validation_roc_auc, "o-",
                             label=f"{criterion.title()} · validation")
        axes[1].plot(group.alpha, group.fit_roc_auc, "--", color=line.get_color(),
                     label=f"{criterion.title()} · fit")
        selected = group.loc[group.selected]
        axes[1].scatter(selected.alpha, selected.validation_roc_auc,
                        marker="*", color=line.get_color(), edgecolors="black", s=110, zorder=3)
    axes[0].set(title="Weakest-link pruning path", xlabel="Cost-complexity alpha", ylabel="Leaf impurity")
    axes[1].set(title="Choose alpha on 2015 validation", xlabel="Cost-complexity alpha", ylabel="ROC-AUC")
    for axis in axes:
        axis.set_xscale("symlog", linthresh=1e-6)
        axis.grid(alpha=0.2)
        axis.legend(frameon=False, fontsize=8)
    figure.savefig(figures / "decision_tree_pruning.png", dpi=180)
    plt.close(figure)


def ensemble_experiment(train, test, results, figures, jobs):
    x_train, x_test = encoded_partitions(train, test)
    rows = []
    for family, depths in (("Random Forest", (8, 20)), ("XGBoost", (2, 4))):
        for depth in depths:
            for count in (25, 75, 150):
                common = dict(n_estimators=count, max_depth=depth, random_state=SEED, n_jobs=jobs)
                if family == "Random Forest":
                    model = RandomForestClassifier(**common, max_features="sqrt")
                else:
                    model = XGBClassifier(**common, learning_rate=0.1, tree_method="hist",
                                          eval_metric="logloss")
                model.fit(x_train, train.target)
                rows.append({
                    "family": family, "depth": depth, "estimators": count,
                    "train_roc_auc": roc_auc(train.target, model.predict_proba(x_train)[:, 1]),
                    "test_roc_auc": roc_auc(test.target, model.predict_proba(x_test)[:, 1]),
                    "train_rows": len(train), "test_rows": len(test),
                })
                print(f"{family}, depth {depth}, trees {count}: complete", flush=True)

    outcome = pd.DataFrame(rows)
    outcome.to_csv(results / "bagging_vs_boosting.csv", index=False)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    for axis, (family, frame) in zip(axes, outcome.groupby("family", sort=False)):
        for depth, group in frame.groupby("depth"):
            line, = axis.plot(group.estimators, group.test_roc_auc, "o-", label=f"Depth {depth} · test")
            axis.plot(group.estimators, group.train_roc_auc, "o--", color=line.get_color(),
                      label=f"Depth {depth} · train")
        axis.set(title=family, xlabel="Number of trees", xticks=[25, 75, 150])
        axis.grid(alpha=0.2)
        axis.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("ROC-AUC")
    figure.savefig(figures / "bagging_vs_boosting.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--results", type=Path, default=ROOT / "results/course_alignment")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures/course_alignment")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--ensemble-train-rows", type=int, default=0,
                        help="Optional train-only stratified subsample to verify the ensemble sweep")
    args = parser.parse_args()
    train, test = [pd.read_parquet(args.data_dir / f"{name}.parquet") for name in ("train", "test")]
    if not train.issue_year.le(2016).all() or not test.issue_year.gt(2016).all():
        raise ValueError("The experiment requires the project's disjoint chronological splits.")
    args.results.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=args.jobs):
        pruning_experiment(train, test, args.results, args.figures, count=10)
        if args.ensemble_train_rows:
            train = make_sample(train, args.ensemble_train_rows)
        ensemble_experiment(train, test, args.results, args.figures, args.jobs)


if __name__ == "__main__":
    main()
