"""Comparable global, feature-effect and local explanations for all final artifacts."""

import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from .analysis_common import (ROOT, OUT, SEED, JOBS, registry, frames, sample_indices,
    unwrap, predictions, savefig, finish, fingerprint, assert_identity, plt)
from .benchmark import _fit, _sha256
from .calibration import CalibratedPipeline
from .evaluate import evaluate, roc_auc
from .explain import feature_groups, explain
from .model_loading import load_model, RawPredictor
from .temporal import development_partitions, row_hashes
from .tune import atomic_csv, atomic_json, positive_probability

OFFER = ["int_rate", "grade", "sub_grade", "verification_status", "verification_status_joint"]
ABLATION_THREADS = 2
EFFECT_LABELS = {"int_rate": "Interest rate (%)", "dti": "Debt-to-income ratio (%)",
    "annual_inc": "Annual income (USD)", "loan_amnt": "Loan amount (USD)",
    "term": "Loan term (months)", "fico": "FICO midpoint score",
    "risk_grade": "Offer grade (subgrade midpoint)", "credit_history": "Credit history (years)"}


def permutation_auc(model, X, y, groups, repeats=3):
    """Paired group permutations: same row shuffles for every model and group."""
    # Row permutations preserve valid domains; validate/cast once, then keep the
    # complete fitted preprocessing + estimator + calibration scoring function.
    if isinstance(model, RawPredictor):
        X = model.validate(X)
        scorer = model.base_pipeline
    else:
        scorer = model
    baseline = roc_auc(y, positive_probability(scorer, X))
    result = []
    orders = [np.random.RandomState(SEED + repeat).permutation(len(X)) for repeat in range(repeats)]
    for name, columns in groups.items():
        drops = []
        for repeat, order in enumerate(orders):
            changed = X.copy()
            for c in columns:
                changed[c] = X[c].iloc[order].to_numpy()
            drop = baseline - roc_auc(y, positive_probability(scorer, changed))
            drops.append(drop)
            result.append({"feature": name, "repeat": repeat, "auc_drop": drop,
                           "baseline_auc": baseline, "rows": len(X)})
    return pd.DataFrame(result)


def rank_comparison(importance, top=15):
    """Correlate common grouped ranks; truncate non-top-15 ranks to a shared tie."""
    scores = importance.pivot(index="feature", columns="model_id", values="mean_auc_drop")
    ranks = scores.rank(ascending=False, method="average")
    selected = ranks.clip(upper=top + 1)
    return ranks, selected.corr(method="spearman"), ranks.corr(method="spearman")


def native_importance(model, entry, folder, figures):
    (folder / "native").mkdir(parents=True, exist_ok=True)
    pipeline, mapping = unwrap(model)
    estimator = pipeline.named_steps["estimator"]
    names = entry["model_feature_names"]
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_)
        kind = type(estimator).__name__
        units = {"LGBMClassifier": "split counts", "CatBoostClassifier": "PredictionValuesChange (%)",
                 "XGBClassifier": "normalized mean gain"}.get(kind, "normalized impurity reduction")
        method = f"{units}; base below calibration"
    elif hasattr(estimator, "coef_"):
        values = estimator.coef_.ravel()
        method = "signed estimator coefficients; feature scales differ"
    else:
        raise ValueError(f"No supported native statistic for {entry['model_id']}")
    assert len(names) == len(values)
    table = pd.DataFrame({"feature": names, "value": values, "absolute_value": np.abs(values)})
    table = table.sort_values("absolute_value", ascending=False)
    atomic_csv(folder / "native" / f"{entry['model_id']}.csv", table)
    top = table.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top.feature, top.value)
    ax.set(xlabel=method, title=f"{entry['model_id']} · native top 15" + (" · PCA component space" if "pca" in pipeline.named_steps else ""))
    savefig(fig, figures / "native" / f"{entry['model_id']}.png")
    return method


def tree_shap(model, entry, raw, figures):
    """Explain the fitted base estimator on its exact encoded input scale."""
    import shap
    pipeline, mapping = unwrap(model)
    estimator = pipeline.named_steps["estimator"]
    kind = type(estimator).__name__
    if "pca" in pipeline.named_steps or kind in {"AdaBoostClassifier", "LogisticRegression"}:
        return {"method": "grouped permutation AUC importance; no TreeExplainer for AdaBoost/linear/PCA",
                "shap_rows": 0, "shap_status": "not_applicable"}
    encoded = np.asarray(pipeline[:-1].transform(raw), dtype=np.float64)
    tree = shap.TreeExplainer(estimator, feature_perturbation="tree_path_dependent", model_output="raw")
    result = tree(encoded, check_additivity=True)
    if result.values.ndim == 3:
        result = result[:, :, 1]
    result.feature_names = entry["encoded_feature_names"]
    # Validate units rather than trusting a plotting label or estimator family.
    if kind in {"DecisionTreeClassifier", "RandomForestClassifier"}:
        target, unit = estimator.predict_proba(encoded)[:, 1], "base default probability"
    elif kind == "XGBClassifier":
        target, unit = estimator.predict(encoded, output_margin=True), "base log-odds"
    elif kind == "LGBMClassifier":
        target, unit = estimator.predict(encoded, raw_score=True), "base log-odds"
    elif kind == "CatBoostClassifier":
        target, unit = estimator.predict(encoded, prediction_type="RawFormulaVal"), "base log-odds"
    else:
        target, unit = estimator.decision_function(encoded), "base log-odds"
    reconstructed = np.asarray(result.base_values) + result.values.sum(axis=1)
    error = float(np.max(np.abs(reconstructed - target)))
    if error > 1e-4:
        raise ValueError(f"Tree SHAP additivity failed for {entry['model_id']}: {error}")
    suffix = " · below final calibration" if mapping is not None and mapping.method != "uncalibrated" else ""
    for plot in ("beeswarm", "bar"):
        plt.figure(figsize=(11, 8))
        if plot == "beeswarm":
            shap.plots.beeswarm(result, max_display=15, show=False, plot_size=(11, 8))
        else:
            shap.plots.bar(result, max_display=15, show=False)
        fig = plt.gcf()
        plt.title(f"{entry['model_id']} · Tree SHAP {plot}\n{unit}{suffix}", fontsize=10)
        savefig(fig, figures / "shap" / f"{entry['model_id']}_{plot}.png")
    return {"method": "TreeExplainer tree_path_dependent on encoded base estimator",
            "output_unit": unit, "explains_final_probability": unit == "base default probability" and not bool(suffix),
            "shap_rows": len(raw), "shap_status": "complete", "shap_max_additivity_error": error}


def feature_values(train, feature, groups):
    if feature == "risk_grade":
        return list("ABCDEFG")
    if feature == "term":
        return [36, 60]
    if feature == "fico":
        return np.unique(np.quantile((train.fico_range_low + train.fico_range_high) / 2, np.linspace(.05, .95, 11)))
    if feature == "credit_history":
        dates = pd.to_datetime(train.earliest_cr_line, format="%b-%Y", errors="coerce").dt.year
        return np.unique(np.rint(np.nanquantile(train.issue_year - dates, np.linspace(.05, .95, 11)))).astype(int)
    column = groups[feature][0]
    numeric = pd.to_numeric(train[column], errors="coerce")
    if pd.api.types.is_numeric_dtype(train[column]) or numeric.notna().mean() > .9:
        return np.unique(numeric.quantile(np.linspace(.05, .95, 11)).dropna())
    return train[column].dropna().value_counts().head(10).index.tolist()


def change_feature(frame, name, value, groups):
    result = frame.copy()
    if name == "risk_grade":
        result["grade"], result["sub_grade"] = value, f"{value}3"
    elif name == "fico":
        result["fico_range_low"], result["fico_range_high"] = float(value) - 2, float(value) + 2
    elif name == "credit_history":
        result["earliest_cr_line"] = "Jan-" + (result.issue_year.astype(int) - int(value)).astype(str)
    elif name == "term":
        result["term"] = f"{int(value)} months"
    else:
        for c in groups[name]:
            result[c] = value
    return result


def feature_effects(model, entry, train, ice_rows, local_rows, features, groups, figures):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), squeeze=False)
    sensitivity, sens_axes = plt.subplots(2, 3, figsize=(15, 9), squeeze=False)
    for ax in [*axes.ravel()[len(features):], *sens_axes.ravel()[len(features):]]:
        ax.set_visible(False)
    records = []
    for name, ax, sx in zip(features, axes.ravel(), sens_axes.ravel()):
        values = feature_values(train, name, groups)
        blocks = [change_feature(ice_rows, name, v, groups) for v in values]
        p = positive_probability(model, pd.concat(blocks, ignore_index=True)).reshape(len(values), len(ice_rows))
        local_blocks = [change_feature(local_rows, name, v, groups) for v in values]
        local_p = positive_probability(model, pd.concat(local_blocks, ignore_index=True)).reshape(len(values), len(local_rows))
        positions = np.arange(len(values))
        for row in range(min(20, len(ice_rows))):
            ax.plot(positions, p[:, row], c="gray", alpha=.2, linewidth=.7)
        ax.plot(positions, p.mean(axis=1), c="crimson", linewidth=2.5, label="PDP · 256 test rows")
        ax.set(xticks=positions[::max(1,len(values)//6)],
               xticklabels=[str(v) if isinstance(v,str) else f"{v:g}" for v in values[::max(1,len(values)//6)]],
               xlabel=EFFECT_LABELS.get(name, name), ylabel="Final default probability", title="PDP and 20 ICE curves")
        ax.tick_params(axis="x", rotation=35); ax.legend(fontsize=8)
        for i, role in enumerate(("confident_default", "confident_paid", "borderline")):
            sx.plot(positions, local_p[:, i], "o-", label=role)
        sx.axhline(entry["threshold"], c="black", ls=":", label="Frozen threshold")
        sx.set(xticks=positions[::max(1,len(values)//6)],
               xticklabels=[str(v) if isinstance(v,str) else f"{v:g}" for v in values[::max(1,len(values)//6)]],
               xlabel=EFFECT_LABELS.get(name, name), ylabel="Final default probability", title="One-feature sensitivity · three examples")
        sx.tick_params(axis="x", rotation=35); sx.legend(fontsize=7)
        records.extend({"model_id": entry["model_id"], "feature": name, "grid_value": v,
                        "pdp_probability": float(p[j].mean()), "ice_rows": len(ice_rows)} for j, v in enumerate(values))
    fig.suptitle(f"{entry['model_id']} · marginal effects, not causal · five shared features")
    sensitivity.suptitle(f"{entry['model_id']} · hypothetical changes; correlated fields may become implausible")
    savefig(fig, figures / "effects" / f"{entry['model_id']}_pdp_ice.png")
    savefig(sensitivity, figures / "effects" / f"{entry['model_id']}_sensitivity.png")
    return records


def offer_ablation(train, folder):
    """Paired development-only refit, with fixed LightGBM parameters and partitions."""
    parts = development_partitions(train, pd.read_parquet(ROOT / "data/processed/issue_months.parquet"))
    original_fit = train.loc[train.issue_year.le(2015)]
    fit = original_fit.drop(columns=OFFER, errors="ignore")
    cal, selection = parts["calibration"], parts["selection"]
    model_ids = {entry["model_id"] for entry in registry()["models"]}
    has_reference = "lightgbm__sigmoid" in model_ids
    baseline = load_model("lightgbm__sigmoid" if has_reference else "lightgbm")
    pipeline, _ = unwrap(baseline)
    if not has_reference:
        # LightGBM can miss the calibration shortlist on a different cohort.
        reference = clone(pipeline)
        _fit(reference, "lightgbm", original_fit)
        baseline = CalibratedPipeline(reference, "sigmoid")
        baseline.fit_calibrator(cal.drop(columns="target"), cal.target)
    ablated = clone(pipeline)
    fit_seconds = _fit(ablated, "lightgbm", fit)
    mapped = CalibratedPipeline(ablated, "sigmoid")
    mapped.fit_calibrator(cal.drop(columns=["target", *OFFER], errors="ignore"), cal.target)
    rows = []
    for name, model, X in (("original_offer_stage", baseline, selection.drop(columns="target")),
                           ("refit_without_offer_signals", mapped, selection.drop(columns=["target", *OFFER], errors="ignore"))):
        rows.append({"experiment": name, "partition": "2016 H2 development selection", "fit_rows": len(fit),
                     **evaluate(selection.target, positive_probability(model, X)),
                     "removed_fields": ",".join(OFFER) if name.startswith("refit") else "",
                     "ablation_fit_seconds": fit_seconds if name.startswith("refit") else np.nan,
                     "ablation_threads": ABLATION_THREADS,
                     "reference_fit": "frozen benchmark artifact" if has_reference else "matched development refit"})
    atomic_csv(folder / "offer_signal_refit_ablation.csv", pd.DataFrame(rows))
    return rows


def run(permutation_rows=2048, repeats=3, shap_rows=256, background_rows=16, paths=8):
    folder, figures = OUT / "analysis_F", ROOT / "figures/analysis_F"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("native", "per_model", "completion"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    private = OUT / "private/explanations"
    private.mkdir(parents=True, exist_ok=True)
    config = {**fingerprint(), "seed": SEED, "permutation_rows": permutation_rows, "repeats": repeats,
              "shap_rows": shap_rows, "background_rows": background_rows, "paths": paths,
              "source": _sha256(__file__), "explain_source": _sha256(ROOT / "src/explain.py")}
    assert_identity(folder / "run.json", config)
    ablation_path = folder / "offer_signal_refit_ablation.csv"
    if not ablation_path.exists():
        # Give the native LightGBM and SciPy fits their own thread limit.
        print("Explainability controlled offer-signal ablation", flush=True)
        subprocess.run([sys.executable, "-m", "src.analysis_F", "--ablation-only"], cwd=ROOT, check=True)
    ablation = pd.read_csv(ablation_path).set_index("experiment").roc_auc
    train, test = frames()
    X = test.drop(columns="target")
    index = sample_indices(test.target, permutation_rows)
    perm_X, y = X.iloc[index].reset_index(drop=True), test.target.iloc[index].to_numpy()
    entries = registry()["models"]
    active = set()
    for entry in entries:
        model = load_model(entry["model_id"])
        pipeline, _ = unwrap(model)
        active.update(pipeline.named_steps["preprocessor"].named_steps["engineer"].output_features_)
        del model, pipeline
    groups = feature_groups(X, active)
    atomic_json(folder / "feature_groups.json", groups)
    atomic_json(private / "sampling.json", {"permutation_row_hashes": row_hashes(test.iloc[index]).tolist(),
        "shap_index_within_permutation_sample": sample_indices(y, shap_rows).tolist()})
    methods, permutation_records = [], []
    raw_shap = perm_X.iloc[sample_indices(y, shap_rows)]
    for entry in entries:
        model_id = entry["model_id"]
        complete = folder / "completion" / f"{model_id}.json"
        perm_path = folder / "per_model" / f"{model_id}.csv"
        if complete.exists():
            methods.append(json.loads(complete.read_text()))
            permutation_records.append(pd.read_csv(perm_path))
            continue
        print(f"Explainability global: {model_id}", flush=True)
        model = load_model(model_id)
        with threadpool_limits(limits=JOBS):
            perm = permutation_auc(model, perm_X, y, {**groups, "JOINT_offer_signals": [c for c in OFFER if c in X]}, repeats)
            perm["model_id"] = model_id
            native = native_importance(model, entry, folder, figures)
            shap_info = tree_shap(model, entry, raw_shap, figures)
        atomic_csv(perm_path, perm)
        summary = perm.groupby("feature").auc_drop.agg(["mean", "std"]).sort_values("mean", ascending=False).head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(summary.index, summary["mean"], xerr=summary["std"])
        ax.axvline(0, c="black", lw=.7)
        ax.set(xlabel="Test ROC-AUC drop · mean ± SD of three shuffles",
               title=f"{model_id} · raw grouped permutation · {len(y):,} shared test rows")
        savefig(fig, figures / "permutation" / f"{model_id}.png")
        info = {"model_id": model_id, "native_method": native,
                "permutation_groups": len(groups), "permutation_rows": len(y), **shap_info}
        atomic_json(complete, info)
        methods.append(info); permutation_records.append(perm)
        del model
        gc.collect()
    all_permutations = pd.concat(permutation_records, ignore_index=True)
    atomic_csv(folder / "permutation_repeats.csv", all_permutations)
    summary = all_permutations.groupby(["model_id", "feature"]).auc_drop.agg(["mean", "std"]).reset_index().rename(
        columns={"mean": "mean_auc_drop", "std": "std_auc_drop"})
    atomic_csv(folder / "permutation_summary.csv", summary)
    ranks, top_corr, full_corr = rank_comparison(summary.loc[summary.feature.ne("JOINT_offer_signals")])
    atomic_csv(folder / "feature_ranks.csv", ranks.rename_axis("feature").reset_index())
    for name, corr in (("top15_rank_correlation", top_corr), ("full_rank_correlation", full_corr)):
        atomic_csv(folder / f"{name}.csv", corr.rename_axis("model_id").reset_index())
        fig, ax = plt.subplots(figsize=(14, 12))
        image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set(xticks=np.arange(len(corr)), yticks=np.arange(len(corr)), xticklabels=corr.columns,
               yticklabels=corr.index, title=f"{name.replace('_',' ')} · common raw feature groups")
        plt.setp(ax.get_xticklabels(), rotation=65, ha="right", fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        fig.colorbar(image, ax=ax, label="Spearman rank correlation")
        savefig(fig, figures / f"{name}.png")
    # One vote per full-training recipe prevents calibrated duplicates dominating consensus.
    consensus = summary.loc[~summary.model_id.str.contains("__") & summary.feature.ne("JOINT_offer_signals")]
    consensus = consensus.groupby("feature").mean_auc_drop.mean().sort_values(ascending=False)
    features = consensus.head(5).index.tolist()
    atomic_json(folder / "effect_features.json", {"features": features, "selection": "top five mean permutation AUC drops across 11 full-training recipes; descriptive only"})
    ice_rows = X.iloc[sample_indices(test.target, 256)].reset_index(drop=True)
    # Training background predates every test borrower and excludes calibration/selection rows.
    reference = train.loc[train.issue_year.le(2014)]
    background = reference.drop(columns="target").iloc[sample_indices(reference.target, background_rows)].reset_index(drop=True)
    effect_records, local_checks = [], []
    for entry in entries:
        model_id = entry["model_id"]
        print(f"Explainability effects/local: {model_id}", flush=True)
        model = load_model(model_id)
        p = predictions(entry, test)
        labels = test.target.to_numpy()
        default = int(np.flatnonzero(labels == 1)[np.argmax(p[labels == 1])])
        paid = int(np.flatnonzero(labels == 0)[np.argmin(p[labels == 0])])
        borderline = int(np.argmin(np.abs(p - entry["threshold"])))
        indices = [default, paid, borderline]
        local_rows = X.iloc[indices].reset_index(drop=True)
        with threadpool_limits(limits=JOBS):
            effect_records.extend(feature_effects(model, entry, train, ice_rows, local_rows, features, groups, figures))
            for i, role in enumerate(("confident_default", "confident_paid", "borderline")):
                result = explain(model, local_rows.iloc[[i]], background=background, groups=groups,
                                 n_permutations=paths, seed=SEED)
                import shap
                values = np.array(list(result["contributions"].values()))
                explanation = shap.Explanation(values=values, base_values=result["base_value"],
                                               feature_names=list(result["contributions"]))
                shap.plots.waterfall(explanation, max_display=12, show=False)
                fig = plt.gcf()
                fig.axes[0].set_xlabel("Final default probability · additive group contributions")
                fig.suptitle(f"{model_id} · {role}\nFinal-probability grouped Shapley · {paths} paths, {len(background)} training background rows", fontsize=10)
                savefig(fig, figures / "local" / f"{model_id}_{role}.png")
                # Row identity and individual attribution records stay local, outside Git.
                atomic_json(private / f"{model_id}_{role}.json", {**result,
                    "row_hash": int(row_hashes(test.iloc[[indices[i]]])[0]), "role": role,
                    "true_label": int(labels[indices[i]]), "threshold": entry["threshold"]})
                local_checks.append({"model_id": model_id, "role": role,
                    "additivity_residual": result["additivity_residual"], "paths": paths,
                    "background_rows": len(background), "method": result["method"]})
        del model
        gc.collect()
    effects = pd.DataFrame(effect_records)
    atomic_csv(folder / "partial_dependence.csv", effects)
    directions = []
    for (model_id, feature), group in effects.groupby(["model_id", "feature"], sort=False):
        directions.append({"model_id": model_id, "feature": feature,
            "first_grid_probability": group.pdp_probability.iloc[0],
            "last_grid_probability": group.pdp_probability.iloc[-1],
            "endpoint_change": group.pdp_probability.iloc[-1] - group.pdp_probability.iloc[0]})
    directions = pd.DataFrame(directions)
    atomic_csv(folder / "effect_directions.csv", directions)
    effect_text = []
    for feature, group in directions.groupby("feature", sort=False):
        effect_text.append(f"- {feature}: increasing the displayed ordered grid raises mean predicted risk in "
                          f"{int(group.endpoint_change.gt(0).sum())}/20 artifacts; median endpoint change "
                          f"{group.endpoint_change.median():+.4f} probability units. Endpoints can hide non-monotonic intermediate responses.")
    atomic_csv(folder / "local_additivity_checks.csv", pd.DataFrame(local_checks))
    atomic_json(folder / "methods.json", methods)
    top = consensus.head(5)
    joint = summary.loc[summary.feature.eq("JOINT_offer_signals")]
    original_auc = ablation["original_offer_stage"]
    ablated_auc = ablation["refit_without_offer_signals"]
    delta = ablated_auc - original_auc
    finish(folder / "findings.md", f"""# Findings and conclusions — Analysis F

1. The consensus top five raw feature groups are **{', '.join(top.index)}**. Mean AUC drops across the 11 full-training recipes are {', '.join(f'{k}: {v:.4f}' for k,v in top.items())}. Every one of the 20 artifacts has the same three-shuffle grouped permutation experiment on {len(y):,} stratified test loans. Correlated grade/subgrade and FICO endpoints are moved together. Negative drops are retained as sampling/noise evidence, not reset to zero.
2. Joint permutation of lender offer signals produces mean AUC drops ranging from {joint.mean_auc_drop.min():.4f} to {joint.mean_auc_drop.max():.4f}. The independent controlled LightGBM refit without rate, grade/subgrade and verification fields changes development-selection AUC from {original_auc:.4f} to {ablated_auc:.4f} ({delta:+.4f}), using fixed parameters and the same fit/calibration/selection partitions. This ablation is development-only and does not replace the frozen model. Rate and grade represent LendingClub's own underwriting signal, not purely independent borrower information.
3. Every artifact has five shared-feature PDP/ICE views, one-feature sensitivity curves, and additive waterfalls for a confident actual default, confident actual paid borrower, and a row closest to that model's frozen threshold. Local roles are selected separately per model; they are illustrative extremes, not a random sample or a counterfactual lending recommendation. All {len(local_checks)} local explanations reconstruct the final probability within 1e-6, including sigmoid/isotonic mappings. Waterfalls show feature-group contributions, omit identifying input values, and do not claim causality.

Measured feature-effect directions:

{chr(10).join(effect_text)}

Higher interest rates, worse grades, heavier debt burden and longer terms can sensibly accompany higher risk; stronger credit scores or income can accompany lower risk. The measured directions above and the full curves determine whether each fitted model supports that interpretation. A lender-set rate or grade is already a risk assessment, so its dominance is economically understandable but limits claims of independent risk discovery. Correlated fields and cohort composition can also produce counterintuitive or non-monotonic effects.

TreeExplainer uses 256 shared stratified test rows in encoded base-estimator space. Its output is explicitly checked as probability for DT/RF or log-odds for the supported boosters; calibration maps are outside those base SHAP values. AdaBoost and PCA use model-agnostic raw grouped permutation importance instead of claiming unsupported Tree SHAP or projecting component importance back to inputs. Linear coefficients and native PCA-component importances are separately labelled and are not used for cross-model raw rankings. The top-15 correlation table ranks common raw groups, tying all ranks below 15 at rank 16; a full-rank table is also supplied. Native impurity importances can favor high-cardinality fields, and correlated predictors can share or mask permutation importance.

Local explanations use {paths} random feature-order paths over {background_rows} target-stratified training background rows through 2014. These approximate marginal Shapley allocations telescope exactly but can vary by path/background; path SDs are saved privately. PDP uses 256 test rows, shows 20 ICE curves, and varies grids determined by training quantiles. Grade/subgrade and FICO endpoint edits remain internally consistent. Changing one group while holding other correlated fields fixed can create implausible loans, so these plots describe the fitted function rather than causal effects. The common five features were chosen descriptively from full-training recipes only, without changing any fitted model or decision threshold.

Method references: [SHAP TreeExplainer](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html), [permutation importance](https://scikit-learn.org/1.6/modules/permutation_importance.html), [partial dependence limitations](https://scikit-learn.org/1.6/modules/partial_dependence.html).
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permutation-rows", type=int, default=2048)
    parser.add_argument("--ablation-only", action="store_true")
    args = parser.parse_args()
    if args.ablation_only:
        with threadpool_limits(limits=ABLATION_THREADS):
            offer_ablation(pd.read_parquet(ROOT / "data/processed/train.parquet"), OUT / "analysis_F")
    else:
        run(permutation_rows=args.permutation_rows)
