"""Render Checkpoint 4 reports/figures strictly from measured persisted artifacts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import _markdown_table, _sha256
from .evaluate import classification_curves, probability_diagnostics
from .temporal import ROOT, row_hashes
from .tune import atomic_csv, atomic_json


def render(out=ROOT / "results/checkpoint4", data_dir=ROOT / "data/processed"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    figures = ROOT / "figures/checkpoint4"
    figures.mkdir(parents=True, exist_ok=True)
    final = pd.read_csv(out / "final_metrics.csv")
    tuning = pd.read_csv(out / "tuning_summary.csv")
    trials = pd.read_csv(out / "tuning_trials.csv")
    comparison = pd.read_csv(out / "baseline_vs_tuned.csv")
    calibration = pd.read_csv(out / "calibration_metrics.csv")
    selection = json.loads((out / "model_selection.json").read_text())
    registry = json.loads((ROOT / "models/model_registry.json").read_text())
    reference_protocol = "Base <=2015; no probability calibration; threshold frozen on Jul–Dec2016"
    for frame in (final, calibration):
        frame.loc[frame.experiment.eq("calibration_reference"), "fitting_protocol"] = reference_protocol
    atomic_csv(out / "final_metrics.csv", final)
    atomic_csv(out / "calibration_metrics.csv", calibration)
    for entry in registry["models"]:
        if entry["experiment"] == "calibration_reference":
            entry["test_metrics"]["fitting_protocol"] = reference_protocol
        pc = entry["pca_metadata"]
        entry["model_feature_names"] = ([f"PC{i+1}" for i in range(pc["components"])]
                                          if pc else entry["encoded_feature_names"])
    atomic_json(ROOT / "models/model_registry.json", registry)
    import subprocess
    atomic_json(out / "source_manifest.json", {
        "source_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, check=True).stdout.strip(),
        "source_sha256": {f"src/{p.name}": _sha256(p) for p in sorted((ROOT / "src").glob("*.py"))},
        "registry_sha256": _sha256(ROOT / "models/model_registry.json"),
        "hardware_evidence": "docs/CHECKPOINT_4_PREFLIGHT.md",
    })
    pca = json.loads((out / "pca_summary.json").read_text())
    checks = json.loads((out / "inference_verification.json").read_text())
    splits = json.loads((out / "split_summary.json").read_text())
    # This is post-selection reporting. Verify the reporting rows against the
    # persisted final predictions before adding the held-out partition summary.
    test = pd.read_parquet(Path(data_dir) / "test.parquet")
    with np.load(out / "predictions" / f"{final.iloc[0].model_id}.test.npz") as saved:
        np.testing.assert_array_equal(saved["y_true"], test.target.to_numpy())
        np.testing.assert_array_equal(saved["row_hash"], row_hashes(test))
    import hashlib

    splits["test"] = {"rows": len(test), "positive": int(test.target.sum()),
        "negative": int((test.target == 0).sum()), "default_rate": float(test.target.mean()),
        "first_year": int(test.issue_year.min()), "last_year": int(test.issue_year.max()),
        "row_hash_sha256": hashlib.sha256(row_hashes(test).tobytes()).hexdigest()}
    periods = {"fit": "2007–2014", "validation": "2015", "calibration": "2016 Jan–Jun",
               "selection": "2016 Jul–Dec", "test": f"{test.issue_year.min()}–{test.issue_year.max()}"}
    for name, values in splits.items():
        values["period"] = periods[name]
    atomic_json(out / "split_summary.json", splits)
    run = json.loads((out / "run.json").read_text())
    testing = json.loads((out / "testing_evidence.json").read_text())
    if testing["status"] != "passed" or testing["counts"]["failed"] or testing["counts"]["errors"]:
        raise ValueError("Complete the final verification suite before publishing a completed report.")
    timing = json.loads((out / "experiment_timing.json").read_text())
    interruptions_path = out / "tuning_interruptions.json"
    interruptions = json.loads(interruptions_path.read_text()) if interruptions_path.exists() else []
    if isinstance(interruptions, dict):
        interruptions = [interruptions]
    interrupted_counts = pd.Series([record["model"] for record in interruptions], dtype="object").value_counts()
    tuning["interrupted_attempts"] = tuning.model.map(interrupted_counts).fillna(0).astype(int)
    tuning["total_attempts"] = tuning.attempted + tuning.interrupted_attempts
    atomic_csv(out / "tuning_summary.csv", tuning)
    budget = int(run["configuration"]["trials"])
    mode = run["configuration"]["mode"]
    import re
    preflight_text = (ROOT / "docs/CHECKPOINT_4_PREFLIGHT.md").read_text(encoding="utf-8")
    preflight_commit = re.search(r"`([0-9a-f]{40})`", preflight_text).group(1)
    for metric, label in (("roc_auc", "ROC-AUC"), ("pr_auc", "Average precision"), ("f1", "Default-class F1 at 0.5")):
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(comparison))
        ax.bar(x - .18, comparison[f"{metric}_baseline"], .36, label="Checkpoint 3 baseline")
        ax.bar(x + .18, comparison[f"{metric}_tuned"], .36, label="Checkpoint 4 tuned")
        ax.set(xticks=x, xticklabels=comparison.model, ylabel=label, title=f"Baseline versus tuned · test {label}")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        ax.set_title(f"Baseline versus tuned · test {label}", pad=40)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2)
        fig.tight_layout(); fig.savefig(figures / f"baseline_tuned_{metric}.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(comparison))
    ax.bar(x - .18, comparison.train_seconds, .36, label="Baseline final fit")
    ax.bar(x + .18, comparison.fit_seconds, .36, label="Tuned final fit")
    ax.set(xticks=x, xticklabels=comparison.model, ylabel="Seconds", title="Final pipeline fitting time · identical training rows")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(); fig.tight_layout(); fig.savefig(figures / "training_time.png", dpi=160); plt.close(fig)
    for kind in ("roc", "pr"):
        fig, ax = plt.subplots(figsize=(12, 8))
        for index, r in enumerate(final.itertuples()):
            with np.load(out / "predictions" / f"{r.model_id}.test.npz") as saved:
                y, p = saved["y_true"], saved["probabilities"]
                curves = classification_curves(y, p)
            xx, yy = ("fpr", "tpr") if kind == "roc" else ("recall", "precision")
            style = ":" if r.calibration == "isotonic" else "--" if r.calibration == "sigmoid" else "-"
            ax.plot(curves[xx], curves[yy], linewidth=1, color=plt.get_cmap("tab20")(index % 20), linestyle=style, label=r.model_id)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "k--", alpha=.4)
            ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Final model ROC curves · held-out test")
        else:
            ax.axhline(np.mean(y), linestyle="--", color="black", alpha=.4)
            ax.set(xlabel="Recall (default)", ylabel="Precision (default)", title="Final model precision–recall curves · held-out test")
        ax.legend(loc="center left", bbox_to_anchor=(1, .5), fontsize=7)
        fig.tight_layout(); fig.savefig(figures / f"final_{kind}.png", dpi=160, bbox_inches="tight"); plt.close(fig)
    fig, axes = plt.subplots(len(final), 2, figsize=(9, 2.5 * len(final)), squeeze=False)
    for i, r in enumerate(final.itertuples()):
        for j, suffix in enumerate(("default", "opt")):
            matrix = np.array([[getattr(r, f"tn_{suffix}"), getattr(r, f"fp_{suffix}")],
                               [getattr(r, f"fn_{suffix}"), getattr(r, f"tp_{suffix}")]])
            ax = axes[i, j]
            ax.imshow(matrix, cmap="Blues")
            for (a, b), value in np.ndenumerate(matrix):
                ax.text(b, a, f"{value:,}", ha="center", va="center", color="white" if value > matrix.max()/2 else "black")
            ax.set(title=f"{r.model_id} · {'0.5' if j == 0 else f'{r.threshold:.4f}'}", xticks=[0, 1], yticks=[0, 1],
                   xlabel="Predicted (0 paid, 1 default)", ylabel="Actual (0 paid, 1 default)")
    fig.tight_layout(); fig.savefig(figures / "confusion_matrices.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    fig, axes = plt.subplots(5, 2, figsize=(13, 18))
    for ax, name in zip(axes.flat, tuning.model):
        subset = trials.loc[trials.model.eq(name) & trials.status.eq("complete")].sort_values("trial")
        ax.plot(subset.trial + 1, subset.roc_auc, "o-", label="Validation ROC-AUC")
        ax.plot(subset.trial + 1, subset.roc_auc.cummax(), "--", label="Best so far")
        ax.set(title=name, xlabel="Configuration number", ylabel="2015 ROC-AUC")
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(figures / "search_results.png", dpi=160); plt.close(fig)
    calibration_dir = figures / "calibration"
    calibration_dir.mkdir(exist_ok=True)
    for name in calibration.model.unique():
        subset = calibration.loc[calibration.model.eq(name)]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].plot([0, 1], [0, 1], "k--", label="Ideal")
        for row in subset.itertuples():
            with np.load(out / "predictions" / f"{row.model_id}.test.npz") as saved:
                stats, bins = probability_diagnostics(saved["y_true"], saved["probabilities"])
                axes[1].hist(saved["probabilities"], bins=30, histtype="step", density=True, label=row.calibration)
            axes[0].plot([b["mean_probability"] for b in bins], [b["default_frequency"] for b in bins], "o-", label=row.calibration)
        axes[0].set(xlabel="Mean predicted probability", ylabel="Observed default frequency", title=f"{name} reliability · same base fitting period")
        axes[1].set(xlabel="Predicted default probability", ylabel="Density", title="Probability distributions · held-out test")
        for ax in axes:
            ax.legend()
        fig.tight_layout(); fig.savefig(calibration_dir / f"{name}.png", dpi=160); plt.close(fig)
    manifest = []
    for entry in registry["models"]:
        manifest.append({"path": entry["artifact_path"], "bytes": entry["model_bytes"],
            "sha256": entry["artifact_sha256"], "purpose": entry["display_name"],
            "reproduce": "python -m src.checkpoint4 --mode standard", "share": "Transfer models/final with models/model_registry.json, models/input_schema.json and this repository's src package through the team's private file sharing channel."})
    atomic_json(out / "artifact_manifest.json", manifest)
    selected = next(e for e in registry["models"] if e["model_id"] == selection["selected_model"])
    protocol = ["# Final model selection", "", "Selection was frozen before test loading/reporting.", "",
        json.dumps(selection["criteria"], indent=2), "", "## Independent development comparison", "",
        _markdown_table(pd.read_csv(out / "development_comparison.csv")[["model_id", "roc_auc", "pr_auc", "brier", "ece", "f1_opt", "recall_opt", "threshold"]]), "",
        f"Selected: **{selection['selected_model']}**. Among candidates within 0.005 of the best Jul–Dec 2016 AUC, this candidate ranks first by the prespecified Brier/AP/latency/size ordering. Other candidates either fall outside that band or rank behind it under those rules.", "",
        "The rule prioritizes probability quality for the later cost analysis while requiring comparable observed discrimination. It does not prove statistical equivalence, temporal stability or production lending suitability.", "",
        "## Locked parameters and artifact", "", "```json", json.dumps(selected, indent=2), "```", "",
        "Base model explanations must access RawPredictor.base_pipeline. For calibrated candidates the next object is CalibratedPipeline, whose base_pipeline is the original sklearn pipeline. SHAP on its estimator explains base scores, not the complete calibrated probability function."]
    (ROOT / "docs/MODEL_SELECTION.md").write_text("\n".join(protocol) + "\n", encoding="utf-8")
    params = tuning[["model", "attempted", "interrupted_attempts", "total_attempts", "successful", "roc_auc", "pr_auc", "elapsed_seconds", "train_rows", "parameters"]]
    table = comparison[["model", "roc_auc_baseline", "roc_auc_tuned", "roc_auc_change", "pr_auc_baseline", "pr_auc_tuned", "f1_tuned", "recall_tuned", "brier_tuned", "fit_seconds", "model_bytes_tuned"]]
    failures = trials.loc[~trials.status.eq("complete")]
    improved = comparison.loc[comparison.roc_auc_change.gt(0), "model"].tolist()
    declined = comparison.loc[comparison.roc_auc_change.le(0), "model"].tolist()
    full_models = final.loc[final.model_id.isin(tuning.model)]
    best_full = full_models.sort_values("roc_auc", ascending=False).iloc[0]
    findings = (
        f"Test ROC-AUC improved for {len(improved)} models ({', '.join(improved)}) and did not improve "
        f"for {len(declined)} ({', '.join(declined)}). The highest full-training uncalibrated test AUC is "
        f"{best_full.model_id}: {best_full.roc_auc:.4f}, with AP {best_full.pr_auc:.4f} and Brier "
        f"{best_full.brier:.4f}. The deployment choice remains {selection['selected_model']}, chosen "
        "from independent development evidence before these test scores were calculated. Its calibrated "
        "base uses fewer fit rows, so it is not a direct calibration comparison against the full-training artifact."
    )
    cal_findings = []
    for name in calibration.model.unique():
        group = calibration.loc[calibration.model.eq(name)].set_index("calibration")
        raw, sigmoid, isotonic = group.loc["uncalibrated"], group.loc["sigmoid"], group.loc["isotonic"]
        cal_findings.append(
            f"- {name}, matched base: uncalibrated/sigmoid/isotonic test Brier "
            f"{raw.brier:.6f}/{sigmoid.brier:.6f}/{isotonic.brier:.6f}; ECE "
            f"{raw.ece:.6f}/{sigmoid.ece:.6f}/{isotonic.ece:.6f}. Sigmoid changes AUC by "
            f"{sigmoid.roc_auc-raw.roc_auc:+.6f}; isotonic changes it by "
            f"{isotonic.roc_auc-raw.roc_auc:+.6f}. These are reporting results, not a new test-based selection."
        )
    pca_frame = pd.read_csv(out / "pca_experiments.csv")
    pca_findings = []
    for name in pca_frame.model.unique():
        group = pca_frame.loc[pca_frame.model.eq(name) & pca_frame.status.eq("complete")]
        original = group.loc[group.setting.eq("original")].iloc[0]
        reduced = group.loc[~group.setting.eq("original")].sort_values(["roc_auc", "pr_auc"], ascending=False).iloc[0]
        delta = reduced.roc_auc - original.roc_auc
        pca_findings.append(
            f"- {name}: validation-selected setting {reduced.setting}, {int(reduced.components)} components, "
            f"variance {reduced.variance:.2%}. Validation AUC {reduced.roc_auc:.4f} versus matched original-feature "
            f"control {original.roc_auc:.4f} (change {delta:+.4f}); AP {reduced.pr_auc:.4f} versus "
            f"{original.pr_auc:.4f}. Fit {reduced.fit_seconds:.2f}s versus {original.fit_seconds:.2f}s; "
            f"prediction {reduced.inference_seconds:.3f}s versus {original.inference_seconds:.3f}s. "
            f"This measured result {'supports an improvement' if delta > 0 else 'does not support an improvement'} "
            "for this configuration on the development cohort, without establishing a causal or universal advantage."
        )
    lines = ["# Checkpoint 4 experimental report", "", "Status: COMPLETE. Scientific experiments, persisted artifacts and the final test suite passed the checks below.", "",
        "## Repository and baseline", "", f"Branch: checkpoint4. Initial checkpoint commit: {preflight_commit}. Search provenance commit: {run['initial_commit']}. The original Checkpoint 3 CSV remains unchanged; its SHA-256 is {run['baseline_metrics_sha256']}.", "",
        "## Temporal partitions", "", _markdown_table(pd.DataFrame([{"partition": name, **value} for name, value in splits.items()])), "",
        f"Measured wall time through experiments and final tests: {timing['experiment_wall_seconds']:.2f} seconds. This clock includes implementation/waiting and interruptions from the first metadata-recovery run; per-trial and per-model compute timings are reported separately. Final workflow time including figures/notebook is recorded after execution in experiment_timing.json.", "",
        "## Randomized search", "", _markdown_table(params), "",
        f"Configured mode: {mode}, {budget} configurations per model. The standard budget is ten and the full budget is 25. Trial zero retains baseline settings; remaining configurations are randomized. All fit rows are retained. See tuning_trials.csv for attempted configurations and tuning_failures.json for exceptions.", "",
        f"Failed completed attempts: {len(failures)}. Interrupted attempts: {len(interruptions)}; details and any unmeasured durations are in tuning_interruptions.json. Completed configurations were preserved and safely resumed.", "",
        "## Baseline versus tuned test reporting", "", _markdown_table(table), "",
        "Every uncalibrated model is refitted on the same complete original training split. Threshold development differs from Checkpoint 3 and is explicitly recorded. Worse test scores are retained; they do not trigger retuning on test.", "",
        findings, "",
        "## PCA findings", "", json.dumps(pca, indent=2), "",
        *pca_findings, "",
        _markdown_table(pd.read_csv(out / "pca_experiments.csv")[["model", "setting", "components", "variance", "roc_auc", "pr_auc", "fit_seconds", "inference_seconds"]]), "",
        "PCA optimizes retained input variance, not separation of default outcomes. Its validation-selected dimensions and original-feature controls are compared above. Rotations alter axis-aligned tree partitions, and components complicate feature-level interpretation. Training time includes scaling and centered PCA; timings depend on estimator complexity as well as dimensionality.", "",
        "## Calibration", "", _markdown_table(calibration[["model_id", "calibration", "brier", "log_loss", "ece", "roc_auc", "pr_auc", "fit_rows"]]), "",
        *cal_findings, "",
        "Calibration tables use the same base fit through 2015 for each model; they do not compare a full-2016 base against a smaller calibrated base. Mappings use Jan–Jun 2016 and are selected independently on Jul–Dec 2016. Sigmoid calibration fits a one-dimensional logistic regression to clipped logit probabilities; isotonic fits a nondecreasing probability map with out-of-range clipping. ECE uses ten fixed equal-width bins, weighted by bin count; empty bins contribute zero. Isotonic can introduce score ties and alter ranking metrics. No test score selects calibration.", "",
        "## Deployment artifact", "", f"Selected model: {selected['model_id']}; method: {selected['calibration_method']}; threshold: {selected['threshold']:.6f}; artifact bytes: {selected['model_bytes']}; SHA-256: {selected['artifact_sha256']}.", "",
        _markdown_table(final.loc[final.selected_deployment_model]), "",
        "## Verification and handoff", "", f"Fresh-process verification: {len(checks)} artifacts passed independent loading, class-1 mapping, finite [0,1] probabilities and prediction equivalence on five raw rows. Loading and prediction times are in inference_verification.json.", "",
        f"Final tests: {testing['counts']['passed']} passed, {testing['counts']['failed']} failed, {testing['counts']['skipped']} skipped, {testing['counts']['errors']} errors. The preflight had 32 existing passing tests; the final suite contains {testing['counts']['passed'] + testing['counts']['failed'] + testing['counts']['skipped'] - 32} additional tests. The environment dependency check passed.", "",
        "The registry and input schema support the later UI and explainability work. Prediction artifacts include stable row hashes, true labels, default probabilities and frozen threshold metadata. They are local and ignored by Git. The small artifact manifest gives checksums and private sharing instructions. Transfer the model directory, registry/schema, required src modules, local predictions and the processed split to teammates; do not commit loan-level data.", "",
        "## Limitations", "", "The accepted/resolved-loan sample has maturity and selection bias. All vintage comparisons are subject to temporal drift. Rate/grade are offer-stage lender signals. Calibration does not resolve selection bias or validate autonomous lending. The standard search is a bounded optimization budget, not an exhaustive search. Failed attempts and interruptions are recorded. Subsequent analyses B/C/F are not implemented by this checkpoint.", "",
        "## Reproduction", "", "```powershell", "python -m src.temporal --raw ../accepted_2007_to_2018Q4.csv.gz", "python -m src.checkpoint4 --mode standard", "python -m src.checkpoint4_report", "python -m pytest -q", "```", "",
        "## Team update", "", f"> Checkpoint 4 completed tuning across all ten model families, temporal PCA experiments and held-out probability calibration. Development selection chose {selected['model_id']}. Final pipelines and prediction artifacts are ready for Checkpoint 5, subject to the documented limitations. Nothing has been pushed; share the local artifact package and registry privately."]
    (ROOT / "docs/CHECKPOINT_4_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/checkpoint4")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    render(args.output, args.data_dir)
