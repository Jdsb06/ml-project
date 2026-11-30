"""Execute and audit Checkpoint 5; reuse frozen models, never select on test."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
import re
import sys
from pathlib import Path
import subprocess
from time import perf_counter

import nbformat
import numpy as np
import pandas as pd
from PIL import Image

from .analysis_common import JOBS, ROOT, OUT, fingerprint, registry, finish, plt, savefig
from .benchmark import _sha256
from .tune import atomic_csv, atomic_json


def verify():
    entries = registry()["models"]
    names = {e["model_id"] for e in entries}
    evidence = fingerprint()
    assert len(names) == 20
    manifest = []
    model_figures = set()
    for entry in entries:
        assert _sha256(ROOT / entry["artifact_path"]) == entry["artifact_sha256"]
    for phase, filename in (("analysis_B", "prediction_metrics.csv"), ("analysis_C", "efficiency.csv"),
                             ("analysis_F", "permutation_summary.csv")):
        table = pd.read_csv(OUT / phase / filename)
        assert set(table.model_id) == names, phase
        assert (OUT / phase / "findings.md").is_file()
        previous = json.loads((OUT / phase / "run.json").read_text())
        assert all(previous.get(key) == value for key, value in evidence.items()), phase
        assert previous["source"] == _sha256(ROOT / f"src/{phase}.py"), phase
        if phase == "analysis_C":
            assert previous["common_source"] == _sha256(ROOT / "src/analysis_common.py")
        if phase == "analysis_F":
            assert previous["explain_source"] == _sha256(ROOT / "src/explain.py")
    fits = pd.read_csv(OUT / "analysis_C/training_repeats.csv")
    assert fits.groupby("model_id").size().eq(3).all()
    assert not fits.duplicated(["model_id", "repeat"]).any()
    assert fits.fit_seconds.gt(0).all() and fits.peak_process_rss_bytes.gt(0).all()
    c = pd.read_csv(OUT / "analysis_C/efficiency.csv")
    assert c.single_mean_ms.gt(0).all() and c.batch_1000_mean_ms.gt(0).all()
    local = pd.read_csv(OUT / "analysis_F/local_additivity_checks.csv")
    assert local.groupby("model_id").size().eq(3).all() and local.additivity_residual.abs().lt(1e-6).all()
    assert not local.duplicated(["model_id", "role"]).any()
    permutations = pd.read_csv(OUT / "analysis_F/permutation_repeats.csv")
    assert permutations.groupby(["model_id", "feature"]).size().eq(3).all()
    assert not permutations.duplicated(["model_id", "feature", "repeat"]).any()
    deciles = pd.read_csv(OUT / "analysis_B/decile_default_rates.csv")
    assert deciles.groupby("model_id").size().eq(10).all()
    test_rows = len(pd.read_parquet(ROOT / "data/processed/test.parquet", columns=["target"]))
    assert deciles.groupby("model_id").rows.sum().eq(test_rows).all()
    methods = json.loads((OUT / "analysis_F/methods.json").read_text())
    assert {m["model_id"] for m in methods} == names
    expected_shap = {e["model_id"] for e in entries
                     if not e["pca_metadata"] and e["source_model"] not in {"adaboost", "logistic_baseline"}}
    assert {m["model_id"] for m in methods if m["shap_status"] == "complete"} == expected_shap
    for method in methods:
        if method["shap_status"] == "complete":
            for plot in ("beeswarm", "bar"):
                path = ROOT / f"figures/analysis_F/shap/{method['model_id']}_{plot}.png"
                assert path.is_file()
                model_figures.add(path)
    for name in names:
        for rel in [f"analysis_B/models/{name}.png", f"analysis_F/native/{name}.png",
                    f"analysis_F/permutation/{name}.png", f"analysis_F/effects/{name}_pdp_ice.png",
                    f"analysis_F/effects/{name}_sensitivity.png",
                    *[f"analysis_F/local/{name}_{r}.png" for r in ("confident_default", "confident_paid", "borderline")]]:
            path = ROOT / "figures" / rel
            assert path.is_file(), rel
            model_figures.add(path)
    for directory in ("analysis_B", "analysis_C", "analysis_F"):
        for p in sorted((ROOT / "figures" / directory).rglob("*.png")):
            if p.parent.name in {"models", "native", "permutation", "effects", "local", "shap"} and p not in model_figures:
                continue
            with Image.open(p) as im:
                dpi = min(im.info.get("dpi", (0, 0)))
                assert dpi >= 150, p
                width, height = im.size
            manifest.append({"analysis": directory, "path": p.relative_to(ROOT).as_posix(),
                             "bytes": p.stat().st_size, "sha256": _sha256(p), "dpi": dpi,
                             "width": width, "height": height})
    atomic_csv(OUT / "figure_manifest.csv", pd.DataFrame(manifest))
    value = {"status": "passed", "models_each_analysis": len(names), "training_repeats": len(fits),
             "local_explanations": len(local), "tree_shap_artifacts": len(expected_shap), "figures": len(manifest),
             "test_rows": test_rows, "baseline_preserved": True, "model_checksums_preserved": True,
             "registry_sha256": evidence["registry"], "verified_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(OUT / "verification.json", value)
    return value


def _table(frame, columns=None, decimals=4):
    f = frame[columns].copy() if columns else frame.copy()
    for c in f.select_dtypes(include="number"):
        f[c] = f[c].map(lambda v: f"{v:.{decimals}f}" if pd.notna(v) else "—")
    return "\n".join(["| " + " | ".join(map(str, f.columns)) + " |",
                     "| " + " | ".join(["---"] * len(f.columns)) + " |",
                     *["| " + " | ".join(map(str, r)) + " |" for r in f.itertuples(index=False, name=None)]])


def report():
    from .analysis_F import ABLATION_THREADS

    testing = json.loads((OUT / "testing_evidence.json").read_text())
    if testing["status"] != "passed" or any(testing["counts"][k] for k in ("failed", "errors")):
        raise ValueError("Run python -m src.analyses --stage audit successfully before the final report.")
    format_cost_plots()
    format_distribution_plot()
    format_local_waterfalls()
    format_nominal_findings()
    structure_table()
    verified = verify()
    efficiency = pd.read_csv(OUT / "analysis_C/efficiency.csv")
    figures = pd.read_csv(OUT / "figure_manifest.csv")
    index = ["# Checkpoint 5 figure index", "", "All images are saved at 170 DPI. Local-example plots omit source identifiers and raw borrower values.", ""]
    for name, group in figures.groupby("analysis", sort=False):
        index.extend([f"## {name} ({len(group)} figures)", ""])
        index.extend(f"- [{row.path}](../{row.path})" for row in group.itertuples())
        index.append("")
    finish(ROOT / "docs/CHECKPOINT_5_FIGURES.md", "\n".join(index))
    sections = [(phase, (OUT / phase / "findings.md").read_text(encoding="utf-8"))
                for phase in ("analysis_B", "analysis_C", "analysis_F")]
    text = ["# Checkpoint 5 — analyses B, C and F", "", "Status: COMPLETE. All 20 frozen Checkpoint 4 artifacts are covered systematically in all three analyses. No model selection or threshold tuning uses these test analyses.", "",
        "## Reproduction", "", "```powershell", ".\\.venv\\Scripts\\python -m src.analyses",
        ".\\.venv\\Scripts\\python scripts/run_analyses_notebook.py", ".\\.venv\\Scripts\\python -m pytest -q", "```", "",
        "The all-stage command runs efficiency first without competing analysis work. Completed fits and global explanations have fingerprint-checked resumable caches. The notebook reads actual persisted results and figures; the command above performs the underlying experiments. Do not alter sampling budgets while reusing the same output/cache directory.", "",
        "## Coverage and evidence", "", json.dumps(verified, indent=2), "",
        f"Final suite: {testing['counts']['passed']} passed, {testing['counts']['failed']} failed, {testing['counts']['skipped']} skipped. The environment dependency check passed.", "",
        "## All-model efficiency table", "", _table(efficiency, ["model_id", "roc_auc", "fit_mean_seconds", "fit_std_seconds", "fit_rows", "single_mean_ms", "single_p95_ms", "batch_1000_mean_ms", "peak_rss_max_MiB", "model_MB", "trees"]), ""]
    for _, finding in sections:
        text.extend([finding, ""])
    text.extend(["## Artifact locations", "",
        "- `results/checkpoint5/analysis_B/`: class/group rates, distribution summaries, calibration bins, deciles, frozen metrics and projection method.",
        "- `results/checkpoint5/analysis_C/`: all 60 fresh-fit records, inference repetitions and the consolidated efficiency/Pareto table.",
        "- `results/checkpoint5/analysis_F/`: permutation repetitions and rankings, native statistics, methods, PDP tables, development ablation and 60 local additivity checks.",
        "- `figures/analysis_B`, `figures/analysis_C`, `figures/analysis_F`: every model's plots; see [complete figure index](CHECKPOINT_5_FIGURES.md).",
        "- `results/checkpoint5/private/` and `.checkpoint5/`: local row identifiers, individual attribution records and caches; ignored by Git.",
        "- `src/explain.py`: reusable final-probability `explain(model, row, background=training_rows)` interface, including calibrated/PCA pipelines.", "",
        "## Interpretation boundaries", "", "All observed test comparisons are descriptive. The original Checkpoint 4 deployment model, parameters, thresholds and binaries remain unchanged. Offer-stage lender signals, correlated predictors, resolved-loan maturity/selection bias and temporal drift constrain interpretation. PDP/sensitivity edits are not causal or actionable lending recommendations. Local waterfalls are approximate grouped marginal Shapley allocations with explicit probability units and numerical additivity checks. Aggregate research figures and tables are versioned; raw loan rows, model binaries and individual attribution records are not."])
    pilot = json.loads((OUT / "efficiency_pilot_note.json").read_text()) if (OUT / "efficiency_pilot_note.json").exists() else None
    if pilot:
        text.extend(["", "## Excluded efficiency pilot", "", json.dumps(pilot, indent=2)])
    order_path = OUT / "execution_order_note.json"
    if order_path.exists():
        text.extend(["", "## Execution sequencing", "", order_path.read_text(encoding="utf-8")])
    hardware = json.loads((OUT / "hardware.json").read_text())
    text.extend(["", "## Hardware and measurement limits", "", json.dumps(hardware, indent=2), "",
        "Hardware and system load affect wall times. Read the repeated-fit SD and single-row p95 alongside the means."])
    snapshots = OUT / "resource_snapshots.json"
    if snapshots.exists():
        text.extend(["", "Later resource observations (not an assumption of constant load):", "", snapshots.read_text(encoding="utf-8")])
    finish(ROOT / "docs/CHECKPOINT_5_REPORT.md", "\n".join(text))
    build_notebook()
    packages = ["numpy", "pandas", "scikit-learn", "shap", "numba", "psutil", "matplotlib", "xgboost", "lightgbm", "catboost"]
    atomic_json(OUT / "provenance.json", {**fingerprint(), "seed": 42,
        "threads": {"visualization_and_explanations": JOBS, "efficiency": hardware["threads_per_fit"],
                    "offer_signal_ablation": ABLATION_THREADS},
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {p.relative_to(ROOT).as_posix(): _sha256(p) for p in
                          [*sorted((ROOT / "src").glob("analysis*.py")), ROOT / "src/explain.py", ROOT / "scripts/run_analyses_notebook.py"]},
        "versions": {p: importlib.metadata.version(p) for p in packages}})


def format_cost_plots():
    """Short point identifiers plus an external legend keep close candidates readable."""
    table = pd.read_csv(OUT / "analysis_C/efficiency.csv")
    for cost, label in [("fit_mean_seconds", "Mean full-protocol fit (seconds)"),
                        ("batch_1000_mean_ms", "End-to-end 1,000-row prediction (ms)"),
                        ("single_mean_ms", "End-to-end single-row prediction (ms)"),
                        ("model_MB", "Compressed complete pipeline size (decimal MB)")]:
        fig, ax = plt.subplots(figsize=(15, 8))
        for i, row in table.iterrows():
            ax.scatter(row[cost], row.roc_auc, s=65, color=plt.get_cmap("tab20")(i), label=f"{i+1}. {row.model_id}")
            if row[f"pareto_{cost}"]:
                ax.annotate(str(i+1), (row[cost], row.roc_auc), xytext=(4, 5),
                            textcoords="offset points", fontsize=8)
        front = table.loc[table[f"pareto_{cost}"]].sort_values(cost)
        ax.plot(front[cost], front.roc_auc, "--", c="crimson", label="Pareto frontier")
        ax.set(xscale="log", xlabel=label, ylabel="Frozen held-out ROC-AUC",
               title="Performance–cost comparison · all 20 final artifacts")
        ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), fontsize=8)
        savefig(fig, ROOT / f"figures/analysis_C/auc_vs_{cost}.png")


def format_distribution_plot():
    """Same seeded data/clipping as B; one shared caption keeps panel titles short."""
    features = ["int_rate", "dti", "annual_inc", "loan_amnt", "fico_range_low", "revol_util"]
    labels = ["Interest rate (%)", "Debt-to-income ratio (%)", "Annual income (USD)",
              "Loan amount (USD)", "FICO lower-end score", "Revolving utilization (%)"]
    train, test = [pd.read_parquet(ROOT / f"data/processed/{p}.parquet", columns=[*features, "target"])
                   for p in ("train", "test")]
    sample = pd.concat([train, test], ignore_index=True)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for c, label, ax in zip(features, labels, axes.ravel()):
        low, high = train[c].quantile([.01, .99])
        values = []
        for target in (0, 1):
            v = sample.loc[sample.target.eq(target), c].dropna().clip(low, high)
            values.append(v.sample(min(10000, len(v)), random_state=42).to_numpy())
        ax.violinplot(values, positions=[0, 1], showmedians=True)
        ax.set(xticks=[0, 1], xticklabels=["Paid", "Default"], ylabel=label, title=c)
    fig.suptitle("Feature distributions by outcome\nDisplay clipped to training 1st–99th percentiles; up to 10,000 sampled observations per class, seed 42", fontsize=12)
    savefig(fig, ROOT / "figures/analysis_B/feature_distributions.png")


def format_local_waterfalls():
    """Render the persisted attributions; keep the x label below SHAP's reference."""
    import shap
    for path in sorted((OUT / "private/explanations").glob("*.json")):
        result = json.loads(path.read_text())
        if "contributions" not in result:
            continue
        explanation = shap.Explanation(values=np.array(list(result["contributions"].values())),
            base_values=result["base_value"], feature_names=list(result["contributions"]))
        shap.plots.waterfall(explanation, max_display=12, show=False)
        fig = plt.gcf()
        fig.axes[0].set_xlabel("Final default probability · additive group contributions", labelpad=40)
        fig.suptitle(f"{path.stem}\nFinal-probability grouped Shapley · {result['n_permutations']} paths, {result['background_rows']} training background rows", fontsize=10)
        savefig(fig, ROOT / "figures/analysis_F/local" / f"{path.stem}.png")


def format_nominal_findings():
    """Nominal categories have contrasts, not an increasing numerical direction."""
    folder = OUT / "analysis_F"
    data = pd.read_csv(folder / "partial_dependence.csv")
    home = data.loc[data.feature.eq("home_ownership")].pivot(index="model_id", columns="grid_value", values="pdp_probability")
    if not {"RENT", "OWN", "MORTGAGE"}.issubset(home.columns):
        return
    rent, own = home.RENT - home.MORTGAGE, home.OWN - home.MORTGAGE
    counts = pd.read_parquet(ROOT / "data/processed/train.parquet", columns=["home_ownership"]).home_ownership.value_counts()
    replacement = (f"- home_ownership is nominal, with no increasing numeric order. Relative to MORTGAGE, "
        f"RENT raises the marginal mean prediction in {int(rent.gt(0).sum())}/20 artifacts "
        f"(median difference {rent.median():+.4f}); OWN does so in {int(own.gt(0).sum())}/20 "
        f"(median difference {own.median():+.4f}). These are fitted-function contrasts, not causal effects. "
        f"Rare training categories have only OTHER={int(counts.get('OTHER',0))}, ANY={int(counts.get('ANY',0))}, "
        f"NONE={int(counts.get('NONE',0))} observations; their curves should not support broad conclusions.")
    path = folder / "findings.md"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines = [replacement if line.startswith("- home_ownership") else line for line in lines]
    addition = "The small development refit-ablation loss is consistent with other predictors carrying overlapping information. A joint permutation disrupts correlations without relearning; removing fields and refitting allows the model to recover information from remaining predictors. Their AUC changes answer different questions."
    text = "\n".join(lines)
    if addition not in text:
        text += "\n\n" + addition
    finish(path, text)


def structure_table():
    """Supplement configured depths with actual booster tree depths, no refitting."""
    from .analysis_C import complexity
    from .analysis_common import unwrap
    from .model_loading import load_model

    def depth(node, children):
        branches = children(node)
        return 0 if not branches else 1 + max(depth(n, children) for n in branches)

    rows = []
    for entry in registry()["models"]:
        model = load_model(entry["model_id"])
        pipeline, mapping = unwrap(model)
        info = complexity(pipeline)
        pca = pipeline.named_steps.get("pca")
        info["pca_loading_values"] = int(pca.components_.size) if pca is not None else 0
        info["calibration_method"] = mapping.method if mapping is not None else "uncalibrated"
        info["calibration_linear_parameters"] = (int(mapping.calibrator.coef_.size + mapping.calibrator.intercept_.size)
            if mapping is not None and mapping.method == "sigmoid" else 0)
        info["isotonic_knots"] = (len(mapping.calibrator.X_thresholds_)
            if mapping is not None and mapping.method == "isotonic" else 0)
        estimator = pipeline.named_steps["estimator"]
        if info["estimator"] == "XGBClassifier":
            trees = [json.loads(s) for s in estimator.get_booster().get_dump(dump_format="json")]
            info["observed_max_depth"] = max(depth(t, lambda n: n.get("children", [])) for t in trees)
        elif info["estimator"] == "LGBMClassifier":
            trees = estimator.booster_.dump_model()["tree_info"]
            info["observed_max_depth"] = max(depth(t["tree_structure"],
                lambda n: [n["left_child"], n["right_child"]] if "left_child" in n else []) for t in trees)
        rows.append({"model_id": entry["model_id"], **info})
    atomic_csv(OUT / "analysis_C/model_structure.csv", pd.DataFrame(rows))


def build_notebook():
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    chosen = registry()["selected_model"]
    test_rows = len(pd.read_parquet(ROOT / "data/processed/test.parquet", columns=["target"]))
    timing_threads = json.loads((OUT / "hardware.json").read_text())["threads_per_fit"]
    cells = [md("# Checkpoint 5 — systematic analyses B, C and F\n\nAll 20 final Checkpoint 4 artifacts are covered. This notebook presents the genuine saved experiments. Run `python -m src.analyses` from the repository root to reproduce computation, then execute this notebook. Models, parameters and development thresholds remain frozen."),
        code('from pathlib import Path\nimport json, sys\nimport pandas as pd\nfrom IPython.display import display, Image, Markdown\npd.set_option("display.max_columns", 80)\npd.set_option("display.max_rows", 100)\npd.set_option("display.max_colwidth", 120)\nROOT = Path.cwd().resolve()\nif ROOT.name == "notebooks": ROOT = ROOT.parent\nsys.path.insert(0, str(ROOT))\nOUT = ROOT / "results/checkpoint5"\nverification = json.loads((OUT / "verification.json").read_text())\nassert verification["status"] == "passed" and verification["models_each_analysis"] == 20\ndef table(name): return pd.read_csv(OUT / name)\ndef figure(name): display(Image(filename=str(ROOT / "figures" / name)))\ndisplay(verification)'),
        md(f"## Analysis B — Data and prediction visualization\n\nData plots describe the modeling sample. Predictive comparisons use the same {test_rows:,} later test loans, saved aligned probabilities and frozen development thresholds. Histograms, calibration, confusion, gains/lift and grade/year rates are generated for every model. The projection metadata records the target-stratified PCA and t-SNE sample."),
        code('display(table("analysis_B/class_balance.csv"))\ndisplay(json.loads((OUT / "analysis_B/projection_method.json").read_text()))\nfor f in ["class_balance.png", "feature_distributions.png", "pca_2d.png", "tsne_2d.png"]: figure("analysis_B/"+f)'),
        code('display(table("analysis_B/prediction_metrics.csv"))\ndeciles = table("analysis_B/decile_default_rates.csv")\ndisplay(deciles.pivot(index="model_id", columns="decile", values="actual_rate"))\nrates = table("analysis_B/predicted_actual_group_rates.csv")\nfor feature in ["grade", "issue_year"]: display(rates.loc[rates.feature.eq(feature)].pivot(index="model_id", columns="group", values=["actual_rate", "predicted_rate"]))\nfor f in ["roc_all_models.png", "pr_all_models.png"]: figure("analysis_B/"+f)\ndisplay(Markdown("[Every model diagnostic panel and data figure](../docs/CHECKPOINT_5_FIGURES.md)"))'),
        md((OUT / "analysis_B/findings.md").read_text(encoding="utf-8")),
        md(f"## Analysis C — Model efficiency\n\nThree fresh full-protocol fits per model, seed 42 and {timing_threads} CPU threads. Inference is warmed, end to end, with ten 1,000-row batches and 100 individual rows. Native OS worker peak RSS includes interpreter and data. Full-data and held-out-calibration fitting budgets are labelled separately."),
        code('efficiency = table("analysis_C/efficiency.csv")\nassert efficiency.model_id.nunique() == 20\ndisplay(efficiency)\ndisplay(table("analysis_C/training_repeats.csv"))\ndisplay(table("analysis_C/model_structure.csv"))\nfor f in ["fit_mean_seconds.png", "auc_vs_single_mean_ms.png", "auc_vs_model_MB.png"]: figure("analysis_C/"+f)'),
        md((OUT / "analysis_C/findings.md").read_text(encoding="utf-8")),
        md("## Analysis F — Interpretability and explainability\n\nShared grouped permutation experiments compare every final probability function. Native statistics and supported Tree SHAP explain the encoded base estimator; calibrated-output local explanations use grouped marginal Shapley in probability units. Five common features receive PDP/ICE and sensitivity views for all models. See the full figure index for all 60 anonymized local waterfalls."),
        code('importance = table("analysis_F/permutation_summary.csv")\nassert importance.model_id.nunique() == 20\ndisplay(importance.sort_values("mean_auc_drop", ascending=False))\ndisplay(table("analysis_F/top15_rank_correlation.csv"))\ndisplay(pd.DataFrame(json.loads((OUT / "analysis_F/methods.json").read_text())))\ndisplay(table("analysis_F/offer_signal_refit_ablation.csv"))\nfigure("analysis_F/top15_rank_correlation.png")\n' + f'figure("analysis_F/permutation/{chosen}.png")'),
        code('checks = table("analysis_F/local_additivity_checks.csv")\nassert len(checks) == 60 and checks.additivity_residual.abs().lt(1e-6).all()\ndisplay(checks)\n' + f'figure("analysis_F/effects/{chosen}_pdp_ice.png")\nfigure("analysis_F/local/{chosen}_borderline.png")\n' + 'from src.explain import explain\n# UI: explain(loaded_model, raw_row, background=representative_training_rows)'),
        md((OUT / "analysis_F/findings.md").read_text(encoding="utf-8")),
        md("## Complete figure list and reproducibility evidence\n\n[All figures](../docs/CHECKPOINT_5_FIGURES.md) · [Report](../docs/CHECKPOINT_5_REPORT.md)\n\nThe figure manifest records dimensions, DPI, bytes and SHA-256. The provenance file records source/data/registry fingerprints and dependency versions. Private caches and individual borrower records remain outside Git."),
        code('figures = table("figure_manifest.csv")\nassert figures.dpi.ge(150).all()\ndisplay(figures[["analysis", "path", "dpi", "width", "height"]])\nprint("All three analyses cover every final artifact; no frozen selection was changed.")')]
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    nbformat.write(notebook, ROOT / "notebooks/04_analyses.ipynb")


def stage(name, function):
    started = datetime.now(timezone.utc).isoformat()
    clock = perf_counter()
    function()
    path = OUT / "stage_timing.json"
    timing = json.loads(path.read_text()) if path.exists() else {}
    timing[name] = {"started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                    "wall_seconds": perf_counter() - clock}
    atomic_json(path, timing)


def audit_tests():
    """Create real coverage evidence before tests, and completion evidence after them."""
    verify()
    environment = os.environ.copy()
    timing_threads = json.loads((OUT / "hardware.json").read_text())["threads_per_fit"]
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = str(timing_threads)
    result = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, env=environment,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    path = ROOT / ".benchmark_runs/checkpoint5-final-tests.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.stdout, encoding="utf-8")
    print(result.stdout, flush=True)
    if result.returncode:
        raise RuntimeError(f"Final test suite failed; see {path}")
    counts = {name: int((re.findall(r"(\d+) " + name, result.stdout) or ["0"])[-1])
              for name in ("passed", "failed", "skipped", "errors")}
    dependencies = subprocess.run([sys.executable, "-m", "pip", "check"], cwd=ROOT,
                                  text=True, capture_output=True, check=True)
    (OUT / "dependency_check.txt").write_text(dependencies.stdout, encoding="utf-8")
    atomic_json(OUT / "testing_evidence.json", {"status": "passed",
        "counts": counts, "command": "python -m pytest -q", "log": path.relative_to(ROOT).as_posix(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "efficiency", "visualization", "explainability", "audit", "report", "verify"], default="all")
    args = parser.parse_args()
    from .analysis_C import run as efficiency
    from .analysis_B import run as visualization
    from .analysis_F import run as explainability
    for name, function in [("efficiency", efficiency), ("visualization", visualization), ("explainability", explainability), ("audit", audit_tests), ("report", report)]:
        if args.stage in ("all", name):
            stage(name, function)
    if args.stage == "verify":
        print(json.dumps(verify(), indent=2))


if __name__ == "__main__":
    main()
