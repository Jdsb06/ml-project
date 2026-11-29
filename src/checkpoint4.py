"""Checkpoint 4 orchestration: development selection, frozen final reporting, persistence."""

import argparse
import gc
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .benchmark import _fit, _sha256
from .calibration import CalibratedPipeline
from .evaluate import evaluate, f1_optimal_threshold, probability_diagnostics, threshold_report
from .features import linear_preprocessor
from .feature_dictionary import MEANINGS
from .model_loading import RawPredictor
from .models import EXTRA_BOOSTERS, FAMILIES, MODEL_NAMES, MODEL_REGISTRY
from .pca_experiments import run_pca
from .temporal import ROOT, development_partitions, row_hashes
from .tune import atomic_csv, atomic_json, positive_probability, run_search


def input_schema(train):
    columns = {}
    dictionary = (ROOT / "docs/DATA_DICTIONARY.md").read_text(encoding="utf-8")
    for c in train.columns.drop("target"):
        values = train[c]
        numeric = pd.api.types.is_numeric_dtype(values)
        observed = values.dropna()
        if numeric:
            default = float(observed.median()) if len(observed) else None
        else:
            default = str(observed.mode().iloc[0]) if len(observed) else None
        description = MEANINGS.get(c, {
            "annual_inc": "Reported primary applicant annual income in dollars",
            "term": "Contract repayment term in months",
            "emp_length": "Reported employment duration",
            "earliest_cr_line": "Month and year of the earliest reported credit line",
            "issue_year": "Origination calendar year, used for credit-history age only",
            "grade": "Platform-assigned offer-stage letter grade",
            "sub_grade": "Platform-assigned offer-stage grade and subgrade",
            "fico_range_low": "Lower endpoint of application-time FICO range",
            "fico_range_high": "Upper endpoint of application-time FICO range",
        }.get(c, c.replace("_", " ")))
        for line in dictionary.splitlines():
            if f"__{c}`" in line:
                fields = line.split("|")
                if len(fields) > 3:
                    description = fields[3].strip()
                    break
        columns[c] = {"dtype": str(values.dtype), "kind": "numeric" if numeric else "categorical",
            "training_default": default, "description": description,
            "allowed_training_values": sorted(map(str, observed.unique())) if not numeric and observed.nunique() <= 100 else None,
            "unseen_categories": "Use fitted Unknown/one-hot all-zero/frequency-zero behavior",
            "availability": "Lender-assigned offer-stage signal" if c in {"grade", "sub_grade", "int_rate", "verification_status", "verification_status_joint"}
                else "Origination year for credit-age engineering only" if c == "issue_year" else "Application/credit-bureau field; see source dictionary",
            "missing_handling": "Training median or Unknown; fitted missingness indicators retained"}
    required = [c for c in ("loan_amnt", "annual_inc", "int_rate", "term", "issue_year", "earliest_cr_line") if c in columns]
    return {"version": "checkpoint4-v1", "required_columns": required,
            "default_scope": "UI reference from base-training rows only; defaults do not override each pipeline's fitted imputation",
            "require_one_of": [[c for c in ("grade", "sub_grade") if c in columns]] if {"grade", "sub_grade"}.intersection(columns) else [],
            "optional_columns": sorted(set(columns) - set(required)), "columns": columns,
            "scoring_point": "Offer stage after platform rate/grade assignment; not an autonomous lending decision system",
            "prohibited_columns": ["target", "loan_status"], "positive_class": 1}


def build_pipeline(name, params, y, jobs, extra_name=None):
    source = extra_name if name == "pca_comparator" else name
    pipeline = MODEL_REGISTRY[source](y, n_jobs=jobs).set_params(**params)
    if name == "pca_comparator":
        pipeline = Pipeline([("preprocessor", linear_preprocessor()),
            ("pca", PCA(n_components=params.get("pca__n_components", 0.95), svd_solver="full", random_state=42)),
            ("estimator", pipeline.named_steps["estimator"])])
    return pipeline


def final_experiments(data_dir=ROOT / "data/processed", out=ROOT / "results/checkpoint4", jobs=4):
    data_dir, out = Path(data_dir), Path(out)
    search_record = json.loads((out / "run.json").read_text())
    configuration = search_record.get("configuration", {})
    if configuration and (configuration.get("mode") == "smoke" or configuration.get("trials", 0) < 10):
        raise ValueError("Final research artifacts require a completed standard/full search of at least ten configurations per model.")
    best = json.loads((out / "best_params.json").read_text())
    pca_summary = json.loads((out / "pca_summary.json").read_text())
    train = pd.read_parquet(data_dir / "train.parquet")
    parts = development_partitions(train, pd.read_parquet(data_dir / "issue_months.parquet"))
    base_fit = pd.concat([parts["fit"], parts["validation"]]).sort_index()
    calibration, selection = parts["calibration"], parts["selection"]
    schema = input_schema(base_fit)
    atomic_json(ROOT / "models/input_schema.json", schema)
    # Existing tuning parameters remain recorded unchanged; final PCA choices are explicit.
    final_params = dict(best)
    for name in ("pca_logistic", "pca_random_forest"):
        setting = pca_summary["chosen"][name]["setting"]
        final_params[name] = {**best[name], "pca__n_components": float(setting) if "." in setting else int(setting)}
    extra_name = pca_summary["additional_model"]
    extra_setting = pca_summary["chosen"][extra_name]["setting"]
    final_params["pca_comparator"] = {**best[extra_name], "pca__n_components": float(extra_setting) if "." in extra_setting else int(extra_setting)}
    identity = {"train_sha256": _sha256(data_dir / "train.parquet"), "parameters": final_params,
                "sources": {name: _sha256(Path(__file__).resolve().parent / f"{name}.py") for name in ("checkpoint4", "calibration", "model_loading")}}
    identity_path = ROOT / ".checkpoint4/final_identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Final-artifact inputs changed; archive prior .checkpoint4 and models/final before explicit retraining.")
    atomic_json(identity_path, identity)
    atomic_json(out / "final_params.json", final_params)
    atomic_json(ROOT / "results/best_params.json", final_params)
    summary = pd.read_csv(out / "tuning_summary.csv")
    ranking = [(r.model, float(r.roc_auc)) for r in summary.itertuples()]
    ranking.append(("pca_comparator", pca_summary["chosen"][extra_name]["validation_roc_auc"]))
    top_three = [name for name, score in sorted(ranking, key=lambda x: x[1], reverse=True)[:3]]
    cache = ROOT / ".checkpoint4/development"
    cache.mkdir(parents=True, exist_ok=True)
    artifact_dir = ROOT / "models/final"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    predictions = out / "predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    candidates, frozen_thresholds, metadata = [], {}, {}
    # Declare criteria before test loading or any final test reporting.
    criteria = {"primary": "2016 July–December ROC-AUC within 0.005 of best candidate",
        "then": ["lowest selection Brier", "highest selection PR-AUC", "lowest latency", "smallest bytes"],
        "threshold": "Maximize F1 on 2016 July–December; larger threshold breaks exact ties",
        "top_three_for_calibration": top_three, "test_used_for_selection": False}
    atomic_json(out / "selection_criteria.json", criteria)
    names = list(MODEL_NAMES) + ["pca_comparator"]
    for name in names:
        source = extra_name if name == "pca_comparator" else name
        pipeline_path = cache / f"{name}.joblib"
        meta_path = cache / f"{name}.json"
        if pipeline_path.exists() and meta_path.exists():
            pipeline = joblib.load(pipeline_path)
            meta = json.loads(meta_path.read_text())
        else:
            params = {k: v for k, v in final_params[name].items() if name != "pca_comparator" or k != "pca__n_components"}
            pipeline = build_pipeline(name, params, base_fit.target, jobs, extra_name)
            if name == "pca_comparator":
                pipeline.set_params(pca__n_components=final_params[name]["pca__n_components"])
            print(f"Development refit: {name} on {len(base_fit):,} rows", flush=True)
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=jobs):
                seconds = _fit(pipeline, source, base_fit)
            meta = {"fit_seconds": seconds, "warnings": [str(w.message) for w in caught]}
            joblib.dump(pipeline, pipeline_path, compress=3)
            atomic_json(meta_path, meta)
        methods = ("uncalibrated", "sigmoid", "isotonic") if name in top_three else ("uncalibrated",)
        for method in methods:
            model_id = name if method == "uncalibrated" else f"{name}__{method}"
            start = perf_counter()
            wrapped = CalibratedPipeline(pipeline, method)
            wrapped.fit_calibrator(calibration.drop(columns="target"), calibration.target)
            calibrate_seconds = perf_counter() - start
            start = perf_counter()
            p = positive_probability(wrapped, selection.drop(columns="target"))
            seconds = perf_counter() - start
            threshold = f1_optimal_threshold(selection.target, p)
            metrics, bins = probability_diagnostics(selection.target, p)
            if metrics["roc_auc"] > 0.85:
                raise ValueError(f"Investigate selection AUC >0.85 for {model_id}.")
            optimized = evaluate(selection.target, p, threshold)
            frozen_thresholds[model_id] = threshold
            deployment = RawPredictor(wrapped, schema)
            chosen_path = cache / f"{model_id}.candidate.joblib"
            joblib.dump(deployment, chosen_path, compress=3)
            np.savez_compressed(predictions / f"{model_id}.development.npz", row_hash=row_hashes(selection),
                                y_true=selection.target.to_numpy(), probabilities=p)
            candidates.append({"model_id": model_id, "source_model": name, "method": method,
                **metrics, "f1_opt": optimized["f1"], "recall_opt": optimized["recall"],
                "threshold": threshold, "predict_seconds": seconds, "model_bytes": chosen_path.stat().st_size,
                "fit_rows": len(base_fit), "calibration_rows": len(calibration) if method != "uncalibrated" else 0,
                "calibration_seconds": calibrate_seconds})
            metadata[model_id] = {"bins": bins, "warnings": meta["warnings"]}
        del pipeline, wrapped, deployment, p
        gc.collect()
    comparison = pd.DataFrame(candidates)
    atomic_csv(out / "development_comparison.csv", comparison)
    maximum = comparison.roc_auc.max()
    near = comparison.loc[comparison.roc_auc.ge(maximum - 0.005)]
    winner = near.sort_values(["brier", "pr_auc", "predict_seconds", "model_bytes"],
                             ascending=[True, False, True, True]).iloc[0]
    selected_id = winner.model_id
    selection_record = {"selected_model": selected_id, "criteria": criteria, "development": winner.to_dict(),
                        "parameters": final_params[winner.source_model], "frozen_before_test": True}
    atomic_json(out / "model_selection.json", selection_record)
    atomic_json(out / "frozen_thresholds.json", frozen_thresholds)
    print(f"FROZEN deployment selection: {selected_id}. Now starting final test reporting.", flush=True)
    test = pd.read_parquet(data_dir / "test.parquet")
    if not test.issue_year.gt(2016).all():
        raise ValueError("Invalid final test years.")
    registry_entries, final_rows, calibration_rows, references = [], [], [], {}
    final_names = names + [c["model_id"] for c in candidates if c["method"] != "uncalibrated"]
    # Same-base uncalibrated comparators make calibration comparisons meaningful.
    final_names += [f"{name}__calibration_reference" for name in top_three]
    for model_id in final_names:
        reference = model_id.endswith("__calibration_reference")
        source = model_id.split("__")[0]
        method = "uncalibrated" if "__" not in model_id or reference else model_id.split("__")[1]
        threshold_key = source if reference else model_id
        threshold = frozen_thresholds[threshold_key]
        artifact = artifact_dir / f"{model_id}.joblib"
        frozen = method != "uncalibrated" or reference
        sidecar = artifact.with_suffix(".json")
        needs_save = not (artifact.exists() and sidecar.exists())
        if artifact.exists() and sidecar.exists():
            predictor = joblib.load(artifact)
            info = json.loads(sidecar.read_text())
        elif frozen:
            predictor = joblib.load(cache / f"{threshold_key}.candidate.joblib")
            info = {"fit_seconds": json.loads((cache / f"{source}.json").read_text())["fit_seconds"], "fit_rows": len(base_fit)}
        else:
            params = {k: v for k, v in final_params[source].items() if source != "pca_comparator" or k != "pca__n_components"}
            pipeline = build_pipeline(source, params, train.target, jobs, extra_name)
            if source == "pca_comparator":
                pipeline.set_params(pca__n_components=final_params[source]["pca__n_components"])
            print(f"Final refit: {model_id} on {len(train):,} rows", flush=True)
            with threadpool_limits(limits=jobs):
                seconds = _fit(pipeline, extra_name if source == "pca_comparator" else source, train)
            predictor = RawPredictor(pipeline, schema)
            info = {"fit_seconds": seconds, "fit_rows": len(train)}
        if needs_save:
            # Use the same five-row batch before and after serialization. Taking
            # p[:5] from a large GEMM can differ slightly for float32 PCA transforms.
            info["reference_probabilities"] = positive_probability(
                predictor, test.drop(columns="target").iloc[:5],
            ).tolist()
            joblib.dump(predictor, artifact, compress=3)
        atomic_json(sidecar, info)
        start = perf_counter()
        p = positive_probability(predictor, test.drop(columns="target"))
        inference = perf_counter() - start
        default = threshold_report(test.target, p, 0.5)
        optimized = threshold_report(test.target, p, threshold)
        diagnostics, bins = probability_diagnostics(test.target, p)
        calibration_seconds = next(c["calibration_seconds"] for c in candidates if c["model_id"] == threshold_key) if method != "uncalibrated" else 0.0
        if default["roc_auc"] > 0.85:
            raise ValueError(f"Investigate test AUC >0.85 for {model_id}; reporting stopped.")
        np.savez_compressed(predictions / f"{model_id}.test.npz", row_hash=row_hashes(test),
                            y_true=test.target.to_numpy(), probabilities=p)
        row = {"model_id": model_id, "model": source, "base_model": extra_name if source == "pca_comparator" else source,
            "experiment": "calibration_reference" if reference else "tuned_calibrated" if frozen else "tuned",
            "calibration": method, **diagnostics, "threshold": threshold,
            **{f"{k}_opt": optimized[k] for k in ("f1", "precision", "recall")},
            **{f"{k}_{suffix}": report[k] for suffix, report in (("default", default), ("opt", optimized)) for k in ("tn", "fp", "fn", "tp")},
            "fit_seconds": info["fit_seconds"] + calibration_seconds,
            "base_fit_seconds": info["fit_seconds"], "calibration_fit_seconds": calibration_seconds,
            "inference_seconds": inference,
            "fit_rows": info["fit_rows"], "model_bytes": artifact.stat().st_size,
            "default_specificity": default["tn"] / (default["tn"] + default["fp"]),
            "selected_deployment_model": model_id == selected_id,
            "fitting_protocol": "Base <=2015; calibrator Jan–Jun2016; threshold Jul–Dec2016" if frozen else "Refit <=2016; threshold frozen from <=2015 base on Jul–Dec2016"}
        final_rows.append(row)
        if frozen:
            calibration_rows.append(row)
        entry = {"model_id": model_id, "display_name": model_id.replace("_", " "),
            "source_model": extra_name if source == "pca_comparator" else source,
            "family": FAMILIES.get(source, "PCA comparator"), "artifact_path": artifact.relative_to(ROOT).as_posix(),
            "artifact_sha256": _sha256(artifact), "model_bytes": artifact.stat().st_size,
            "parameters": final_params[source], "calibration_method": method, "threshold": threshold,
            "input_schema_version": schema["version"], "positive_class": 1, "python": sys.version,
            "experiment": row["experiment"], "test_metrics": row,
            "validation_metrics": next(c for c in candidates if c["model_id"] == threshold_key),
            "selected_deployment_model": model_id == selected_id}
        if source == "pca_comparator":
            entry["display_name"] = f"PCA + {extra_name} ({method})"
        if entry["source_model"] in EXTRA_BOOSTERS:
            entry["display_name"] += " (extra)"
        run_metadata = json.loads((out / "run.json").read_text())
        entry.update(experiment_run_id=run_metadata["run_id"], library_versions=run_metadata["versions"])
        underlying = predictor.base_pipeline
        if isinstance(underlying, CalibratedPipeline):
            underlying = underlying.base_pipeline
        entry["encoded_feature_names"] = underlying.named_steps["preprocessor"].get_feature_names_out().tolist()
        entry["resolved_estimator_parameters"] = underlying.named_steps["estimator"].get_params()
        pc = underlying.named_steps.get("pca")
        entry["pca_metadata"] = {"components": int(pc.n_components_),
            "explained_variance": float(pc.explained_variance_ratio_.sum())} if pc else None
        entry["training_fingerprint"] = run_metadata.get("configuration", {}).get("train")
        registry_entries.append(entry)
        # Only five raw rows are persisted locally for independent inference verification.
        references[model_id] = info["reference_probabilities"]
        atomic_csv(out / "final_metrics.csv", pd.DataFrame(final_rows))
        atomic_json(ROOT / "models/model_registry.json", {"selected_model": selected_id, "models": registry_entries})
        del predictor, p
        if "pipeline" in locals():
            del pipeline
        gc.collect()
    atomic_csv(out / "calibration_metrics.csv", pd.DataFrame(calibration_rows))
    atomic_json(out / "calibration_summary.json", {"top_three": top_three, "development_bins": metadata,
                "selection_partition": "2016 Jul–Dec", "calibration_partition": "2016 Jan–Jun",
                "methods": ["uncalibrated", "sigmoid", "isotonic"], "ece_bins": "10 equal-width bins, weighted by counts"})
    rows_path = ROOT / ".checkpoint4/inference_rows.parquet"
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    test.drop(columns="target").iloc[:5].to_parquet(rows_path, index=False)
    atomic_json(ROOT / ".checkpoint4/inference_reference.json", references)
    selected_test = next(r for r in final_rows if r["model_id"] == selected_id)
    selection_record["final_test_reporting"] = selected_test
    atomic_json(out / "model_selection.json", selection_record)
    baseline = pd.read_csv(ROOT / "results/metrics.csv")
    tuned = pd.DataFrame(final_rows).loc[lambda x: x.model_id.isin(MODEL_NAMES)]
    merged = baseline.merge(tuned, on="model", suffixes=("_baseline", "_tuned"))
    for metric in ("roc_auc", "pr_auc", "f1", "recall", "brier"):
        merged[f"{metric}_change"] = merged[f"{metric}_tuned"] - merged[f"{metric}_baseline"]
    merged["fit_seconds_change"] = merged.fit_seconds - merged.train_seconds
    merged["comparison_note"] = (
        "Same final train/test rows; threshold development protocol differs from Checkpoint 3. "
        "Artifact bytes also include the new raw-input contract. Timing observations come from separate runs."
    )
    atomic_csv(out / "baseline_vs_tuned.csv", merged)
    return final_rows


def verify_fresh_process(model_id, output, root=ROOT):
    from .model_loading import load_model

    start = perf_counter()
    root = Path(root)
    model = load_model(model_id, root=root)
    load_seconds = perf_counter() - start
    X = pd.read_parquet(root / ".checkpoint4/inference_rows.parquet")
    start = perf_counter()
    p = positive_probability(model, X)
    seconds = perf_counter() - start
    expected = json.loads((root / ".checkpoint4/inference_reference.json").read_text())[model_id]
    np.testing.assert_allclose(p, expected, atol=1e-10, rtol=1e-10)
    if model.predict_proba(X).shape != (5, 2):
        raise ValueError("Unexpected inference dimensions.")
    atomic_json(output, {"model_id": model_id, "status": "passed", "load_seconds": load_seconds,
                        "predict_seconds": seconds, "rows": len(X), "positive_class": 1})


def verify_all(out=ROOT / "results/checkpoint4"):
    registry = json.loads((ROOT / "models/model_registry.json").read_text())
    checks = []
    for entry in registry["models"]:
        output = ROOT / ".checkpoint4" / f"verify_{entry['model_id']}.json"
        subprocess.run([sys.executable, "-m", "src.checkpoint4", "--verify", entry["model_id"],
                        "--verify-output", str(output), "--artifact-root", str(ROOT)], cwd=ROOT,
                        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}, check=True)
        checks.append(json.loads(output.read_text()))
    atomic_json(Path(out) / "inference_verification.json", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "standard", "full"], default="standard")
    parser.add_argument("--stage", choices=["all", "tune", "pca", "final", "verify", "audit"], default="all")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output", type=Path, default=ROOT / "results/checkpoint4")
    parser.add_argument("--verify")
    parser.add_argument("--verify-output", type=Path)
    parser.add_argument("--artifact-root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.verify:
        verify_fresh_process(args.verify, args.verify_output, args.artifact_root)
    else:
        if args.mode == "smoke":
            raise SystemExit("Use src.tune --mode smoke for workflow checks; final experiments require standard/full.")
        if args.stage in {"all", "tune"}:
            run_search(args.data_dir, args.output, mode=args.mode, trials=args.trials, jobs=args.jobs, seed=args.seed)
        if args.stage in {"all", "pca"}:
            run_pca(args.data_dir, args.output, jobs=args.jobs)
        if args.stage in {"all", "final"}:
            final_experiments(args.data_dir, args.output, jobs=args.jobs)
        if args.stage in {"all", "verify"}:
            verify_all(args.output)
        if args.stage in {"all", "audit"}:
            from .checkpoint4_audit import run_audit

            run_audit(args.output)
