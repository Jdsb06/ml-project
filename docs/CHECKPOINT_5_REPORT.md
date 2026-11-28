# Checkpoint 5 — analyses B, C and F

Status: COMPLETE. All 20 frozen Checkpoint 4 artifacts are covered systematically in all three analyses. No model selection or threshold tuning uses these test analyses.

## Reproduction

```powershell
.\.venv\Scripts\python -m src.analyses
.\.venv\Scripts\python scripts/run_analyses_notebook.py
.\.venv\Scripts\python -m pytest -q
```

The all-stage command runs efficiency first without competing analysis work. Completed fits and global explanations have fingerprint-checked resumable caches. The notebook reads actual persisted results and figures; the command above performs the underlying experiments. Do not alter sampling budgets while reusing the same output/cache directory.

## Coverage and evidence

{
  "status": "passed",
  "models_each_analysis": 20,
  "training_repeats": 60,
  "local_explanations": 60,
  "tree_shap_artifacts": 15,
  "figures": 212,
  "baseline_preserved": true,
  "model_checksums_preserved": true,
  "registry_sha256": "d4ef93648d007d09e37627131197ef3baf3da24341c1ec63220d4e76f2af324a",
  "verified_utc": "2026-11-28T10:17:31.910769+00:00"
}

Final suite: 89 passed, 0 failed, 0 skipped. Preflight: 57 existing tests passed. The environment dependency check passed.

## All-model efficiency table

| model_id | roc_auc | fit_mean_seconds | fit_std_seconds | fit_rows | single_mean_ms | single_p95_ms | batch_1000_mean_ms | peak_rss_max_MiB | model_MB | trees |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decision_tree | 0.6781 | 20.5104 | 0.2217 | 208070.0000 | 88.9890 | 97.4143 | 121.4627 | 1393.1602 | 0.0231 | 1.0000 |
| random_forest | 0.7098 | 45.2674 | 3.3734 | 208070.0000 | 129.7889 | 155.4243 | 174.7570 | 1457.9766 | 25.2296 | 100.0000 |
| adaboost | 0.7117 | 1083.6001 | 296.0152 | 208070.0000 | 128.0735 | 141.7719 | 186.7519 | 1390.5547 | 0.0637 | 150.0000 |
| gradient_boosting | 0.7189 | 172.5223 | 63.8956 | 208070.0000 | 94.9840 | 103.5717 | 136.1174 | 1392.0664 | 0.2221 | 150.0000 |
| xgboost | 0.7202 | 21.5625 | 0.6727 | 208070.0000 | 79.4727 | 83.8246 | 116.3056 | 1497.1172 | 0.1456 | 600.0000 |
| lightgbm | 0.7264 | 20.8462 | 0.2895 | 208070.0000 | 80.5313 | 85.5086 | 128.4926 | 1411.3008 | 0.4589 | 600.0000 |
| catboost | 0.7228 | 44.0328 | 0.2514 | 208070.0000 | 98.1937 | 109.1907 | 133.9338 | 1395.1523 | 0.4064 | 600.0000 |
| pca_logistic | 0.7079 | 11.7660 | 0.6826 | 208070.0000 | 92.3461 | 103.1906 | 130.2110 | 1391.4297 | 0.0673 | 0.0000 |
| pca_random_forest | 0.6994 | 435.6342 | 0.3512 | 208070.0000 | 139.5357 | 154.6975 | 209.0740 | 1519.0742 | 50.5164 | 200.0000 |
| logistic_baseline | 0.7114 | 11.0693 | 0.6103 | 208070.0000 | 90.6138 | 101.3009 | 128.4223 | 1391.3359 | 0.0232 | 0.0000 |
| pca_comparator | 0.7068 | 52.2871 | 0.2485 | 208070.0000 | 96.3123 | 110.1995 | 138.6979 | 1394.2656 | 0.4913 | 600.0000 |
| xgboost__sigmoid | 0.7111 | 16.6083 | 0.1715 | 153604.0000 | 77.0535 | 81.4661 | 115.3404 | 1423.9062 | 0.1455 | 600.0000 |
| xgboost__isotonic | 0.7106 | 16.2708 | 0.1163 | 153604.0000 | 77.8756 | 82.9763 | 114.4773 | 1422.6484 | 0.1462 | 600.0000 |
| lightgbm__sigmoid | 0.7149 | 15.8699 | 0.2888 | 153604.0000 | 79.0026 | 87.0451 | 126.8555 | 1321.0469 | 0.4556 | 600.0000 |
| lightgbm__isotonic | 0.7145 | 15.8012 | 0.0805 | 153604.0000 | 79.2126 | 85.9375 | 129.0989 | 1335.9414 | 0.4570 | 600.0000 |
| catboost__sigmoid | 0.7121 | 37.4574 | 0.1519 | 153604.0000 | 92.4776 | 105.1907 | 127.6192 | 1321.7852 | 0.3916 | 600.0000 |
| catboost__isotonic | 0.7118 | 37.8300 | 0.2951 | 153604.0000 | 94.1650 | 106.5329 | 132.4758 | 1321.6406 | 0.3931 | 600.0000 |
| catboost__calibration_reference | 0.7121 | 36.4179 | 0.2490 | 153604.0000 | 92.5539 | 104.7665 | 124.0968 | 1293.3477 | 0.3913 | 600.0000 |
| lightgbm__calibration_reference | 0.7149 | 14.2551 | 0.5547 | 153604.0000 | 77.6571 | 82.4016 | 122.1447 | 1295.7656 | 0.4553 | 600.0000 |
| xgboost__calibration_reference | 0.7111 | 14.7417 | 0.1792 | 153604.0000 | 77.2985 | 82.8471 | 110.6002 | 1397.9883 | 0.1452 | 600.0000 |

# Findings and conclusions — Analysis B

1. Classes overlap substantially: a descriptive 10,000-loan stratified embedding has class-label silhouette -0.0099 in PCA2 and -0.0010 in t-SNE2. These unsupervised projections are not predictive validation. Grade A/G observed default rates in the sampled resolved loans are 6.0%/49.8%; lender-assigned risk grades separate groups, but do not determine individual outcomes.
2. The strongest full-test rank separation is lightgbm, AUC 0.7264, AP 0.4069. Its paid/default probability medians are 0.179/0.303; their central 80% intervals are [0.048, 0.383] and [0.131, 0.518], showing substantial overlap. The highest first-decile lift is lightgbm: 2.26× prevalence, capturing 22.6% of defaults in 10.0% of loans. All models use the same test rows and frozen development thresholds.
3. Ranking quality and probability calibration differ: the lowest test Brier is lightgbm (0.1494), compared with decision_tree (0.2435) at the other end. Weighted models can achieve high recall at 0.5 while overstating default probabilities. The fixed-bin reliability and grade/year predicted-versus-observed plots locate these discrepancies; frozen-threshold confusion matrices expose false positives and false negatives. Exact rates, counts and deciles are saved beside the figures; small groups should be read with their Wilson intervals.

Data distributions use the original sample, with only displayed violin tails clipped at training-derived 1st/99th percentiles; the summary CSV retains unclipped quartiles. Each violin uses at most 10,000 observed values per class, sampled at seed 42. PCA fits on 20,000 stratified training rows after frozen training-only scaling. PCA/t-SNE show a separately recorded 10,000-row target-stratified sample from combined train/test. t-SNE is transductive and can create apparent clusters or distort distances; a single seed/perplexity is descriptive evidence only. Joint feature correlation and the accepted/resolved-loan maturity bias prevent causal conclusions. Test visualizations do not alter model or threshold selection.


# Findings and conclusions — Analysis C

1. The fastest measured single-row artifact is **xgboost__sigmoid**, 77.05 ± 4.04 ms, with test AUC 0.7111. This includes input validation, feature engineering, preprocessing and prediction; a warmed model is already in memory.
2. The highest AUC is **lightgbm**, 0.7264; among artifacts within 0.01 AUC of it, the lowest measured single-row mean is **xgboost**, 79.47 ms. This is a post-hoc descriptive latency option, not a change to the frozen deployment selection.
3. Training cost is measured using three fresh full-protocol fits per artifact. The slowest mean is adaboost at 1083.60 s. PCA can add preprocessing cost and rotate useful tree split directions, so fewer columns need not mean faster fitting.

Use the Pareto plots to choose a cost constraint, rather than dividing AUC by time: AUC has a chance baseline and is not a ratio-scale benefit. Calibrated bases and their references use 153,604 rows through 2015, while full uncalibrated models use 208,070 rows through 2016. Compare these training budgets explicitly. All repetitions use seed 42, four CPU threads and fresh worker processes, sequentially, without simultaneous analysis computation. SD measures machine/runtime variation, not predictive uncertainty. Peak RSS uses the actual worker's OS high-water mark, including interpreter, inputs and loaded reference model; it excludes the venv redirector/controller and avoids active polling overhead. Tree/node and coefficient counts describe different structures and are not equivalent parameter counts. No deployment model, threshold or hyperparameter was changed using these test comparisons.


# Findings and conclusions — Analysis F

1. The consensus top five raw feature groups are **risk_grade, int_rate, term, dti, home_ownership**. Mean AUC drops across the 11 full-training recipes are risk_grade: 0.0361, int_rate: 0.0099, term: 0.0087, dti: 0.0065, home_ownership: 0.0065. Every one of the 20 artifacts has the same three-shuffle grouped permutation experiment on 2,048 stratified test loans. Correlated grade/subgrade and FICO endpoints are moved together. Negative drops are retained as sampling/noise evidence, not reset to zero.
2. Joint permutation of lender offer signals produces mean AUC drops ranging from 0.0379 to 0.1356. The independent controlled LightGBM refit without rate, grade/subgrade and verification fields changes development-selection AUC from 0.6998 to 0.6964 (-0.0034), using fixed parameters and the same fit/calibration/selection partitions. This ablation is development-only and does not replace the frozen model. Rate and grade represent LendingClub's own underwriting signal, not purely independent borrower information.
3. Every artifact has five shared-feature PDP/ICE views, one-feature sensitivity curves, and additive waterfalls for a confident actual default, confident actual paid borrower, and a row closest to that model's frozen threshold. Local roles are selected separately per model; they are illustrative extremes, not a random sample or a counterfactual lending recommendation. All 60 local explanations reconstruct the final probability within 1e-6, including sigmoid/isotonic mappings. Waterfalls show feature-group contributions, omit identifying input values, and do not claim causality.

Measured feature-effect directions:

- risk_grade: increasing the displayed ordered grid raises mean predicted risk in 20/20 artifacts; median endpoint change +0.1627 probability units. Endpoints can hide non-monotonic intermediate responses.
- int_rate: increasing the displayed ordered grid raises mean predicted risk in 19/20 artifacts; median endpoint change +0.0682 probability units. Endpoints can hide non-monotonic intermediate responses.
- term: increasing the displayed ordered grid raises mean predicted risk in 20/20 artifacts; median endpoint change +0.1033 probability units. Endpoints can hide non-monotonic intermediate responses.
- dti: increasing the displayed ordered grid raises mean predicted risk in 20/20 artifacts; median endpoint change +0.0552 probability units. Endpoints can hide non-monotonic intermediate responses.
- home_ownership is nominal, with no increasing numeric order. Relative to MORTGAGE, RENT raises the marginal mean prediction in 20/20 artifacts (median difference +0.0283); OWN does so in 20/20 (median difference +0.0159). These are fitted-function contrasts, not causal effects. Rare training categories have only OTHER=33, ANY=13, NONE=11 observations; their curves should not support broad conclusions.

Higher interest rates, worse grades, heavier debt burden and longer terms can sensibly accompany higher risk; stronger credit scores or income can accompany lower risk. The measured directions above and the full curves determine whether each fitted model supports that interpretation. A lender-set rate or grade is already a risk assessment, so its dominance is economically understandable but limits claims of independent risk discovery. Correlated fields and cohort composition can also produce counterintuitive or non-monotonic effects.

TreeExplainer uses 256 shared stratified test rows in encoded base-estimator space. Its output is explicitly checked as probability for DT/RF or log-odds for the supported boosters; calibration maps are outside those base SHAP values. AdaBoost and PCA use model-agnostic raw grouped permutation importance instead of claiming unsupported Tree SHAP or projecting component importance back to inputs. Linear coefficients and native PCA-component importances are separately labelled and are not used for cross-model raw rankings. The top-15 correlation table ranks common raw groups, tying all ranks below 15 at rank 16; a full-rank table is also supplied. Native impurity importances can favor high-cardinality fields, and correlated predictors can share or mask permutation importance.

Local explanations use 8 random feature-order paths over 16 target-stratified training background rows through 2014. These approximate marginal Shapley allocations telescope exactly but can vary by path/background; path SDs are saved privately. PDP uses 256 test rows, shows 20 ICE curves, and varies grids determined by training quantiles. Grade/subgrade and FICO endpoint edits remain internally consistent. Changing one group while holding other correlated fields fixed can create implausible loans, so these plots describe the fitted function rather than causal effects. The common five features were chosen descriptively from full-training recipes only, without changing any fitted model or decision threshold.

Method references: [SHAP TreeExplainer](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html), [permutation importance](https://scikit-learn.org/1.6/modules/permutation_importance.html), [partial dependence limitations](https://scikit-learn.org/1.6/modules/partial_dependence.html).

The small development refit-ablation loss is consistent with other predictors carrying overlapping information. A joint permutation disrupts correlations without relearning; removing fields and refitting allows the model to recover information from remaining predictors. Their AUC changes answer different questions.


## Artifact locations

- `results/checkpoint5/analysis_B/`: class/group rates, distribution summaries, calibration bins, deciles, frozen metrics and projection method.
- `results/checkpoint5/analysis_C/`: all 60 fresh-fit records, inference repetitions and the consolidated efficiency/Pareto table.
- `results/checkpoint5/analysis_F/`: permutation repetitions and rankings, native statistics, methods, PDP tables, development ablation and 60 local additivity checks.
- `figures/analysis_B`, `figures/analysis_C`, `figures/analysis_F`: every model's plots; see [complete figure index](CHECKPOINT_5_FIGURES.md).
- `results/checkpoint5/private/` and `.checkpoint5/`: local row identifiers, individual attribution records and caches; ignored by Git.
- `src/explain.py`: reusable final-probability `explain(model, row, background=training_rows)` interface, including calibrated/PCA pipelines.

## Interpretation boundaries

All observed test comparisons are descriptive. The original Checkpoint 4 deployment model, parameters, thresholds and binaries remain unchanged. Offer-stage lender signals, correlated predictors, resolved-loan maturity/selection bias and temporal drift constrain interpretation. PDP/sensitivity edits are not causal or actionable lending recommendations. Local waterfalls are approximate grouped marginal Shapley allocations with explicit probability units and numerical additivity checks. Aggregate research figures and tables are versioned; raw loan rows, model binaries and individual attribution records are not.

## Excluded efficiency pilot

{
  "excluded_pilots": [
    {
      "reason": "Initial Windows memory monitor observed the venv redirector instead of the actual Python worker. Pilot fits are excluded from final training and memory summaries.",
      "completed_pilot_fits": 6,
      "recorded_pilot_fit_seconds": 179.07036529993638,
      "interrupted_model": "adaboost",
      "interrupted_repeat": 0,
      "interrupted_elapsed_seconds": null,
      "private_archive": ".checkpoint5/efficiency_pilot",
      "final_protocol": "Rerun all three fits per artifact; use actual worker OS peak working set and sampled parent-plus-descendant RSS."
    },
    {
      "completed_fits": 7,
      "recorded_fit_seconds": 957.4229956003837,
      "reason": "Controller process used 168.46875 CPU seconds during approximately 317.9 elapsed seconds in an observed interval. Retired active descendant/RSS polling to avoid observer overhead in fit timings. All pilot measurements remain archived.",
      "interrupted_model": "adaboost",
      "interrupted_repeat": 1,
      "interrupted_elapsed_seconds": null,
      "archive": ".checkpoint5/efficiency_observer"
    }
  ],
  "final_protocol": "Three fresh fits per artifact, no active sampling; actual worker Windows peak_wset / POSIX getrusage high-water mark.",
  "note": "Pilot rows are excluded from all final efficiency means, SDs and memory comparisons."
}

## Execution sequencing

{
  "timestamp_utc": "2026-11-28T07:06:27.482929+00:00",
  "reason": "Execute focused explanation checks and analyses B/F before resuming remaining C fits, enabling plot review during later benchmark execution. Measured fits and analysis computation remain sequential.",
  "completed_fits_preserved": 11,
  "interrupted_model": "gradient_boosting",
  "interrupted_repeat": 2,
  "interrupted_elapsed_seconds": null,
  "scientific_sources_unchanged": [
    "src/analysis_C.py",
    "src/analysis_common.py"
  ],
  "training_rows_reduced": false
}

## Hardware and measurement limits

{
  "timestamp_utc": "2026-11-28T06:36:38.830426+00:00",
  "platform": "Windows-11-10.0.26200-SP0",
  "processor": "Intel64 Family 6 Model 183 Stepping 1, GenuineIntel",
  "logical_cpus": 20,
  "physical_cores": 14,
  "ram_bytes": 16944848896,
  "available_ram_bytes_at_snapshot": 590180352,
  "system_cpu_percent_one_second_snapshot": 45.7,
  "estimator_threads": 4,
  "training_repeats": "three sequential independent fresh processes per artifact",
  "note": "Laptop wall times vary with OS load and clock/thermal conditions. Snapshot is descriptive; no causal diagnosis of runtime variation is made."
}

These laptop wall times are descriptive measurements under changing system load, rather than isolated algorithm constants. The captured resource snapshot had substantial background CPU use and limited available RAM; repeated-fit SD and single-row p95 should be read alongside the means. Only this experiment's jobs were serialized; unrelated applications were not stopped. No causal diagnosis of timing changes or cross-machine speed guarantee is made.

Later resource observations (not an assumption of constant load):

[
  {
    "timestamp_utc": "2026-11-28T08:38:39.716152+00:00",
    "available_ram_MiB": 1526.1,
    "system_cpu_percent": 13.5,
    "context": "User freed resources; recheck while Analysis F runs."
  }
]
