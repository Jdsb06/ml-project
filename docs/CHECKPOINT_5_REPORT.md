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
  "test_rows": 41930,
  "baseline_preserved": true,
  "model_checksums_preserved": true,
  "registry_sha256": "7798801e0052a7fe54185e6b64d6badeecf8a8a89cd8bded66dfc21dcc2075bc",
  "verified_utc": "2026-11-29T20:28:02.480491+00:00"
}

Final suite: 99 passed, 0 failed, 0 skipped. The environment dependency check passed.

## All-model efficiency table

| model_id | roc_auc | fit_mean_seconds | fit_std_seconds | fit_rows | single_mean_ms | single_p95_ms | batch_1000_mean_ms | peak_rss_max_MiB | model_MB | trees |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decision_tree | 0.6738 | 19.7630 | 0.0981 | 208070.0000 | 27.1432 | 28.1200 | 39.9078 | 1495.2148 | 0.0221 | 1.0000 |
| random_forest | 0.7098 | 33.5498 | 1.4254 | 208070.0000 | 80.5147 | 96.7370 | 110.7874 | 1608.5078 | 25.2301 | 100.0000 |
| adaboost | 0.7117 | 290.8847 | 17.3973 | 208070.0000 | 36.9226 | 40.3570 | 55.1624 | 1469.6445 | 0.0639 | 150.0000 |
| gradient_boosting | 0.7189 | 48.0462 | 3.8571 | 208070.0000 | 26.1827 | 29.2001 | 45.7829 | 1494.1602 | 0.2222 | 150.0000 |
| xgboost | 0.7257 | 15.2483 | 0.9172 | 208070.0000 | 26.6353 | 29.0022 | 39.5789 | 1491.9688 | 0.1865 | 400.0000 |
| lightgbm | 0.7264 | 25.9992 | 3.4065 | 208070.0000 | 27.3652 | 29.2355 | 79.7771 | 1472.3438 | 0.4589 | 600.0000 |
| catboost | 0.7225 | 39.4565 | 2.3343 | 208070.0000 | 26.2210 | 27.1684 | 41.1798 | 1503.7734 | 0.4068 | 600.0000 |
| pca_logistic | 0.7079 | 8.8127 | 0.3384 | 208070.0000 | 25.1469 | 26.2093 | 37.7891 | 1461.1602 | 0.0670 | 0.0000 |
| pca_random_forest | 0.6986 | 492.0430 | 22.4716 | 208070.0000 | 103.1087 | 119.4957 | 78.6034 | 1692.4180 | 50.6607 | 200.0000 |
| logistic_baseline | 0.7114 | 7.7830 | 0.5560 | 208070.0000 | 29.6075 | 53.3418 | 37.0512 | 1496.2461 | 0.0233 | 0.0000 |
| pca_comparator | 0.7047 | 31.5387 | 2.1762 | 208070.0000 | 27.1518 | 42.3341 | 37.6876 | 1499.3945 | 0.4696 | 600.0000 |
| xgboost__sigmoid | 0.7137 | 12.3957 | 1.4624 | 153604.0000 | 25.1897 | 26.7907 | 42.7826 | 1417.2383 | 0.1873 | 400.0000 |
| xgboost__isotonic | 0.7132 | 11.6663 | 1.0900 | 153604.0000 | 26.0097 | 28.7787 | 38.7244 | 1413.9453 | 0.1879 | 400.0000 |
| lightgbm__sigmoid | 0.7149 | 18.9068 | 1.8898 | 153604.0000 | 26.2452 | 30.3448 | 83.5324 | 1405.1367 | 0.4561 | 600.0000 |
| lightgbm__isotonic | 0.7145 | 13.8225 | 2.0267 | 153604.0000 | 25.9610 | 29.4663 | 49.3147 | 1419.8672 | 0.4575 | 600.0000 |
| catboost__sigmoid | 0.7122 | 22.4879 | 0.8296 | 153604.0000 | 25.9898 | 28.2097 | 52.2412 | 1421.8984 | 0.3930 | 600.0000 |
| catboost__isotonic | 0.7118 | 22.2172 | 1.3528 | 153604.0000 | 26.7956 | 28.9294 | 41.4993 | 1418.9414 | 0.3944 | 600.0000 |
| catboost__calibration_reference | 0.7122 | 22.2375 | 0.3884 | 153604.0000 | 25.0243 | 26.9452 | 38.5258 | 1391.8438 | 0.3926 | 600.0000 |
| lightgbm__calibration_reference | 0.7149 | 11.8666 | 0.0714 | 153604.0000 | 28.3992 | 52.5859 | 53.3522 | 1386.4023 | 0.4558 | 600.0000 |
| xgboost__calibration_reference | 0.7137 | 9.2371 | 0.2627 | 153604.0000 | 28.1619 | 51.7473 | 42.3126 | 1389.0430 | 0.1869 | 400.0000 |

# Findings and conclusions — Analysis B

1. Classes overlap substantially: the 10,000-loan stratified embedding has class-label silhouette -0.0099 in PCA2 and -0.0014 in t-SNE2. Grade A/G observed default rates in the sampled resolved loans are 6.0%/49.8%.
2. The strongest full-test rank separation is lightgbm, AUC 0.7264, AP 0.4069. Its paid/default probability medians are 0.179/0.303; their central 80% intervals are [0.048, 0.383] and [0.131, 0.518], showing substantial overlap. The highest first-decile lift is lightgbm: 2.26× prevalence, capturing 22.6% of defaults in 10.0% of loans. All models use the same test rows and frozen development thresholds.
3. Ranking quality and probability calibration differ: the lowest test Brier is lightgbm (0.1494), compared with decision_tree (0.2450) at the other end. Weighted models can achieve high recall at 0.5 while overstating default probabilities. The fixed-bin reliability and grade/year predicted-versus-observed plots locate these discrepancies; frozen-threshold confusion matrices expose false positives and false negatives. Exact rates, counts and deciles are saved beside the figures; small groups should be read with their Wilson intervals.

Data distributions use the original sample. Displayed violin tails are clipped at training-derived 1st/99th percentiles, while the summary CSV retains unclipped quartiles. Each violin uses at most 10,000 observed values per class, sampled at seed 42. PCA uses eigendecomposition of the covariance matrix on 20,000 stratified training rows after frozen training-only scaling. The projections show a separate 10,000-row target-stratified sample from combined train/test. t-SNE can create apparent clusters or distort distances, so a single seed and perplexity provide descriptive evidence. Model and threshold selection were frozen before these visualizations. Feature correlations and the accepted/resolved-loan maturity bias limit causal interpretation.


# Findings and conclusions — Analysis C

1. The fastest measured single-row artifact is **catboost__calibration_reference**, 25.02 ± 1.23 ms, with test AUC 0.7122. This includes input validation, feature engineering, preprocessing and prediction; a warmed model is already in memory.
2. The highest AUC is **lightgbm**, 0.7264; among artifacts within 0.01 AUC of it, the lowest measured single-row mean is **gradient_boosting**, 26.18 ms. This is a post-hoc descriptive latency option, not a change to the frozen deployment selection.
3. Training cost is measured using three fresh full-protocol fits per artifact. The slowest mean is pca_random_forest at 492.04 s. PCA can add preprocessing cost and rotate useful tree split directions, so fewer columns need not mean faster fitting.

Compare the Pareto frontier at the latency or memory budget relevant to the deployment. AUC has a chance baseline, so dividing it by time obscures the trade-off. The experiments use 153,604, 208,070 training rows depending on the artifact. Calibrated bases and their references are fitted through 2015, and full refits are fitted through 2016. Repetitions use seed 42, 2 configured CPU threads and sequential fresh worker processes. SD measures variation across timing repeats. Peak RSS includes the interpreter, model and inputs in the worker. The tree, leaf, node and coefficient counts describe distinct structures. These results were produced after freezing model selection and thresholds.


# Findings and conclusions — Analysis F

1. The consensus top five raw feature groups are **risk_grade, int_rate, term, dti, loan_amnt**. Mean AUC drops across the 11 full-training recipes are risk_grade: 0.0411, int_rate: 0.0104, term: 0.0089, dti: 0.0069, loan_amnt: 0.0063. Every one of the 20 artifacts has the same three-shuffle grouped permutation experiment on 2,048 stratified test loans. Correlated grade/subgrade and FICO endpoints are moved together. Negative drops are retained as sampling/noise evidence, not reset to zero.
2. Joint permutation of lender offer signals produces mean AUC drops ranging from 0.0379 to 0.1450. The independent controlled LightGBM refit without rate, grade/subgrade and verification fields changes development-selection AUC from 0.6998 to 0.6964 (-0.0034), using fixed parameters and the same fit/calibration/selection partitions. This ablation is development-only and does not replace the frozen model. Rate and grade represent LendingClub's own underwriting signal, not purely independent borrower information.
3. Every artifact has five shared-feature PDP/ICE views, one-feature sensitivity curves, and additive waterfalls for a confident actual default, confident actual paid borrower, and a row closest to that model's frozen threshold. Local roles are selected separately per model; they are illustrative extremes, not a random sample or a counterfactual lending recommendation. All 60 local explanations reconstruct the final probability within 1e-6, including sigmoid/isotonic mappings. Waterfalls show feature-group contributions, omit identifying input values, and do not claim causality.

Measured feature-effect directions:

- risk_grade: increasing the displayed ordered grid raises mean predicted risk in 20/20 artifacts; median endpoint change +0.1729 probability units. Endpoints can hide non-monotonic intermediate responses.
- int_rate: increasing the displayed ordered grid raises mean predicted risk in 15/20 artifacts; median endpoint change +0.0619 probability units. Endpoints can hide non-monotonic intermediate responses.
- term: increasing the displayed ordered grid raises mean predicted risk in 20/20 artifacts; median endpoint change +0.1031 probability units. Endpoints can hide non-monotonic intermediate responses.
- dti: increasing the displayed ordered grid raises mean predicted risk in 19/20 artifacts; median endpoint change +0.0581 probability units. Endpoints can hide non-monotonic intermediate responses.
- loan_amnt: increasing the displayed ordered grid raises mean predicted risk in 19/20 artifacts; median endpoint change +0.0804 probability units. Endpoints can hide non-monotonic intermediate responses.

Higher interest rates, worse grades, heavier debt burden and longer terms can sensibly accompany higher risk; stronger credit scores or income can accompany lower risk. The measured directions above and the full curves determine whether each fitted model supports that interpretation. A lender-set rate or grade is already a risk assessment, so its dominance is economically understandable but limits claims of independent risk discovery. Correlated fields and cohort composition can also produce counterintuitive or non-monotonic effects.

TreeExplainer uses 256 shared stratified test rows in encoded base-estimator space. Its output is explicitly checked as probability for DT/RF or log-odds for the supported boosters; calibration maps are outside those base SHAP values. AdaBoost and PCA use model-agnostic raw grouped permutation importance instead of claiming unsupported Tree SHAP or projecting component importance back to inputs. Linear coefficients and native PCA-component importances are separately labelled and are not used for cross-model raw rankings. The top-15 correlation table ranks common raw groups, tying all ranks below 15 at rank 16; a full-rank table is also supplied. Native impurity importances can favor high-cardinality fields, and correlated predictors can share or mask permutation importance.

Local explanations use 8 random feature-order paths over 16 target-stratified training background rows through 2014. These approximate marginal Shapley allocations telescope exactly but can vary by path/background; path SDs are saved privately. PDP uses 256 test rows, shows 20 ICE curves, and varies grids determined by training quantiles. Grade/subgrade and FICO endpoint edits remain internally consistent. Changing one group while holding other correlated fields fixed can create implausible loans, so these plots describe the fitted function rather than causal effects. The common five features were chosen descriptively from full-training recipes only, without changing any fitted model or decision threshold.

Method references: [SHAP TreeExplainer](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html), [permutation importance](https://scikit-learn.org/1.6/modules/permutation_importance.html), [partial dependence limitations](https://scikit-learn.org/1.6/modules/partial_dependence.html).


## Artifact locations

- `results/checkpoint5/analysis_B/`: class/group rates, distribution summaries, calibration bins, deciles, frozen metrics and projection method.
- `results/checkpoint5/analysis_C/`: all 60 fresh-fit records, inference repetitions and the consolidated efficiency/Pareto table.
- `results/checkpoint5/analysis_F/`: permutation repetitions and rankings, native statistics, methods, PDP tables, development ablation and 60 local additivity checks.
- `figures/analysis_B`, `figures/analysis_C`, `figures/analysis_F`: every model's plots; see [complete figure index](CHECKPOINT_5_FIGURES.md).
- `results/checkpoint5/private/` and `.checkpoint5/`: local row identifiers, individual attribution records and caches; ignored by Git.
- `src/explain.py`: reusable final-probability `explain(model, row, background=training_rows)` interface, including calibrated/PCA pipelines.

## Interpretation boundaries

All observed test comparisons are descriptive. The original Checkpoint 4 deployment model, parameters, thresholds and binaries remain unchanged. Offer-stage lender signals, correlated predictors, resolved-loan maturity/selection bias and temporal drift constrain interpretation. PDP/sensitivity edits are not causal or actionable lending recommendations. Local waterfalls are approximate grouped marginal Shapley allocations with explicit probability units and numerical additivity checks. Aggregate research figures and tables are versioned; raw loan rows, model binaries and individual attribution records are not.

## Hardware and measurement limits

{
  "platform": "Linux-7.0.0-44-generic-x86_64-with-glibc2.43",
  "python": "3.12.14",
  "cpu": "13th Gen Intel(R) Core(TM) i3-1315U",
  "logical_cpus": 8,
  "threads_per_fit": 2,
  "ram_bytes": 15855476736,
  "available_ram_bytes_at_start": 5899857920,
  "estimator_device": "CPU"
}

Hardware and system load affect wall times. Read the repeated-fit SD and single-row p95 alongside the means.
