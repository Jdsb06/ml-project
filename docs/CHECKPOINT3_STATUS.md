# Checkpoint 3 complete — 24 November 2026

All ten model pipelines were trained and benchmarked on the supplied real LendingClub data. The notebook executed end to end with no error outputs. No model used the sampling fallback, and no test ROC-AUC exceeded 0.85.

## Data and protocol

The source GZIP contains 1,345,350 resolved loans. The seed-42 sample contains 250,000 loans, with 208,070 training loans through 2016 and 41,930 test loans after 2016. There are 105 source predictors and 155 encoded features. The raw checksum and preparation settings are in [dataset_manifest.json](../data/processed/dataset_manifest.json).

Threshold-model fitting used 83,818 loans through 2014; threshold selection used 124,252 loans from 2015–2016. Each final pipeline was freshly fitted on all 208,070 training loans. Thresholds were frozen before test reporting. All predictive metrics use src/evaluate.py.

## Measured comparison

F1, precision and recall use threshold 0.5; F1-val uses the threshold selected on validation. Class 1 means default. PR-AUC is average precision. Fit time includes preprocessing and the final estimator; validation fitting is recorded separately in the full CSV.

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | KS | Brier | F1-val | Final fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0.6825 | 0.3435 | 0.4247 | 0.2990 | 0.7328 | 0.2732 | 0.2439 | 0.4267 | 25.55 |
| Random Forest | 0.7106 | 0.3819 | 0.4438 | 0.3385 | 0.6442 | 0.3067 | 0.2079 | 0.4356 | 67.41 |
| AdaBoost | 0.7023 | 0.3701 | 0.4354 | 0.3091 | 0.7362 | 0.2972 | 0.2345 | 0.4378 | 118.70 |
| Gradient Boosting | 0.7158 | 0.3909 | 0.4443 | 0.3127 | 0.7670 | 0.3184 | 0.2334 | 0.4459 | 224.66 |
| XGBoost | 0.7245 | 0.4037 | 0.4518 | 0.3231 | 0.7512 | 0.3301 | 0.2277 | 0.4538 | 7.11 |
| LightGBM | 0.7231 | 0.3979 | 0.4537 | 0.3272 | 0.7397 | 0.3320 | 0.2244 | 0.4515 | 6.45 |
| CatBoost | 0.7247 | 0.4036 | 0.4538 | 0.3266 | 0.7433 | 0.3314 | 0.2260 | 0.4537 | 12.43 |
| PCA + Logistic Regression | 0.7026 | 0.3652 | 0.2158 | 0.4583 | 0.1411 | 0.3007 | 0.1557 | 0.4355 | 5.87 |
| PCA + Random Forest | 0.6960 | 0.3635 | 0.4268 | 0.3569 | 0.5309 | 0.2874 | 0.2051 | 0.4252 | 94.67 |
| Logistic Regression (reference) | 0.7122 | 0.3788 | 0.1925 | 0.4866 | 0.1200 | 0.3146 | 0.1531 | 0.4384 | 6.56 |

## Findings and unusual behavior

- CatBoost has the highest measured test ROC-AUC (0.7247), very close to XGBoost (0.7245). XGBoost has the highest average precision (0.4037). These small differences do not establish a decisive winner.
- LightGBM reached AUC 0.7231 with a 6.45-second final fit. Classic sklearn Gradient Boosting was retained and took 224.66 seconds for its final fit; no HistGradientBoosting substitution was needed.
- Both PCA variants retain 57 of 155 dimensions (95.25% variance). PCA changes Logistic Regression AUC by -0.0095 and Random Forest AUC by -0.0146. PCA forest fitting is slower (94.67s versus 67.41s); the PCA logistic fit is slightly faster (5.87s versus 6.56s).
- PCA Random Forest has in-sample AUC 0.9043 versus test AUC 0.6960, the largest gap (0.2083). Plain Random Forest also has a substantial gap (0.1409). The single tree gap is 0.0406. These are overfitting/cohort-shift diagnostics; the high PCA forest number is training AUC, not a test leakage-guard violation.
- Validation-optimal thresholds do not guarantee higher test F1 after a fresh refit and cohort shift. Random Forest F1 changes from 0.4438 to 0.4356; this measured result is retained rather than selecting a new threshold on test.
- The unweighted Logistic Regression reference has the lowest Brier score (0.1531); weighted boosting models have better ranking but less favorable Brier scores in this run. Probability calibration is a later analysis, not a result assumed here.
- LightGBM emitted an array/feature-name wrapper warning. Its probabilities were finite and its recorded metrics passed the saved-prediction consistency check. No estimator emitted a convergence warning.

## Validation and outputs

- Final test suite: **32 passed, no skips**. The environment dependency check passed.
- The eight code cells in the real notebook have execution counts 1–8 and zero error outputs.
- Saved-probability checks reproduce all scalar test metrics and both confusion matrices for every model, with labels aligned to the real test Parquet.
- Source and processed-data SHA-256 hashes match the run manifest.
- End-to-end benchmark time was 818.32 seconds on the recorded machine; each model used the four-thread limit.
- Full results: [metrics.csv](../results/metrics.csv), [family interpretation](BENCHMARK.md), [run manifest](../results/benchmark_run.json), [environment freeze](../results/benchmark_environment.txt), and [executed notebook](../notebooks/03_benchmarking.ipynb).
- Five PNGs plus comparison CSV/Markdown are saved in figures/benchmark/. Compressed fitted pipelines and exact probabilities remain local in models/benchmark/ and results/predictions/.
- Results are committed locally. Nothing was pushed.

## Manual steps

Review the executed notebook and generated interpretation with the team. No data transfer or rerun is required on this machine. To reproduce, use the two Checkpoint 3 commands in the README: prepare directly from the supplied GZIP with --skip-baseline, then execute scripts/run_benchmark_notebook.py. For later tuning/analyses, keep the chronological validation protocol and the same test holdout.

## Team message

> Checkpoint 3 is complete on the real data: all ten models, validation-selected thresholds, metrics, plots and runtime/model-size records. CatBoost AUC 0.7247, XGBoost 0.7245, LightGBM 0.7231. All models used full training data; 32 tests pass. PCA hurt AUC for both variants. Changes are committed locally, not pushed.
