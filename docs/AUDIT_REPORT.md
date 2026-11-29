# Grader-style audit · Team Morpheus

**Status on 29 November 2026** · In progress on `audit/final-review`. Baseline `main` is `4a624c2`. This scorecard estimates readiness from evidence available so far. Individual viva marks require the examiners to hear each team member.

The rubric and project scope come from the course's *ML Project Evaluation and Marking Scheme*, the *Topic 5: Predicting Loan Defaults* brief, and the supplied Lecture 15–16 scope.

## Executive summary

1. **Dataset eligibility is unverified at borrower level.** The raw archive contains 1,345,350 distinct resolved loan IDs and zero populated borrower IDs among those loans. It supports an auditable loan-level study. Ask the TA whether the provided LendingClub archive is accepted for the one-row-per-borrower rule. [Source checks](../results/audit/dataset_checks.json)
2. **Origination-time holdout and a historical backtest answer different questions.** Of 899,155 eventually paid loans issued before 2017, 511,724 have a recorded last payment in 2017 or later. The retrospective split measures out-of-cohort discrimination on resolved loans. A point-in-time backtest would require a label-availability timestamp and a fixed observation horizon. [Source checks](../results/audit/dataset_checks.json)
3. **The original project trained two different deployment pipelines.** Checkpoint 4 froze a calibrated model after development selection. The original Streamlit and policy notebook trained other fixed, uncalibrated artifacts. The audit is switching the app and policy notebook to the final benchmark registry and its held-out scores.
4. **Fresh-runtime model reproduction is in progress.** Colab verified the pinned Python 3.12 environment, Drive archive, persistent cache, and fresh EDA/preprocessing kernels. A verified Git bundle provided the private source for the run. [Colab notebook](https://colab.research.google.com/drive/12BNhMZz9JRQjQQgdKnnZQypBT1uPJa7M)
5. **Report proof needs to be tightened.** The Checkpoint 7 report contains screenshot and contribution placeholders. Some claims also extend beyond the evidence, including the borrower-level sample claim and assigning a causal meaning to missing values. The revised report and PDF remain publication gates.

## Rubric scorecard

| Rubric | Available | Before | Verified progress | Status and evidence |
| --- | ---: | ---: | ---: | --- |
| EDA and preprocessing | 2 | 1.50 | 1.50 | **PARTIAL.** Dataset, representative sampling, temporal partitions and training-only preprocessing have evidence. Borrower uniqueness and an as-of label design remain unresolved. [Source checks](../results/audit/dataset_checks.json), [sample distances](../results/audit/sample_distances.csv) |
| Model benchmarking | 5 | 4.50 | 4.75 | **PARTIAL.** Baseline includes the required three boosters, Decision Tree, Random Forest, and actual PCA pipelines. Entropy pruning and the bagging comparison ran on the complete sample. The aligned final model results and Colab comparisons are pending. [Baseline metrics](../results/metrics.csv), [pruning](../results/course_alignment/pruning_test.csv), [ensemble comparison](../results/course_alignment/bagging_vs_boosting.csv) |
| B, C, F analyses | 6 | 5.25 | 5.25 | **PARTIAL.** Saved tables cover all 20 original artifacts. Aligned figures, clean-runtime evidence, measured repeat timing and the figure spot-check remain open. [Analysis tables](../results/checkpoint5/) |
| Additional development and UI | 2 | 1.25 | 1.25 | **PARTIAL.** The original six-tab app ran locally. The canonical registry integration, calibrated explanations, thresholds, and screenshots still require final verification. [App smoke tests](../tests/test_app_smoke.py) |
| Individual viva | 5 | 3.00 | 3.25 | **UNVERIFIED individual marks.** The scores shown estimate material readiness. The theory notebook finished in a fresh local kernel. [Viva guide](VIVA_QA.md), [theory demos](../notebooks/06_theory_demos.ipynb) |
| **Total readiness estimate** | **20** | **15.50** | **16.00** | Reassess once the aligned final artifacts and remaining runtime checks are verified. |

### EDA and preprocessing checks

| Sub-item | Result | Evidence |
| --- | --- | --- |
| Source, dimensions and target | PASS | 2,260,701 rows and 151 source fields. Resolved outcomes are Fully Paid (0), Charged Off or Default (1). The sample contains 105 raw candidate predictors. [Source checks](../results/audit/dataset_checks.json) |
| Required borrower granularity | UNVERIFIED | Every resolved loan ID is distinct. No resolved loan row exposes a member ID. [Source checks](../results/audit/dataset_checks.json) |
| Resolved pool and sample distributions | PASS | Grade, term, purpose, target and year total variation distances are all below 0.0015. KS distances for amount, rate, income and DTI are below 0.0018. [Sample distances](../results/audit/sample_distances.csv) |
| Known servicing exclusions and single-feature screen | PASS | No listed leakage exclusions appear in the modeling inputs. On 2016 loans, the strongest single candidate was `int_rate` at 0.690342 ROC-AUC. None of the raw input scores exceeded the 0.75 review trigger. The production scoring point is the lender's offer stage. [Screen](../results/audit/univariate_auc_2016.csv), [preprocessor](../src/features.py) |
| Timing of remaining credit fields | PARTIAL | Funding amounts, disbursement and listing status are dropped. Rate, grade and verification reflect the offer stage. Reviewed every raw predictor's treatment in the through-2015 fit and through-2016 refit. Remaining credit-account fields follow the underwriting snapshot assumption because the public file lacks field-level timestamps. [Feature timing audit](../results/audit/feature_availability.csv), [feature dictionary](DATA_DICTIONARY.md) |
| Missingness and train-only transformations | PASS | Numeric flags follow training missingness, medians and category mappings are fitted on training only, and EDA compares missing versus observed outcomes. [EDA](../notebooks/01_eda.ipynb), [preprocessing](../notebooks/02_preprocessing.ipynb) |
| Chronological cohorts | PARTIAL | The last train issue year is 2016 and the first test issue year is 2017. Label maturity precludes a claim of point-in-time reproduction. [Manifest](../data/processed/dataset_manifest.json), [source checks](../results/audit/dataset_checks.json) |

### Model benchmarking checks

| Required family | Baseline evidence | Audit status |
| --- | --- | --- |
| Decision Tree | Gini tree, shared test metrics | Entropy with weakest-link CCP ran. Validation picked alpha 0.0004729621. Test AUC increased from 0.5503 unpruned to 0.6738 after refitting with that alpha. Final registry and analyses regeneration are pending. [Comparison](../results/course_alignment/pruning_test.csv) |
| Random Forest | Bootstrap and feature sampling, shared test metrics | Baseline fit verified locally. New depth and estimator sweep completed. [Bagging versus boosting](../results/course_alignment/bagging_vs_boosting.csv) |
| PCA | Transforms fit inside pipelines and report explained variance with downstream models | Saved evidence available. Fresh full PCA ablation rerun pending. [PCA results](../results/checkpoint4/pca_experiments.csv) |
| AdaBoost, Gradient Boosting, XGBoost | Required scope, common holdout and `src.evaluate` | Full local and Colab reproduction in progress. [Main benchmark](../results/metrics.csv) |
| Extra boosters | LightGBM and CatBoost extend the comparison | Both remain labelled as extras and participate across B, C and F. [Registry](../models/model_registry.json) |

### B, C and F checks

| Analysis | Methodology | Across models | Metrics and figures | Interpretation |
| --- | --- | --- | --- | --- |
| B | PASS for saved evidence | PASS for saved evidence | PASS for saved evidence | PARTIAL. Refresh the aligned decision tree and verify five regenerated figures overall. [B findings](../results/checkpoint5/analysis_B/findings.md) |
| C | PASS for saved protocol | PASS for 20 main artifacts | PARTIAL pending aligned tree and environment-qualified reruns | PASS for saved results. Saved timing reflects the original hardware. [C findings](../results/checkpoint5/analysis_C/findings.md) |
| F | PASS for saved methodology | PASS for 20 main artifacts | PASS for saved evidence | PARTIAL pending regenerated importance, raw group checks, and UI explanation parity. [F findings](../results/checkpoint5/analysis_F/findings.md) |

## Reproduction results

The gzip archive SHA-256 agrees with the baseline. The sample, train and test files regenerated locally with exactly the prior row values, dtypes and row order. Colab reproduced the full data preparation from the mounted Drive archive and reused the persistent Parquet on a second pass. EDA and preprocessing executed from top to bottom in fresh local and Colab kernels. [Dataset manifest](../data/processed/dataset_manifest.json), [Colab record](https://colab.research.google.com/drive/12BNhMZz9JRQjQQgdKnnZQypBT1uPJa7M)

All ten original Checkpoint 3 recipes reproduced locally using 208,070 training loans and 41,930 test loans per model. None used the fallback sample. The largest observed absolute AUC delta was approximately 6.8 × 10⁻⁹. [Exact local deltas and tolerances](../results/audit/reproduction_baseline_local.csv)

Each of those ten fitted files loaded in a separate process and reproduced its saved probabilities across all 41,930 test rows using the original thread limit. All 90 numerical cells in the report's baseline table agreed with the published source at their display precision. [Artifact checks](../results/audit/baseline_artifacts.csv), [report cell checks](../results/audit/report_benchmark_checks.csv)

| Checkpoint 3 model | Published ROC-AUC | Local full-run ROC-AUC | Local delta | Local result | Colab result |
| --- | ---: | ---: | ---: | --- | --- |
| Decision Tree | 0.682546 | 0.682546 | 0 | PASS | In progress |
| Random Forest | 0.710623 | 0.710623 | 0 | PASS | In progress |
| AdaBoost | 0.702290 | 0.702290 | 0 | PASS | In progress |
| Gradient Boosting | 0.715828 | 0.715828 | 0 | PASS | In progress |
| XGBoost | 0.724511 | 0.724511 | 0 | PASS | In progress |
| LightGBM (extra) | 0.723056 | 0.723056 | 0 | PASS | In progress |
| CatBoost (extra) | 0.724733 | 0.724733 | 0 | PASS | In progress |
| PCA + Logistic | 0.702614 | 0.702614 | 0 | PASS | In progress |
| PCA + Random Forest | 0.696009 | 0.696009 | 0 | PASS | In progress |
| Logistic reference | 0.712151 | 0.712151 | +6.8 × 10⁻⁹ | PASS | In progress |

The audit reports the intentionally changed entropy recipe separately from the historical Gini baseline. Its own exact train, validation and test records are in the [course results](../results/course_alignment/).

## Issue register

| ID | Severity | Location | Result or action | Fix commit |
| --- | --- | --- | --- | --- |
| DATA-01 | Major | Source archive | One row per distinct resolved loan verified. Borrower uniqueness requires a populated identifier or TA acceptance of the loan-level interpretation. | Needs team or TA decision |
| DATA-02 | Major | Validation protocol and report | Measured the extent to which eventual outcomes extend beyond the calendar boundaries. Describe evaluation as retrospective and distinguish outcome maturity from predictor leakage. | Evidence recorded, report review pending |
| DATA-03 | Major | Raw input and EDA | Original EDA required a hard-coded local plain CSV. Implemented `.csv` and `.gz` path configuration and a chunked cache, preserving the sample exactly. | `9d4b877` |
| MODEL-01 | Major | Decision Tree | Added entropy with a fit-only alpha path and 2015 selection, including Gini comparison. | `15f88d9` |
| MODEL-02 | Minor | Benchmark scope | Label LightGBM and CatBoost as extras. Provide runnable theory demonstrations and depth/estimator comparison. | `15f88d9`, `5b99aef` |
| APP-01 | Major | Registry and policy notebook | The old app loaded a separately fitted fixed-model registry. Canonical publication and app changes require end-to-end verification. | In progress |
| DOC-01 | Major | Report and rendered PDF | Remove submission placeholders, correct unverified claims and verify that figures and numbers agree with the audited results. | In progress |
| COLAB-01 | Major | Colab mount and kernels | Verified the mounted archive and warm Drive cache. Isolated the project kernels from the host's startup extensions. | `e8bfe15`, Colab run record |

## What the team must verify

- Ask the TA whether a distinct loan ID satisfies Topic 5's borrower-granularity rule for this specific source. Obtain a dataset with a reliable borrower ID if the answer is no.
- Ask the TA to confirm the prescribed set from Lectures 15–16, the submission PDF format and limits, and whether the UI needs a demo recording.
