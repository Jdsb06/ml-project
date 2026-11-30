# Grader-style audit · Team Morpheus

**Audit date** 30 November 2026. The baseline is `main` at `4a624c2`. The scorecard estimates readiness from project evidence. Individual viva marks depend on each team member's performance.

The rubric and project scope come from the course's *ML Project Evaluation and Marking Scheme*, the *Topic 5: Predicting Loan Defaults* brief, and the supplied Lecture 15–16 scope.

## Executive summary

1. **Dataset eligibility is unverified at borrower level.** The raw archive contains 1,345,350 distinct resolved loan IDs and zero populated borrower IDs among those loans. It supports an auditable loan-level study. Ask the TA whether the provided LendingClub archive is accepted for the one-row-per-borrower rule. [Source checks](../results/audit/dataset_checks.json)
2. **Origination-time holdout and a historical backtest answer different questions.** Of 899,155 eventually paid loans issued before 2017, 511,724 have a recorded last payment in 2017 or later. The retrospective split measures out-of-cohort discrimination on resolved loans. A point-in-time backtest would require a label-availability timestamp and a fixed observation horizon. [Source checks](../results/audit/dataset_checks.json)
3. **The offer stage defines which inputs are available.** The strongest marginal predictor was the lender-set interest rate. The model also uses lender grades and verification fields. The controlled refit measures their contribution, and the public archive gives no field-level snapshot timestamps for the remaining bureau variables. [Timing audit](../results/audit/feature_availability.csv), [offer ablation](../results/checkpoint5/analysis_F/offer_signal_refit_ablation.csv)
4. **Exact tuning selections can change across environments.** All ten baseline models passed the full Colab AUC comparison. The Linux full research replay selected a different XGBoost configuration and different PCA component counts for two pipelines. The final models use the newly validation-selected recipes, and differences are recorded per model. [Colab baseline](../results/audit/reproduction_baseline_colab.csv), [final comparisons](../results/audit/final_holdout_comparison.csv)
5. **The calibrated demo requires policy and explanation context.** The app and policy notebook now use the benchmark registry. The validation-derived cutoff depends on the assumed cost ratio, and the explanation compares a synthetic offer with a training background. The display bands are independent of the decision cutoff. [Policy results](../results/audit/cost_policies.csv), [app evidence](audit_screenshots/)

## Rubric scorecard

| Rubric | Available | Before | After fixes | Status and evidence |
| --- | ---: | ---: | ---: | --- |
| EDA and preprocessing | 2 | 1.50 | 1.50 | **PARTIAL.** Dataset, representative sampling, temporal partitions and training-only preprocessing have evidence. Borrower uniqueness and an as-of label design remain unresolved. [Source checks](../results/audit/dataset_checks.json), [sample distances](../results/audit/sample_distances.csv) |
| Model benchmarking | 5 | 4.50 | 5.00 | **PASS.** The required three boosters, Decision Tree, Random Forest and PCA pipelines share one holdout. Entropy pruning and the bagging comparison ran on the full sample. The final model recipes use validation-selected settings. [Baseline metrics](../results/metrics.csv), [final metrics](../results/checkpoint4/final_metrics.csv), [pruning](../results/course_alignment/pruning_test.csv), [ensemble comparison](../results/course_alignment/bagging_vs_boosting.csv) |
| B, C, F analyses | 6 | 5.25 | 6.00 | **PASS.** Data and prediction figures, measured efficiency trade-offs, and comparable explanations cover all 20 final artifacts. The audit compared regenerated figures against the saved baseline. [Analysis tables](../results/checkpoint5/), [figure checks](../results/audit/figure_spot_checks.csv) |
| Additional development and UI | 2 | 1.25 | 1.75 | **PARTIAL browser coverage.** All six tabs were exercised, canonical registry integration and explanation checks passed, and the valid batch payload was verified in AppTest. A complete browser upload/download remains unverified. [Checklist](#app-and-policy-checks), [app smoke tests](../tests/test_app_smoke.py) |
| Individual viva | 5 | 3.00 | 4.00 | **UNVERIFIED individual marks.** The readiness estimate reflects the corrected answers, executable theory demonstrations and rehearsals assigned to all four speakers. [Viva guide](VIVA_QA.md), [theory demos](../notebooks/06_theory_demos.ipynb), [rehearsal checklist](LAST_24_HOURS.md) |
| **Total readiness estimate** | **20** | **15.50** | **18.25** | Borrower granularity, historical label timing, live browser transfer and individual viva delivery account for the remaining uncertainty. |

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
| Decision Tree | Gini tree, shared test metrics | PASS. The entropy weakest-link CCP path ran and validation selected alpha 0.0004729621. Test AUC increased from 0.5503 unpruned to 0.6738 after refitting with that alpha. [Comparison](../results/course_alignment/pruning_test.csv), [final metrics](../results/checkpoint4/final_metrics.csv) |
| Random Forest | Bootstrap and feature sampling, shared test metrics | Baseline fit verified locally. New depth and estimator sweep completed. [Bagging versus boosting](../results/course_alignment/bagging_vs_boosting.csv) |
| PCA | Transforms fit inside pipelines and report explained variance with downstream models | PASS. The 27 full-sample validation configurations completed. Logistic selected 99% variance, while Random Forest and CatBoost each selected 50 components. [PCA trials](../results/checkpoint4/pca_experiments.csv), [selected settings](../results/checkpoint4/pca_summary.json) |
| AdaBoost, Gradient Boosting, XGBoost | Required scope, common holdout and `src.evaluate` | PASS. All three passed the full-sample local and Colab baseline comparisons. The audited XGBoost became the top prescribed method at 0.7257 test AUC. [Main benchmark](../results/metrics.csv), [final metrics](../results/checkpoint4/final_metrics.csv), [Colab baseline](../results/audit/reproduction_baseline_colab.csv) |
| Extra boosters | LightGBM and CatBoost extend the comparison | Both remain labelled as extras and participate across B, C and F. [Registry](../models/model_registry.json) |

### B, C and F checks

| Analysis | Methodology | Across models | Metrics and figures | Interpretation |
| --- | --- | --- | --- | --- |
| B | PASS. Descriptive PCA/t-SNE and frozen holdout scores | PASS. All 20 final artifacts | PASS. Seven full-size figures visually checked against `main` | PASS. Class overlap, segment calibration and concentration of defaults are interpreted. [B findings](../results/checkpoint5/analysis_B/findings.md), [figure checks](../results/audit/figure_spot_checks.csv) |
| C | PASS. Sequential fresh fits and warmed single/batch predictions | PASS. Three full-protocol fits for each of 20 artifacts | PASS. Latency, peak RSS, serialized bytes, complexity and Pareto plots | PASS. Findings describe measured variability and environment. [C findings](../results/checkpoint5/analysis_C/findings.md), [training repeats](../results/checkpoint5/analysis_C/training_repeats.csv), [hardware](../results/checkpoint5/hardware.json) |
| F | PASS. Common raw-group permutations, supported native SHAP and final-probability local Shapley | PASS. All 20 final artifacts and 60 local checks | PASS. Ranking agreement, PDP/ICE, local waterfalls and sensitivity | PASS. Offer-signal refit and correlation limits are documented. [F findings](../results/checkpoint5/analysis_F/findings.md), [additivity checks](../results/checkpoint5/analysis_F/local_additivity_checks.csv) |

The visual spot-check covered 12 regenerated figures across B, C and F. Timing plots visibly change with the hardware and refreshed fitted recipes. The updated F effect panel follows the newly measured group rankings. [Figure checks](../results/audit/figure_spot_checks.csv)

### App and policy checks

| Sub-item | Result | Evidence |
| --- | --- | --- |
| Predict, validation and model comparison | PASS | The browser scored DTI 0, rejected DTI 999, negative income and an extreme loan amount, and restored the default for blank income. It displayed a second model's score for the same offer. Automated checks compare three models with direct pipeline scoring. [Predict](audit_screenshots/predict.jpg), [browser checks](../results/audit/browser_input_checks.json), [smoke tests](../tests/test_app_smoke.py) |
| Explain | PASS | The browser displayed the grouped waterfall. AppTest exercises all 20 models, including PCA and calibrated variants, against their final probability functions. [Explain](audit_screenshots/explain.jpg), [smoke tests](../tests/test_app_smoke.py) |
| Cost and threshold | PASS | The browser moved the cutoff from 7.379% at 10:1 to 13.959% at 5:1. Both match the policy notebook. The browser displays validation cost, and the notebook separately reports held-out cost. [10:1 browser check](audit_screenshots/cost.jpg), [5:1 browser check](audit_screenshots/cost-five-to-one.jpg), [ratio comparison](../results/audit/cost_sensitivity.csv) |
| Benchmark and Data Insights | PASS | The browser displayed benchmark curves, metrics and PCA variance from the fitted artifact. [Benchmark](audit_screenshots/benchmark.jpg), [Data Insights](audit_screenshots/insights.jpg) |
| Batch CSV | PARTIAL browser coverage | The live browser uploaded and rejected a malformed CSV with an actionable message. AppTest passed two valid synthetic offers through scoring and checked the exact CSV bytes supplied to Download predictions. The browser file transfer timed out before a valid upload and resulting download were verified. [Batch validation](audit_screenshots/batch-invalid.jpg), [smoke tests](../tests/test_app_smoke.py) |
| Model and report integration | PASS | Registry paths and hashes match the final models. App probabilities and policy calculations use the aligned benchmark predictions. [Registry](../models/model_registry.json), [inference verification](../results/checkpoint4/inference_verification.json), [app metrics](../results/app_metrics.csv) |

The app now compares two fitted models for the same offer and displays their calibration methods. The score panel explains how risk bands and the chosen policy cutoff are applied. Training-cohort bounds catch invalid values in both the form and the batch scorer. [Compare view](audit_screenshots/predict.jpg), [app usage](../app/README.md)

### Viva coverage

| Rubric sub-item | Material evidence |
| --- | --- |
| Problem and dataset | PASS. Define the offer-stage prediction point, explain the target and discuss eligibility, sampling and outcome maturity. [Viva guide](VIVA_QA.md), [source checks](../results/audit/dataset_checks.json) |
| Algorithms | PASS. Derive entropy pruning, AdaBoost weights, Gradient Boosting pseudo-residuals and PCA from executable examples. Rehearse XGBoost curvature and Random Forest variance reduction. [Theory notebook](../notebooks/06_theory_demos.ipynb), [ensemble sweep](../results/course_alignment/bagging_vs_boosting.csv) |
| Implementation, training and metrics | PASS. Trace one raw row through training-only transforms, a fitted artifact and its calibrated or uncalibrated probability. Explain ROC-AUC, average precision, Brier and threshold selection. [Viva guide](VIVA_QA.md), [validation protocol](VALIDATION_PROTOCOL.md) |
| Interpretation and design limits | PASS. Discuss model complexity, probability explanations, validation cost, drift and limits of the public source. [Analysis report](CHECKPOINT_5_REPORT.md), [policy memo](../report/memo_head_of_risk.md) |
| Individual delivery | UNVERIFIED. Each speaker should answer cross-member questions aloud without notes. [15-step rehearsal checklist](LAST_24_HOURS.md) |

## Reproduction results

The gzip archive SHA-256 agrees with the baseline. The sample, train and test files regenerated locally with exactly the prior row values, dtypes and row order. Colab reproduced the full data preparation from the mounted Drive archive and reused the persistent Parquet on a second pass. EDA and preprocessing executed from top to bottom in fresh local and Colab kernels. [Dataset manifest](../data/processed/dataset_manifest.json), [Colab verification record](../results/audit/colab_data_verification.json)

Colab ran the full EDA, preprocessing and baseline benchmark, and executed `04_analyses.ipynb` on the committed full-sample tables and figures. For fresh research training, Colab used 50,000 real loans, with 41,614 train and 8,386 test rows. The reduced run completed 100 tuning trials and 27 PCA configurations, loaded all 20 final artifacts in fresh processes, and passed all seven Streamlit AppTests. It executed the tuning, analysis, policy and theory notebooks in fresh kernels. Its B, C and F analyses covered all 20 artifacts with 60 fresh timing fits and 60 local explanation checks. The final reduced-run suite recorded 98 passes, one skip and zero failures. The reduced development split chose full-training LightGBM. The submission uses the independent full-sample research results and its selected calibrated model. [Colab notebook](https://colab.research.google.com/drive/12BNhMZz9JRQjQQgdKnnZQypBT1uPJa7M), [per-stage evidence](../results/audit/colab_quick_verification.json)

All ten original Checkpoint 3 recipes reproduced locally and in Colab using 208,070 training loans and 41,930 test loans per model, without fallback sampling. The largest absolute AUC delta was about 6.8 × 10⁻⁹ locally and 0.000787 in Colab. All comparisons pass a 0.005 tolerance. [Local deltas](../results/audit/reproduction_baseline_local.csv), [Colab deltas](../results/audit/reproduction_baseline_colab.csv)

Each of those ten fitted files loaded in a separate process and reproduced its saved probabilities across all 41,930 test rows using the original thread limit. All 90 numerical cells in the report's baseline table agreed with the published source at their display precision. [Artifact checks](../results/audit/baseline_artifacts.csv), [report cell checks](../results/audit/report_benchmark_checks.csv)

| Checkpoint 3 model | Published AUC | Local full-run AUC | Colab full-run AUC | Colab delta | Both |
| --- | ---: | ---: | ---: | ---: | --- |
| Decision Tree | 0.682546 | 0.682546 | 0.682546 | 0 | PASS |
| Random Forest | 0.710623 | 0.710623 | 0.710623 | 0 | PASS |
| AdaBoost | 0.702290 | 0.702290 | 0.702290 | 0 | PASS |
| Gradient Boosting | 0.715828 | 0.715828 | 0.715828 | 0 | PASS |
| XGBoost | 0.724511 | 0.724511 | 0.724511 | 0 | PASS |
| LightGBM (extra) | 0.723056 | 0.723056 | 0.723056 | 0 | PASS |
| CatBoost (extra) | 0.724733 | 0.724733 | 0.723947 | −0.000787 | PASS |
| PCA + Logistic | 0.702614 | 0.702614 | 0.702614 | −4.07 × 10⁻⁸ | PASS |
| PCA + Random Forest | 0.696009 | 0.696009 | 0.695383 | −0.000626 | PASS |
| Logistic reference | 0.712151 | 0.712151 | 0.712151 | +2.72 × 10⁻⁸ | PASS |

The audit reports the intentionally changed entropy recipe separately from the historical Gini baseline. Its own exact train, validation and test records are in the [course results](../results/course_alignment/).

The independent XGBoost tuning rerun used the same ten configurations and changed the winning 2015 validation trial from index 2 to index 3. Linux runs with two and four threads agreed exactly. The maximum observed trial AUC difference from the published Windows run was 0.00124326. This isolates the difference from the tested thread counts. The exact cross-platform cause remains unverified. [Runtime comparison](../results/audit/xgboost_tuning_runtime_comparison.csv)

The full PCA replay completed all 27 validation fits. The maximum AUC delta was below 0.001. Random Forest and the CatBoost PCA comparator both selected 50 components and were refitted. Thirteen unchanged final recipes passed their AUC tolerance, with a maximum difference of 0.000353. The seven revised recipes are marked separately. Every final artifact was checked for loading and aligned probability reproduction in a fresh process. [PCA validation replay](../results/audit/pca_validation_reproduction.csv), [holdout comparison](../results/audit/final_holdout_comparison.csv), [final inference checks](../results/checkpoint4/inference_verification.json)

### Repository and environment

The clean baseline suite passed 69 tests and skipped 26 artifact-dependent cases. The final full-sample local suite passed all 99 tests, including the exact comparison between the replay summary and its saved probabilities. Local and Colab Python 3.12 environments passed `pip check`. Source and history checks covered raw-data files, model binaries, bytecode, notebook errors, credential patterns, debug markers and large tracked files. Ruff and Flake8 were unavailable in the audit environment. [Final tests](../results/checkpoint5/testing_evidence.json), [audit log](AUDIT_LOG.md), [dependency pins](../requirements.txt)

## Issue register

| ID | Severity | Location | Result or action | Fix commit |
| --- | --- | --- | --- | --- |
| DATA-01 | Major | Source archive | One row per distinct resolved loan verified. Borrower uniqueness requires a populated identifier or TA acceptance of the loan-level interpretation. | Needs team or TA decision |
| DATA-02 | Major | Validation protocol and report | Measured how eventual outcomes extend beyond the calendar boundaries and documented the retrospective estimand. A fixed-horizon historical backtest needs source timestamps. | `8dab7f0`, needs team decision for a new design |
| DATA-03 | Major | Raw input and EDA | Original EDA required a hard-coded local plain CSV. Implemented `.csv` and `.gz` path configuration and a chunked cache, preserving the sample exactly. | `9d4b877` |
| MODEL-01 | Major | Decision Tree | Added entropy with a fit-only alpha path and 2015 selection, including Gini comparison. | `15f88d9` |
| MODEL-02 | Minor | Benchmark scope | Label LightGBM and CatBoost as extras. Provide runnable theory demonstrations and depth/estimator comparison. | `15f88d9`, `5b99aef` |
| MODEL-03 | Minor | XGBoost tuning | Linux reproduced the same ten configurations at two thread limits. A small Windows–Linux score difference changed the development winner. Refitted the final XGBoost artifacts and updated every downstream evaluation. | `36a4076`, `597192c` |
| MODEL-04 | Minor | PCA comparison | Replayed all 27 validation settings and refitted the two pipelines whose selected component count changed. | `597192c` |
| ANALYSIS-01 | Major | Native numeric code | The Linux environment crashed in the full SVD for Analysis B and the four-thread sigmoid ablation for Analysis F. Covariance PCA and an isolated two-thread ablation completed the full reruns. | `48bb8b1`, `7d14138` |
| APP-01 | Major | Registry and policy notebook | Canonical publication, registry-linked validation scores and calibrated/PCA explanations replace the separately fitted app artifacts. Verified numerical probability and threshold parity. | `34073a7`, `77af7ae`, `90634b6`, `597192c` |
| APP-02 | Minor | Browser batch transfer | Malformed upload and validation are visible in the browser. Valid scoring and download bytes passed AppTest. The browser transfer timed out. | Needs native browser replay |
| DOC-01 | Major | Report and rendered PDF | Corrected borrower, missingness and performance claims. Replaced screenshot and contribution placeholders and checked the refreshed tables and figures against study outputs. | `5dbeed2`, `b6f10d1` |
| COLAB-01 | Major | Colab mount and kernels | Verified the mounted archive and warm Drive cache. Isolated the project kernels from the host's startup extensions. | `e8bfe15`, Colab run record |
| COLAB-02 | Major | Clean-checkout pytest | Created the test temp parent before the audit suite starts. The Colab research run resumed using its verified fitted models. | `144e235` |
| COLAB-03 | Major | Matched offer-signal ablation | The smaller cohort selected a different calibration shortlist. The ablation now fits a matched LightGBM reference if the registry lacks one, and figure verification uses the actual roster. | `8dfdfe4` |
| REPRO-01 | Major | Benchmark notebook | Write replay metrics to a local run directory so the original baseline CSV can be used for comparisons after a notebook run. | `e5c55c5` |
| REPRO-02 | Minor | Exact replay regression test | Pair the replay summary with probabilities and model sizes from that same local run. Use AUC tolerances for cross-environment reproduction. | `171cef9` |

## What the team must verify

- Ask the TA whether a distinct loan ID satisfies Topic 5's borrower-granularity rule for this specific source. Obtain a dataset with a reliable borrower ID if the answer is no.
- For a historical point-in-time backtest, obtain feature snapshot and label-availability dates, define an outcome horizon, and rebuild every development/test cohort from information available as of its cutoff.
- To isolate the XGBoost tuning drift, repeat the recorded ten trials on the original Windows environment with the recorded dependency versions and candidate seeds, then compare per-trial validation probabilities with the Linux replay.
- Verify the native-browser batch transfer by downloading the app's example CSV, uploading it under **Batch**, selecting **Score CSV**, and opening **Download predictions**. Check the output row count and appended probability, decision and risk-band columns.
- Rehearse the viva individually and use the shared checklist to cross-train.

## Questions for the professor or TA

1. Does the course-recommended LendingClub archive satisfy the granularity rule when loan IDs are unique and member IDs are blank?
2. Can we confirm that AdaBoost, Gradient Boosting and XGBoost are the prescribed boosting set, with LightGBM and CatBoost eligible as extensions?
3. Are there fixed PDF sections, a page limit, or a separate template for the report and one-page memo?
4. Should the team submit a UI demo video, the local app instructions, or both?
