# Loan Default Prediction on Historical LendingClub Loans

**Team Morpheus** · Course Project Report (Topic 5: Predicting Loan Defaults)  
**Date:** 30 November 2026

**Repository** [github.com/Jdsb06/ml-project](https://github.com/Jdsb06/ml-project)

---

## 1. Introduction & Problem Statement

Consumer lending institutions face an asymmetric risk problem: approving a borrower who defaults incurs substantial principal and recovery losses, whereas declining a creditworthy applicant forfeits net interest margin. Using historical accepted-loan records from LendingClub (2007–2018 Q4), this project builds an end-to-end machine learning pipeline that excludes known post-origination predictors to estimate the probability of loan default at the **offer stage**, compare prescribed model families systematically, evaluate model efficiency and explainability, translate probabilities into cost-sensitive lending policies, and expose the pipeline through an interactive Streamlit web application.

### Team and Contribution Table

| Name | Roll Number | Primary Ownership |
| --- | --- | --- |
| **Jashandeep Singh** | IMT2024022 | Streamlit UI, visualization, cost-sensitive analysis, and Head of Risk memo |
| **Naman Jindal** | BT2024203 | Data ingestion, leakage audit, EDA, preprocessing, and feature engineering |
| **Ayush Patel** | BT2024171 | Decision Tree, Random Forest, PCA, AdaBoost, Gradient Boosting, benchmarking, and tuning |
| **Harshil Srivastav** | BT2024187 | XGBoost, LightGBM, CatBoost, efficiency measurement, SHAP, and interpretability |

---

## 2. Dataset, Target Definition, Sampling Strategy & Justification

### 2.1 Source Dataset
The Kaggle LendingClub archive contains 2,260,701 rows and 151 fields. Each resolved record is one distinct accepted loan. The sample contains 250,000 loans and 105 candidate predictors. Borrower uniqueness is unverified because the archive leaves `member_id` blank on every resolved loan. [LendingClub archive](https://www.kaggle.com/datasets/wordsforthewise/lending-club), [source and identifier audit](../results/audit/dataset_checks.json)

### 2.2 Target Definition
We restrict the dataset to resolved loans so open loans are excluded from the paid class. This restriction selects on resolution timing.

- `Fully Paid` $\rightarrow$ `target = 0` (negative / repaid class)
- `Charged Off` or `Default` $\rightarrow$ `target = 1` (positive / default class)
- All unresolved or ambiguous statuses (`Current`, `Late (16-30 days)`, `Late (31-120 days)`, `In Grace Period`, `Issued`, and policy-exception statuses) are dropped before sampling.

Across the raw file, **1,345,350** loans have resolved outcomes with a baseline default rate of **19.96%** (`0.1996499`).

### 2.3 Sampling Strategy and Justification
We sampled 250,000 resolved loans without replacement to make tuning, PCA, repeated efficiency measurements and SHAP feasible on a laptop. Sampling used seed 42 and proportional strata defined by outcome and issue year. Topic 5 specifies a minimum of 100,000 borrowers. The source provides distinct loan IDs and leaves borrower uniqueness unverified. [Sample checks](../results/audit/sample_distances.csv)
- **Sampled default rate**: **19.97%** (`0.199652`), preserving the full resolved-loan prevalence.
- **Temporal coverage**: 2007–2018, preserving the year-by-year origination mix to sampling-rounding precision.
- **Predictor count**: **105** raw predictors after leakage and identifier removal (expanding to **155** encoded features in the Checkpoint 2/3 pipeline and **120** in the 2007–2014 development fit).

![Cohort Outcomes by Issue Year](../figures/eda/01_cohort_outcomes.png)

---

## 3. Exploratory Data Analysis & Preprocessing

### 3.1 Leakage Handling (Dropped Columns & Reasons)
Real-world LendingClub records contain post-origination servicing and outcome fields. Keeping them would inflate offline AUC artificially while failing completely at application/offer time. All exclusions are enforced in `src/data.py` and `src/features.py`:

1. **Target & Split Source Columns** (used to construct `target` and `issue_year`, then dropped from `X`):
   - `loan_status`, `issue_d`. (`issue_year` is passed only to compute `credit_history_years` and excluded from the final encoded matrix.)
2. **Post-Approval Payment, Servicing & Recovery Fields**:
   - `total_pymnt`, `total_pymnt_inv`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `recoveries`, `collection_recovery_fee`, `last_pymnt_d`, `last_pymnt_amnt`, `next_pymnt_d`, `out_prncp`, `out_prncp_inv`, `last_credit_pull_d`, `last_fico_range_high`, `last_fico_range_low`.
   - *Reason*: Directly record repayment progress, post-default recoveries, or credit pulls after origination.
3. **Hardship, Repayment Plan & Settlement Fields**:
   - `hardship_*` (all prefix columns), `settlement_*` (all prefix columns), `debt_settlement_flag`, `debt_settlement_flag_date`, `deferral_term`, `payment_plan_start_date`, `orig_projected_additional_accrued_interest`, `pymnt_plan`.
   - *Reason*: Triggered only after borrower distress or delinquency post-issuance.
4. **Identifiers & Free Text**:
   - `id`, `member_id`, `url`, `desc`, `title`, `emp_title`.
   - *Reason*: High-cardinality identifiers/URLs risk memorization; free text is out of scope and inconsistent across years. (All 1,345,350 resolved rows had distinct `id`s; `member_id` was blank.)
5. **Redundant, Near-Constant, Post-Intake, or Unobserved-in-Training Predictors** (removed in Checkpoint 2 preprocessing):
   - `funded_amnt`, `funded_amnt_inv` (near-duplicates of `loan_amnt` reflecting funding decisions)
   - `installment` (deterministic function of principal, `term`, and `int_rate`)
   - `num_sats` (near-duplicate of `open_acc` with narrower coverage)
   - `initial_list_status`, `disbursement_method` (post-intake listing/disbursement attributes; low variance)
   - `policy_code`, `delinq_amnt` ($\ge 99.5\%$ single-value dominance in training)
   - Secondary-applicant fields (`sec_app_*` and `revol_bal_joint`) have zero observed values in the through-2015 fit. The through-2016 refit has some observations and learns its own preprocessing rules. [Field-by-field audit](../results/audit/feature_availability.csv)

A leakage guardrail aborts any run whose test ROC-AUC exceeds **0.85** and audits marginal feature AUCs above **0.75**.

### 3.2 Missingness Findings
Missingness can carry predictive information. The EDA compares default rates by missingness status and applies Holm adjustment to its Fisher tests. [EDA notebook](../notebooks/01_eda.ipynb)

- Joint and secondary-applicant fields have sparse coverage and are concentrated in later cohorts. The offer reference fit through 2015 has no observed values for its secondary-applicant fields. [Source audit](../results/audit/dataset_checks.json)
- Delinquency-history fields frequently lack values. Missing values can reflect absent events, incomplete histories or changes in bureau reporting. The archive does not identify the reason for individual rows. [Missingness table](../docs/MISSINGNESS_NOTES.md)
- **Treatment**: Numeric fields are imputed with **training-only medians**, and a binary missingness indicator is added for every numeric predictor with **$>5\%$ missingness in training**. Categorical fields are stripped and missing levels are encoded as `"Unknown"`.

![Missingness by Column](../figures/eda/06_missingness_by_column.png)

### 3.3 Feature Engineering
All transformations are implemented in `src/features.py` and fitted **strictly on the training partition** (or inside each CV/development training fold):
- `term` $\rightarrow$ `term_months` (numeric 36 or 60)
- `emp_length` $\rightarrow$ `emp_length_years` (`< 1 year` $\rightarrow$ 0, `10+ years` $\rightarrow$ 10; missing preserved for indicator)
- `earliest_cr_line`, `issue_year` $\rightarrow$ `credit_history_years` (calendar-year difference; invalid/negative treated as missing)
- `fico_range_low`, `fico_range_high` $\rightarrow$ `fico_average` (midpoint)
- `annual_inc` $\rightarrow$ `log_annual_inc` via $\log(1 + \text{annual\_inc})$ to compress right-skewness
- `grade`, `sub_grade` $\rightarrow$ `risk_grade_ordinal` (A1=0 through G5=34, with grade-midpoint fallback if `sub_grade` is absent)
- **Encoding**: Low-cardinality categoricals ($\le 20$ levels) use one-hot encoding (`handle_unknown="ignore"`); high-cardinality fields and geography (`zip_code`, `addr_state`) use training-only frequency encoding. `linear_preprocessor()` applies `StandardScaler` to numeric columns; `tree_preprocessor()` leaves numeric features unscaled.

### 3.4 Time-Based Split Rationale
Random train/test splits mix origination vintages and are unsuitable for measuring transfer to a later vintage. This study uses a **retrospective split by origination year**.

- **Training (2007–2016)**: **208,070** loans (19.70% default rate)
- **Test (2017–2018)**: **41,930** loans (21.29% default rate)

In **Checkpoint 4**, the 208,070 training rows are further subdivided into disjoint chronological roles:
- **Fit (2007–2014)**: 83,818 loans (16.96% default)
- **Tuning Validation (2015)**: 69,786 loans (20.18% default)
- **Calibration (Jan–Jun 2016)**: 32,529 loans (22.27% default)
- **Model/Threshold Selection (Jul–Dec 2016)**: 21,937 loans (24.79% default)

![Default rates by loan grade, term, purpose, home ownership, verification and state](../figures/eda/02_segment_default_rates.png)

---

## 4. Models Implemented & Tuning Protocol

All prescribed rubric families are implemented in `src/models.py` and benchmarked under identical splits and evaluation (`src/evaluate.py`):

1. **Decision Tree (`decision_tree`)**: The baseline uses Gini impurity. The course-aligned tree maximizes entropy information gain, the decrease in sample-weighted impurity from parent to children. `cost_complexity_pruning_path` finds successive weakest-link subtrees. Its objective is $R_\alpha(T)=R(T)+\alpha\lvert T\rvert$, where $R$ is total weighted leaf impurity and $\lvert T\rvert$ is the leaf count. The smallest effective alpha identifies the next subtree to prune. We generated candidates on pre-2015 loans, selected alpha by 2015 ROC-AUC with average precision as the tie-breaker, and refitted through 2016 before using the holdout. [Validation trial results](../results/course_alignment/pruning_validation.csv)
2. **Random Forest (`random_forest`)**: Trains an ensemble of decorrelated decision trees on bootstrap samples with random feature subsampling (`max_features="sqrt"`) and averages their predicted probabilities to reduce variance. *Tuned*: `n_estimators=100`, `max_depth=24`, `min_samples_leaf=25`, `class_weight="balanced_subsample"`.
3. **Principal Component Analysis (`pca_logistic`, `pca_random_forest`, `pca_comparator`)**: Centers the encoded predictors and changes basis to orthonormal directions ordered by variance. Retaining fewer coordinates projects away low-variance directions before fitting Logistic Regression, Random Forest, or CatBoost. Retains 95% variance (57/155 components in Checkpoint 3 and 45/120 in Checkpoint 4 development) or 99% (61/120 components). [PCA experiments](../results/checkpoint4/pca_experiments.csv)
4. **AdaBoost (`adaboost`)**: The lecture algorithm starts with equal weights, fits a weak learner, computes its weighted error $\epsilon_t$, and adds it with vote weight $\alpha_t=\tfrac{1}{2}\log((1-\epsilon_t)/\epsilon_t)$. The normalized weight update multiplies each weight by $\exp(-\alpha_t y_i h_t(x_i))$. The benchmark uses scikit-learn SAMME, a shrinkage factor, and class-balanced starting weights. The [theory notebook](../notebooks/06_theory_demos.ipynb) verifies the binary update against scikit-learn on a small training subsample.
5. **Gradient Boosting (`gradient_boosting`)**: Fits additive shallow trees sequentially to the negative gradient of the binomial log-loss, using subsampling (`0.8`) and shrinkage (`learning_rate=0.1`) to control variance. *Tuned*: `n_estimators=150`, `max_depth=4`, `min_samples_leaf=100`, `max_features="sqrt"`.
6. **XGBoost (`xgboost`)**: Regularized gradient boosting uses loss gradients and curvature, histogram binning, regularized leaf weights, and supports column subsampling. The final recipe uses all rows and columns at each round. The validation-selected XGBoost recipe is recorded with the other models. [Final parameters](../results/checkpoint4/final_params.json)
7. **LightGBM (`lightgbm`, extra)**: Leaf-wise gradient boosting with histogram-based split finding. *Tuned*: `n_estimators=600`, `num_leaves=15`, `learning_rate=0.03`, `min_child_samples=50`, `colsample_bytree=0.6`, `reg_alpha=3`, `reg_lambda=5`.
8. **CatBoost (`catboost`, extra)**: Builds symmetric trees whose nodes at the same depth share a feature and threshold. *Tuned*: `iterations=600`, `depth=6`, `learning_rate=0.03`, `l2_leaf_reg=1`.
9. **Logistic Regression (`logistic_baseline`)**: L2-regularized linear model on standardized features (`C=0.00191`, `class_weight="balanced"` in Checkpoint 4), serving as an interpretable linear reference.

Standard-budget randomized search completed 100 configurations, ten per model, with seed 42 and two CPU threads. It used 2007–2014 fit rows and 2015 validation. The three boosters selected for calibration (`xgboost`, `lightgbm`, `catboost`) were fitted on the 153,604 loans issued through 2015. Sigmoid and isotonic mappings were fitted on Jan–Jun 2016 and compared on Jul–Dec 2016. The 2017–2018 test cohort was held out. [Run configuration](../results/checkpoint4/run.json), [tuning trials](../results/checkpoint4/tuning_trials.csv)

---

## 5. Benchmarking Results & Interpretation

### 5.1 Checkpoint 3 Baseline Benchmark (`results/metrics.csv`, Full 2007–2016 Train $\rightarrow$ 2017–2018 Test)

| Model | ROC-AUC | PR-AUC | F1 (@0.5) | Precision (@0.5) | Recall (@0.5) | KS | Brier | Test F1 at tuned cutoff | Final Fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CatBoost (extra)** | **0.7247** | 0.4036 | **0.4538** | 0.3266 | 0.7433 | 0.3314 | 0.2260 | 0.4537 | 12.43 |
| **XGBoost** | 0.7245 | **0.4037** | 0.4518 | 0.3231 | 0.7512 | 0.3301 | 0.2277 | **0.4538** | 7.11 |
| **LightGBM (extra)** | 0.7231 | 0.3979 | 0.4537 | 0.3272 | 0.7397 | **0.3320** | 0.2244 | 0.4515 | **6.45** |
| **Gradient Boosting** | 0.7158 | 0.3909 | 0.4443 | 0.3127 | **0.7670** | 0.3184 | 0.2334 | 0.4459 | 224.66 |
| **Logistic Regression (ref)** | 0.7122 | 0.3788 | 0.1925 | **0.4866** | 0.1200 | 0.3146 | **0.1531** | 0.4384 | 6.56 |
| **Random Forest** | 0.7106 | 0.3819 | 0.4438 | 0.3385 | 0.6442 | 0.3067 | 0.2079 | 0.4356 | 67.41 |
| **PCA + Logistic** | 0.7026 | 0.3652 | 0.2158 | 0.4583 | 0.1411 | 0.3007 | 0.1557 | 0.4355 | 5.87 |
| **AdaBoost** | 0.7023 | 0.3701 | 0.4354 | 0.3091 | 0.7362 | 0.2972 | 0.2345 | 0.4378 | 118.70 |
| **PCA + Random Forest** | 0.6960 | 0.3635 | 0.4268 | 0.3569 | 0.5309 | 0.2874 | 0.2051 | 0.4252 | 94.67 |
| **Decision Tree** | 0.6825 | 0.3435 | 0.4247 | 0.2990 | 0.7328 | 0.2732 | 0.2439 | 0.4267 | 25.55 |

![Benchmark ROC Curves](../figures/benchmark/roc_curves.png)
![Benchmark PR Curves](../figures/benchmark/pr_curves.png)

### 5.2 Checkpoint 4 Tuned & Calibrated Results (`docs/CHECKPOINT_4_REPORT.md`)
- **Full-training refits (208,070 rows).** The LightGBM extra reached 0.7264 test ROC-AUC, 0.4069 average precision and 0.1494 Brier. XGBoost led the prescribed boosters at 0.7257 test ROC-AUC. Its Linux tuning run selected a different validation winner from the original Windows run. [Final metrics](../results/checkpoint4/final_metrics.csv), [runtime comparison](../results/audit/xgboost_tuning_runtime_comparison.csv)
- **PCA findings.** The 2015 validation AUC was 0.7346 for PCA Logistic versus 0.7347 for its original-feature control, 0.7288 versus 0.7344 for Random Forest, and 0.7341 versus 0.7391 for CatBoost. Validation selected 99% retained variance for Logistic and 50 components each for Random Forest and CatBoost. PCA optimizes variance in the inputs, and rotating the encoded columns can make supervised tree splits harder to express. [PCA trials](../results/checkpoint4/pca_experiments.csv), [selected settings](../results/checkpoint4/pca_summary.json)
- **Calibration & Deployment Selection**: Sigmoid calibration reduced test ECE substantially for all three boosters on matched 153,604-row bases (LightGBM ECE `0.0239` $\rightarrow$ `0.0121`, Brier `0.1520` $\rightarrow$ `0.1519`). Development selection chose **`lightgbm__sigmoid`** (frozen threshold `0.226434`, test ROC-AUC `0.7149`, AP `0.3879`, Brier `0.1519`, ECE `0.0121`).

![Checkpoint 4 Calibration — LightGBM](../figures/checkpoint4/calibration/lightgbm.png)

### 5.3 Course experiments

The entropy tree's 2015 validation search selected alpha 0.0004729621. The unpruned tree had 27,272 leaves and depth 61, with train/test ROC-AUC of 1.0000/0.5503. Pruning gave 20 leaves and depth 6, with train/test AUC of 0.7029/0.6738. Validation-selected Gini pruning kept 24 leaves with test AUC of 0.6774. The entropy tree gives up training fit to improve generalization. [Pruning results](../results/course_alignment/pruning_test.csv)

![Fit and validation AUC along the cost-complexity pruning path](../figures/course_alignment/decision_tree_pruning.png)

Bagging fits independent trees on bootstrap samples and averages their outputs to reduce variance. Boosting builds shallow trees sequentially to correct the current ensemble. With 150 trees, the depth-20 Random Forest had train/test ROC-AUC of 0.9937/0.7074. Depth-4 XGBoost reached 0.7463/0.7222. The held-out comparison covers the prespecified grid of depths and tree counts. [Ensemble results](../results/course_alignment/bagging_vs_boosting.csv)

![Train and test ROC-AUC by model depth and number of trees](../figures/course_alignment/bagging_vs_boosting.png)

### 5.4 Cross-Checkpoint Reconciliation Note
Three distinct training protocols exist across the repository and must not be conflated:
1. **Checkpoint 3 (`results/metrics.csv`)**: Class-weighted defaults fitted on 2007–2016 (208,070 rows); CatBoost `0.7247`, LightGBM `0.7231`.
2. **Checkpoint 4 (`results/checkpoint4/final_metrics.csv`)**: Randomized-search tuned models on 208,070 rows (LightGBM `0.7264`) and calibrated 2007–2015 base models on 153,604 rows (`lightgbm__sigmoid` `0.7149`).
3. **Historical Checkpoint 6** used separate fixed pipelines fitted through 2015. The audited app and policy notebook use the same final artifacts as Checkpoint 4, with thresholds evaluated on the July–December 2016 development cohort. The earlier fixed-model run is available through `python -m src.train --legacy-fixed-models` for reproduction.

---

## 6. Additional Analyses (B, C, and F)

### 6.1 Analysis B — Data & Prediction Visualization
We used all 250,000 sampled loans for segment rates, a separate 10,000-row stratified sample for the PCA and t-SNE projections, and all 41,930 test loans for ROC/PR, calibration and lift across 20 artifacts. The 2D projections show heavy class overlap, with silhouette scores of −0.0099 (PCA) and −0.0014 (t-SNE). [Methods and findings](../results/checkpoint5/analysis_B/findings.md), [projection metadata](../results/checkpoint5/analysis_B/projection_method.json)

Observed default rates increase from 6.02% at Grade A to 49.80% at Grade G. Full-training LightGBM captured 22.6% of defaults in the highest-scored 10% of test loans, giving 2.26× first-decile lift. Calibration is a separate check on how closely predicted probabilities match observed rates. [Grade rates](../results/checkpoint5/analysis_B/data_rates_by_grade.csv), [decile results](../results/checkpoint5/analysis_B/decile_default_rates.csv)

The [first-decile lift chart](../figures/analysis_B/top_decile_lift.png) compares each artifact at the same review volume.

![Held-out ROC-AUC and average precision by fitting protocol. The accent identifies the app default](../figures/analysis_B/ranking_scorecard.png)

### 6.2 Analysis C — Model Efficiency Analysis

All 20 artifacts received three fresh-process fits. The Linux host used a 13th Gen Intel(R) Core(TM) i3-1315U with 2 configured threads per fit. We timed ten warmed 1,000-row batches and 100 single-row calls per artifact. Peak resident memory covers the whole worker process. [Hardware](../results/checkpoint5/hardware.json), [timing repeats](../results/checkpoint5/analysis_C/training_repeats.csv)

`catboost__calibration_reference` had the lowest mean end-to-end single-row latency at 25.02 ± 1.23 ms, with a 95th percentile of 26.95 ms. Full-training LightGBM reached 0.7264 test AUC, took 26.00 ± 3.41 s per fit and occupied 0.46 MB. [All-model timing and Pareto table](../results/checkpoint5/analysis_C/efficiency.csv)

`pca_random_forest` had both the slowest mean fit (492.04 s) and the largest serialized pipeline (50.66 MB). The plots compare the alternatives on the same held-out discrimination metric. Latency includes input handling and the full prediction pipeline. The timing rankings apply to the measured environment. [Efficiency interpretation](../results/checkpoint5/analysis_C/findings.md)

![Analysis C — AUC vs Fit Time](../figures/analysis_C/auc_vs_fit_mean_seconds.png)

### 6.3 Analysis F — Model Interpretability & Explainability
We compared all 20 artifacts with three grouped permutation repeats on 2,048 stratified test loans, five shared PDP/ICE effects per artifact and 60 local grouped Shapley explanations. All local explanations reconstruct the final probability within $10^{-6}$. Supported trees also have native TreeExplainer summaries on 256 test loans. [Methods](../results/checkpoint5/analysis_F/methods.json), [additivity checks](../results/checkpoint5/analysis_F/local_additivity_checks.csv)

Across the 11 full-training recipes, the largest mean permutation AUC drops were for risk grade (0.0411), interest rate (0.0104), term (0.0089), DTI (0.0069) and loan amount (0.0063). Jointly shuffling offer signals reduced AUC by 0.0379–0.1450 across artifacts. A LightGBM refit without rate, grade and verification fields moved the 2016 selection AUC from 0.6998 to 0.6964. The smaller refit difference is consistent with overlap among credit predictors and lender-set offer terms. [Importance summary](../results/checkpoint5/analysis_F/permutation_summary.csv), [paired ablation](../results/checkpoint5/analysis_F/offer_signal_refit_ablation.csv)

The higher-risk endpoints for grade and term increased predicted risk in all 20 artifacts. Higher rate increased mean risk in 15 artifacts on the displayed grid. PDP/ICE describes fitted behavior under hypothetical inputs, so correlated fields and intermediate non-monotonic effects matter. [Effect directions](../results/checkpoint5/analysis_F/effect_directions.csv), [interpretation](../results/checkpoint5/analysis_F/findings.md)

![Tree SHAP for full-training LightGBM in log-odds](../figures/analysis_F/shap/lightgbm_beeswarm.png)

---

## 7. Cost-Sensitive Lending Extension

Following Topic 5's optional extension (`src/cost.py`, `notebooks/05_cost_sensitive.ipynb`, `report/memo_head_of_risk.md`), we evaluate lending policies under asymmetric error costs:
- **Cost Assumptions**: Approving a defaulter (False Negative) costs **10 units** (principal + recovery loss), declining a creditworthy borrower (False Positive) costs **1 unit** (foregone net interest margin), and correct decisions cost **0 units** ($\text{Cost} = 10 \times \text{FN} + \text{FP}$).

We evaluated the benchmark's selected sigmoid-calibrated LightGBM. It fits the base through 2015 and calibrates on January–June 2016. Policies use 21,937 July–December 2016 validation loans and report results on 41,930 test loans from 2017–2018. [Policy results](../results/audit/cost_policies.csv)

| Test policy at 10:1 | Rule | Cost units | Approval rate |
| --- | --- | ---: | ---: |
| Approve all | All | 89,280 | 100.00% |
| Decline all | None | 33,002 | 0.00% |
| Fixed cutoff | Decline at 0.500000 | 79,327 | 94.51% |
| Validation F1 cutoff | Decline at 0.226434 | 41,330 | 57.58% |
| Grade rule | Approve grade A | 30,678 | 17.45% |
| Validation cost cutoff | Decline at 0.073790 | 29,999 | 13.33% |

The cost cutoff saves 59,281 units (66.40%) versus approve-all. The approved loans default at 4.21%. The validation cutoff moves from 0.523699 at 1:1 to 0.040977 at 20:1. [Cost-ratio sensitivity](../results/audit/cost_sensitivity.csv)

---

## 8. User Interface Description (`app/app.py`)

The six-tab Streamlit app starts from the released model ZIP and checked-in aggregate evidence. The fitted files are the final benchmark artifacts. The public inputs contain training summaries, validation policy counts, and sampled holdout curves. The research replay publishes an app registry after checking model hashes and score alignment. [App guide](../app/README.md)

1. **Predict** scores an offer with the active model and threshold. Fields start at training medians or modes. Edits clear the previous result. After scoring, the app can compare two models on the same offer.
2. **Explain** shows grouped Shapley contributions relative to a synthetic reference offer in the public demo and eight training references in the research replay. PCA and calibration stay inside the prediction function.
3. **Cost & Threshold** recomputes the July–December 2016 validation optimum as the cost ratio changes from 1:1 to 20:1. Predict and Batch share the chosen cutoff. The app identifies models that transfer a development cutoff from a through-2015 fit to a through-2016 refit.
4. **Benchmark**: Displays held-out 2017–2018 metrics, fit/inference timings, and ROC and precision–recall curves for selected artifacts.
5. **Data Insights**: Renders saved EDA figures and the cumulative explained variance curve from the fitted PCA pipeline.
6. **Batch**: Supports CSV upload (up to 10,000 rows), schema validation, training-default imputation, and downloadable predictions.

![A synthetic offer scored by the selected calibrated model](../docs/audit_screenshots/predict.jpg)

![The validation cutoff and validation policy cost at a 10-to-1 ratio](../docs/audit_screenshots/cost.jpg)

---

## 9. Limitations, Ethical Considerations & Future Work

### 9.1 Technical & Data Limitations
- **Borrower granularity.** The 1,345,350 resolved records have distinct loan IDs and zero populated borrower IDs. Borrower count and borrower-disjoint splits remain unverified. [Identifier audit](../results/audit/dataset_checks.json)
- **Tuning environment.** Windows selected XGBoost trial 2 and Linux selected trial 3 on 2015 validation. Linux scores for two and four configured threads matched in this comparison. [Runtime comparison](../results/audit/xgboost_tuning_runtime_comparison.csv)
- **Accepted-loan selection and outcome maturity.** The sample covers accepted loans with eventual resolved outcomes. Of 899,155 eventually paid loans originated before 2017, 511,724 record their last payment in 2017 or later. The calendar split measures discrimination on later resolved cohorts using eventual labels. Among eligible 2018 archive records, 303,399 of 344,671 36-month loans (88.03%) and 135,525 of 150,571 60-month loans (90.01%) were still open. A point-in-time lending backtest requires label-availability dates and a fixed observation horizon. [Source audit](../results/audit/dataset_checks.json)
- **Offer-Stage Underwriting Signals**: `int_rate` and `grade`/`sub_grade` reflect LendingClub's own risk pricing. While our ablation (`-0.0034` selection AUC) shows similar discrimination in one development refit after removing those inputs, an intake-only model without lender pricing should be evaluated separately before replacing underwriting.
- **Temporal Drift & Calibration**: Observed default rates were 16.96% (2007–2014), 24.79% (Jul–Dec 2016) and 21.29% (2017–2018). Score calibration and the cost of a fixed decision threshold can change between cohorts.
- **Uniform Cost Ratio**: The 10:1 cost model omits loan-specific principal (`loan_amnt`), term, interest yield, and partial recovery rates.

### 9.2 Ethical & Regulatory Considerations
- **Fairness & Geographic Proxy Risk**: Frequency-encoding `zip_code` and `addr_state` can act as a proxy for protected demographic attributes (e.g., race or socioeconomic status, historically associated with redlining). Similarly, `annual_inc` and `home_ownership` correlate with structural wealth disparities. Production deployment requires formal disparate-impact / equal-opportunity audits and consideration of dropping geographic identifiers.
- **Regulatory context.** Regulation B requires specific principal reasons when the creditor provides reasons for an adverse action under the covered notification provision. The demo's grouped SHAP estimates are exploratory and would need separate reason-code validation before any regulated use. [CFPB Regulation B, § 1002.9](https://www.consumerfinance.gov/rules-policy/regulations/1002/9/)

### 9.3 Future Work
1. Incorporate loan-level dollar-weighted expected loss ($\text{PD} \times \text{LGD} \times \text{EAD}$) instead of uniform 10:1 unit costs.
2. Perform fairness auditing across `addr_state`, income brackets, and `home_ownership`, and evaluate a geography-free model.
3. Evaluate transportability and calibration on another lender's independently collected portfolio.

---

## 10. Reproducibility & References

### 10.1 Reproduction

The setup uses Python 3.12 with pinned dependencies. Data preparation accepts CSV and gzip and records the source hash. Each notebook starts in a fresh project kernel. The full procedure preserves the committed benchmark metrics, fits and checks the final models, publishes their registry, regenerates analyses B, C and F, and runs the policy notebook. Use the documented 50,000-loan option when a Colab session cannot complete the research stages on the full sample. [Setup and execution commands](../README.md#dataset--reproduction), [Colab run and full-sample comparison](../docs/AUDIT_REPORT.md#reproduction-results)

### 10.2 References

1. LendingClub Loan Data (2007–2018 Q4), Kaggle. [Source archive](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
2. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
3. Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS. [Proceedings](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
4. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD. [Paper](https://arxiv.org/abs/1603.02754)
5. Prokhorenkova, L., et al. (2018). *CatBoost: Unbiased Boosting with Categorical Features*. NeurIPS. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html)
6. Platt, J. (1999). *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods*. In *Advances in Large Margin Classifiers*, pp. 61–74. MIT Press.
