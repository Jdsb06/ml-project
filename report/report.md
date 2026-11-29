# Loan Default Prediction on Historical LendingClub Loans

**Team Morpheus** · Course Project Report (Topic 5: Predicting Loan Defaults)  
**Date:** 29 November 2026

---

## 1. Introduction & Problem Statement

Consumer lending institutions face an asymmetric risk problem: approving a borrower who defaults incurs substantial principal and recovery losses, whereas declining a creditworthy applicant forfeits net interest margin. Using historical accepted-loan records from LendingClub (2007–2018 Q4), this project builds an end-to-end, leakage-controlled machine learning pipeline to estimate the probability of loan default at the **offer stage**, compare prescribed model families systematically, evaluate model efficiency and explainability, translate probabilities into cost-sensitive lending policies, and expose the pipeline through an interactive Streamlit web application.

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
The [Kaggle LendingClub archive](https://www.kaggle.com/datasets/wordsforthewise/lending-club) contains 2,260,701 rows and 151 fields. Each resolved record is one distinct accepted loan. The sample contains 250,000 loans and 105 candidate predictors. Borrower uniqueness is unverified because the archive leaves `member_id` blank on every resolved loan. [Source and identifier audit](../results/audit/dataset_checks.json)

### 2.2 Target Definition
To prevent **outcome-window leakage** (labeling active loans that have not yet had time to default as non-defaults), we restrict the dataset to **resolved loans** only:
- `Fully Paid` $\rightarrow$ `target = 0` (negative / repaid class)
- `Charged Off` or `Default` $\rightarrow$ `target = 1` (positive / default class)
- All unresolved or ambiguous statuses (`Current`, `Late (16-30 days)`, `Late (31-120 days)`, `In Grace Period`, `Issued`, and policy-exception statuses) are dropped before sampling.

Across the raw file, **1,345,350** loans have resolved outcomes with a baseline default rate of **19.96%** (`0.1996499`).

### 2.3 Sampling Strategy and Justification
Fitting ten model families (including 10-trial hyperparameter search, 27 PCA ablations, 60 fresh-process efficiency repeats, and SHAP explanations) on 1.345M rows is computationally prohibitive on standard laptop hardware (16 GB RAM). Following Topic 5 guidelines (minimum 100,000 borrowers with a justified representative subset), we draw a **stratified random sample without replacement of 250,000 resolved loans** (`seed = 42`), stratified jointly by **`target × issue_year`**:
- **Sampled default rate**: **19.97%** (`0.199652`), preserving the full resolved-loan prevalence.
- **Temporal coverage**: 2007–2018, preserving the exact year-by-year origination mix.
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
   - 13 secondary-applicant (`sec_app_*` and `revol_bal_joint`) columns: completely unobserved in the 2007–2016 training partition (98.63%–99.51% missing overall, appearing only in later cohorts).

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
Random train/test splits leak future macroeconomic conditions and underwriting changes into training. We use a **strict chronological out-of-time split**:
- **Training (2007–2016)**: **208,070** loans (19.70% default rate)
- **Test (2017–2018)**: **41,930** loans (21.29% default rate)

In **Checkpoint 4**, the 208,070 training rows are further subdivided into disjoint chronological roles:
- **Fit (2007–2014)**: 83,818 loans (16.96% default)
- **Tuning Validation (2015)**: 69,786 loans (20.18% default)
- **Calibration (Jan–Jun 2016)**: 32,529 loans (22.27% default)
- **Model/Threshold Selection (Jul–Dec 2016)**: 21,937 loans (24.79% default)

![Default Rate by Grade](../figures/eda/02_segment_default_rates.png)

---

## 4. Models Implemented & Tuning Protocol

All prescribed rubric families are implemented in `src/models.py` and benchmarked under identical splits and evaluation (`src/evaluate.py`):

1. **Decision Tree (`decision_tree`)**: The baseline uses Gini impurity. The course-aligned tree maximizes entropy information gain, the decrease in sample-weighted impurity from parent to children. `cost_complexity_pruning_path` finds successive weakest-link subtrees. Its objective is $R_\alpha(T)=R(T)+\alpha\lvert T\rvert$, where $R$ is total weighted leaf impurity and $\lvert T\rvert$ is the leaf count. The smallest effective alpha identifies the next subtree to prune. We generated candidates on pre-2015 loans, selected alpha by 2015 ROC-AUC with average precision as the tie-breaker, and refitted through 2016 before using the holdout. [Validation trial results](../results/course_alignment/pruning_validation.csv)
2. **Random Forest (`random_forest`)**: Trains an ensemble of decorrelated decision trees on bootstrap samples with random feature subsampling (`max_features="sqrt"`) and averages their predicted probabilities to reduce variance. *Tuned*: `n_estimators=100`, `max_depth=24`, `min_samples_leaf=25`, `class_weight="balanced_subsample"`.
3. **Principal Component Analysis (`pca_logistic`, `pca_random_forest`, `pca_comparator`)**: Centers the encoded predictors and changes basis to orthonormal directions ordered by variance. Retaining fewer coordinates projects away low-variance directions before fitting Logistic Regression, Random Forest, or CatBoost. Retains 95% variance (57/155 components in Checkpoint 3 and 45/120 in Checkpoint 4 development) or 99% (61/120 components). [PCA experiments](../results/checkpoint4/pca_experiments.csv)
4. **AdaBoost (`adaboost`)**: The lecture algorithm starts with equal weights, fits a weak learner, computes its weighted error $\epsilon_t$, and adds it with vote weight $\alpha_t=\tfrac{1}{2}\log((1-\epsilon_t)/\epsilon_t)$. The normalized weight update multiplies each weight by $\exp(-\alpha_t y_i h_t(x_i))$. The benchmark uses scikit-learn SAMME, a shrinkage factor, and class-balanced starting weights. The [theory notebook](../notebooks/06_theory_demos.ipynb) verifies the binary update against scikit-learn on a small training subsample.
5. **Gradient Boosting (`gradient_boosting`)**: Fits additive shallow trees sequentially to the negative gradient of the binomial log-loss, using subsampling (`0.8`) and shrinkage (`learning_rate=0.1`) to control variance. *Tuned*: `n_estimators=150`, `max_depth=4`, `min_samples_leaf=100`, `max_features="sqrt"`.
6. **XGBoost (`xgboost`)**: Regularized gradient boosting using second-order Taylor approximations, histogram binning (`tree_method="hist"`), L1/L2 leaf penalties (`reg_alpha=3`, `reg_lambda=10`), and column subsampling. *Tuned*: `n_estimators=600`, `max_depth=3`, `learning_rate=0.03`, `min_child_weight=15`, `colsample_bytree=0.6`.
7. **LightGBM (`lightgbm`, extra)**: Leaf-wise gradient boosting with histogram-based split finding. *Tuned*: `n_estimators=600`, `num_leaves=15`, `learning_rate=0.03`, `min_child_samples=50`, `colsample_bytree=0.6`, `reg_alpha=3`, `reg_lambda=5`.
8. **CatBoost (`catboost`, extra)**: Builds symmetric trees whose nodes at the same depth share a feature and threshold. *Tuned*: `iterations=600`, `depth=6`, `learning_rate=0.03`, `l2_leaf_reg=1`.
9. **Logistic Regression (`logistic_baseline`)**: L2-regularized linear model on standardized features (`C=0.00191`, `class_weight="balanced"` in Checkpoint 4), serving as an interpretable linear reference.

**Tuning & Calibration Protocol (Checkpoint 4)**: Standard-budget randomized search ran **10 configurations per model** (`seed=42`, 4 CPU threads) on 2007–2014 fit rows evaluated on 2015 validation (100/100 completed configurations). For the top three development boosters (`xgboost`, `lightgbm`, `catboost`), bases were fitted through 2015 (153,604 rows), calibrated via **Sigmoid (Platt)** or **Isotonic** regression on Jan–Jun 2016, and selected on Jul–Dec 2016 before touching the 2017–2018 test set.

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
- **Tuned Full-Training (208,070 rows)**: **LightGBM** achieved the highest test ROC-AUC (**0.7264**, +0.0034 vs. baseline), PR-AUC (**0.4069**), and Brier (**0.1494**). CatBoost achieved `0.7228` and XGBoost `0.7202`.
- **PCA Findings**: None of the PCA pipelines beat their matched original-feature controls on 2015 validation (`pca_logistic` 0.7346 vs. 0.7347; `pca_random_forest` 0.7288 vs. 0.7344; `catboost` on PCA 0.7342 vs. 0.7390). PCA maximizes input variance rather than default separation and rotates axis-aligned tree split directions.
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
- **Method**: Visualized all 250,000 sampled loans for segment default rates and distributions, a 10,000-row stratified PCA/t-SNE projection, and all 41,930 test loans for ROC/PR, calibration, and top-decile lift across all 20 Checkpoint 4 artifacts.
- **Results**:
  - Unsupervised 2D embeddings show heavy class overlap: silhouette scores are **-0.0099** (PCA-2D) and **-0.0010** (t-SNE-2D).
  - Observed default rates rise monotonically from **6.02%** (Grade A) to **49.80%** (Grade G).
  - Full-training LightGBM achieves **2.26×** first-decile lift (capturing **22.6%** of all defaults in the riskiest 10% of loans).
- **Conclusion**: No linear or 2D manifold cleanly separates defaulters; ranking models concentrate risk effectively in upper deciles, while probability calibration (e.g., sigmoid) is essential when converting scores to risk bands.

![Analysis B — Top Decile Lift](../figures/analysis_B/top_decile_lift.png)

### 6.2 Analysis C — Model Efficiency Analysis
- **Method**: Three sequential fresh-process fits per artifact (60 total fits, 4 CPU threads) plus 10 warmed 1,000-row batch timings, 100 single-row raw-input calls, OS peak RSS, and serialized model size (`docs/CHECKPOINT_5_REPORT.md`).
- **Results**:
  - **Fastest single-row inference**: `xgboost__sigmoid` at **77.05 ± 4.04 ms** (test AUC `0.7111`); uncalibrated `xgboost` is **79.47 ms** (AUC `0.7202`).
  - **Best AUC–fit-time trade-off**: Full `lightgbm` fits in **20.85 ± 0.29 s** (AUC `0.7264`, `0.46 MB`).
  - **Slowest fit / largest footprint**: `adaboost` averages **1,083.60 ± 296.02 s**; `pca_random_forest` requires **50.52 MB** and **435.63 s** (200 trees).
- **Conclusion**: Modern histogram-based gradient boosters (LightGBM, XGBoost) dominate both predictive accuracy and computational efficiency, whereas sklearn AdaBoost and PCA+Random Forest incur severe runtime or memory penalties.

![Analysis C — AUC vs Fit Time](../figures/analysis_C/auc_vs_fit_mean_seconds.png)

### 6.3 Analysis F — Model Interpretability & Explainability
- **Method**: Paired grouped permutation importance (3 repeats on 2,048 stratified test rows) across all 20 artifacts, TreeExplainer SHAP summaries (256 rows across 15 supported tree models), 5-feature PDP/ICE plots, offer-signal ablation, and 60 local grouped Shapley waterfalls verified to reconstruct final probability within $10^{-6}$.
- **Results**:
  - **Consensus Top-5 Feature Groups** (mean AUC drop across 11 full-training models): `risk_grade` (**0.0361**), `int_rate` (**0.0099**), `term` (**0.0087**), `dti` (**0.0065**), and `home_ownership` (**0.0065**).
  - **Offer-Signal Ablation**: Joint permutation of offer signals drops AUC by `0.0379–0.1356`, whereas refitting LightGBM without `int_rate`, `grade/sub_grade`, and verification fields reduces 2016 selection AUC from `0.6998` to `0.6964` (`-0.0034`) because remaining borrower credit features partially compensate.
  - **Directional Effects**: Higher `risk_grade` (+0.1627 median endpoint shift), higher `int_rate` (+0.0682), 60-month `term` (+0.1033), higher `dti` (+0.0552), and `RENT` vs. `MORTGAGE` (+0.0283) consistently increase predicted default risk.
- **Conclusion**: Models rely primarily on underwriting risk grade, pricing, loan term, and debt burden; all 60 local explanations satisfy exact numerical additivity.

![Analysis F — LightGBM SHAP Summary](../figures/analysis_F/shap/lightgbm_beeswarm.png)

---

## 7. Cost-Sensitive Lending Extension

Following Topic 5's optional extension (`src/cost.py`, `notebooks/05_cost_sensitive.ipynb`, `report/memo_head_of_risk.md`), we evaluate lending policies under asymmetric error costs:
- **Cost Assumptions**: Approving a defaulter (False Negative) costs **10 units** (principal + recovery loss), declining a creditworthy borrower (False Positive) costs **1 unit** (foregone net interest margin), and correct decisions cost **0 units** ($\text{Cost} = 10 \times \text{FN} + \text{FP}$).
- **Policy Comparison (LightGBM fitted through 2015, threshold tuned on 54,466 loans in 2016, evaluated on 41,930 loans in 2017–2018)**:
  - **Approve-all**: `89,280` cost units.
  - **Decline-all**: `33,002` cost units.
  - **Fixed 0.50 threshold**: `83,241` cost units.
  - **Validation F1-optimal threshold**: `42,733` cost units.
  - **Grade rule (Approve Grade A only)**: `30,678` cost units.
  - **Validation-optimal 10:1 cutoff (`0.073501`)**: **`29,862` cost units** — saving **59,418 units (66.55%)** over approve-all while approving **17.06%** of test loans with a **5.10%** default rate among approved loans.
- **Cost-Ratio Sensitivity**: As the default-to-missed-margin ratio increases from `1:1` to `20:1`, LightGBM's validation-optimal cutoff tightens monotonically from **`0.453471`** to **`0.039019`**.

---

## 8. User Interface Description (`app/app.py`)

The six-tab Streamlit application references the same fitted files as the final benchmark. The publishing command checks model hashes and verifies that each score vector is aligned with its validation or test records. [App guide](../app/README.md)

1. **Predict**: Interactive loan-offer form (loan terms, borrower profile, credit history) initialized to 2007–2015 training medians/modes, displaying predicted default probability, risk band (Low `<10%`, Moderate `10%–25%`, High `≥25%`), and Approve/Decline decision at the active threshold.
2. **Explain** shows a grouped Shapley waterfall in probability units relative to eight training reference loans. PCA and calibration stay inside the prediction function when present.
3. **Cost & Threshold** recomputes the July–December 2016 validation optimum as the cost ratio changes from 1:1 to 20:1. Predict and Batch share the chosen cutoff. The app identifies models that transfer a development cutoff from a through-2015 fit to a through-2016 refit.
4. **Benchmark**: Displays held-out 2017–2018 metrics, fit/inference timings, and interactive Altair ROC and Precision–Recall curves.
5. **Data Insights**: Renders saved EDA figures and the cumulative explained variance curve from the fitted PCA pipeline.
6. **Batch**: Supports CSV upload (up to 10,000 rows), schema validation, training-default imputation, and downloadable predictions.

---

## 9. Limitations, Ethical Considerations & Future Work

### 9.1 Technical & Data Limitations
- **Accepted-loan selection and outcome maturity.** The sample covers accepted loans with eventual resolved outcomes. Of 899,155 eventually paid loans originated before 2017, 511,724 record their last payment in 2017 or later. The calendar split measures discrimination on later resolved cohorts using eventual labels. A point-in-time lending backtest requires label-availability dates and a fixed observation horizon. [Source audit](../results/audit/dataset_checks.json)
- **Offer-Stage Underwriting Signals**: `int_rate` and `grade`/`sub_grade` reflect LendingClub's own risk pricing. While our ablation (`-0.0034` selection AUC) shows borrower features compensate when removed, an intake-only model without lender pricing should be evaluated separately before replacing underwriting.
- **Temporal Drift & Calibration**: Default rates rose from 16.96% (2007–2014) to 24.79% (Jul–Dec 2016) and 21.29% (2017–2018). Uncalibrated models or static thresholds drift as macroeconomic regimes shift.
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

### 10.1 Reproduction Commands
```powershell
# 1. Environment setup (Python 3.12)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q

# 2. Data preparation (place accepted_2007_to_2018Q4.csv in data/raw/)
python -m src.data --raw data/raw/accepted_2007_to_2018Q4.csv --out data/processed/sample.parquet

# 3. EDA, preprocessing, and Checkpoint 3 benchmark
jupyter-execute --inplace --timeout=300 notebooks/01_eda.ipynb notebooks/02_preprocessing.ipynb
python scripts/run_benchmark_notebook.py

# 4. Checkpoint 4 tuning/calibration & Checkpoint 5 analyses B/C/F
python -m src.temporal --raw data/raw/accepted_2007_to_2018Q4.csv
python -m src.checkpoint4 --mode standard --jobs 4
python -m src.analyses

# 5. Checkpoint 6 app training, cost-sensitive notebook & Streamlit UI
python -m src.train --jobs 2
jupyter-execute --inplace --timeout=300 notebooks/05_cost_sensitive.ipynb
streamlit run app/app.py
```

### 10.2 References
1. LendingClub Loan Data (2007–2018 Q4), Kaggle (`wordsforthewise/lending-club`).
2. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions* (SHAP). NeurIPS.
3. Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS.
4. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
5. Prokhorenkova, L., et al. (2018). *CatBoost: Unbiased Boosting with Categorical Features*. NeurIPS.
6. Platt, J. (1999). *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods*.
