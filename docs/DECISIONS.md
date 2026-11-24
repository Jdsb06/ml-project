# Checkpoint 1 decisions

1. **Dataset.** Use LendingClub accepted loans from 2007 through 2018 Q4 because it is a large real-lender dataset with multiple origination cohorts. The source is loan-level and covers accepted applicants. Borrower uniqueness and applicability to rejected applicants cannot be established from the cleaned data.
2. **Target.** Map `Fully Paid` to 0 and `Charged Off` or `Default` to 1, and drop every other status, including Current, Late, and In Grace Period, so unresolved loans cannot be labeled as good outcomes.
3. **Sample.** Use 200,000–300,000 loans, with 250,000 by default and random seed 42. Proportional sampling without replacement by target × issue year preserves the class and cohort mix to rounding while keeping local experiments practical.
4. **Split.** Train on issue years through 2016 and test on later years to approximate future-cohort evaluation. A target-stratified 80/20 split with seed 42 is a fallback. Keep `issue_year` for splitting and cohort analysis and exclude it from baseline inputs.
5. **Leakage and exclusions.** Drop servicing and outcome fields, identifiers, and free text because they can reveal the outcome or let a model memorize individual records. Build `target` and `issue_year` from `loan_status` and `issue_d`, then remove both source columns.
6. **Judgment-call predictors.** Retain `int_rate`, `grade`, `sub_grade`, `funded_amnt`, and `installment` for the first pass. Later, ablate these as a group to quantify how much the results depend on information tied to the lender's underwriting or funding decision.
7. **Analyses and extension.** Plan B (data and prediction visualization), C (model efficiency), and F (explainability with SHAP) to cover model behavior, runtime, and decision drivers. Keep E (error analysis) as backup. Compare cost-sensitive thresholds and summarize the lending trade-offs in a memo to the Head of Risk.
8. **Stack.** Use Python, pandas, scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, Streamlit, joblib, and PyArrow for a common workflow from data preparation to an integrated browser UI.
9. **Proposed roles.** Naman leads EDA and preprocessing. Ayush leads Decision Tree, Random Forest, PCA, AdaBoost, and Gradient Boosting. Harshil owns XGBoost, LightGBM, CatBoost, efficiency and SHAP. Jashandeep owns Streamlit, visualization, and cost-sensitive analysis. These assignments give each workstream an owner while everyone learns the full pipeline for viva.

## Excluded columns

- Payment and servicing totals `total_pymnt`, `total_pymnt_inv`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `recoveries`, `collection_recovery_fee`, `last_pymnt_d`, `last_pymnt_amnt`, `next_pymnt_d`, `out_prncp`, `out_prncp_inv`, `last_credit_pull_d`, `last_fico_range_high`, and `last_fico_range_low`.
- Hardship, repayment plans and settlement fields `hardship_*`, `settlement_*`, `debt_settlement_flag`, `debt_settlement_flag_date`, `deferral_term`, `payment_plan_start_date`, `orig_projected_additional_accrued_interest`, and `pymnt_plan`. The explicit additions cover related fields outside the prefixes.
- Identifiers and free text `id`, `member_id`, `url`, `desc`, `title`, and `emp_title`.

## First-pass missingness treatment

Fit medians and categorical encoding on training data only. Add missing indicators for numeric fields with over 5% missing in training because missing entries may reflect credit history or eligibility for a reporting field. Encode missing categories as `Unknown` and scale numeric features for models that need it. Use the generated missingness notes to guide EDA before refining the transformer.

## Checkpoint 2 preprocessing decisions

### Training and leakage checks

- **Fixed chronological split.** Fit the entire transformer on loans issued through 2016. Transform the later holdout with the same column selection, value maps, medians, missingness thresholds and scale statistics. In cross-validation, fit the builder again inside each training fold.
- **Input schema.** Pass the Checkpoint 1 predictors and `issue_year`, with `target` passed separately. Credit age uses issue year. The matrix excludes the year itself, outcome sources, and the entire Checkpoint 1 leakage and identifier list. A new scoring row may omit optional input fields, which are treated as missing.
- **Leakage review.** Require each source exclusion to have a reason and review timing as well as signal strength. The raw screen learns categorical diagnostic scores through 2015 and tests on 2016. The final screen ranks every transformed column on the fixed holdout after fitting. A direction-independent AUC above 0.75 flags a feature for source review. This screen measures marginal association.
- **Scoring point.** Retain `int_rate`, the ordinal grade and income-verification statuses for the offer-stage benchmark. Rate and grade reflect lender underwriting, and verification status may be assigned during processing. For an intake-only comparison, ablate rate, grade and verification status as a group. [LendingClub underwriting and loan terms](https://www.sec.gov/Archives/edgar/data/1409970/000119312512151868/d306143ds1a.htm)

### Row transformations

| Input | Final treatment and reason |
| --- | --- |
| `term` | Parse the number of months as `term_months` to preserve duration and order. |
| `emp_length` | Parse `emp_length_years`. Less than one year maps to 0 and 10+ maps to 10. Missing or invalid entries remain missing until imputation so the training-derived flag can preserve their signal. |
| `earliest_cr_line`, `issue_year` | Subtract the calendar year of the earliest credit line from issue year to get `credit_history_years`. Use calendar-year precision because the cleaned data preserves issue year. Invalid or negative ages become missing. |
| `fico_range_low`, `fico_range_high` | Use both application-time endpoints to compute `fico_average`. The endpoints are redundant and their midpoint preserves score magnitude. A missing endpoint leaves the midpoint missing for imputation. |
| `annual_inc` | Use `log1p` on nonnegative income to compress the long right tail and keep zero valid. A negative or invalid value is treated as missing. Other numeric fields retain their original units and no outlier clipping is applied. |
| `grade`, `sub_grade` | Encode A1 through G5 as an ordered 0–34 feature. Training grade agreed with the first letter of subgrade for every row. Use the midpoint of a known grade when its subgrade is unavailable, and use the training median when both are unknown. |

### Missing values and encodings

- **Numeric fields.** Fill nonfinite or missing numeric values with training medians. Add one binary flag per numeric input with more than 5% missing in training. Retain each eligible flag because similar reporting patterns can diverge across cohorts. Apply standard scaling only to numeric values in the linear/PCA builder. Trees use the original numeric scales.
- **Categorical fields.** Strip extra whitespace and treat blank values as missing. Fill missing categories with `Unknown`. Use one-hot encoding for low-cardinality fields. An unseen level yields an all-zero block. Categories with more than 20 observed training levels use frequency encoding.
- **Geography.** Frequency-encode `zip_code` and `addr_state` using the share of training rows for each level, regardless of cardinality. Unseen codes map to zero. The mapping uses predictor counts alone. Geography remains a potential proxy and a candidate for ablation.
- **Cohort coverage.** The missingness study reports both group sizes and default rates, with Holm-adjusted Fisher tests. Secondary-applicant coverage and loan age explain why several fields can show similar gaps. The train-only threshold avoids treating holdout coverage as evidence to keep a field.

### Removed predictors

| Fields | Reason |
| --- | --- |
| `funded_amnt`, `funded_amnt_inv` | Both are nearly redundant with `loan_amnt` and reflect funding decisions. Keep the requested amount. |
| `installment` | Calculated from funded principal, term and rate. Keep the requested amount, term and rate to avoid duplicating the repayment offer. |
| `num_sats` | Near-duplicate of `open_acc` in training. The open-account count has broader coverage. |
| `initial_list_status`, `disbursement_method` | Listing and disbursement attributes may become available after the intake score. Disbursement method also has little variation in training. |
| `policy_code`, `delinq_amnt` | One value, with missing counted as a value, covers at least 99.5% of training. Apply this rule using training counts to keep the remaining features usable across cohorts. |
| `revol_bal_joint`, `sec_app_fico_range_low`, `sec_app_fico_range_high`, `sec_app_earliest_cr_line`, `sec_app_inq_last_6mths`, `sec_app_mort_acc`, `sec_app_open_acc`, `sec_app_revol_util`, `sec_app_open_act_il`, `sec_app_num_rev_accts`, `sec_app_chargeoff_within_12_mths`, `sec_app_collections_12_mths_ex_med`, `sec_app_mths_since_last_major_derog` | Completely unobserved in training. Their holdout values cannot support a learned training relationship. |

Retain correlated quantities with distinct meanings, such as total credit balance and total credit limit. Keep the remaining joint income, DTI and verification fields because they have training observations. The notebooks list the observed correlations and every exclusion with its reason. [EDA](../notebooks/01_eda.ipynb) · [Preprocessing](../notebooks/02_preprocessing.ipynb) · [Final feature dictionary](DATA_DICTIONARY.md)

## Checkpoint 3 benchmark protocol

- **Model coverage.** Decision Tree, Random Forest, AdaBoost, classic sklearn Gradient Boosting, XGBoost, LightGBM and CatBoost; PCA retaining 95% variance before Logistic Regression and Random Forest; scaled Logistic Regression as a reference baseline. No tuning search is performed in this checkpoint.
- **Chronological validation.** Fit a complete pipeline on issue years through 2014, then maximize default-class F1 on the 2015–2016 validation slice. Break exact ties by selecting the larger threshold. Refit a fresh pipeline on all training rows through 2016 and freeze the previously selected threshold for test reporting after 2016. Probability calibration can shift after refitting, so validation-optimal does not mean test-optimal.
- **Shared metrics.** Every predictive scalar metric, threshold search and confusion count uses `src/evaluate.py`. PR-AUC is average precision. Both the default threshold 0.5 and validation-selected threshold use the rule `probability >= threshold`. Rank metrics and Brier do not change with threshold.
- **Class imbalance.** Balanced weights for Decision Tree, balanced bootstrap weights for both forests, negative/positive training-count ratios for XGBoost and LightGBM, automatic balanced class weights for CatBoost, and balanced sample weights passed to AdaBoost and Gradient Boosting. Logistic Regression uses unweighted classes as the simple reference. Recompute weights on the actual fit rows, including a fallback sample. Weighted probabilities may require later calibration; report Brier rather than assuming calibration.
- **Shared preprocessing.** All ensembles, including CatBoost, use the Checkpoint 2 encoding for comparability. This does not test CatBoost's native categorical processing. Linear/PCA pipelines scale numeric columns; binary missingness flags, one-hot categories and frequency encodings retain their established scales. PCA is fitted only within each pipeline's training partition.
- **Time budget.** A separate worker process permits hard termination at 15 minutes per model attempt, including both chronological and final fits plus reporting/serialization. Retry only the model that exceeded its budget with 50,000 target-by-year stratified fit rows. Keep validation and test whole. Log fit counts, timeout cost and successful attempt wall time. `--full-data` disables fallback; increase `--max-seconds` for Checkpoint 4. No boosting algorithm is silently substituted.
- **Efficiency.** Measure complete final-pipeline fit and full-test probability prediction separately. Also log chronological-model fit/predict cost, total fit cost, overall worker wall time, time wasted on terminated attempts, and compressed complete-pipeline bytes. Use the same four-thread limit and record hardware/versions; timings are not hardware-independent.
- **Artifacts and reproducibility.** Publish one CSV row per registered model only after the complete run passes checks. Keep exact probabilities, fitted pipelines, deep parameters, environment freeze and SHA-256 hashes of inputs/source. Retain prior metrics and worker logs under the local run directory. Stop immediately above test AUC 0.85, write marginal feature-audit candidates, and investigate leakage before continuing.
- **Interpretation.** Generate model-family paragraphs directly from the measured table. Report training/test AUC gaps as evidence consistent with overfitting or drift, not a causal diagnosis. Compare both PCA pipelines with their corresponding unrotated estimators. Do not assert boosting wins unless supported by this run. All resolved-loan benchmark findings remain subject to cohort and outcome-window limitations.
