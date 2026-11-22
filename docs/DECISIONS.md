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
