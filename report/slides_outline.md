# Presentation Slide Outline — Loan Default Prediction (Team Morpheus)

**Total Duration:** 10 minutes (4 speakers × ~2.5 minutes each)  
**Target:** 14 slides

---

## 10-Minute Speaking Split

| Segment | Slides | Speaker | Time | Focus |
| --- | --- | --- | --- | --- |
| **Part 1: Problem, Data & Preprocessing** | Slides 1–4 | **Naman Jindal** | 2:30 | Business problem, LendingClub dataset, leakage audit, missingness & chronological split |
| **Part 2: Models, Tuning & Benchmark** | Slides 5–8 | **Ayush Patel** | 2:30 | Prescribed models, PCA findings, benchmark and calibration |
| **Part 3: Analyses B, C & F (SHAP)** | Slides 9–11 | **Harshil Srivastav** | 2:30 | Class overlap & lift (B), efficiency Pareto (C), SHAP & ablation (F) |
| **Part 4: Cost-Sensitive Policy, UI & Conclusion** | Slides 12–14 | **Jashandeep Singh** | 2:30 | 10:1 cost optimization, Head of Risk memo, live Streamlit demo & ethics/limits |

---

## Slide-by-Slide Outline

### Slide 1 — Title & Team Overview *(Naman, 0:25)*
- **Title:** Loan Default Prediction on Historical LendingClub Loans
- **Talking Points:** Team Morpheus (4 members), Topic 5 problem statement (offer-stage default risk), end-to-end pipeline from raw CSV to interactive UI.
- **Visual:** Clean title slide with team table.

### Slide 2 — Dataset, Target & Sampling Justification *(Naman, 0:40)*
- **Talking Points:** 1,345,350 resolved loans (`Fully Paid` = 0, `Charged Off`/`Default` = 1; `Current`/`Late` dropped). Stratified sample of **250,000** loans (`seed=42`, 19.97% default rate) across 2007–2018; 105 raw predictors $\rightarrow$ 155 encoded features.
- **Figure:** `figures/eda/01_cohort_outcomes.png`

### Slide 3 — Leakage Audit & Informative Missingness *(Naman, 0:45)*
- **Talking Points:** Drop servicing and recovery columns such as `recoveries`, `total_pymnt`, and `out_prncp`. The 12 `sec_app_*` fields have no observed training values. Eligible numeric fields receive a binary indicator when training missingness exceeds 5%. [Feature timing audit](../results/audit/feature_availability.csv)
- **Figure:** `figures/eda/06_missingness_by_column.png`

### Slide 4 — Feature Engineering & Chronological Split *(Naman, 0:40)*
- **Talking Points:** Offer-stage transforms (`risk_grade_ordinal`, `fico_average`, `log_annual_inc`, `credit_history_years`). Strict out-of-time split: Train 2007–2016 (`208,070` loans, 19.70% default) $\rightarrow$ Test 2017–2018 (`41,930` loans, 21.29% default).
- **Figure:** `figures/eda/02_segment_default_rates.png`

### Slide 5 — Prescribed Model Families & Protocol *(Ayush, 0:40)*
- **Talking Points:** The prescribed boosters are AdaBoost, Gradient Boosting and XGBoost. LightGBM and CatBoost are extras. The Decision Tree chooses entropy pruning alpha on 2015 validation. Random Forest, PCA and Logistic complete the comparison.
- **Figure:** `figures/course_alignment/decision_tree_pruning.png`

### Slide 6 — Benchmark Results (Checkpoint 3 & 4) *(Ayush, 0:45)*
- **Talking Points:** Checkpoint 3: CatBoost `0.7247`, XGBoost `0.7245`, LightGBM `0.7231` vs. DT `0.6825` and RF `0.7106`. Checkpoint 4 tuned full-training LightGBM reaches **`0.7264`** ROC-AUC (`0.4069` PR-AUC, `0.1494` Brier).
- **Figures:** `figures/benchmark/roc_curves.png` and `figures/course_alignment/bagging_vs_boosting.png`. At 150 trees, highlight the measured train–test gap for Random Forest at depth 20 and XGBoost at depth 4.

### Slide 7 — Why PCA Did Not Improve Performance *(Ayush, 0:30)*
- **Talking Points:** 57/155 components retain 95.25% variance, but PCA drops Logistic (`0.7122` $\rightarrow$ `0.7026`) and Random Forest (`0.7106` $\rightarrow$ `0.6960`). PCA preserves variance, not default separation, and rotates axis-aligned tree splits.
- **Figure:** `figures/checkpoint4/pca/roc_auc_by_components.png`

### Slide 8 — Probability Calibration (`lightgbm__sigmoid`) *(Ayush, 0:35)*
- **Talking Points:** Weighted models rank well but overstate probabilities. Sigmoid fits on Jan–Jun 2016 and is selected on Jul–Dec 2016. On 2017–2018 test it reduces matched-base LightGBM ECE from `0.0239` to `0.0121` (`0.7149` test AUC, frozen development F1 cutoff `0.2264`).
- **Figure:** `figures/checkpoint4/calibration/lightgbm.png`

### Slide 9 — Analysis B: Class Overlap & Top-Decile Lift *(Harshil, 0:50)*
- PCA and t-SNE projections show heavy overlap (silhouettes −0.0099 and −0.0014). Default rates rise from 6.02% at Grade A to 49.80% at Grade G. LightGBM captures 22.6% of all defaults in the riskiest 10% of loans, giving 2.26× lift.
- **Figure:** `figures/analysis_B/top_decile_lift.png` (and `figures/analysis_B/pca_2d.png`)

### Slide 10 — Analysis C: Efficiency & Pareto Trade-offs *(Harshil, 0:45)*
- Explain the 60 fresh fits, warmed latency and process memory. LightGBM took 26.00 s per fit (0.46 MB) and `catboost__calibration_reference` had the fastest observed single-row mean (25.02 ms). `pca_random_forest` averaged 492.04 s per fit on this host.
- **Figure:** `figures/analysis_C/auc_vs_fit_mean_seconds.png`

### Slide 11 — Analysis F: Explainability (SHAP & Ablation) *(Harshil, 0:55)*
- The leading raw groups are risk grade, rate, term, DTI and loan amount. Removing lender offer signals in the controlled LightGBM refit changed 2016 development AUC by −0.0034. All 60 local Shapley waterfalls reconstruct probability within $10^{-6}$.
- **Figure:** `figures/analysis_F/shap/lightgbm_beeswarm.png`

### Slide 12 — Cost-Sensitive Lending Policy (10:1 Ratio) *(Jashandeep, 0:55)*
- **Talking Points:** The default-to-missed-margin ratio is 10:1. The selected calibrated model's late-2016 validation cutoff is 0.073790. It yields 29,999 test cost units, a 66.40% reduction from approve-all (89,280). The grade rule costs 30,678 and the fixed 0.50 rule costs 79,327. [Policy results](../results/audit/cost_policies.csv)
- **Figure:** Cost-curve / sensitivity plot from `notebooks/05_cost_sensitive.ipynb` (or Streamlit Cost & Threshold screenshot).

### Slide 13 — Live Streamlit Application (`app/app.py`) *(Jashandeep, 0:55)*
- **Talking Points:** Walk through the 6 tabs: `Predict` (single loan offer), `Explain` (SHAP waterfall), `Cost & Threshold` (live 1:1–20:1 slider), `Benchmark`, `Data Insights`, and `Batch` (up to 10,000 CSV rows).
- **Visual:** Screenshots from `Predict`, `Explain`, and `Cost & Threshold` tabs.

### Slide 14 — Limitations, Ethics & Conclusion *(Jashandeep, 0:40)*
- Cover accepted-loan selection, blank borrower IDs, the eventual-label limit on historical simulation, geographic proxy risk and the uniform cost assumption.
- **Visual:** Concise 4-bullet summary card.
