# Loan Default Prediction on LendingClub

Team Morpheus estimates offer stage default risk on historical LendingClub loans and compares model quality, operating costs, and explanations in a Streamlit demo.

**IIIT Bangalore · Machine Learning course project · Submission deadline 30 November 2026**

[Final report (PDF)](report/report.pdf) · [Final benchmark](results/checkpoint4/final_metrics.csv) · [Head of Risk memo](report/memo_head_of_risk.md) · [Audit](docs/AUDIT_REPORT.md)

| Team member | Roll number | Main responsibility |
| --- | --- | --- |
| Jashandeep Singh | IMT2024022 | Streamlit and lending policy |
| Naman Jindal | BT2024203 | Data preparation and leakage audit |
| Ayush Patel | BT2024171 | Prescribed models, benchmarking, and tuning |
| Harshil Srivastav | BT2024187 | Boosting, efficiency, and explainability |

## At a glance

| Measure | Published result |
| --- | --- |
| Best prescribed model by held-out ROC-AUC | XGBoost |
| XGBoost test ROC-AUC / PR-AUC | **0.7257 / 0.4049** |
| XGBoost test KS / Brier | **0.3334 / 0.1496** |
| Stratified sample / train / test | **250,000 / 208,070 / 41,930 loans** |
| Observed default rate | **19.97%** in the sample, **21.29%** in the test cohort |

Metrics come from the [final holdout table](results/checkpoint4/final_metrics.csv). Cohort sizes and prevalence are documented in the [report](report/report.pdf) and [sample checks](results/audit/sample_distances.csv).

- The full-training LightGBM extra led overall on test ROC-AUC (**0.7264**). The development protocol selected sigmoid-calibrated LightGBM for the app and policy demo. Its test ROC-AUC was **0.7149**. [Final metrics](results/checkpoint4/final_metrics.csv)
- Risk grade and interest rate were the highest-ranked feature groups by mean grouped-permutation AUC drop. Both reflect LendingClub's offer-stage underwriting. [Explainability findings](results/checkpoint5/analysis_F/findings.md)
- At the **10:1** cost ratio, the development-selected **7.379%** cutoff reduced modeled holdout cost by **66.40%** relative to approving all offers. [Cost policies](results/audit/cost_policies.csv)

## Problem and dataset

The scoring point is a historical LendingClub **offer**, after the platform assigned a grade and rate. The [Kaggle accepted-loans archive](https://www.kaggle.com/datasets/wordsforthewise/lending-club) contains **2,260,701 rows** and **151 fields**. The study keeps **1,345,350** resolved loans, with **19.96%** defaults before sampling. `Fully Paid` maps to `0`, and `Charged Off` or `Default` maps to `1`. Active, ambiguous, and policy-exception outcomes are excluded. [Dataset audit](results/audit/dataset_checks.json)

The **250,000-loan** sample is stratified by outcome and issue year. Training uses issues through **2016** and testing starts in **2017**. This puts later originations in the holdout and exposes shifts in the origination mix and default prevalence. The archive has distinct loan IDs for the resolved records and blank `member_id` values. Repeat borrowers therefore cannot be identified. [Validation protocol](docs/VALIDATION_PROTOCOL.md)

## Pipeline

```mermaid
flowchart LR
    A["Raw archive"] --> B["Filter resolved loans and define target"]
    B --> C["Drop leakage and identifiers"]
    C --> D["Stratified sample and chronological split"]
    D --> E["Fit preprocessing on training folds"]
    E --> F["Train candidate models"]
    F --> G["Tune and select on development cohorts"]
    G --> H["Calibrate and freeze cutoffs"]
    H --> I["Evaluate holdout and run analyses"]
    I --> J["Publish verified Streamlit artifacts"]
```

## Leakage and missing values

| Excluded fields | Reason |
| --- | --- |
| `loan_status` and `issue_d` | Derive the target and chronology, then exclude the source fields. The issue year is used to engineer credit-history length. |
| Payments, principal balances, recoveries, and later credit pulls | Reveal servicing progress or events after the scoring point. |
| Hardship, repayment plan, and settlement fields | Reflect distress after issuance. |
| IDs, URLs, and free text | Can encourage memorization and give inconsistent coverage. |
| Funding, listing, disbursement, and redundant fields | Can reflect post-intake decisions or duplicate retained information. |

Numeric columns use training medians and receive a missingness indicator when training missingness exceeds **5%**. Missing categorical values are encoded as `Unknown`. Encoders, scalers, imputation, and PCA are fitted on the applicable training partition before transforming later cohorts. [Feature availability](results/audit/feature_availability.csv) · [Missingness notes](docs/MISSINGNESS_NOTES.md) · [Implementation](src/features.py)

## Models

The settings below describe the final recipes. [Exact parameters](results/checkpoint4/final_params.json) · [Course comparisons](results/course_alignment/)

| Model | Family | Role | Key settings |
| --- | --- | --- | --- |
| Logistic Regression | Linear | Baseline | Class-balanced with a tuned regularization strength |
| Decision Tree | Single tree | Prescribed | Entropy information gain and validation-selected cost-complexity pruning |
| Random Forest | Bagged trees | Prescribed | **100** trees, square-root feature sampling, balanced subsamples |
| PCA + Logistic Regression | PCA and linear | Prescribed | Standardized inputs, **99%** explained variance, class balancing |
| PCA + Random Forest | PCA and bagged trees | Prescribed | **50** components, **200** trees, balanced subsamples |
| AdaBoost | Adaptive boosting | Prescribed | Depth-**2** learners, **150** estimators, learning rate **0.5** |
| Gradient Boosting | Gradient boosting | Prescribed | Depth-**4** trees, **150** estimators, learning rate **0.1** |
| XGBoost | Regularized gradient boosting | Prescribed | Depth-**4** trees, **400** estimators, learning rate **0.05**, L1/L2 regularization |
| LightGBM | Histogram gradient boosting | Extra | **15** leaves, **600** estimators, learning rate **0.03** |
| CatBoost | Gradient boosting | Extra | Depth **6**, **600** iterations, learning rate **0.03** |
| PCA + CatBoost | PCA and gradient boosting | Extra comparator | **50** components with the selected CatBoost recipe |

The final Decision Tree maximizes entropy information gain. Its weakest-link pruning path is generated on earlier loans, with alpha selected by validation ROC-AUC before the final refit. Calibrated booster variants use sigmoid or isotonic mappings and are compared with the corresponding uncalibrated development-fit model. [Pruning evidence](results/course_alignment/pruning_validation.csv) · [Calibration methods and selection](docs/CHECKPOINT_4_REPORT.md)

## Benchmark results

All 20 artifacts use the same out-of-time holdout. The table includes 11 full-training recipes, three uncalibrated development-fit references, and six calibrated variants. PR-AUC is average precision. F1 and recall in this table use the default **0.5** cutoff. The CSV also gives results at frozen development cutoffs. [Final metrics](results/checkpoint4/final_metrics.csv) · [Baseline benchmark](results/metrics.csv)

<details open>
<summary>Full holdout table</summary>

| Artifact | ROC-AUC | PR-AUC | F1 | Recall | KS | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `decision_tree` | 0.6738 | 0.3219 | 0.4269 | 0.6902 | 0.2726 | 0.2450 |
| `random_forest` | 0.7098 | 0.3811 | 0.4423 | 0.6461 | 0.3066 | 0.2091 |
| `adaboost` | 0.7117 | 0.3822 | 0.4428 | 0.7564 | 0.3155 | 0.2320 |
| `gradient_boosting` | 0.7189 | 0.3957 | 0.4450 | 0.7620 | 0.3240 | 0.2361 |
| `xgboost` | 0.7257 | 0.4049 | 0.1857 | 0.1129 | 0.3334 | 0.1496 |
| `lightgbm` | 0.7264 | 0.4069 | 0.1967 | 0.1206 | 0.3347 | 0.1494 |
| `catboost` | 0.7225 | 0.4005 | 0.1872 | 0.1139 | 0.3273 | 0.1502 |
| `pca_logistic` | 0.7079 | 0.3707 | 0.4437 | 0.7445 | 0.3095 | 0.2422 |
| `pca_random_forest` | 0.6986 | 0.3645 | 0.4274 | 0.5374 | 0.2884 | 0.1999 |
| `logistic_baseline` | 0.7114 | 0.3764 | 0.4470 | 0.7388 | 0.3162 | 0.2363 |
| `pca_comparator` | 0.7047 | 0.3752 | 0.1836 | 0.1128 | 0.2991 | 0.1536 |
| `xgboost__sigmoid` | 0.7137 | 0.3867 | 0.1878 | 0.1154 | 0.3115 | 0.1519 |
| `xgboost__isotonic` | 0.7132 | 0.3789 | 0.1866 | 0.1145 | 0.3098 | 0.1521 |
| `lightgbm__sigmoid` | 0.7149 | 0.3879 | 0.1984 | 0.1248 | 0.3121 | 0.1519 |
| `lightgbm__isotonic` | 0.7145 | 0.3795 | 0.1987 | 0.1250 | 0.3114 | 0.1521 |
| `catboost__sigmoid` | 0.7122 | 0.3834 | 0.1915 | 0.1192 | 0.3097 | 0.1524 |
| `catboost__isotonic` | 0.7118 | 0.3761 | 0.2237 | 0.1457 | 0.3085 | 0.1525 |
| `catboost__calibration_reference` | 0.7122 | 0.3834 | 0.1435 | 0.0832 | 0.3097 | 0.1523 |
| `lightgbm__calibration_reference` | 0.7149 | 0.3879 | 0.1481 | 0.0862 | 0.3121 | 0.1520 |
| `xgboost__calibration_reference` | 0.7137 | 0.3867 | 0.1342 | 0.0771 | 0.3115 | 0.1522 |

</details>

![Held-out ROC-AUC and average precision for all 20 artifacts](figures/analysis_B/ranking_scorecard.png)

[All-model ROC curves](figures/analysis_B/roc_all_models.png) · [All-model precision–recall curves](figures/analysis_B/pr_all_models.png)

## Additional analyses

<details>
<summary>Analysis B · Visualization</summary>

The PCA projection shows substantial overlap between paid and defaulted loans. Observed default rates ranged from **6.0%** for grade A to **49.8%** for grade G. LightGBM achieved **2.26×** first-decile lift. [Findings](results/checkpoint5/analysis_B/findings.md)

![Class balance](figures/analysis_B/class_balance.png)
![Observed default rates by loan grade](figures/analysis_B/default_rate_by_grade.png)
![Observed default rates by issue year](figures/analysis_B/default_rate_by_issue_year.png)
![PCA projection colored by outcome](figures/analysis_B/pca_2d.png)
![Top-decile lift by model](figures/analysis_B/top_decile_lift.png)
![Cumulative gains curves](figures/analysis_B/gains_all_models.png)

</details>

<details>
<summary>Analysis C · Efficiency</summary>

- The warmed CatBoost calibration reference had the fastest measured single-row mean (**25.02 ms**), including input handling and prediction.
- Gradient Boosting averaged **26.18 ms** among artifacts within **0.01** ROC-AUC of the strongest artifact.
- PCA + Random Forest had the longest mean fit (**492.04 s**). Fewer columns can still mean more preprocessing work and slower tree fits. [Findings and hardware context](results/checkpoint5/analysis_C/findings.md)

![Fit time versus test ROC-AUC](figures/analysis_C/auc_vs_fit_mean_seconds.png)
![Serialized model size versus test ROC-AUC](figures/analysis_C/auc_vs_model_MB.png)
![Single-row prediction time versus test ROC-AUC](figures/analysis_C/auc_vs_single_mean_ms.png)

</details>

<details>
<summary>Analysis F · Explainability</summary>

The leading raw feature groups were grade, interest rate, term, debt-to-income ratio, and loan amount. The rank correlations compare grouped permutation importance, PDP/ICE plots describe fitted responses, and the waterfall explains one model score in probability units. Historical underwriting, correlated inputs, and the chosen comparison rows constrain the interpretation. [Findings](results/checkpoint5/analysis_F/findings.md)

![Cross-model full rank correlations](figures/analysis_F/full_rank_correlation.png)
![XGBoost partial dependence and individual conditional expectations](figures/analysis_F/effects/xgboost_pdp_ice.png)
![XGBoost grouped local waterfall for a borderline offer](figures/analysis_F/local/xgboost_borderline.png)

</details>

## Cost-sensitive lending extension

The ratio compares the cost of approving a defaulting loan with the cost of declining one that would repay. The policy declines at or above the cutoff. Cutoffs were chosen on **July–December 2016** validation and then evaluated on the later holdout.

| Approved-default : declined-paid cost | Validation-optimal default probability | Holdout cost units |
| --- | ---: | ---: |
| 10:1 | **7.379%** | 29,999 |
| 5:1 | **13.959%** | 25,795 |

[Head of Risk memo](report/memo_head_of_risk.md) · [Base policy comparison](results/audit/cost_policies.csv) · [Cost-ratio sensitivity](results/audit/cost_sensitivity.csv)

![Streamlit validation cost curve at the 10:1 ratio](docs/audit_screenshots/cost.jpg)

## Streamlit demo

| Tab | What it does |
| --- | --- |
| Predict | Scores a loan, applies the active cutoff, and can compare models on the same offer. |
| Explain | Shows a grouped Shapley waterfall for the selected offer. |
| Cost & Threshold | Adjusts loss weights and compares validation cutoffs and approval trade-offs. |
| Benchmark | Displays held-out scores, fit and inference timings, and ROC and PR curves. |
| Data Insights | Displays exploratory plots and cumulative PCA explained variance. |
| Batch | Validates an uploaded CSV, scores valid rows, and offers a prediction download. |

<details>
<summary>App screenshots</summary>

![Predict tab with its loan form and result](docs/audit_screenshots/predict.jpg)
![Explain tab with its probability waterfall](docs/audit_screenshots/explain.jpg)
![Cost and Threshold tab at the alternative cost ratio](docs/audit_screenshots/cost-five-to-one.jpg)
![Benchmark tab with test metrics](docs/audit_screenshots/benchmark.jpg)
![Data Insights tab with exploratory plots](docs/audit_screenshots/insights.jpg)
![Batch tab reporting invalid inputs](docs/audit_screenshots/batch-invalid.jpg)

</details>

## How to run

### Getting the models

Use this source checkout with the original release’s fitted model asset. GitHub’s automatic source archives on that release contain the earlier source snapshot.

Download [`models_bundle.zip`](https://github.com/Jdsb06/ml-project/releases/download/v1.0-submission/models_bundle.zip) and extract it **at the repository root**. The ZIP has a top-level `models/` directory. Load artifacts only from the team's distribution and verify their hashes against the [artifact manifest](results/checkpoint4/artifact_manifest.json). Use the pinned Python environment.

The public demo uses the ZIP’s fitted pipelines and checked-in training summaries, exact validation policy counts, and sampled holdout curves. All six tabs work after extracting the ZIP and installing the requirements. [App guide](app/README.md)

### Quick start

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run app/app.py --server.headless true
```

Open the local URL printed by Streamlit. For a quick check, score the default offer, change the cost ratio from 10:1 to 5:1, then upload and score the example CSV in Batch.

On Windows PowerShell, create the environment with your Python 3.12 interpreter. Run install and reproduction commands through `.\.venv\Scripts\python.exe`, and launch with `.\.venv\Scripts\python.exe -m streamlit run app/app.py`. See the [app guide](app/README.md) for the scoring workflow.

### Dataset & reproduction

Download the [Kaggle LendingClub dataset](https://www.kaggle.com/datasets/wordsforthewise/lending-club) and extract only `accepted_2007_to_2018Q4.csv.gz` from the download into `data/raw/`. The expected SHA-256 is `55c16f75120f897683f02e7aabcf080d0e4a20c4832feb1d592cfa941bd62a2d`, recorded in the [dataset manifest](data/processed/dataset_manifest.json). Run from the repository root in a disposable clone because replay can write new metrics and registries.

```bash
export LENDINGCLUB_RAW_PATH="$PWD/data/raw/accepted_2007_to_2018Q4.csv.gz"
export LENDINGCLUB_CACHE_DIR="$PWD/.lendingclub-cache"
python -m src.data --out data/processed/sample.parquet --skip-baseline
```

For PowerShell, use `$env:LENDINGCLUB_RAW_PATH = "$PWD\data\raw\accepted_2007_to_2018Q4.csv.gz"` and `$env:LENDINGCLUB_CACHE_DIR = "$PWD\.lendingclub-cache"`. Data preparation caches resolved loans and writes the sample, train, test, and issue-month Parquet files beside `--out`.

### Research-mode app replay

For research replication, install dependencies, extract the model bundle, and run the full-size data preparation command above. The final stage refits the development models and generates score files using the checked-in tuning evidence. The app uses the training split and both score tables when all three are present.

```bash
python -m src.checkpoint4 --mode standard --stage final --jobs 2
python -m src.train --jobs 2
python -m streamlit run app/app.py --server.headless true
```

<details>
<summary>Full research rerun</summary>

For a full retraining run, start from a fresh clone without the bundle. Preserve the published tuning and analysis outputs before running new experiments.

```bash
python scripts/execute_notebooks.py notebooks/01_eda.ipynb notebooks/02_preprocessing.ipynb notebooks/03_benchmarking.ipynb
mkdir -p .checkpoint4 .checkpoint5
mv results/checkpoint4 .checkpoint4/reference-results
mv results/checkpoint5 .checkpoint5/reference-results
python -m src.checkpoint4 --mode standard --jobs 2
python -m src.checkpoint4_report
python -m src.train --jobs 2
python -m src.analyses
python scripts/execute_notebooks.py notebooks/03b_hyperparameter_tuning.ipynb notebooks/04_analyses.ipynb notebooks/05_cost_sensitive.ipynb notebooks/06_theory_demos.ipynb
python -m pytest -q
```

For an all-rows baseline replay, set `FULL_DATA = True` in the disposable copy of the benchmarking notebook. Increase its timeout if needed and check the output's `subsampled` column before comparing metrics.

For a quick workflow check, add `--sample-size 50000` during data preparation. Use `python -m src.tune --mode smoke` for a tuning-only check. The reduced-cohort Colab run used the standard research workflow and selected different finalists. Its final tests took **302.65 seconds**, separate from training and analyses. [Colab verification](results/audit/colab_quick_verification.json)

The published full-cohort run used `--mode standard`. Use `--mode full` for a larger search budget. The recorded standard search took about **58 minutes**, and the repeated efficiency analysis took about **62 minutes** on the audit machine. Allow additional time for data preparation, model refits and the other analyses. [Tuning runtime](results/checkpoint4/runtime_summary.json) · [Analysis runtime](results/checkpoint5/stage_timing.json)

</details>

<details>
<summary>Google Colab with Drive</summary>

Open the [Colab audit notebook](https://colab.research.google.com/drive/12BNhMZz9JRQjQQgdKnnZQypBT1uPJa7M) in an authorized account or use the [repository copy](notebooks/colab_audit.ipynb). It runs the audit-branch replay and shows how to authenticate or use a Git bundle. To reproduce the submitted branch, keep the checkout on `main`, set the Drive paths below, and run the local reproduction commands from `/content/loan-default` with its virtual environment active. Start at `python -m src.data` so the shell does not replace the Drive paths.

```python
import os
from google.colab import drive

drive.mount("/content/drive")
os.environ["LENDINGCLUB_RAW_PATH"] = "/content/drive/MyDrive/accepted_2007_to_2018Q4.csv.gz"
os.environ["LENDINGCLUB_CACHE_DIR"] = "/content/drive/MyDrive/morpheus_cache"
```

</details>

Run `python -m pytest -q` for the suite and `python -m pytest -q tests/test_app_smoke.py` for app interactions with artifacts installed. Tests that need local datasets or fitted pipelines may skip in a clean clone.

### Rebuild the submission PDF

Use the [PDF build script](scripts/build_report_pdf.py) with the report's Markdown source and the optional Markdown and WeasyPrint dependencies. See the [audit log](docs/AUDIT_LOG.md) for the PDF verification evidence.

## Repository map

```text
app/        Streamlit UI, input validation, and scoring helpers
data/       Local raw and processed data paths
docs/       Audit, validation protocol, data dictionary, screenshots, and viva guides
figures/    EDA, benchmark, calibration, and analysis figures
models/     Model registry and input schema, with fitted files distributed separately
notebooks/  EDA, benchmarking, tuning, analyses, policy, and lecture demonstrations
report/     Final PDF, source report, policy memo, and slides outline
results/    Metrics, experiment records, and audit evidence
scripts/    Notebook runners, report tooling, and submission checks
src/        Data preparation, training, evaluation, and analysis
tests/      Unit and integration checks
```

| Rubric item | Evidence |
| --- | --- |
| EDA and preprocessing | [EDA notebook](notebooks/01_eda.ipynb), [preprocessing notebook](notebooks/02_preprocessing.ipynb), [feature audit](results/audit/feature_availability.csv) |
| Benchmark and prescribed algorithms | [Benchmark notebook](notebooks/03_benchmarking.ipynb), [final metrics](results/checkpoint4/final_metrics.csv), [course experiments](results/course_alignment/), [lecture demos](notebooks/06_theory_demos.ipynb) |
| Analyses B, C, and F | [Analysis notebook](notebooks/04_analyses.ipynb), [analysis report](docs/CHECKPOINT_5_REPORT.md), [figure index](docs/CHECKPOINT_5_FIGURES.md) |
| User interface | [App source](app/app.py), [app guide](app/README.md), [screenshots](docs/audit_screenshots/) |
| Cost-sensitive extension | [Policy notebook](notebooks/05_cost_sensitive.ipynb), [risk memo](report/memo_head_of_risk.md), [policy results](results/audit/cost_policies.csv) |
| Viva and presentation | [Viva Q&A](docs/VIVA_QA.md), [rehearsal guide](docs/LAST_24_HOURS.md), [slides outline](report/slides_outline.md) |

## Reproducibility and audit evidence

The project uses `random_state=42` for seeded experiments. The [audit report](docs/AUDIT_REPORT.md) and [audit results](results/audit/) document dataset identity, baseline replay, tuning differences, and holdout checks. The [final check](docs/FINAL_CHECK.md) records packaging and independent verification. The [model manifest](results/checkpoint4/artifact_manifest.json) binds the bundled final pipelines to their SHA-256 hashes.

## Limitations

- The public archive identifies loans. Borrower-level splits, duplicates, and eligibility under a one-row-per-borrower rule remain unverified.
- The chronological holdout is retrospective and restricted to accepted loans with resolved labels. In the 2018 archive cohort, 88.03% of 36-month loans and 90.01% of 60-month loans in the audit were still open. Some earlier issues also resolved after a later cohort had begun. [Status-by-year-and-term audit](results/audit/dataset_checks.json)
- `int_rate` and `grade` are assigned at the offer stage. Their predictive value depends partly on LendingClub's existing underwriting and on their availability at the intended scoring point.
- Tuning winners can vary with environment, threading, and numeric runtime. The [audit comparison](results/audit/xgboost_tuning_runtime_comparison.csv) records the observed XGBoost difference.
- The public file lacks field-level timestamps. The feature timing audit uses documented field meanings, and individual historical availability remains unverified.

## Team contributions

| Team member | Primary ownership in the report |
| --- | --- |
| Jashandeep Singh Bedi | Streamlit UI, visualization, cost-sensitive analysis, and Head of Risk memo |
| Naman Jindal | Data ingestion, leakage audit, EDA, preprocessing, and feature engineering |
| Ayush Patel | Decision Tree, Random Forest, PCA, AdaBoost, Gradient Boosting, benchmarking, and tuning |
| Harshil Srivastav | XGBoost, LightGBM, CatBoost, efficiency measurement, SHAP, and interpretability |

[Report contribution table](report/report.md#team-and-contribution-table)
