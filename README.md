# Loan Default Prediction

Team Morpheus is building a model to estimate default risk using LendingClub's historical accepted loans. Checkpoint 1 establishes the dataset, leakage controls, shared preprocessing and evaluation, and a single baseline sanity check.

## Team

| Name | Roll number | Proposed role |
| --- | --- | --- |
| Jashandeep Singh | IMT2024022 | Streamlit UI, visualization, and cost-sensitive analysis |
| Naman Jindal | BT2024203 | Data lead, EDA and preprocessing |
| Ayush Patel | BT2024171 | Models lead, Decision Tree, Random Forest, PCA, AdaBoost, and Gradient Boosting |
| Harshil Srivastav | BT2024187 | XGBoost, LightGBM, CatBoost, efficiency, and SHAP |

Everyone is expected to understand the end-to-end project for the individual viva.

## Set up

Run from the repository root using Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
```

On Windows, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` in PowerShell. On macOS, the boosting libraries may require the OpenMP runtime (`brew install libomp`).

## Download the raw CSV

1. Sign in to Kaggle and open [All Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club). The dataset slug is `wordsforthewise/lending-club`.
2. Download the accepted loans file, `accepted_2007_to_2018Q4.csv.gz`, or locate it in the dataset ZIP. Extract the ZIP first if needed. Decompress the GZIP with `gzip -dk accepted_2007_to_2018Q4.csv.gz` or an archive utility.
3. From the repository root, create the raw directory with `mkdir -p data/raw` and move the extracted CSV to `data/raw/accepted_2007_to_2018Q4.csv`. Check that the CSV is directly inside `data/raw/`.

## Regenerate the sample

```bash
python -m src.data --raw data/raw/accepted_2007_to_2018Q4.csv --out data/processed/sample.parquet
```

The command writes `sample.parquet`, `train.parquet`, and `test.parquet` in `data/processed/`. It prints the resolved, sampled, and split row counts and default rates, counts the remaining predictors, checks the leakage exclusions, and runs a single logistic regression baseline. It also generates [missingness notes](docs/MISSINGNESS_NOTES.md) and appends the baseline metrics to `results/metrics.csv`.

Use the same Kaggle file, pinned dependencies, and default command to reproduce the same row selections. Keep `target` and `issue_year` out of the predictor matrix. For each model, pass class-1 probabilities to `src.evaluate.evaluate` and record the result with `src.evaluate.append_metrics`. Time the full fit and test-set probability prediction, in seconds, on the same splits.

## Checkpoint 1 results

| Dataset | Loans | Default rate |
| --- | ---: | ---: |
| Resolved loans | 1,345,350 | 19.96% |
| Stratified sample | 250,000 | 19.97% |
| Train through 2016 | 208,070 | 19.70% |
| Test after 2016 | 41,930 | 21.29% |

The sample contains 105 predictors and zero columns from the leakage and identifier exclusion lists. The first logistic regression baseline achieved **0.7104 test ROC-AUC**. If a future run exceeds 0.85, investigate feature availability at scoring time before accepting the result. The CLI prints the strongest standalone numeric predictors as leads.

All resolved rows had distinct loan IDs. The borrower identifier was blank for every resolved row, so borrower uniqueness could not be verified.

## Checkpoint 2 EDA and preprocessing

With the virtual environment active and the raw CSV and sample files in place, run from the repository root.

```bash
jupyter-execute --inplace --timeout=300 notebooks/01_eda.ipynb notebooks/02_preprocessing.ipynb
python -m pytest -q
```

The EDA notebook writes eight figures to `figures/eda/`. The preprocessing notebook regenerates the fitted unscaled transformer at `models/preprocessor.joblib` and writes the ordered [feature dictionary](docs/DATA_DICTIONARY.md). Both builders produce 155 features and finite matrices from the real split.

For benchmarking, use `tree_preprocessor()` for trees and ensembles or `linear_preprocessor()` for scaled models and PCA. Fit on the training partition or each cross-validation training fold. Keep `issue_year` in the input for credit history age, pass the target separately, and use `get_feature_names(preprocessor)` to map encoded columns for SHAP and the UI. [Preprocessing decisions](docs/DECISIONS.md#checkpoint-2-preprocessing-decisions)

## Fit the model registry

With the processed Parquet files in place, run the fixed benchmark from the repository root.

```bash
python -m src.train --jobs 2
```

The training partition still ends in 2016. The benchmark fits through 2015 and holds out 2016 for model selection and threshold tuning, so the saved estimator scores validation and the post-2016 test set without having fitted on either. The registry selects its default model by 2016 ROC-AUC. Test evaluation uses class-1 probabilities and stops publication if either cohort exceeds 0.85 ROC-AUC. Preprocessing is fitted once per model family and its fit time is included in each model’s recorded training time.

The run writes local pipelines and `models/model_registry.json`, plus validation and test score Parquets in `results/`. It appends the test benchmark to `results/metrics.csv`. Keep the run outputs together when sharing model artifacts.

## Checkpoint 6 cost analysis and app

Run the notebook after fitting the model registry. It tunes the approval policies on 2016 validation, reports their later test performance, and regenerates the [Head of Risk memo](report/memo_head_of_risk.md).

```bash
jupyter-execute --inplace --timeout=300 notebooks/05_cost_sensitive.ipynb
streamlit run app/app.py
```

See the [app guide](app/README.md) for scoring, verification, and screenshot instructions.

## Repository map

| Path | Purpose |
| --- | --- |
| `data/raw/`, `data/processed/` | Local source CSV and reproducible Parquet outputs |
| `notebooks/` | EDA, preprocessing, benchmarking, and analyses |
| `src/` | Dataset preparation, preprocessing, and shared metrics |
| `tests/` | Synthetic data and pipeline tests |
| `models/`, `figures/` | Model artifacts and figures |
| `app/`, `report/` | Streamlit app and final report |
| `docs/`, `results/` | Decisions, missingness, and local metric logs |

## Checkpoint timeline

| Date in 2026 | Deliverable |
| --- | --- |
| Nov 22 | Checkpoint 1. Repository, dataset foundation, and baseline sanity check after download |
| Nov 23–24 | EDA, preprocessing, feature-time audit, and benchmark setup |
| Nov 25–26 | Run Decision Tree, Random Forest, PCA, and boosting benchmarks |
| Nov 27–28 | Complete analyses B, C, and F, integrate Streamlit, and draft the report |
| Nov 29 | Final integration, review, submission readiness, and viva rehearsal |
| Nov 30 | Buffer only. Course deadline is end of day |

See [project decisions](docs/DECISIONS.md) for the reasoning behind the dataset and evaluation design.
