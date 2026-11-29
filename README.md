# Loan Default Prediction

Team Morpheus's end-to-end machine learning project predicting offer-stage loan default risk on historical LendingClub accepted loans (2007–2018 Q4), complete with chronological validation, 10-model benchmarking, hyperparameter tuning, probability calibration, analyses B/C/F (visualization, efficiency, and SHAP explainability), cost-sensitive lending policy optimization, and an interactive Streamlit web application.

## Team

| Name | Roll number | Primary ownership |
| --- | --- | --- |
| Jashandeep Singh | IMT2024022 | Streamlit UI, visualization, cost-sensitive analysis, and Head of Risk memo |
| Naman Jindal | BT2024203 | Data lead: ingestion, leakage audit, EDA, and preprocessing |
| Ayush Patel | BT2024171 | Models lead: Decision Tree, Random Forest, PCA, AdaBoost, Gradient Boosting, and tuning |
| Harshil Srivastav | BT2024187 | XGBoost, LightGBM, CatBoost, efficiency analysis, and SHAP explainability |

Everyone is expected to understand the end-to-end pipeline for the individual viva. See [docs/VIVA_QA.md](docs/VIVA_QA.md) for preparation questions.

## Setup

Run from the repository root using **Python 3.12**.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. On macOS, boosting libraries may require `brew install libomp`.

## Dataset & Reproduction

1. Download [All Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (`wordsforthewise/lending-club`) from Kaggle and extract `accepted_2007_to_2018Q4.csv` into `data/raw/`.
2. Generate the stratified 250,000-loan sample and chronological splits (`2007–2016` train: 208,070 rows; `2017–2018` test: 41,930 rows):
   ```bash
   python -m src.data --raw data/raw/accepted_2007_to_2018Q4.csv --out data/processed/sample.parquet
   ```
3. Run EDA, preprocessing, and the Checkpoint 3 benchmark:
   ```bash
   jupyter-execute --inplace --timeout=300 notebooks/01_eda.ipynb notebooks/02_preprocessing.ipynb
   python scripts/run_benchmark_notebook.py
   ```
4. Run Checkpoint 4 tuning/calibration and Checkpoint 5 analyses (B, C, F):
   ```bash
   python -m src.temporal --raw data/raw/accepted_2007_to_2018Q4.csv
   python -m src.checkpoint4 --mode standard --jobs 4
   python -m src.analyses
   ```
5. Train the app registry, run the cost-sensitive analysis, and launch the Streamlit UI:
   ```bash
   python -m src.train --jobs 2
   jupyter-execute --inplace --timeout=300 notebooks/05_cost_sensitive.ipynb
   streamlit run app/app.py
   ```

See [app/README.md](app/README.md) for UI usage, smoke tests, and screenshot instructions.

## Results Summary

### Dataset & Partitions
- **Resolved loans**: 1,345,350 (19.96% default rate) | **Stratified sample (`seed=42`)**: 250,000 (19.97% default rate, 105 raw predictors $\rightarrow$ 155 encoded features).
- **Train (`2007–2016`)**: 208,070 loans (19.70% default) | **Test (`2017–2018`)**: 41,930 loans (21.29% default).

### Checkpoint 3 Baseline Benchmark (`results/metrics.csv`, Test `2017–2018`)

| Model | ROC-AUC | PR-AUC | F1 (@0.5) | KS | Brier | Final Fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | **0.7247** | 0.4036 | **0.4538** | 0.3314 | 0.2260 | 12.43 |
| XGBoost | 0.7245 | **0.4037** | 0.4518 | 0.3301 | 0.2277 | 7.11 |
| LightGBM | 0.7231 | 0.3979 | 0.4537 | **0.3320** | 0.2244 | **6.45** |
| Gradient Boosting | 0.7158 | 0.3909 | 0.4443 | 0.3184 | 0.2334 | 224.66 |
| Logistic Regression (ref) | 0.7122 | 0.3788 | 0.1925 | 0.3146 | **0.1531** | 6.56 |
| Random Forest | 0.7106 | 0.3819 | 0.4438 | 0.3067 | 0.2079 | 67.41 |
| PCA + Logistic Regression | 0.7026 | 0.3652 | 0.2158 | 0.3007 | 0.1557 | 5.87 |
| AdaBoost | 0.7023 | 0.3701 | 0.4354 | 0.2972 | 0.2345 | 118.70 |
| PCA + Random Forest | 0.6960 | 0.3635 | 0.4268 | 0.2874 | 0.2051 | 94.67 |
| Decision Tree | 0.6825 | 0.3435 | 0.4247 | 0.2732 | 0.2439 | 25.55 |

### Key Highlights (Checkpoints 4–6)
- **Tuning & Calibration**: Full-training tuned **LightGBM** reached **0.7264** test ROC-AUC (`0.4069` PR-AUC, `0.1494` Brier). Sigmoid-calibrated **`lightgbm__sigmoid`** (fitted through 2015, calibrated Jan–Jun 2016) achieved `0.7149` test ROC-AUC and cut ECE from `0.0239` to **`0.0121`**.
- **Analyses B, C, F**: First-decile lift of **2.26×** (LightGBM); fastest single-row latency **`xgboost__sigmoid`** at **77.05 ms**; consensus top-5 drivers `risk_grade`, `int_rate`, `term`, `dti`, and `home_ownership` across all 20 artifacts.
- **Cost-Sensitive Lending (10:1 ratio)**: Validation-optimal LightGBM cutoff (`0.073501`) reduced 2017–2018 portfolio cost to **29,862 units**, saving **66.55%** over approve-all (`89,280` units).

## Repository Map

| Path | Purpose |
| --- | --- |
| `src/` | Data prep (`data.py`, `temporal.py`), features (`features.py`), models (`models.py`, `benchmark.py`, `checkpoint4.py`, `train.py`), metrics (`evaluate.py`), explainability (`explain.py`), analyses (`analyses.py`, `analysis_B.py`, `analysis_C.py`, `analysis_F.py`), and cost optimization (`cost.py`) |
| `app/` | 6-tab Streamlit application (`app.py`, `utils.py`, `README.md`) |
| `notebooks/` | Executed notebooks for EDA, preprocessing, benchmarking, tuning, analyses B/C/F, and cost-sensitive lending |
| `report/` | Final project report (`report.md`, `report.pdf`), slide outline (`slides_outline.md`), and Head of Risk memo (`memo_head_of_risk.md`) |
| `docs/` | Project decisions (`DECISIONS.md`), checkpoint reports, data dictionary, missingness notes, and viva Q&A (`VIVA_QA.md`) |
| `results/`, `figures/` | Benchmark CSVs, Checkpoint 4/5 tables, and generated plots |
| `tests/` | Unit and smoke test suites (`pytest`) |
| `data/`, `models/` | Local datasets and fitted `.joblib` pipelines (gitignored) |
