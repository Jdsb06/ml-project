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

The course-prescribed boosters are AdaBoost, Gradient Boosting, and XGBoost. LightGBM and CatBoost are extras and participate in the same B, C, and F comparisons.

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

1. Download the accepted-loans file from [All Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (`wordsforthewise/lending-club`). Put `accepted_2007_to_2018Q4.csv.gz` or the plain `.csv` in `data/raw/`, or set `LENDINGCLUB_RAW_PATH` to its location. The CLI's `--raw` overrides the environment variable.
2. Generate the stratified 250,000-loan sample and chronological splits (208,070 loans issued through 2016 for training, 41,930 issued in 2017–2018 for testing).
   ```bash
   python -m src.data --out data/processed/sample.parquet --skip-baseline
   ```
3. Run the notebooks in separate kernels from the pinned environment.
   ```bash
   python scripts/execute_notebooks.py notebooks/01_eda.ipynb notebooks/02_preprocessing.ipynb notebooks/03_benchmarking.ipynb
   ```
   The benchmark notebook saves its new models and metrics under `.benchmark_runs/baseline-replay/`. For a full baseline comparison, use `FULL_DATA = True` and allow more time per model if needed.
4. For a new full research run, move the published results directories to backup locations or work in a disposable clone. The tuning and analysis jobs require each output directory to be empty or to belong to a compatible run.
   ```bash
   mkdir -p .checkpoint4 .checkpoint5
   mv results/checkpoint4 .checkpoint4/reference-results
   mv results/checkpoint5 .checkpoint5/reference-results
   python -m src.checkpoint4 --mode standard --jobs 2
   python -m src.checkpoint4_report
   python -m src.train --jobs 2
   python -m src.analyses
   python scripts/execute_notebooks.py notebooks/03b_hyperparameter_tuning.ipynb notebooks/04_analyses.ipynb notebooks/06_theory_demos.ipynb
   ```
5. Run the cost-sensitive notebook against the published benchmark artifacts and launch Streamlit.
   ```bash
   python scripts/execute_notebooks.py notebooks/05_cost_sensitive.ipynb
   streamlit run app/app.py
   ```

See [app/README.md](app/README.md) for UI usage, smoke tests, and screenshot instructions.

For the course alignment experiments, run `python -m src.course_experiments --jobs 2`. The output includes the entropy and Gini pruning paths and a train/test comparison of deep Random Forests and shallow XGBoost ensembles. [Theory demos](notebooks/06_theory_demos.ipynb) show the lecture derivations and check them against scikit-learn.

### Google Colab and Drive

Open the [Colab audit notebook](https://colab.research.google.com/drive/12BNhMZz9JRQjQQgdKnnZQypBT1uPJa7M) in the authorized account. Colab's host Python can differ from the pinned Python 3.12 project environment. Run the project commands with the `.venv/bin/python` executable, and use `scripts/execute_notebooks.py` so each notebook starts a fresh kernel from the same environment.

```python
import os
from google.colab import drive

drive.mount('/content/drive')
os.environ['LENDINGCLUB_RAW_PATH'] = '/content/drive/MyDrive/accepted_2007_to_2018Q4.csv.gz'
os.environ['LENDINGCLUB_CACHE_DIR'] = '/content/drive/MyDrive/morpheus_cache'
```

Run step 2 from the repository root. It reads the archive in chunks, filters to resolved loans and drops excluded fields before writing a Parquet cache. Subsequent runs reuse the cache while the source path, size, and modification time match. Sample, training, test, and 2016 issue-month files go beside `--out`. Keep the issue-month file with those splits for the temporal tuning and calibration steps. `python -m src.temporal` can recover that file for older processed datasets.

The [repository copy of the Colab notebook](notebooks/colab_audit.ipynb) includes the Drive setup, a verified Git bundle option for private repository access, the full metric comparison, and the research and app stages.

The preparation command, the benchmark's per-model timeout and fallback sample, and the tuning trial budget control different stages. For a small end-to-end execution check, use a separate clone, pass `--sample-size 50000` to data preparation, and preserve the published results for reference. Use `python -m src.tune --mode smoke` for the tuning-only check. Compare published metrics only with runs that use the complete benchmark sample and the corresponding recipe.

### Rebuild the submission PDF

On a Python 3.12 environment with Pango and HarfBuzz installed, add the optional PDF dependencies and render the Markdown report.

```bash
python -m pip install 'Markdown==3.10.2' 'WeasyPrint==68.1' 'Pillow<12'
python scripts/build_report_pdf.py
```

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
- **Analyses B, C and F.** LightGBM achieved 2.26× first-decile lift. The five leading raw groups across the 11 full-training recipes were risk grade, interest rate, term, DTI and loan amount. The efficiency results include three fresh fits per artifact on the recorded hardware. [Analysis report](docs/CHECKPOINT_5_REPORT.md)
- **Cost-sensitive lending at 10:1.** The selected calibrated model's 2016 validation cutoff (0.073790) yielded 29,999 test cost units, a 66.40% reduction from approve-all. [Policy results](results/audit/cost_policies.csv)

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
