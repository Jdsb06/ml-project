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

Use the same Kaggle file, pinned dependencies, and default command to reproduce the same row selections. Keep `target` separate from predictors. The Checkpoint 1 baseline omits `issue_year`; the Checkpoint 2/3 pipelines receive it for credit-age engineering and remove it from the final matrix. For each model, pass class-1 probabilities to `src.evaluate.evaluate` and record the result with `src.evaluate.append_metrics`. Time the full fit and test-set probability prediction, in seconds, on the same splits.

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

## Checkpoint 3 benchmark

Use the real Checkpoint 1 `train.parquet` and `test.parquet` in `data/processed/`.
The GitHub ZIP excludes these local data files. On 24 November 2026 the supplied
`accepted_2007_to_2018Q4.csv.gz` was used to regenerate the split. The raw checksum,
sample counts and preparation settings are recorded in
[dataset_manifest.json](data/processed/dataset_manifest.json).

The loader reads GZIP directly. To reproduce preparation with the source file
beside this extracted repository:

```powershell
.\.venv\Scripts\python -m src.data --raw ..\accepted_2007_to_2018Q4.csv.gz --out data/processed/sample.parquet --skip-baseline
```

`--skip-baseline` prepares the data without running the old Checkpoint 1 test-set
baseline or appending it to the ten-model benchmark summary.

The real Checkpoint 3 run is complete: all ten models used the full training
partition and the notebook ran end to end. See the
[measured comparison and checks](docs/CHECKPOINT3_STATUS.md),
[full metrics CSV](results/metrics.csv), and
[model-family interpretation](docs/BENCHMARK.md). The CSV includes both thresholds,
both confusion matrices, prediction times and pipeline sizes. The fitted pipelines
and retained probabilities are local artifacts; the source, report, figures,
executed notebook and run metadata are committed without pushing.

From the repository root on Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-benchmark.txt
.\.venv\Scripts\python -m pip check
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python scripts/run_benchmark_notebook.py
```

The last command executes and saves every cell of `notebooks/03_benchmarking.ipynb`
with the current Python environment. It creates its Jupyter kernel configuration
inside the project. Alternatively, run the training CLI without executing the notebook:

```powershell
.\.venv\Scripts\python -m src.benchmark
```

The registry in `src/models.py` contains Decision Tree, Random Forest, AdaBoost,
classic sklearn Gradient Boosting, XGBoost, LightGBM, CatBoost, PCA→Logistic Regression,
PCA→Random Forest, and a scaled Logistic Regression reference baseline. Both PCA
pipelines retain at least 95% of training variance. The classic Gradient Boosting
algorithm is retained; HistGradientBoosting is not substituted.

Threshold selection fits through 2014 and validates on 2015–2016, then refits on
all training loans through 2016 with the threshold frozen. Final reports use loans
after 2016. Pass `issue_year` into the pipeline for credit-age engineering; the
preprocessor removes it from the final model matrix. Never pass the target as a predictor.

Outputs after a successful real-data run:

| Path | Contents |
| --- | --- |
| `results/metrics.csv` | Exactly ten rows; all shared metrics at 0.5, validation thresholds, F1/precision/recall at those thresholds, both confusion matrices, timings, pipeline bytes and training counts |
| `figures/benchmark/` | Comparison CSV/Markdown/table image/bar chart, combined ROC and PR curves, all confusion matrices |
| `docs/BENCHMARK.md` | Family interpretations generated from the measured results, runtime exceptions and warnings |
| `results/benchmark_run.json` | Data/source hashes, versions, split protocol, hardware, parameters and run metadata |
| `results/benchmark_environment.txt` | Exact installed environment for the run |
| `models/benchmark/` | Compressed fitted pipelines and their complete parameter records (local, ignored by Git) |
| `results/predictions/` | Exact test labels/probabilities for later analyses (local, ignored by Git) |
| `.benchmark_runs/` | Per-attempt logs, failed-run diagnostics, previous metrics and intermediate artifacts (local, ignored by Git) |

Each full-data model attempt has a 900-second wall-clock budget, covering threshold
fit, final refit, prediction and serialization. Only a timed-out model retries
with a cap of 50,000 target-by-year stratified training rows; validation/test rows
are never sampled. The summary records sample counts and wasted timeout cost.
Any other exception stops the benchmark and leaves the prior summary intact.
A test AUC above 0.85 stops immediately and writes a feature audit for investigation.

For Checkpoint 4, disable fallback and allow a longer attempt when necessary:

```powershell
.\.venv\Scripts\python -m src.benchmark --full-data --max-seconds 7200
```

Or set `FULL_DATA=True` and `MAX_SECONDS=7200` in the notebook. A fresh run replaces
the summary instead of accumulating duplicate model rows; the previous CSV is
archived in the new local run directory. Avoid concurrent benchmark runs to the
same output root. Pipeline sizes use joblib compression level 3 and timings use
four threads by default; compare efficiency on the same hardware and environment.

Tests use explicitly synthetic temporary data to verify every pipeline, chronological
threshold selection, timeout fallback, serialization, and full notebook execution.
Those smoke-test measurements are never copied into the project benchmark outputs.
The real-results completeness check skips until a real `results/metrics.csv` exists.

The downloaded ZIP has no Git history. This local checkout starts with a snapshot
commit of the supplied source, followed by separate implementation commits. Nothing
is pushed; reconcile these changes with the original repository history before a
future push.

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
