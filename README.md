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

The downloaded ZIP had no Git history. This checkout started with a source snapshot.
The user subsequently pushed Checkpoint 3 to `checkpoint3-benchmark`. On 27 November
the original upstream history was joined on the local `checkpoint4` branch after
verifying that the snapshot exactly matched the upstream Checkpoint 2 tree.

## Checkpoint 4 workflow

Checkpoint 4 is complete: 100 successful tuning configurations across ten models,
27 PCA comparisons, and held-out calibration of the three development leaders.
The development-selected deployment artifact is sigmoid-calibrated LightGBM,
with a frozen threshold of 0.2264343845435313. Its held-out ROC-AUC is 0.714856,
AP 0.387894 and Brier 0.151938. The full-training uncalibrated LightGBM reaches
ROC-AUC 0.726433; its additional training rows prevent treating that difference
as a calibration effect. All 57 tests and 20 independent-process artifact checks
passed. See the [measured experimental report](docs/CHECKPOINT_4_REPORT.md).

The existing training partition is divided into through-2014 fit rows, 2015 tuning,
Jan–Jun 2016 calibration, and Jul–Dec 2016 model/threshold selection. Month metadata
is recovered from the existing raw source without changing the sample or adding
date metadata to model inputs. See [validation protocol](docs/VALIDATION_PROTOCOL.md)
and [preflight](docs/CHECKPOINT_4_PREFLIGHT.md).

```powershell
.\.venv\Scripts\python -m src.temporal --raw ..\accepted_2007_to_2018Q4.csv.gz
.\.venv\Scripts\python -m src.checkpoint4 --mode standard --jobs 4
.\.venv\Scripts\python -m src.checkpoint4_report
.\.venv\Scripts\python scripts/run_checkpoint4_notebook.py
.\.venv\Scripts\python -m pytest -q
```

Standard mode uses ten configurations per model; full mode uses 25. The separate
`python -m src.tune --mode smoke` command uses three and stores its outputs under
`results/checkpoint4_smoke/`; these are software checks, not final optimization.
The tuning CLI accepts `--models`, `--trials`, `--seed`, `--jobs`, `--output` and
`--data-dir`. Its completed records are reused only when data, estimator/split
sources and every previously attempted configuration agree. CPU models run
sequentially with bounded estimator threads to avoid oversubscription. No training
rows are silently sampled. Failed trials are retained with their errors.

Individual stages are available through `python -m src.checkpoint4 --stage tune`,
`--stage pca`, `--stage final`, `--stage verify` and `--stage audit`. The default
all-stage workflow includes the final suite audit before report generation. Search/PCA tables and final
metrics are in `results/checkpoint4/`, with figures in `figures/checkpoint4/`.
The original ten-row `results/metrics.csv` is preserved; tuned and calibrated
experiments use explicit labels in `final_metrics.csv` rather than breaking the
existing baseline schema.

The final artifact contract uses `models/model_registry.json` and
`models/input_schema.json`; binary pipelines remain local in `models/final/`.
After completing final training and verification:

```python
from src.model_loading import load_model
model = load_model()  # Development-selected deployment model; checksum verified.
probabilities = model.predict_proba(raw_input_dataframe)
```

Critical inputs are required explicitly; training-derived defaults apply to
optional values. At least one offer-stage grade/subgrade is required. Rate/grade
availability defines the offer-stage scoring point. Unknown optional categories
follow the fitted preprocessing behavior. Model wrappers retain the underlying
pipeline for later explainability, including the original base below calibration.

The local `results/checkpoint4/predictions/` files contain aligned row hashes,
labels and probabilities and are ignored by Git. `artifact_manifest.json` records
model bytes, checksums and private sharing instructions. Share those artifacts,
the registry/schema, compatible source and pinned environment with teammates;
do not commit borrower-level rows or model binaries. Archive an incompatible
previous search/cache before an explicit retraining run with a different budget or
configuration; the workflow rejects incompatible cache reuse.

Checkpoint 4 does not implement the full Checkpoint 5 analyses or UI. The maturity,
selection and temporal-drift limitations documented in the validation protocol
continue to apply.

## Checkpoint 5 analysis workflow

Checkpoint 5 completed all three analyses across 20 artifacts: 60 fresh fit
measurements, 212 figures, 60 local explanations, and 89 passing tests. See the
[experimental report](docs/CHECKPOINT_5_REPORT.md),
[complete figure list](docs/CHECKPOINT_5_FIGURES.md), and executed
[analysis notebook](notebooks/04_analyses.ipynb). Runtime measurements span
changing laptop load; consult the reported SDs and resource observations.

The B/C/F workflow covers all 20 final registry artifacts, including calibrated
variants, their matched references, and PCA pipelines. Its methodological choices
are recorded in [Checkpoint 5 methods](docs/CHECKPOINT_5_METHODS.md). Run from the
repository root with the local data and Checkpoint 4 models available:

```powershell
.\.venv\Scripts\python -m src.analyses
.\.venv\Scripts\python scripts/run_analyses_notebook.py
.\.venv\Scripts\python -m pytest -q
```

The all-stage command measures efficiency first, using three fresh fits per
artifact, then generates data/prediction visualizations and explanations.
Individual stages use `--stage efficiency`, `visualization`, `explainability`,
`audit`, `report`, or `verify`. The all-stage workflow audits coverage, runs the
final tests and checks dependencies before declaring the report complete.
Results live in `results/checkpoint5/`; figures live in
`figures/analysis_B`, `figures/analysis_C`, and `figures/analysis_F`. The generated
report, complete figure index and executed `notebooks/04_analyses.ipynb` provide
the actual findings and coverage evidence after successful execution.

The generated notebook uses the committed tables and figures. Recomputing the
experiments requires the private model/data artifacts. On another machine or
after changing dependencies, archive the existing `results/checkpoint5/` and
`.checkpoint5/` directories outside Git before starting a fresh run; do not mix
hardware timings from different runs. Baseline content verification accepts Git's
LF normalization as well as the original Windows line endings.

For the subsequent UI, final-probability explanations use raw inputs:

```python
from src.model_loading import load_model
from src.explain import explain

model = load_model()
explanation = explain(model, raw_row, background=representative_training_rows)
```

Provide a small training background for consistent comparisons. Without one,
the saved schema supplies a synthetic training median/mode reference. The return
value includes the probability, reference value, grouped contributions, path
variation and numerical additivity check. It supports the final calibrated and
PCA wrappers. Individual attribution records and row identifiers remain local
under the ignored `results/checkpoint5/private/` directory.

## Fit the model registry

With the processed Parquet files in place, run the fixed benchmark from the repository root.

```bash
python -m src.train --jobs 2
```

The training partition still ends in 2016. The benchmark fits through 2015 and holds out 2016 for model selection and threshold tuning, so the saved estimator scores validation and the post-2016 test set without having fitted on either. The registry selects its default model by 2016 ROC-AUC. Test evaluation uses class-1 probabilities and stops publication if either cohort exceeds 0.85 ROC-AUC. Preprocessing is fitted once per model family and its fit time is included in each model’s recorded training time.

The run writes local pipelines and `models/app_model_registry.json`, plus validation and test score Parquets in `results/`. It writes the app benchmark to `results/app_metrics.csv`. Keep the run outputs together when sharing model artifacts.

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
