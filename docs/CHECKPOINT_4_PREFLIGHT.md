# Checkpoint 4 preflight — 27 November 2026

Initial local commit: `98f84543bca618e20327c38e5aff80a52c7a9ab7`.
Fetched GitHub branches over the user's configured WSL SSH connection.
`origin/checkpoint3-benchmark` matches that commit. `origin/main` ends at
`7c41fc4` and its complete tree exactly matches the original ZIP snapshot
`ba29c02`. A local merge commit, `8149716`, connects both histories on branch
`checkpoint4`, preserving the complete Checkpoint 3 tree. Nothing was pushed.

Windows Git reports a clean working tree. The ten WSL modifications were verified
byte-for-byte against committed versions after CRLF/LF normalization; they contain
no additional research changes. No local work was stashed, reset or discarded.

Existing baseline verification: **32 tests passed, 0 failed, 0 skipped**. Warnings
are the previously recorded matplotlib deprecations, LightGBM feature-name warning
and Windows Jupyter event-loop fallback. The tests include a full synthetic
notebook execution and checks of real saved probabilities against baseline metrics.

The registry contains Decision Tree, Random Forest, AdaBoost, classic Gradient
Boosting, XGBoost, LightGBM, CatBoost, PCA Logistic Regression, PCA Random Forest
and reference Logistic Regression. All ten baseline pipelines, retained test
probabilities, the executed notebook, five figures and the ten-row baseline CSV
are present. Baseline results will be preserved.

Data: the existing processed sample, train and test Parquet files are present.
Train contains 208,070 loans issued through 2016; test contains 41,930 loans from
2017–2018. The supplied source GZIP remains beside the repository. No dataset
download is needed. The cleaned files retain issue year but not issue month;
monthly metadata must be recovered from the existing raw source to divide 2016
chronologically without changing the established sample or predictor matrix.

Environment: project-local Python 3.12.5 with the pinned benchmark dependencies;
20 logical CPU cores, 16,944,848,896 bytes total physical RAM and approximately
183 GB free disk at preflight. Only approximately 1.4 GB RAM was available at the
measurement, so experiments should run sequentially with bounded estimator threads.
GPU: NVIDIA GeForce RTX 3050 Laptop, 6,144 MiB. CPU training remains the comparable
default across model families. No environment-wide upgrade is needed.

Existing offer-stage preprocessing retains lender-assigned rate/grade signals and
uses issue year only to calculate credit age. Existing limitations include resolved-
outcome selection, cohort drift, unavailable borrower identifiers, and maturity bias
for recent vintages. These limitations also apply to Checkpoint 4.
