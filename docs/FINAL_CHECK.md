# Final submission check

Team Morpheus · 30 November 2026

## Merge and integrity

| Check | Result | Evidence |
| --- | --- | --- |
| Backup and safe merge | PASS | Backup tag `backup-before-final-merge` pins `4a624c2d95b1168a4cafc9110840aaa0364f0d2d`. Audit tip `4dc7e2c7e791d60dece5e904aef83a6fbca92372` merged as `1df79e1d29a02ec0b0e71090e4b748de088c817e` and pushed normally. |
| Clean checkout and audit versions | PASS | The working copy already had untracked model and processed-data folders. The merge used a clean sibling clone. Immediately after the merge, `results/`, `report/` and `docs/` matched the audit tip. |
| Raw data, model binaries and size | PASS | Tracked artifact and introduced history scans found no raw archives, processed Parquet or fitted model binaries. The largest tracked blob at the audit tip was `notebooks/03b_hyperparameter_tuning.ipynb` at 4,830,670 bytes. |
| Secret patterns | PASS | No matches for common GitHub, AWS, Slack, Google and private-key formats in the tracked tree or the core credential patterns in audit-added history. |
| Fresh GitHub clone and PDF | PASS | Cloned merged `main` from GitHub and confirmed `report/report.pdf` exists. |

## Pre-submission checks

| Check | Result | Evidence |
| --- | --- | --- |
| TODO, FIXME, INSERT and lorem | PASS | No actionable drafting markers found in tracked prose or source. |
| Placeholder and absolute path review | PASS | The audit discusses historical placeholders. The README has the intentional model-link marker `<<MODELS_LINK>>`. The original Windows paths in `results/benchmark_run.json` and captured output in `notebooks/03_benchmarking.ipynb` record an earlier run. They were retained as provenance. Colab's `/content/drive/…` paths are required setup values. |
| Relative links, images and Markdown fragments | PASS | Rechecked with `python scripts/check_markdown_links.py` after the README rewrite. All 532 relative destinations across 19 Markdown files resolved. |
| PDF and cover | PASS | Extracted all 18 pages with pypdf. The cover has every team name and roll number from the project report. No drafting markers appeared in extracted text. |
| PDF numerical spot-check | PASS | Compared five values below with the final metrics CSV at the PDF's precision. |
| Fresh requirements installation | PASS | `pip install -r requirements.txt` completed in a fresh Python 3.12.16 environment. `pip check` reported no broken requirements. |
| Import app | PASS | `python -c "import app.app"` imported successfully. Streamlit emitted its usual cache warnings outside a running server. |
| Clean-clone pytest | PASS | 70 passed and 29 artifact-dependent tests skipped in the fresh GitHub clone. The first run was blocked by the sandbox's IPython configuration path. Redirecting IPython and Jupyter configuration into Downloads resolved it. |
| README | PASS | Includes the full holdout table, source links, B/C/F figures, app screenshots, setup, and recorded limitations. |
| Fitted model bundle | PASS | All 20 bundled models match the checked-in byte counts and SHA-256 digests. The model registry, schema, verified app registry, and final model sidecars are included. The local SHA-256 inventory also lists the older root-level binaries. |
| Fitted bundle holdout scoring | PASS | Loaded all 20 bundled models and reproduced all six README metrics per model to the displayed precision on the checksum-matching local holdout. The largest absolute metric difference was approximately 2.75 × 10⁻⁷. |
| Cost-policy replay | PASS | The bundled sigmoid LightGBM reproduced the 10:1 and 5:1 validation cutoffs and held-out costs recorded in [the sensitivity table](../results/audit/cost_sensitivity.csv). |
| Headless Streamlit | PASS | From the fresh replay checkout, with the model ZIP and matching local app inputs restored, health returned HTTP 200 before and after a 20-second wait. The server log showed no traceback. |
| App smoke tests with restored inputs | PASS | Rebuilt the validation and test score tables from the matching local processed splits. The replay selected the same sigmoid LightGBM as the audit. All seven app tests passed, including scoring and explanation across the final artifacts, cutoff controls, and batch download. |
| Published results, figures and report | PASS | The corresponding file trees match the audit branch. |
| Submission archive and release tag | PASS | The source ZIP records the tagged commit. The archive excludes data and model directories and generated caches. The model ZIP and per-file hashes are supplied separately. |
| Memo PDF | SKIP | Pandoc was unavailable. The Markdown memo is included. |

| PDF spot-check | Published value | PDF page |
| --- | ---: | ---: |
| XGBoost test ROC-AUC | 0.7257 | 10 |
| LightGBM test ROC-AUC | 0.7264 | 10 |
| LightGBM test PR-AUC | 0.4069 | 10 |
| LightGBM test Brier | 0.1494 | 10 |
| Sigmoid LightGBM test ROC-AUC | 0.7149 | 10 |

[Final metrics CSV](../results/checkpoint4/final_metrics.csv) · [Submission report PDF](../report/report.pdf) · [Artifact manifest](../results/checkpoint4/artifact_manifest.json)

## Submission checklist

- [x] Push the backup tag and merge the audit branch into `main`.
- [x] Check the report cover, PDF values, links, dependency installation and app import.
- [x] Rewrite the README and verify fitted artifact hashes.
- [x] Complete clean-clone and app verification.
- [x] Prepare the submission folder and tag the exact submitted commit `v1.0-submission`.
- [ ] Upload `models_bundle.zip` to the release for `v1.0-submission` or to Drive, then replace `<<MODELS_LINK>>` in the README and `SUBMISSION_LINKS.txt`.
- [ ] Confirm the graders can open the repository, Colab notebook and model download with the intended permissions.
- [ ] Confirm the TA's ruling on whether this archive's distinct loan IDs satisfy the borrower-granularity requirement, then submit the requested links and files.
