# Checkpoint 3 status — 24 November 2026

Implementation and synthetic verification are complete. **The real LendingClub
benchmark is pending data. Checkpoint 3 is not yet complete.**

The supplied GitHub ZIP contains the Checkpoint 2 source but no raw CSV or processed
Parquet data. `data/processed/` currently contains only `.gitkeep`. Therefore no real
`results/metrics.csv`, benchmark figures, or model-family interpretation has been
published. Synthetic test outputs remain in ignored temporary directories and
must not be used as course-project results.

Completed:

- Ten registry pipelines: Decision Tree, Random Forest, five boosting algorithms,
  PCA→Logistic Regression, PCA→Random Forest, and Logistic Regression reference.
- Chronological threshold selection, fresh final refits, shared evaluation at both
  thresholds, fit/predict timing, pipeline size, source/data hashes and environment capture.
- Per-model 15-minute worker limit with logged per-model sampling fallback and a
  full-data flag for Checkpoint 4.
- Comparison tables/bar chart, all-model ROC/PR curves, confusion-matrix figures,
  and family paragraphs generated automatically from a successful real run.
- Executable benchmark notebook and project-local kernel launcher.
- Final validation: **28 tests passed, 1 skipped**; dependency check passed. Every
  notebook cell executed successfully with explicitly synthetic temporary inputs.
  The skipped check requires a real benchmark summary.
- Test warnings were library deprecations, the LightGBM array/feature-name warning,
  and the Windows Jupyter event-loop fallback. They did not fail the checks.

Required next input: place the real Checkpoint 1 `train.parquet` and `test.parquet`
in `data/processed/`. `sample.parquet` is useful but is not required for this runner.
Alternatively provide the real accepted-loans CSV and regenerate the split with
the existing `src.data` command in the README.

Then run from the repository root:

```powershell
.\.venv\Scripts\python scripts/run_benchmark_notebook.py
.\.venv\Scripts\python -m pytest -q
```

Inspect the actual scores, convergence warnings, training/test gaps and sampled
models; investigate any leakage stop. Commit the resulting real CSV, figures,
executed notebook, run manifest and interpretation, and update this status. Do not
push. The source ZIP had no Git history, so the initial local commit is a source
snapshot; reconcile with the upstream history before any later push.

Suggested team message:

> Checkpoint 3 code is ready: all ten pipelines, time-based validation, shared
> metrics, plots and runtime tracking. The notebook passes an end-to-end synthetic
> check. Please send the real Checkpoint 1 train.parquet and test.parquet so we can
> run and commit the actual benchmark. No project scores have been reported yet.
