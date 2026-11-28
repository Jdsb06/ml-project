# Checkpoint 5 experiment methods

The analysis scope is all 20 artifacts in the final Checkpoint 4 registry: all ten required/reference recipes, the additional PCA CatBoost comparator, six calibrated variants, and three matched uncalibrated calibration references. Earlier baseline versions remain preserved as Checkpoint 3 evidence. Their families are all represented by the final recipes.

## Frozen inputs and selection

Keep the 250,000-row sample and original chronological train/test split unchanged. Use existing aligned held-out probabilities, thresholds, model checksums and feature metadata. Never change the Checkpoint 4 deployment model, hyperparameters or thresholds in response to these test analyses. Use seed 42 throughout. Verify prediction row hashes against the current test frame before plotting. Private row identifiers and individual attribution records remain ignored by Git.

## B — Data and prediction visualization

- Describe class balance and grade/term/purpose/year default rates using the original sample. Retain counts and Wilson 95% intervals for group rates. These intervals do not account for temporal or outcome-selection bias.
- Display violin distributions with training-derived 1st/99th percentile clipping, using at most 10,000 observed values per class for rendering. Preserve unclipped quartiles and observed counts in tables.
- Reuse the training-fitted scaled preprocessor. Fit PCA on 20,000 target-stratified training rows; project a separate 10,000-row target-stratified sample from the combined original sample. Apply t-SNE to its first 50 training-fitted PCs, perplexity 30, 1,000 iterations, seed 42. This is descriptive/transductive, not predictive validation.
- For each final artifact, use the same complete later test set. Show ROC/PR, within-class probability density, ten fixed probability-bin calibration, the frozen-threshold confusion matrix, cumulative gains/decile lift and grade/year calibration. Equal-count deciles break probability ties with seeded random ordering to prevent source-order bias.

## C — Efficiency

- Run three fresh full-protocol fits per artifact in independent sequential worker processes. Full uncalibrated fits use all 208,070 original training rows. Calibrated models and their matched references fit bases through 2015 (153,604 rows); mappings use independent 2016 H1 rows. Repeat seed 42, with four estimator/BLAS CPU threads. Do not run other analysis jobs during timing.
- Use the existing complete raw-input prediction wrapper, including validation and feature engineering. Exclude a warm-up. Measure ten batches of 1,000 target-stratified test rows, and 100 separate single-row calls. Record means, sample standard deviations and single-row p95. Loading time and row slicing are excluded from inference timing.
- Use the actual worker's OS peak working set on Windows, or `getrusage` peak RSS on Linux/macOS. Include interpreter/data/reference-model overhead, excluding the venv redirector/controller. This is whole-worker memory, not isolated estimator allocation. Archive and exclude the initial redirector-only pilot and the later actively sampled pilot; the latter consumed substantial controller CPU, so the final benchmark uses native counters without polling.
- Record compressed pipeline size in decimal MB, tree/node counts, configured and available observed depths, linear coefficient counts and PCA dimension. These model structures are not interchangeable parameter counts.
- Highlight non-dominated ROC-AUC/cost pairs. Any tight-latency recommendation is a post-hoc descriptive option; it does not replace development-selected deployment.

## F — Explainability

- Use one shared 2,048-row target-stratified test sample, three identical seeded row permutations per group/model, and default-class ROC-AUC drop. Keep grade/subgrade, FICO endpoints and credit-age source fields grouped. Preserve negative drops. Jointly permute rate/grade/verification signals in an additional stress test, explicitly distinct from refit ablation.
- Compare common raw-group ranks across all models. In the top-15 Spearman table, ranks below 15 are tied at 16; also provide full-rank correlation. The consensus five effect features average only the 11 full-training recipes, so calibrated duplicates do not dominate selection.
- Plot native tree importance or signed coefficients in actual encoded/component coordinates. Do not project PCA importance back to original features or compare coefficients with differing scales as universal importance.
- Apply TreeExplainer on 256 shared stratified test rows for the 15 supported direct-tree artifacts. Verify numerical additivity against base probability for DT/RF, or raw log-odds for supported boosters. Calibrated artifacts' base SHAP plots are labelled as below calibration. AdaBoost/PCA use grouped permutation importance.
- For every model, show five common-feature PDP/ICE views over 256 test rows, with 20 ICE curves and training-derived grids. Use coherent grade/subgrade and FICO endpoint edits. Show one-group sensitivity for three local roles.
- Select local roles separately per model: highest predicted probability among actual defaults, lowest among actual paid loans, and closest to that model's frozen threshold. Explain each final probability with eight random-order grouped marginal Shapley paths and 16 shared target-stratified training background rows through 2014. Validate additive reconstruction; retain path variation privately. These are illustrative examples, not a population performance estimate.
- Run a fixed-parameter development-only LightGBM refit ablation removing rate, grade/subgrade and verification fields. Preserve its through-2015 fit, 2016 H1 sigmoid calibration and 2016 H2 evaluation roles. No test-based selection or replacement artifact follows.

Correlated-field perturbations can create implausible hybrid borrowers. Permutation, marginal Shapley, PDP and ICE explain fitted associations, not causal effects or actionable borrower advice. Accepted/resolved-loan selection, maturity bias, offer-stage signals and temporal drift remain limitations.

References: [SHAP TreeExplainer](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html), [scikit-learn permutation importance](https://scikit-learn.org/1.6/modules/permutation_importance.html), [partial dependence and ICE](https://scikit-learn.org/1.6/modules/partial_dependence.html).
