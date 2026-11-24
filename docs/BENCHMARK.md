# Checkpoint 3: model benchmarking

All values below come from this run.

**Decision Tree.** Test ROC-AUC is 0.6825, versus training ROC-AUC 0.7231 (gap +0.0406). A positive gap is consistent with overfitting and cohort shift, rather than proving either cause alone. Depth 8 and a minimum of 50 samples per leaf constrain this interpretable baseline.

**Random Forest.** Test ROC-AUC is 0.7106, PR-AUC 0.3819, and the train/test AUC gap is +0.1409. Its AUC difference from the single tree is +0.0281. Averaging trees reduces variance, while balanced bootstrap weights emphasize defaults. The final fit takes 67.41 seconds and the saved pipeline uses 39.43 MiB.

**Boosting.** Test ROC-AUCs are catboost: 0.7247; xgboost: 0.7245; lightgbm: 0.7231; gradient_boosting: 0.7158; adaboost: 0.7023. The strongest boosting result is catboost (0.7247). Its AUC difference from Random Forest is +0.0141. Sequential corrections can capture nonlinear risk interactions efficiently; the measured differences determine whether that advantage materializes here. AdaBoost reweights errors; sklearn Gradient Boosting, XGBoost, LightGBM and CatBoost fit additive loss-reducing trees. All receive imbalance weights; CatBoost uses the shared encoded features for comparability rather than its native category handling.

**PCA.** pca_logistic retains 57/155 components/features (95.25% variance), AUC 0.7026, AUC change -0.0095 versus logistic_baseline; pca_random_forest retains 57/155 components/features (95.25% variance), AUC 0.6960, AUC change -0.0146 versus random_forest. PCA preserves variance rather than default separation, so removing low-variance directions can remove useful signal. Rotations may also make axis-aligned tree splits less effective. Numeric values are scaled; dummy variables and frequency encodings retain the Checkpoint 2 scales. The transforms add fit cost and make individual components harder to explain.

**Reference Logistic Regression.** The scaled linear baseline has test ROC-AUC 0.7122, PR-AUC 0.3788, and Brier score 0.1531. It provides a simple reference for nonlinear ensembles and the PCA comparison; it is not counted as a required rubric model.

Thresholds maximize F1 on 2015–2016 predictions from a pipeline fitted through 2014. Those thresholds are frozen before refitting on all training years through 2016. A refit may change probability calibration, so the chosen threshold need not maximize F1 for the refitted model. Neither test labels nor test metrics select thresholds or hyperparameters.

PR-AUC means average precision. Class 1 is default. Brier is lower-is-better. Class weighting can distort probability calibration; compare Brier as well as ranking scores. These resolved-loan cohorts have different outcome observation windows; results do not establish production performance on all issued loans.

## Runtime and warnings

- decision_tree: final fit 25.55s; validation fit 6.08s; test prediction 0.83s; pipeline 0.03 MiB; training rows 208070/208070; subsampled=False; timed-out attempt cost 0.00s. Warnings: none.
- random_forest: final fit 67.41s; validation fit 20.76s; test prediction 0.72s; pipeline 39.43 MiB; training rows 208070/208070; subsampled=False; timed-out attempt cost 0.00s. Warnings: none.
- adaboost: final fit 118.70s; validation fit 26.80s; test prediction 0.75s; pipeline 0.03 MiB; training rows 208070/208070; subsampled=False; timed-out attempt cost 0.00s. Warnings: none.
- gradient_boosting: final fit 224.66s; validation fit 71.70s; test prediction 0.44s; pipeline 0.09 MiB; training rows 208070/208070; subsampled=False; timed-out attempt cost 0.00s. Warnings: none.
- xgboost: final fit 7.11s; validation fit 2.46s; test prediction 0.39s; pipeline 0.10 MiB; training rows 208070/208070; subsampled=False; timed-out attempt cost 0.00s. Warnings: none.
- lightgbm: final fit 6.45s; validation fit 2.36s; test prediction 0.43s; pipeline 0.30 MiB; training rows 208070/208070; subsampled=False; timed-out attempt cost 0.00s. Warnings: UserWarning: X does not have valid feature names, but LGBMClassifier was fitted with feature names.
- catboost: final fit 12.43s; validation fit 5.72s; test prediction 0.36s; pipeline 0.24 MiB; training rows 208070/208070; subsampled=False; timed-out attempt cost 0.00s. Warnings: none.
- pca_logistic: final fit 5.87s; validation fit 1.72s; test prediction 0.39s; pipeline 0.05 MiB; training rows 208070/208070; subsampled=False; timed-out attempt cost 0.00s. Warnings: none.
- pca_random_forest: final fit 94.67s; validation fit 27.00s; test prediction 0.63s; pipeline 41.40 MiB; training rows 208070/208070; subsampled=False; timed-out attempt cost 0.00s. Warnings: none.
- logistic_baseline: final fit 6.56s; validation fit 2.01s; test prediction 0.37s; pipeline 0.02 MiB; training rows 208070/208070; subsampled=False; timed-out attempt cost 0.00s. Warnings: none.
