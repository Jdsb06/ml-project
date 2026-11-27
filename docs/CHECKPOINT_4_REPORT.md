# Checkpoint 4 experimental report

Status: COMPLETE. Scientific experiments, persisted artifacts and the final test suite passed the checks below.

## Repository and baseline

Branch: checkpoint4. Initial checkpoint commit: 98f84543bca618e20327c38e5aff80a52c7a9ab7. Search provenance commit: 814971648e4693c9ddf4b1e7ec66fde620b8894f. The original Checkpoint 3 CSV remains unchanged; its SHA-256 is 174b3ed6a7781e6cac11b1e3f437df7a8069dcaf3ee1faea1a15f4c50729bc2d.

## Temporal partitions

| partition | rows | positive | negative | default_rate | first_year | last_year | row_hash_sha256 | period |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fit | 83818 | 14216 | 69602 | 0.1696 | 2007 | 2014 | f02e735c700c13964de8aed65632ea0cee5b0a3f80ac229a839a7dd68cc968cc | 2007–2014 |
| validation | 69786 | 14086 | 55700 | 0.2018 | 2015 | 2015 | a0ee58b9e03bfc0bdc00efb9d02da13728f06acac7678ecb2a64fba9c314d96c | 2015 |
| calibration | 32529 | 7244 | 25285 | 0.2227 | 2016 | 2016 | a6899e46f96e97359032d5137cffd13c43386ebc124d58505a86b9762ce70e82 | 2016 Jan–Jun |
| selection | 21937 | 5439 | 16498 | 0.2479 | 2016 | 2016 | f246635592fcb973575d761b439eedd05da861ef6456e3def5dd8207edd28e41 | 2016 Jul–Dec |
| test | 41930 | 8928 | 33002 | 0.2129 | 2017 | 2018 | ffe960ab7c79ff8fc632ecded963df52efa9907f3b373c0295ceeaebc743e881 | 2017–2018 |

Measured wall time through experiments and final tests: 7096.01 seconds. This clock includes implementation/waiting and interruptions from the first metadata-recovery run; per-trial and per-model compute timings are reported separately. Final workflow time including figures/notebook is recorded after execution in experiment_timing.json.

## Randomized search

| model | attempted | interrupted_attempts | total_attempts | successful | roc_auc | pr_auc | elapsed_seconds | train_rows | parameters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decision_tree | 10 | 0 | 10 | 10 | 0.7156 | 0.3708 | 64.2065 | 83818 | {"estimator__class_weight": "balanced", "estimator__criterion": "gini", "estimator__max_depth": 5, "estimator__max_features": null, "estimator__min_samples_leaf": 10, "estimator__min_samples_split": 10} |
| random_forest | 10 | 0 | 10 | 10 | 0.7340 | 0.4082 | 242.8304 | 83818 | {"estimator__class_weight": "balanced_subsample", "estimator__max_depth": 24, "estimator__max_features": "sqrt", "estimator__min_samples_leaf": 25, "estimator__min_samples_split": 10, "estimator__n_estimators": 100} |
| adaboost | 10 | 1 | 11 | 10 | 0.7335 | 0.4134 | 1218.2498 | 83818 | {"estimator__estimator__max_depth": 2, "estimator__learning_rate": 0.5, "estimator__n_estimators": 150} |
| gradient_boosting | 10 | 0 | 10 | 10 | 0.7374 | 0.4168 | 1209.6002 | 83818 | {"estimator__learning_rate": 0.1, "estimator__max_depth": 4, "estimator__max_features": "sqrt", "estimator__min_samples_leaf": 100, "estimator__n_estimators": 150, "estimator__subsample": 0.8} |
| xgboost | 10 | 0 | 10 | 10 | 0.7380 | 0.4190 | 79.2592 | 83818 | {"estimator__colsample_bytree": 0.6, "estimator__gamma": 0, "estimator__learning_rate": 0.03, "estimator__max_depth": 3, "estimator__min_child_weight": 15, "estimator__n_estimators": 600, "estimator__reg_alpha": 3, "estimator__reg_lambda": 10, "estimator__scale_pos_weight": 1, "estimator__subsample": 1.0} |
| lightgbm | 10 | 0 | 10 | 10 | 0.7385 | 0.4178 | 108.2962 | 83818 | {"estimator__colsample_bytree": 0.6, "estimator__learning_rate": 0.03, "estimator__max_depth": -1, "estimator__min_child_samples": 50, "estimator__n_estimators": 600, "estimator__num_leaves": 15, "estimator__reg_alpha": 3, "estimator__reg_lambda": 5, "estimator__scale_pos_weight": 1, "estimator__subsample": 1.0, "estimator__subsample_freq": 1} |
| catboost | 10 | 0 | 10 | 10 | 0.7389 | 0.4185 | 197.8986 | 83818 | {"estimator__auto_class_weights": "None", "estimator__depth": 6, "estimator__iterations": 600, "estimator__l2_leaf_reg": 1, "estimator__learning_rate": 0.03, "estimator__random_strength": 1} |
| pca_logistic | 10 | 0 | 10 | 10 | 0.7341 | 0.4108 | 60.2514 | 83818 | {"estimator__C": 0.001267425589893723, "estimator__class_weight": "balanced", "pca__n_components": 0.95} |
| pca_random_forest | 10 | 0 | 10 | 10 | 0.7288 | 0.4027 | 689.6790 | 83818 | {"estimator__class_weight": "balanced_subsample", "estimator__max_depth": 24, "estimator__max_features": 0.3, "estimator__min_samples_leaf": 25, "estimator__min_samples_split": 25, "estimator__n_estimators": 200, "pca__n_components": 0.95} |
| logistic_baseline | 10 | 0 | 10 | 10 | 0.7346 | 0.4124 | 62.1832 | 83818 | {"estimator__C": 0.0019145111285710716, "estimator__class_weight": "balanced"} |

Configured mode: standard, 10 configurations per model. The standard budget is ten and the full budget is 25. Trial zero retains baseline settings; remaining configurations are randomized. All fit rows are retained. See tuning_trials.csv for attempted configurations and tuning_failures.json for exceptions.

Failed completed attempts: 0. Interrupted attempts: 1; details and any unmeasured durations are in tuning_interruptions.json. Completed configurations were preserved and safely resumed.

## Baseline versus tuned test reporting

| model | roc_auc_baseline | roc_auc_tuned | roc_auc_change | pr_auc_baseline | pr_auc_tuned | f1_tuned | recall_tuned | brier_tuned | fit_seconds | model_bytes_tuned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decision_tree | 0.6825 | 0.6781 | -0.0044 | 0.3435 | 0.3267 | 0.4259 | 0.7248 | 0.2435 | 7.7041 | 23088 |
| random_forest | 0.7106 | 0.7098 | -0.0009 | 0.3819 | 0.3811 | 0.4423 | 0.6461 | 0.2091 | 18.4327 | 25229604 |
| adaboost | 0.7023 | 0.7117 | 0.0095 | 0.3701 | 0.3822 | 0.4428 | 0.7564 | 0.2320 | 240.7074 | 63731 |
| gradient_boosting | 0.7158 | 0.7189 | 0.0031 | 0.3909 | 0.3957 | 0.4450 | 0.7620 | 0.2361 | 37.5682 | 222129 |
| xgboost | 0.7245 | 0.7202 | -0.0043 | 0.4037 | 0.3977 | 0.1737 | 0.1039 | 0.1505 | 10.4055 | 145639 |
| lightgbm | 0.7231 | 0.7264 | 0.0034 | 0.3979 | 0.4069 | 0.1967 | 0.1206 | 0.1494 | 10.1651 | 458891 |
| catboost | 0.7247 | 0.7228 | -0.0019 | 0.4036 | 0.4010 | 0.1939 | 0.1190 | 0.1501 | 20.5047 | 406427 |
| pca_logistic | 0.7026 | 0.7079 | 0.0053 | 0.3652 | 0.3707 | 0.4437 | 0.7445 | 0.2422 | 5.8800 | 67313 |
| pca_random_forest | 0.6960 | 0.6994 | 0.0034 | 0.3635 | 0.3671 | 0.4276 | 0.5339 | 0.1989 | 206.6018 | 50516387 |
| logistic_baseline | 0.7122 | 0.7114 | -0.0007 | 0.3788 | 0.3764 | 0.4470 | 0.7388 | 0.2363 | 5.5713 | 23241 |

Every uncalibrated model is refitted on the same complete original training split. Threshold development differs from Checkpoint 3 and is explicitly recorded. Worse test scores are retained; they do not trigger retuning on test.

Test ROC-AUC improved for 5 models (adaboost, gradient_boosting, lightgbm, pca_logistic, pca_random_forest) and did not improve for 5 (decision_tree, random_forest, xgboost, catboost, logistic_baseline). The highest full-training uncalibrated test AUC is lightgbm: 0.7264, with AP 0.4069 and Brier 0.1494. The deployment choice remains lightgbm__sigmoid, chosen from independent development evidence before these test scores were calculated. Its calibrated base uses fewer fit rows, so it is not a direct calibration comparison against the full-training artifact.

## PCA findings

{
  "chosen": {
    "pca_logistic": {
      "setting": "0.99",
      "validation_roc_auc": 0.7345834921211098,
      "validation_pr_auc": 0.41208596858089025
    },
    "pca_random_forest": {
      "setting": "0.95",
      "validation_roc_auc": 0.7288441940773668,
      "validation_pr_auc": 0.40270048082479326
    },
    "catboost": {
      "setting": "0.99",
      "validation_roc_auc": 0.7342099060120811,
      "validation_pr_auc": 0.41232362122072824
    }
  },
  "variance_components": {
    "0.9": 35,
    "0.95": 45,
    "0.99": 61
  },
  "original_fit_features": 120,
  "visualization_rows": 4000,
  "selection_partition": "2015",
  "additional_model": "catboost",
  "train_sha256": "0f8c54f23648bdb54c1681da3faca5a8984a05e87b7b5c5718f786395f106603"
}

- pca_logistic: validation-selected setting 0.99, 61 components, variance 99.09%. Validation AUC 0.7346 versus matched original-feature control 0.7347 (change -0.0001); AP 0.4121 versus 0.4125. Fit 4.66s versus 3.87s; prediction 1.242s versus 1.261s. This measured result does not support an improvement for this configuration on the development cohort, without establishing a causal or universal advantage.
- pca_random_forest: validation-selected setting 0.95, 45 components, variance 95.36%. Validation AUC 0.7288 versus matched original-feature control 0.7344 (change -0.0055); AP 0.4027 versus 0.4099. Fit 1149.17s versus 28.92s; prediction 1.710s versus 0.973s. This measured result does not support an improvement for this configuration on the development cohort, without establishing a causal or universal advantage.
- catboost: validation-selected setting 0.99, 61 components, variance 99.09%. Validation AUC 0.7342 versus matched original-feature control 0.7390 (change -0.0048); AP 0.4123 versus 0.4188. Fit 11.59s versus 10.13s; prediction 0.581s versus 0.529s. This measured result does not support an improvement for this configuration on the development cohort, without establishing a causal or universal advantage.

| model | setting | components | variance | roc_auc | pr_auc | fit_seconds | inference_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pca_logistic | 2 | 2 | 0.2053 | 0.5628 | 0.2368 | 4.4551 | 1.2745 |
| pca_logistic | 5 | 5 | 0.3842 | 0.6854 | 0.3478 | 4.1650 | 1.1820 |
| pca_logistic | 10 | 10 | 0.5654 | 0.7280 | 0.4009 | 4.4142 | 1.3405 |
| pca_logistic | 20 | 20 | 0.7467 | 0.7304 | 0.4042 | 4.4933 | 1.2232 |
| pca_logistic | 50 | 50 | 0.9711 | 0.7342 | 0.4109 | 4.5486 | 1.1864 |
| pca_logistic | 0.9 | 35 | 0.9023 | 0.7319 | 0.4068 | 4.4258 | 1.2486 |
| pca_logistic | 0.95 | 45 | 0.9536 | 0.7341 | 0.4108 | 4.4922 | 1.2143 |
| pca_logistic | 0.99 | 61 | 0.9909 | 0.7346 | 0.4121 | 4.6574 | 1.2420 |
| pca_logistic | original | 120 | 1.0000 | 0.7347 | 0.4125 | 3.8713 | 1.2607 |
| pca_random_forest | 2 | 2 | 0.2053 | 0.5368 | 0.2215 | 19.9727 | 1.8880 |
| pca_random_forest | 5 | 5 | 0.3842 | 0.6824 | 0.3491 | 17.2753 | 2.0593 |
| pca_random_forest | 10 | 10 | 0.5654 | 0.7235 | 0.3974 | 32.6277 | 1.9373 |
| pca_random_forest | 20 | 20 | 0.7467 | 0.7260 | 0.3997 | 56.8753 | 1.9003 |
| pca_random_forest | 50 | 50 | 0.9711 | 0.7286 | 0.4018 | 133.8082 | 1.9630 |
| pca_random_forest | 0.9 | 35 | 0.9023 | 0.7272 | 0.4004 | 76.7071 | 1.0043 |
| pca_random_forest | 0.95 | 45 | 0.9536 | 0.7288 | 0.4027 | 1149.1674 | 1.7104 |
| pca_random_forest | 0.99 | 61 | 0.9909 | 0.7283 | 0.4017 | 75.2960 | 0.9160 |
| pca_random_forest | original | 120 | 1.0000 | 0.7344 | 0.4099 | 28.9155 | 0.9727 |
| catboost | 2 | 2 | 0.2053 | 0.5575 | 0.2352 | 4.9257 | 0.4935 |
| catboost | 5 | 5 | 0.3842 | 0.6867 | 0.3508 | 5.3244 | 0.4902 |
| catboost | 10 | 10 | 0.5654 | 0.7273 | 0.4026 | 5.7302 | 0.5043 |
| catboost | 20 | 20 | 0.7467 | 0.7300 | 0.4044 | 6.4873 | 0.4983 |
| catboost | 50 | 50 | 0.9711 | 0.7340 | 0.4107 | 9.4171 | 0.5409 |
| catboost | 0.9 | 35 | 0.9023 | 0.7326 | 0.4091 | 8.0357 | 0.5115 |
| catboost | 0.95 | 45 | 0.9536 | 0.7341 | 0.4129 | 9.0894 | 0.5124 |
| catboost | 0.99 | 61 | 0.9909 | 0.7342 | 0.4123 | 11.5933 | 0.5812 |
| catboost | original | 120 | 1.0000 | 0.7390 | 0.4188 | 10.1292 | 0.5293 |

PCA optimizes retained input variance, not separation of default outcomes. Its validation-selected dimensions and original-feature controls are compared above. Rotations alter axis-aligned tree partitions, and components complicate feature-level interpretation. Training time includes scaling and centered PCA; timings depend on estimator complexity as well as dimensionality.

## Calibration

| model_id | calibration | brier | log_loss | ece | roc_auc | pr_auc | fit_rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost__sigmoid | sigmoid | 0.1525 | 0.4706 | 0.0146 | 0.7111 | 0.3844 | 153604 |
| xgboost__isotonic | isotonic | 0.1526 | 0.4725 | 0.0146 | 0.7106 | 0.3760 | 153604 |
| lightgbm__sigmoid | sigmoid | 0.1519 | 0.4689 | 0.0121 | 0.7149 | 0.3879 | 153604 |
| lightgbm__isotonic | isotonic | 0.1521 | 0.4731 | 0.0124 | 0.7145 | 0.3795 | 153604 |
| catboost__sigmoid | sigmoid | 0.1522 | 0.4701 | 0.0126 | 0.7121 | 0.3843 | 153604 |
| catboost__isotonic | isotonic | 0.1524 | 0.4729 | 0.0126 | 0.7118 | 0.3780 | 153604 |
| catboost__calibration_reference | uncalibrated | 0.1523 | 0.4710 | 0.0219 | 0.7121 | 0.3843 | 153604 |
| lightgbm__calibration_reference | uncalibrated | 0.1520 | 0.4697 | 0.0239 | 0.7149 | 0.3879 | 153604 |
| xgboost__calibration_reference | uncalibrated | 0.1525 | 0.4714 | 0.0245 | 0.7111 | 0.3844 | 153604 |

- xgboost, matched base: uncalibrated/sigmoid/isotonic test Brier 0.152530/0.152472/0.152618; ECE 0.024493/0.014626/0.014618. Sigmoid changes AUC by -0.000000; isotonic changes it by -0.000539. These are reporting results, not a new test-based selection.
- lightgbm, matched base: uncalibrated/sigmoid/isotonic test Brier 0.152011/0.151938/0.152116; ECE 0.023922/0.012097/0.012404. Sigmoid changes AUC by +0.000000; isotonic changes it by -0.000364. These are reporting results, not a new test-based selection.
- catboost, matched base: uncalibrated/sigmoid/isotonic test Brier 0.152296/0.152219/0.152369; ECE 0.021937/0.012643/0.012590. Sigmoid changes AUC by +0.000000; isotonic changes it by -0.000305. These are reporting results, not a new test-based selection.

Calibration tables use the same base fit through 2015 for each model; they do not compare a full-2016 base against a smaller calibrated base. Mappings use Jan–Jun 2016 and are selected independently on Jul–Dec 2016. Sigmoid calibration fits a one-dimensional logistic regression to clipped logit probabilities; isotonic fits a nondecreasing probability map with out-of-range clipping. ECE uses ten fixed equal-width bins, weighted by bin count; empty bins contribute zero. Isotonic can introduce score ties and alter ranking metrics. No test score selects calibration.

## Deployment artifact

Selected model: lightgbm__sigmoid; method: sigmoid; threshold: 0.226434; artifact bytes: 455554; SHA-256: c870f55cfee3557edcd389f4df1bded1cb8e8aaf4fb7a80bc85de378fb4004c3.

| model_id | model | base_model | experiment | calibration | roc_auc | pr_auc | f1 | precision | recall | ks | brier | log_loss | ece | threshold | f1_opt | precision_opt | recall_opt | tn_default | fp_default | fn_default | tp_default | tn_opt | fp_opt | fn_opt | tp_opt | fit_seconds | base_fit_seconds | calibration_fit_seconds | inference_seconds | fit_rows | model_bytes | default_specificity | selected_deployment_model | fitting_protocol |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm__sigmoid | lightgbm | lightgbm | tuned_calibrated | sigmoid | 0.7149 | 0.3879 | 0.1984 | 0.4841 | 0.1248 | 0.3121 | 0.1519 | 0.4689 | 0.0121 | 0.2264 | 0.4474 | 0.3360 | 0.6694 | 31815 | 1187 | 7814 | 1114 | 21192 | 11810 | 2952 | 5976 | 7.4130 | 6.9643 | 0.4487 | 0.7151 | 153604 | 455554 | 0.9640 | True | Base <=2015; calibrator Jan–Jun2016; threshold Jul–Dec2016 |

## Verification and handoff

Fresh-process verification: 20 artifacts passed independent loading, class-1 mapping, finite [0,1] probabilities and prediction equivalence on five raw rows. Loading and prediction times are in inference_verification.json.

Final tests: 57 passed, 0 failed, 0 skipped, 0 errors. The preflight had 32 existing passing tests; the final suite contains 25 additional tests. The environment dependency check passed.

The registry and input schema support the later UI and explainability work. Prediction artifacts include stable row hashes, true labels, default probabilities and frozen threshold metadata. They are local and ignored by Git. The small artifact manifest gives checksums and private sharing instructions. Transfer the model directory, registry/schema, required src modules, local predictions and the processed split to teammates; do not commit loan-level data.

## Limitations

The accepted/resolved-loan sample has maturity and selection bias. All vintage comparisons are subject to temporal drift. Rate/grade are offer-stage lender signals. Calibration does not resolve selection bias or validate autonomous lending. The standard search is a bounded optimization budget, not an exhaustive search. Failed attempts and interruptions are recorded. Subsequent analyses B/C/F are not implemented by this checkpoint.

## Reproduction

```powershell
python -m src.temporal --raw ../accepted_2007_to_2018Q4.csv.gz
python -m src.checkpoint4 --mode standard
python -m src.checkpoint4_report
python -m pytest -q
```

## Team update

> Checkpoint 4 completed tuning across all ten model families, temporal PCA experiments and held-out probability calibration. Development selection chose lightgbm__sigmoid. Final pipelines and prediction artifacts are ready for Checkpoint 5, subject to the documented limitations. Nothing has been pushed; share the local artifact package and registry privately.
