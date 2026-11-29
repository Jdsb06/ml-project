# Checkpoint 4 experimental report

Status: COMPLETE. Scientific experiments, persisted artifacts and the final test suite passed the checks below.

## Repository and baseline

Branch: checkpoint4. Initial checkpoint commit: 98f84543bca618e20327c38e5aff80a52c7a9ab7. Search provenance commit: 15f88d97e595d8610ac5bbbce3da0d4859e22d02. The original Checkpoint 3 CSV remains unchanged; its SHA-256 is bfd1718be51728861b452a240e13775fbccd50dedc60f0d754751ec811e0ab89.

## Temporal partitions

| partition | rows | positive | negative | default_rate | first_year | last_year | row_hash_sha256 | period |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fit | 83818 | 14216 | 69602 | 0.1696 | 2007 | 2014 | f02e735c700c13964de8aed65632ea0cee5b0a3f80ac229a839a7dd68cc968cc | 2007–2014 |
| validation | 69786 | 14086 | 55700 | 0.2018 | 2015 | 2015 | a0ee58b9e03bfc0bdc00efb9d02da13728f06acac7678ecb2a64fba9c314d96c | 2015 |
| calibration | 32529 | 7244 | 25285 | 0.2227 | 2016 | 2016 | a6899e46f96e97359032d5137cffd13c43386ebc124d58505a86b9762ce70e82 | 2016 Jan–Jun |
| selection | 21937 | 5439 | 16498 | 0.2479 | 2016 | 2016 | f246635592fcb973575d761b439eedd05da861ef6456e3def5dd8207edd28e41 | 2016 Jul–Dec |
| test | 41930 | 8928 | 33002 | 0.2129 | 2017 | 2018 | ffe960ab7c79ff8fc632ecded963df52efa9907f3b373c0295ceeaebc743e881 | 2017–2018 |

Measured wall time through experiments and final tests: 4515.59 seconds. This clock includes implementation/waiting and interruptions from the first metadata-recovery run; per-trial and per-model compute timings are reported separately. Final workflow time including figures/notebook is recorded after execution in experiment_timing.json.

## Randomized search

| model | attempted | interrupted_attempts | total_attempts | successful | roc_auc | pr_auc | elapsed_seconds | train_rows | parameters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decision_tree | 10 | 0 | 10 | 10 | 0.7143 | 0.3641 | 91.9076 | 83818 | {"estimator__ccp_alpha": 0.0004729621080437549, "estimator__class_weight": "balanced", "estimator__criterion": "entropy", "estimator__max_depth": null, "estimator__max_features": null, "estimator__max_leaf_nodes": null, "estimator__min_impurity_decrease": 0.0, "estimator__min_samples_leaf": 1, "estimator__min_samples_split": 2, "estimator__min_weight_fraction_leaf": 0.0, "estimator__monotonic_cst": null, "estimator__random_state": 42, "estimator__splitter": "best"} |
| random_forest | 10 | 0 | 10 | 10 | 0.7340 | 0.4082 | 555.5090 | 83818 | {"estimator__class_weight": "balanced_subsample", "estimator__max_depth": 24, "estimator__max_features": "sqrt", "estimator__min_samples_leaf": 25, "estimator__min_samples_split": 10, "estimator__n_estimators": 100} |
| adaboost | 10 | 1 | 11 | 10 | 0.7335 | 0.4134 | 1008.3325 | 83818 | {"estimator__estimator__max_depth": 2, "estimator__learning_rate": 0.5, "estimator__n_estimators": 150} |
| gradient_boosting | 10 | 0 | 10 | 10 | 0.7374 | 0.4168 | 576.2886 | 83818 | {"estimator__learning_rate": 0.1, "estimator__max_depth": 4, "estimator__max_features": "sqrt", "estimator__min_samples_leaf": 100, "estimator__n_estimators": 150, "estimator__subsample": 0.8} |
| xgboost | 10 | 0 | 10 | 10 | 0.7378 | 0.4167 | 46.6180 | 83818 | {"estimator__colsample_bytree": 1.0, "estimator__gamma": 1, "estimator__learning_rate": 0.05, "estimator__max_depth": 4, "estimator__min_child_weight": 15, "estimator__n_estimators": 400, "estimator__reg_alpha": 3, "estimator__reg_lambda": 10, "estimator__scale_pos_weight": 1, "estimator__subsample": 1.0} |
| lightgbm | 10 | 0 | 10 | 10 | 0.7385 | 0.4178 | 108.5877 | 83818 | {"estimator__colsample_bytree": 0.6, "estimator__learning_rate": 0.03, "estimator__max_depth": -1, "estimator__min_child_samples": 50, "estimator__n_estimators": 600, "estimator__num_leaves": 15, "estimator__reg_alpha": 3, "estimator__reg_lambda": 5, "estimator__scale_pos_weight": 1, "estimator__subsample": 1.0, "estimator__subsample_freq": 1} |
| catboost | 10 | 0 | 10 | 10 | 0.7392 | 0.4179 | 127.3866 | 83818 | {"estimator__auto_class_weights": "None", "estimator__depth": 6, "estimator__iterations": 600, "estimator__l2_leaf_reg": 1, "estimator__learning_rate": 0.03, "estimator__random_strength": 1} |
| pca_logistic | 10 | 0 | 10 | 10 | 0.7341 | 0.4108 | 29.8961 | 83818 | {"estimator__C": 0.001267425589893723, "estimator__class_weight": "balanced", "pca__n_components": 0.95} |
| pca_random_forest | 10 | 0 | 10 | 10 | 0.7285 | 0.4025 | 911.6949 | 83818 | {"estimator__class_weight": "balanced_subsample", "estimator__max_depth": 24, "estimator__max_features": 0.3, "estimator__min_samples_leaf": 25, "estimator__min_samples_split": 25, "estimator__n_estimators": 200, "pca__n_components": 0.95} |
| logistic_baseline | 10 | 0 | 10 | 10 | 0.7346 | 0.4124 | 30.0673 | 83818 | {"estimator__C": 0.0019145111285710716, "estimator__class_weight": "balanced"} |

Configured mode: standard, 10 configurations per model. The standard budget is ten and the full budget is 25. Trial zero retains baseline settings; remaining configurations are randomized. All fit rows are retained. See tuning_trials.csv for attempted configurations and tuning_failures.json for exceptions.

Failed completed attempts: 0. Interrupted attempts: 1; details and any unmeasured durations are in tuning_interruptions.json. Completed configurations were preserved and safely resumed.

## Baseline versus tuned test reporting

| model | roc_auc_baseline | roc_auc_tuned | roc_auc_change | pr_auc_baseline | pr_auc_tuned | f1_tuned | recall_tuned | brier_tuned | fit_seconds | model_bytes_tuned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decision_tree | 0.6825 | 0.6738 | -0.0088 | 0.3435 | 0.3219 | 0.4269 | 0.6902 | 0.2450 | 20.5114 | 22073 |
| random_forest | 0.7106 | 0.7098 | -0.0009 | 0.3819 | 0.3811 | 0.4423 | 0.6461 | 0.2091 | 34.5064 | 25230126 |
| adaboost | 0.7023 | 0.7117 | 0.0095 | 0.3701 | 0.3822 | 0.4428 | 0.7564 | 0.2320 | 297.0308 | 63879 |
| gradient_boosting | 0.7158 | 0.7189 | 0.0031 | 0.3909 | 0.3957 | 0.4450 | 0.7620 | 0.2361 | 43.5745 | 222192 |
| xgboost | 0.7245 | 0.7257 | 0.0012 | 0.4037 | 0.4049 | 0.1857 | 0.1129 | 0.1496 | 17.1698 | 186498 |
| lightgbm | 0.7231 | 0.7264 | 0.0034 | 0.3979 | 0.4069 | 0.1967 | 0.1206 | 0.1494 | 29.6949 | 458924 |
| catboost | 0.7247 | 0.7225 | -0.0023 | 0.4036 | 0.4005 | 0.1872 | 0.1139 | 0.1502 | 46.4397 | 406812 |
| pca_logistic | 0.7026 | 0.7079 | 0.0053 | 0.3652 | 0.3707 | 0.4437 | 0.7445 | 0.2422 | 10.6753 | 66956 |
| pca_random_forest | 0.6960 | 0.6986 | 0.0026 | 0.3635 | 0.3645 | 0.4274 | 0.5374 | 0.1999 | 356.3657 | 50660684 |
| logistic_baseline | 0.7122 | 0.7114 | -0.0007 | 0.3788 | 0.3764 | 0.4470 | 0.7388 | 0.2363 | 5.4862 | 23323 |

Every uncalibrated model is refitted on the same complete original training split. Threshold development differs from Checkpoint 3 and is explicitly recorded. Worse test scores are retained; they do not trigger retuning on test.

Test ROC-AUC improved for 6 models (adaboost, gradient_boosting, xgboost, lightgbm, pca_logistic, pca_random_forest) and did not improve for 4 (decision_tree, random_forest, catboost, logistic_baseline). The highest full-training uncalibrated test AUC is lightgbm: 0.7264, with AP 0.4069 and Brier 0.1494. The deployment choice remains lightgbm__sigmoid, chosen from independent development evidence before these test scores were calculated. Its calibrated base uses fewer fit rows, so it is not a direct calibration comparison against the full-training artifact.

## PCA findings

{
  "chosen": {
    "pca_logistic": {
      "setting": "0.99",
      "validation_roc_auc": 0.7345834972193128,
      "validation_pr_auc": 0.4120860387535197
    },
    "pca_random_forest": {
      "setting": "50",
      "validation_roc_auc": 0.7287683761535639,
      "validation_pr_auc": 0.4016973914042503
    },
    "catboost": {
      "setting": "50",
      "validation_roc_auc": 0.7341332201192419,
      "validation_pr_auc": 0.4118607924171535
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

- pca_logistic: validation-selected setting 0.99, 61 components, variance 99.09%. Validation AUC 0.7346 versus matched original-feature control 0.7347 (change -0.0001); AP 0.4121 versus 0.4125. Fit 2.81s versus 1.83s; prediction 0.535s versus 0.683s. This measured result does not support an improvement for this configuration on the development cohort, without establishing a causal or universal advantage.
- pca_random_forest: validation-selected setting 50, 50 components, variance 97.11%. Validation AUC 0.7288 versus matched original-feature control 0.7344 (change -0.0056); AP 0.4017 versus 0.4099. Fit 168.13s versus 70.90s; prediction 1.348s versus 1.853s. This measured result does not support an improvement for this configuration on the development cohort, without establishing a causal or universal advantage.
- catboost: validation-selected setting 50, 50 components, variance 97.11%. Validation AUC 0.7341 versus matched original-feature control 0.7391 (change -0.0049); AP 0.4119 versus 0.4177. Fit 17.31s versus 17.93s; prediction 0.732s versus 0.733s. This measured result does not support an improvement for this configuration on the development cohort, without establishing a causal or universal advantage.

| model | setting | components | variance | roc_auc | pr_auc | fit_seconds | inference_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pca_logistic | 2 | 2 | 0.2053 | 0.5628 | 0.2368 | 2.3360 | 0.5275 |
| pca_logistic | 5 | 5 | 0.3842 | 0.6854 | 0.3478 | 2.6082 | 0.4769 |
| pca_logistic | 10 | 10 | 0.5654 | 0.7280 | 0.4009 | 2.6212 | 0.5061 |
| pca_logistic | 20 | 20 | 0.7467 | 0.7304 | 0.4042 | 2.5541 | 0.5097 |
| pca_logistic | 50 | 50 | 0.9711 | 0.7342 | 0.4109 | 3.7673 | 0.7742 |
| pca_logistic | 0.9 | 35 | 0.9023 | 0.7319 | 0.4068 | 2.7263 | 0.7434 |
| pca_logistic | 0.95 | 45 | 0.9536 | 0.7341 | 0.4108 | 2.8724 | 0.6530 |
| pca_logistic | 0.99 | 61 | 0.9909 | 0.7346 | 0.4121 | 2.8069 | 0.5354 |
| pca_logistic | original | 120 | 1.0000 | 0.7347 | 0.4125 | 1.8333 | 0.6831 |
| pca_random_forest | 2 | 2 | 0.2053 | 0.5368 | 0.2215 | 21.2085 | 1.3720 |
| pca_random_forest | 5 | 5 | 0.3842 | 0.6821 | 0.3488 | 16.4620 | 1.5701 |
| pca_random_forest | 10 | 10 | 0.5654 | 0.7235 | 0.3975 | 31.9773 | 1.1836 |
| pca_random_forest | 20 | 20 | 0.7467 | 0.7257 | 0.3993 | 76.2073 | 1.6300 |
| pca_random_forest | 50 | 50 | 0.9711 | 0.7288 | 0.4017 | 168.1297 | 1.3478 |
| pca_random_forest | 0.9 | 35 | 0.9023 | 0.7271 | 0.3998 | 108.0590 | 1.1484 |
| pca_random_forest | 0.95 | 45 | 0.9536 | 0.7285 | 0.4025 | 139.6226 | 1.7035 |
| pca_random_forest | 0.99 | 61 | 0.9909 | 0.7282 | 0.4026 | 232.6211 | 1.6765 |
| pca_random_forest | original | 120 | 1.0000 | 0.7344 | 0.4099 | 70.8989 | 1.8527 |
| catboost | 2 | 2 | 0.2053 | 0.5580 | 0.2353 | 8.7523 | 0.6531 |
| catboost | 5 | 5 | 0.3842 | 0.6869 | 0.3520 | 7.6564 | 0.4612 |
| catboost | 10 | 10 | 0.5654 | 0.7268 | 0.4003 | 9.5595 | 0.6317 |
| catboost | 20 | 20 | 0.7467 | 0.7300 | 0.4050 | 10.8611 | 0.7526 |
| catboost | 50 | 50 | 0.9711 | 0.7341 | 0.4119 | 17.3076 | 0.7316 |
| catboost | 0.9 | 35 | 0.9023 | 0.7326 | 0.4095 | 13.7728 | 0.5153 |
| catboost | 0.95 | 45 | 0.9536 | 0.7339 | 0.4121 | 13.9648 | 0.5259 |
| catboost | 0.99 | 61 | 0.9909 | 0.7333 | 0.4116 | 17.1700 | 0.5837 |
| catboost | original | 120 | 1.0000 | 0.7391 | 0.4177 | 17.9312 | 0.7332 |

PCA optimizes retained input variance, not separation of default outcomes. Its validation-selected dimensions and original-feature controls are compared above. Rotations alter axis-aligned tree partitions, and components complicate feature-level interpretation. Training time includes scaling and centered PCA; timings depend on estimator complexity as well as dimensionality.

## Calibration

| model_id | calibration | brier | log_loss | ece | roc_auc | pr_auc | fit_rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost__sigmoid | sigmoid | 0.1519 | 0.4690 | 0.0101 | 0.7137 | 0.3867 | 153604 |
| xgboost__isotonic | isotonic | 0.1521 | 0.4711 | 0.0101 | 0.7132 | 0.3789 | 153604 |
| lightgbm__sigmoid | sigmoid | 0.1519 | 0.4689 | 0.0121 | 0.7149 | 0.3879 | 153604 |
| lightgbm__isotonic | isotonic | 0.1521 | 0.4731 | 0.0124 | 0.7145 | 0.3795 | 153604 |
| catboost__sigmoid | sigmoid | 0.1524 | 0.4704 | 0.0140 | 0.7122 | 0.3834 | 153604 |
| catboost__isotonic | isotonic | 0.1525 | 0.4748 | 0.0150 | 0.7118 | 0.3761 | 153604 |
| catboost__calibration_reference | uncalibrated | 0.1523 | 0.4708 | 0.0215 | 0.7122 | 0.3834 | 153604 |
| lightgbm__calibration_reference | uncalibrated | 0.1520 | 0.4697 | 0.0239 | 0.7149 | 0.3879 | 153604 |
| xgboost__calibration_reference | uncalibrated | 0.1522 | 0.4704 | 0.0249 | 0.7137 | 0.3867 | 153604 |

- xgboost, matched base: uncalibrated/sigmoid/isotonic test Brier 0.152191/0.151924/0.152054; ECE 0.024888/0.010096/0.010074. Sigmoid changes AUC by -0.000000; isotonic changes it by -0.000533. These are reporting results, not a new test-based selection.
- lightgbm, matched base: uncalibrated/sigmoid/isotonic test Brier 0.152011/0.151938/0.152116; ECE 0.023922/0.012097/0.012404. Sigmoid changes AUC by +0.000000; isotonic changes it by -0.000364. These are reporting results, not a new test-based selection.
- catboost, matched base: uncalibrated/sigmoid/isotonic test Brier 0.152295/0.152371/0.152489; ECE 0.021471/0.014030/0.014973. Sigmoid changes AUC by +0.000000; isotonic changes it by -0.000405. These are reporting results, not a new test-based selection.

Calibration tables use the same base fit through 2015 for each model; they do not compare a full-2016 base against a smaller calibrated base. Mappings use Jan–Jun 2016 and are selected independently on Jul–Dec 2016. Sigmoid calibration fits a one-dimensional logistic regression to clipped logit probabilities; isotonic fits a nondecreasing probability map with out-of-range clipping. ECE uses ten fixed equal-width bins, weighted by bin count; empty bins contribute zero. Isotonic can introduce score ties and alter ranking metrics. No test score selects calibration.

## Deployment artifact

Selected model: lightgbm__sigmoid; method: sigmoid; threshold: 0.226434; artifact bytes: 456093; SHA-256: 77d5c24e0589383f2b9510edbf659905fe9b92f3d93bd1f089124f139a47705c.

| model_id | model | base_model | experiment | calibration | roc_auc | pr_auc | f1 | precision | recall | ks | brier | log_loss | ece | threshold | f1_opt | precision_opt | recall_opt | tn_default | fp_default | fn_default | tp_default | tn_opt | fp_opt | fn_opt | tp_opt | fit_seconds | base_fit_seconds | calibration_fit_seconds | inference_seconds | fit_rows | model_bytes | default_specificity | selected_deployment_model | fitting_protocol |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm__sigmoid | lightgbm | lightgbm | tuned_calibrated | sigmoid | 0.7149 | 0.3879 | 0.1984 | 0.4841 | 0.1248 | 0.3121 | 0.1519 | 0.4689 | 0.0121 | 0.2264 | 0.4474 | 0.3360 | 0.6694 | 31815 | 1187 | 7814 | 1114 | 21192 | 11810 | 2952 | 5976 | 31.4319 | 30.8365 | 0.5954 | 0.9404 | 153604 | 456093 | 0.9640 | True | Base <=2015; calibrator Jan–Jun2016; threshold Jul–Dec2016 |

## Verification and handoff

Fresh-process verification: 20 artifacts passed independent loading, class-1 mapping, finite [0,1] probabilities and prediction equivalence on five raw rows. Loading and prediction times are in inference_verification.json.

Final tests: 98 passed, 0 failed, 1 skipped, 0 errors. The preflight had 32 existing passing tests; the final suite contains 67 additional tests. The environment dependency check passed.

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
