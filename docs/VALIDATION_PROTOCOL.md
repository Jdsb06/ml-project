# Checkpoint 4 temporal validation protocol

The established sample and train/test Parquet files are unchanged. Seed 42 is used
for randomized configuration sampling. No random K-fold split crosses time.

| Partition | Origination period | Rows | Default | Paid | Default rate | Purpose |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Development fit | 2007–2014 | 83,818 | 14,216 | 69,602 | 16.9606% | Fit every search pipeline |
| Tuning validation | 2015 | 69,786 | 14,086 | 55,700 | 20.1846% | Select parameters and PCA dimensions |
| Calibration | Jan–Jun 2016 | 32,529 | 7,244 | 25,285 | 22.2694% | Fit sigmoid/isotonic mappings |
| Model/threshold selection | Jul–Dec 2016 | 21,937 | 5,439 | 16,498 | 24.7937% | Compare frozen candidates and choose F1 thresholds |
| Final test | 2017–2018 | 41,930 | 8,928 | 33,002 | 21.2926% | Final reporting only |

Counts and rates are computed in results/checkpoint4/split_summary.json; the test
counts come from the preserved Checkpoint 3 split. No test score selects a parameter,
PCA dimension, calibration map, threshold or deployment model.

The original processed files retain year only. `python -m src.temporal --raw
../accepted_2007_to_2018Q4.csv.gz` recovers month metadata from the already available
source, with the original parser dtypes and exact hashes of all sampled fields.
All 54,466 sampled 2016 rows matched unambiguously. The resulting local Parquet is
metadata only and never enters a predictor matrix. Duplicate hashes and missing
matches are rejected. Partition membership is exhaustive and disjoint. Hashes
include outcomes for auditing only; hashes are never model predictors.

Each randomized trial fits a fresh existing registry pipeline through 2014, then
scores 2015. Trial zero is the Checkpoint 3 configuration as a validation reference;
remaining trials are seeded randomized configurations. Parameters are chosen by
validation ROC-AUC, with average precision breaking ties. Standard mode uses ten
configurations per model, a bounded subset of the larger full-mode search. No row
sampling is permitted for these research runs. Smoke mode is software verification
and writes separately from final results.

After parameters and PCA settings are frozen, development comparison pipelines
are fitted through 2015. For the three highest 2015 candidates, the base estimator
stays frozen while probability maps are fitted on Jan–Jun 2016. All candidate
methods are compared independently on Jul–Dec 2016. F1 thresholds use that period.
Deployment selection is declared before test reporting: candidates within 0.005
ROC-AUC of the best development candidate are ordered by Brier, then average
precision, latency and artifact size. This is a practical prespecified rule, not
a statistical equivalence claim. Criteria and selection are written before loading
the final test partition.

Uncalibrated final artifacts are freshly refitted on all original training rows
through 2016, keeping the threshold fixed. Calibrated artifacts keep their base
fit through 2015 and their independent Jan–Jun 2016 mapping. They are never refitted
on their calibration rows. Separate same-base uncalibrated artifacts support fair
calibration comparisons. Differences in training rows and threshold protocols are
explicitly recorded. Refitting can change score calibration, so a validation-selected
threshold need not improve final test F1.

The split estimates performance among accepted loans with observed final outcomes.
Recent loans, especially 60-month terms, may not have matured at the dataset cutoff.
Excluding unresolved outcomes can change both class balance and risk composition.
Default rates differ substantially across the observed cohorts; neither temporal
validation nor calibration eliminates this selection/maturity bias. Source servicing
fields remain excluded. Lender-assigned interest rate/grade signals define the
offer-stage scoring point and limit applicability to earlier applicant screening.
The artifacts do not establish suitability for autonomous real-world lending.
