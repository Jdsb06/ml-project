# Lending policy memo

- **To** Head of Risk
- **From** Team Morpheus
- **Subject** Cost-sensitive approval on historical LendingClub loans

## Context

We used the benchmark's selected deployment model, lightgbm  sigmoid (extra) (sigmoid). Its base fits use loans through 2015. We fixed the decision rules on 21,937 validation loans from July–December 2016 and evaluated them on 41,930 later loans. The model’s validation and test ROC-AUC were 0.6998 and 0.7149.

## Assumptions

Approving a borrower who defaults costs 10 units, reflecting potential principal and recovery losses. Declining a borrower who would repay costs one unit of foregone net margin. Correct decisions have zero incremental cost. The weights are a scenario assumption, applied uniformly across loan amounts and terms.

## Findings

Declining at a predicted default probability of 0.073790 or higher yielded 29,999 test cost units. Approve-all cost 89,280 units, so the model saved 59,281 units (66.40%). It approved 13.33% of test loans, of which 4.21% defaulted. Decline-all cost 33,002 units. The grade rule (approve A) cost 30,678 units. The fixed 0.5 and validation F1 rules cost 79,327 and 41,330 units, respectively. For lightgbm  sigmoid (extra), the validation threshold moved from 0.523699 at 1:1 to 0.040977 at 20:1.

## Recommendation

Use the validation-tuned rule as the base-case benchmark for an offer-stage pilot. Review the approval volume alongside savings and estimate product-level principal loss and net margin before setting a live cutoff.

## Risks and limitations

LendingClub data cover accepted loans with resolved outcomes. The results cannot establish performance on rejected applicants. Rates and grades reflect prior underwriting. Probability calibration can drift across cohorts. Uniform loss weights omit balance, recoveries, and loan duration. Reassess calibration and operating thresholds on a more recent cohort before deployment.
