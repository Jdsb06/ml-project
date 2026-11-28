# Lending policy memo

- **To** Head of Risk
- **From** Team Morpheus
- **Subject** Cost-sensitive approval on historical LendingClub loans

## Context

We selected LightGBM by 2016 validation ROC-AUC (0.7173). Models were fitted through 2015. We fixed the decision rules on 54,466 validation loans and evaluated them on 41,930 later loans. The selected model’s test ROC-AUC was 0.7110.

## Assumptions

Approving a borrower who defaults costs 10 units, reflecting potential principal and recovery losses. Declining a borrower who would repay costs one unit of foregone net margin. Correct decisions have zero incremental cost. The weights are a scenario assumption, applied uniformly across loan amounts and terms.

## Findings

Declining at a predicted default probability of 0.073501 or higher yielded 29,862 test cost units. Approve-all cost 89,280 units, so the model saved 59,418 units (66.55%). It approved 17.06% of test loans, of which 5.10% defaulted. Decline-all cost 33,002 units. The grade rule (approve A) cost 30,678 units. The fixed 0.5 and validation F1 rules cost 83,241 and 42,733 units, respectively. For LightGBM, the validation threshold moved from 0.453471 at 1:1 to 0.039019 at 20:1.

## Recommendation

Use the validation-tuned rule as the base-case benchmark for an offer-stage pilot. Review the approval volume alongside savings and estimate product-level principal loss and net margin before setting a live cutoff.

## Risks and limitations

LendingClub data cover accepted loans with resolved outcomes. The results cannot establish performance on rejected applicants. Rates and grades reflect prior underwriting. The model scores have no separate calibration pass, and probability calibration can drift. Uniform loss weights omit balance, recoveries, and loan duration. Reassess calibration and operating thresholds on a more recent cohort before deployment.
