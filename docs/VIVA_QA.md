# Viva Preparation Guide — Loan Default Prediction (Team Morpheus)

This document contains **42 core viva questions** with concise model answers grounded in our repository, plus **cross-member questions** so every team member can explain all parts of the pipeline.

---

## 1. Problem, Dataset & Target Definition

1. **What business problem are we solving, and at what decision point?**  
   We predict the probability that an approved LendingClub loan applicant will default (`Charged Off` or `Default`) at the **offer stage** (when loan terms, rate, and grade are known, before post-issuance servicing begins).

2. **Why did we use LendingClub instead of a smaller benchmark dataset like German Credit?**  
   Topic 5 requires a genuine lender dataset with at least 100,000 borrowers and 50+ features. This archive has 1,345,350 distinct resolved loans and 105 raw candidate predictors. The borrower requirement is unverified because the archive leaves member IDs blank on resolved loans. [Source audit](../results/audit/dataset_checks.json)

3. **How is the target variable defined, and why did we drop `Current` and `Late` loans?**  
   `Fully Paid` maps to `0`, and `Charged Off` or `Default` maps to `1`. Excluding unresolved loans avoids labeling them as paid. It also selects loans that had already resolved by the archive snapshot, so the sample can favor different terms or vintages. [Source audit](../results/audit/dataset_checks.json)

4. **Why did we sample 250,000 rows instead of using all 1.345M rows?**  
   Sampling limits the cost of repeated model fits, PCA experiments, and explanations. Our 250,000-loan sample uses seed 42 and stratifies by target and issue year. The default rate is 19.96% in the resolved pool and 19.97% in the sample. [Dataset manifest](../data/processed/dataset_manifest.json)

5. **Why couldn't we verify borrower uniqueness across loans?**  
   Every resolved row had a unique `id`, but `member_id` was completely blank in the source CSV. Thus, repeat borrowers across multiple loans cannot be ruled out.

6. **What is the 0.85 ROC-AUC leakage guardrail?**

   The project uses 0.85 as a review trigger. An unexpectedly strong score warrants investigating feature timestamps, target construction and cohort boundaries. A score below the trigger still requires those checks. [Benchmark guard](../src/benchmark.py), [final experiment guard](../src/checkpoint4.py)

---

## 2. Leakage, Missingness & Chronological Splitting

7. **Give three examples of leakage columns we dropped and why.**  
   - `recoveries` / `collection_recovery_fee`: only exist after a loan defaults.  
   - `total_pymnt` / `last_pymnt_amnt`: record post-origination repayment history.  
   - `out_prncp` / `last_fico_range_high`: reflect post-issuance principal balance and later credit pulls.

8. **Why did we drop `funded_amnt`, `installment`, and `num_sats` in preprocessing?**  
   `funded_amnt` and `funded_amnt_inv` nearly duplicate `loan_amnt`; `installment` is a deterministic function of principal, term, and rate; `num_sats` duplicates `open_acc` with lower coverage.

9. **Why were `sec_app_*` columns dropped even though they are valid application fields?**  
   The through-2015 training sample for the offer-stage reference has no observed values for these fields, so that preprocessor drops them. The through-2016 refit has some observations and applies its own training-only feature rules. [Field availability](../results/audit/feature_availability.csv)

10. **Why is missingness informative in LendingClub, and how did we handle it?**  
    Missingness can reflect an absent event, unavailable bureau history, or a reporting change. The archive cannot distinguish those mechanisms for an individual loan. We estimate numeric medians on training rows and add binary indicators for numeric columns with more than 5% missingness in training. Categorical missing values map to `"Unknown"`. [Preprocessing decisions](DECISIONS.md)

11. **Why did we use a chronological split (train $\le 2016$, test $> 2016$) instead of a random 80/20 split?**  
    A random split mixes LendingClub underwriting policies and economic periods across the train and test sets. A chronological split measures performance on a later origination cohort of resolved loans. The label-timing audit shows why eventual outcomes cannot be treated as labels known at each historical cutoff. [Source audit](../results/audit/dataset_checks.json)

12. **How does Checkpoint 4 partition the 208,070 training rows without leaking test data?**  
    - `2007–2014` (83,818 rows): base model fitting & hyperparameter search.  
    - `2015` (69,786 rows): tuning validation & PCA selection.  
    - `Jan–Jun 2016` (32,529 rows): probability calibration (Sigmoid / Isotonic).  
    - `Jul–Dec 2016` (21,937 rows): final model and threshold selection.  
    The `2017–2018` test set (41,930 rows) is used for evaluation and post-selection diagnostics. Model and threshold selection use development rows. [Validation protocol](VALIDATION_PROTOCOL.md)

13. **Why did we apply `log1p` to `annual_inc` and midpoint averaging to FICO?**  
    `annual_inc` has an extreme right tail; `log1p` compresses skewness while keeping `0` valid. `fico_range_low` and `fico_range_high` are redundant 4-point band endpoints, so their midpoint `fico_average` preserves score magnitude without collinearity.

14. **How do we prevent data leakage during preprocessing and PCA?**  
    All medians, missingness thresholds, `StandardScaler` statistics, frequency-encoding maps, and PCA projections are wrapped inside scikit-learn `Pipeline`s and fitted **only** on the training partition (or inside each CV fold).

---

## 3. Algorithms & Modeling

15. **How does a Decision Tree split nodes, and why does it overfit?**  
    The course-aligned tree maximizes entropy information gain. For a numeric feature, candidate splits place the threshold between sorted distinct values. A fully grown tree can isolate noisy rows. The unpruned entropy tree reached 1.0000 train AUC and 0.5503 test AUC. Cost-complexity pruning selected on 2015 improved test AUC to 0.6738. The historical Checkpoint 3 tree uses Gini. [Pruning comparison](../results/course_alignment/pruning_test.csv)

16. **What is Bagging, and how does Random Forest improve on a single Decision Tree?**  
    Bagging trains many trees on bootstrap resamples of the training data and averages predictions to reduce variance. Random Forest adds random feature subsampling (`max_features="sqrt"`) at each split to decorrelate trees, raising test AUC from `0.6825` to `0.7106` (Checkpoint 3).

17. **Why did Random Forest have a large train–test AUC gap (+0.1409) in Checkpoint 3?**  
    The baseline forest reached 0.8515 train AUC and 0.7106 test AUC. Flexible trees can fit training-specific patterns, and the later cohort has a different distribution. The gap measures both effects together. [Baseline metrics](../results/metrics.csv)

18. **Compare Bagging vs. Boosting.**  
    Bagging can train trees in parallel on independent bootstrap draws and reduces variance by averaging partially correlated predictions. Boosting builds an additive ensemble sequentially to lower its objective. It can reduce bias, and the variance depends on depth, shrinkage, subsampling and the data.

19. **How does AdaBoost differ from Gradient Boosting?**  
    AdaBoost reweights misclassified training examples after each round and combines weak learners by weighted vote. Gradient Boosting fits each new tree to the **negative gradient** (pseudo-residuals) of a differentiable loss function (binomial log-loss).

20. **Why did the baseline Gradient Boosting fit take 224.66 seconds while LightGBM took 6.45 seconds?**

    Gradient Boosting builds its trees sequentially with exact split search. LightGBM bins continuous values and parallelizes work inside its tree fitting. The comparison also includes the configured depths, estimator counts and hardware, so the baseline timings apply to those measured recipes. [Checkpoint 3 measurements](../results/metrics.csv)

21. **What makes XGBoost, LightGBM, and CatBoost different from each other?**  
    - **XGBoost** uses histogram splits, gradient and curvature information, and explicit L1/L2 leaf regularization in this benchmark.
    - **LightGBM**: Leaf-wise (best-first) growth with histogram binning, very fast on large tabular datasets.  
    - **CatBoost**: Symmetric (oblivious) trees where all nodes at a given depth share the same feature and threshold, reducing overfitting.

22. **Why did we use PCA, and why did PCA hurt AUC in both Logistic Regression and Random Forest?**  
    PCA projects correlated predictors onto orthogonal directions of maximum **input variance** (`57/155` components for 95.25% variance in Checkpoint 3). Because PCA is unsupervised, it can discard low-variance directions that carry default signal, and rotating axes makes axis-aligned tree splits less effective (`pca_random_forest` dropped from `0.7106` to `0.6960`).

23. **Why did `pca_random_forest` take longer to fit (94.67s) than `random_forest` (67.41s) even with fewer features (57 vs. 155)?**  
    PCA adds a fitting and transformation step. Dense component values can also increase the number of candidate thresholds relative to the original binary indicators. The measured comparison includes both effects. [Baseline metrics](../results/metrics.csv)

24. **Why did we include an unweighted `logistic_baseline`?**  
    It serves as a fast, well-calibrated linear benchmark (`0.7122` test ROC-AUC, `0.1531` Brier) to verify whether nonlinear ensembles and PCA actually add value.

---

## 4. Evaluation Metrics & Calibration

25. **Why does accuracy mislead on this dataset?**  
    Predicting every test loan as paid would be correct 78.71% of the time and catch zero actual defaults. Average precision and default-class recall show that failure. [Test class balance](../results/checkpoint5/analysis_B/class_balance.csv)

26. **What is the difference between ROC-AUC and average precision, and why report both?**

    ROC-AUC measures how often a default receives a higher score than a paid loan, with half credit for ties. Average precision summarizes precision as recall rises. Precision depends directly on default prevalence, making average precision useful for judging how many flagged loans truly default. The project records average precision in the `pr_auc` field. [Shared evaluator](../src/evaluate.py)

27. **What is the KS statistic in credit scoring?**  
    Kolmogorov–Smirnov (KS) is $\max_t |\text{TPR}(t) - \text{FPR}(t)|$, measuring the maximum separation between the cumulative score distributions of defaulters and non-defaulters. LightGBM achieved `0.3320` in Checkpoint 3.

28. **What do Brier score and ECE measure?**  
    - **Brier score**: Mean squared error of predicted probabilities, $\frac{1}{N}\sum (p_i - y_i)^2$ (lower is better; measures both discrimination and calibration).  
    - **ECE (Expected Calibration Error)**: Weighted average absolute gap between predicted probability and observed default frequency across 10 equal-width bins.

29. **Why did weighted CatBoost in Checkpoint 3 have higher ROC-AUC (0.7247) than Logistic Regression (0.7122) but worse Brier (0.2260 vs. 0.1531)?**

    The measurements show stronger ranking but larger probability error for the weighted CatBoost recipe. Giving defaults more weight changes the training objective and can move scores away from the unweighted default probability. A monotone recalibration can improve Brier while preserving rank. Class weighting during fitting can also change rank. [Checkpoint 3 results](../results/metrics.csv)

30. **How did Checkpoint 4 compare calibration maps and select the demo artifact?**
    We fitted the sigmoid map on Jan–Jun 2016 and selected it using the separate Jul–Dec 2016 cohort. On 2017–2018 test the same-base LightGBM ECE changed from `0.0239` to `0.0121` and Brier from `0.1520` to `0.1519`. Its positive-slope sigmoid preserves score ordering and existing ties. Isotonic can create ties. Test AP was `0.3879` for sigmoid and `0.3795` for isotonic.

---

## 5. Explainability, Cost-Sensitive Lending & UI

31. **Compare Permutation Importance vs. SHAP (TreeExplainer).**  
    - **Permutation importance** is model-agnostic and measures global ROC-AUC drop when a feature group is shuffled on held-out data.  
    - **SHAP** uses game-theoretic Shapley values to decompose **individual predictions** additively into feature contributions.

32. **Why did we group `grade`+`sub_grade` and `fico_range_low`+`fico_range_high` in permutation/local explanations?**  
    Permuting `grade` while holding `sub_grade` fixed creates impossible combinations (e.g., `grade=A`, `sub_grade=G5`). Grouping correlated sources keeps perturbations coherent.

33. **What did the offer-signal ablation show?**  
    Jointly permuting offer signals reduced test AUC by 0.0379–0.1450 across artifacts. Refitting LightGBM without rate, grade and verification fields moved 2016 selection AUC from 0.6998 to 0.6964. The smaller refit difference is consistent with remaining credit fields carrying overlapping information.

34. **Which groups ranked highest by global permutation importance?**
    Across the 11 full-training recipes, the highest mean grouped-permutation AUC drops were for risk grade, interest rate, term, DTI and loan amount. [Grouped permutation results](../results/checkpoint5/analysis_F/permutation_summary.csv)

35. **How does cost-sensitive thresholding work, and why is 0.50 suboptimal?**  
    At a 10:1 cost ratio, the theoretical cutoff is 1/11 for perfectly calibrated probabilities and the stated uniform costs. The empirical cutoff from late-2016 validation was 0.073790 for the sigmoid-calibrated deployment model. Its test cost was 29,999 units versus 79,327 at 0.50 and 89,280 under approve-all. [Policy results](../results/audit/cost_policies.csv)

36. **How does the optimal threshold change as the cost ratio varies from 1:1 to 20:1?**  
    In the measured grid, the selected model's threshold moved from 0.523699 at 1:1 to 0.040977 at 20:1. The higher relative cost of an approved default favors a lower cutoff. [Sensitivity table](../results/audit/cost_sensitivity.csv)

37. **Why is our Streamlit app structured around `models/app_model_registry.json` and 6 tabs?**  
    The app registry projects the final benchmark registry into a format the cost notebook and UI share. It points to the same fitted model files and pairs each model with verified test scores and independent development scores for threshold selection. The tabs cover single-loan scoring, explanation, thresholding, benchmarking, EDA/PCA, and batch scoring. [Registry publisher](../src/train.py)

38. **How does the Explain tab handle PCA pipelines?**  
    The app's grouped Shapley calculation perturbs raw feature groups and runs the fitted pipeline for each hybrid row. PCA and calibration stay inside the prediction function when present. The base probability plus grouped contributions reconstructs the displayed probability. [Explanation implementation](../src/explain.py)

---

## 6. Limitations, Ethics & Design Decisions

39. **What is "reject inference" bias in our dataset?**  
    LendingClub only records outcomes for **approved** loans. Applicants who were rejected never received a loan, so we cannot verify how the model behaves on the full applicant population.

40. **What fairness risks arise from `zip_code`, `addr_state`, and `annual_inc`?**  
    Frequency-encoded `zip_code` and `addr_state` can act as geographic proxies for race or socioeconomic status (redlining risk). Production credit models require disparate-impact testing and regulatory review before using location features.

41. **Can we use our PDP/ICE or SHAP plots as financial advice to tell a borrower "increase income by X to get approved"?**  
    No. Both SHAP and PDP/ICE describe the **fitted statistical function**, not causal effects; changing one correlated feature while holding others fixed can produce unrealistic profiles.

42. **What are the limitations of the 10:1 unit cost model?**  
    It treats every loan's loss and margin as identical, ignoring loan amount (`loan_amnt`), interest rate, term length, and partial recoveries.

---

## 7. Cross-Member Questions (What Every Member Must Know About Others' Parts)

### For Everyone to Answer About Naman's Part (Data, EDA & Preprocessing)
1. Why did we drop `Current` loans and `recoveries`, and what would happen to ROC-AUC if we kept them?
2. How does `src/features.py` handle unseen categories in test/UI inputs and missing numeric values?
3. Why are `tree_preprocessor()` and `linear_preprocessor()` different?

### For Everyone to Answer About Ayush's Part (DT, RF, PCA, AdaBoost, GB & Tuning)
1. Why did `pca_random_forest` underperform plain `random_forest` in both AUC and fit time?
2. How does Checkpoint 4's 4-way chronological split (`<=2014`, `2015`, `Jan–Jun 2016`, `Jul–Dec 2016`) prevent overfitting during tuning and calibration?
3. What explains the difference between AdaBoost's repeated fit time and the pruned tree's fit time in the measured efficiency table?

### For Everyone to Answer About Harshil's Part (XGBoost, LightGBM, CatBoost, Efficiency & SHAP)
1. Why did we pick `lightgbm__sigmoid` as the Checkpoint 4 deployment model over full-training `lightgbm`?
2. How do the native Tree SHAP outputs differ from the grouped probability explanations shared by Analysis F and the UI?
3. Which models are on the measured latency/AUC Pareto frontier, and which would you pick under a tight single-row latency budget?

### For Everyone to Answer About Jashandeep's Part (Streamlit UI, Visualization & Cost-Sensitive Lending)
1. How does the app recompute the threshold when the cost ratio changes, and where do those validation scores come from?
2. How does the `Batch` tab handle a CSV that only provides `loan_amnt`, `term`, `annual_inc`, and `grade`?
3. What are the 6 tabs in `app/app.py` and how does `Cost & Threshold` control `Predict` and `Batch`?

## 8. Fifteen strict-examiner questions

1. **What does information gain measure for a discrete or continuous predictor?** It subtracts the weighted child entropies from the parent entropy. For a binary category the branch is membership. For a continuous feature we compare splits at midpoints between distinct sorted values. The toy examples calculate both cases and match scikit-learn's root splits. [Theory notebook](../notebooks/06_theory_demos.ipynb)
2. **How does effective alpha differ from the alpha we select?** At each internal node, effective alpha is the increase in leaf impurity from collapsing its subtree divided by the reduction in leaf count. The smallest effective alpha identifies the next weakest link. We evaluated fit-generated candidate steps on 2015 and selected 0.0004729621 by validation AUC. [Pruning path](../results/course_alignment/pruning_validation.csv)
3. **Does a smaller tree show that pruning helped?** Use both size and performance. Unpruned entropy reached 1.0000 train and 0.5503 test AUC with 27,272 leaves. The selected entropy tree had 20 leaves and 0.6738 test AUC. A separately tuned Gini tree reached 0.6774 with 24 leaves. We fixed the entropy criterion for lecture alignment before comparing test scores. [Pruning results](../results/course_alignment/pruning_test.csv)
4. **Walk through the first AdaBoost weight update.** For the binary lecture derivation, start weights at 1/n and fit a stump. In the final benchmark, initial weights reflect class balance and weak trees can have depth 2. Sum the weights of mistakes to get epsilon. The vote weight is half the log of correct-to-incorrect weighted odds. Multiply each weight by exp(−alpha × label × stump prediction), then renormalize. The next stump sees larger relative weights on mistakes. [Theory notebook](../notebooks/06_theory_demos.ipynb)
5. **Why does the notebook compare twice the lecture alpha with scikit-learn?** At learning rate 1 and two classes, SAMME uses full log-odds and applies the exponential multiplier only to mistakes. In general the weight is learning_rate × [log((1 − error)/error) + log(K − 1)]. Normalization cancels the common factor in the symmetric binary update. We checked the estimator errors, weights and predictions on one 800-loan training subsample. [Theory notebook](../notebooks/06_theory_demos.ipynb)
6. **What is a pseudo-residual in Gradient Boosting?** It is the negative derivative of the loss with respect to the current prediction score. For squared loss it equals y minus the prediction. For binary log loss on logits it equals y minus the current probability. The learning rate scales each tree's contribution. The toy squared-loss case uses 0.1 and shows training residuals shrinking. [Theory notebook](../notebooks/06_theory_demos.ipynb)
7. **What does XGBoost change relative to scikit-learn Gradient Boosting?** Our XGBoost uses gradients and curvature, regularized leaf weights, and histogram splits. It supports sampling features, and the final recipe uses all rows and columns at each round. The scikit-learn model fits sequential shallow trees using negative gradients with its own split and leaf-value procedure. The baseline held-out ROC-AUC values were 0.7245 and 0.7158 respectively. [Benchmark metrics](../results/metrics.csv)
8. **Why did the deeper forest overfit even after bagging?** Averaging decorrelated trees reduces variance. Deep trees still fit idiosyncrasies, especially when late cohorts differ. At 150 trees, depth-20 Random Forest achieved train/test AUC of 0.9937/0.7074. Depth-4 XGBoost reached 0.7463/0.7222 in the same sweep. [Ensemble results](../results/course_alignment/bagging_vs_boosting.csv)
9. **Why can PCA preserve variance and reduce test AUC?** Variance describes X and can be concentrated in directions unrelated to y. Rotation also makes axis-aligned tree rules harder to express. In the baseline, PCA plus Random Forest had 0.6960 test AUC versus 0.7106 for Random Forest. [Benchmark metrics](../results/metrics.csv)
10. **Could a chronological split leak future information?** Yes, through predictors unavailable at scoring or through eventual labels that had yet to mature. Here 511,724 eventually paid pre-2017 loans show a last payment in 2017 or later. Our result is an out-of-cohort evaluation on resolved loans. A historical simulation would train on outcomes known by each cutoff. [Source audit](../results/audit/dataset_checks.json)
11. **What does Brier score reveal that ROC-AUC misses?** It is the mean squared error between probability and the binary outcome. A positive monotone score transform can preserve ROC-AUC while changing Brier. The project compares calibration maps on later data and also reports ECE and reliability plots. [Calibration metrics](../results/checkpoint4/calibration_metrics.csv)
12. **Does a strong grade or rate automatically prove leakage?** No. The 2016 raw screen gives rate 0.690342 AUC and subgrade 0.690264. These are lender offer signals available for the defined offer-stage use case. An application-stage system would have to omit those signals or prove when they become available. [Raw feature screen](../results/audit/univariate_auc_2016.csv)
13. **How do you distinguish SHAP from a causal effect?** SHAP allocates a model's probability difference relative to reference loans. The perturbation can combine fields in ways that do not occur together. We group linked grade and FICO fields, verify additivity, and use the attribution to describe the model. [Additivity checks](../results/checkpoint5/analysis_F/local_additivity_checks.csv)
14. **Why can the policy threshold differ from 1/11 at a 10:1 ratio?** The analytical cutoff is 1/11 with correctly calibrated probabilities and uniform scenario costs. The empirical cutoff minimizes observed errors on the independent late-2016 validation cohort. Model calibration error, finite data and cohort drift can move the empirical optimum. The 2017–2018 comparison reports the outcome of using that frozen policy. [Policy implementation](../src/cost.py)
15. **What would you do first with another week?** Seek trustworthy borrower IDs and exact outcome-availability dates. Then use borrower-disjoint point-in-time cohorts and a fixed horizon. Verify borrower-level eligibility, repeat calibration checks by year and loan term, and measure subgroup and geographic performance. [Source audit](../results/audit/dataset_checks.json)
