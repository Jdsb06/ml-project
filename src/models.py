"""Unfitted benchmark pipelines. Each call learns preprocessing from its fit rows."""

from functools import partial

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .data import SEED
from .features import linear_preprocessor, tree_preprocessor


def _forest(n_jobs):
    return RandomForestClassifier(
        n_estimators=200, max_depth=16, min_samples_leaf=20,
        class_weight="balanced_subsample", random_state=SEED, n_jobs=n_jobs,
    )


def _build(name, y_train, *, n_jobs=4):
    labels, counts = np.unique(y_train, return_counts=True)
    if not np.array_equal(labels, [0, 1]):
        raise ValueError("Both classes 0 and 1 are required to build a model.")
    ratio = float(counts[0] / counts[1])
    estimators = {
        "decision_tree": lambda: DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=50, class_weight="balanced", random_state=SEED,
        ),
        "random_forest": lambda: _forest(n_jobs),
        "adaboost": lambda: AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),
            n_estimators=100, learning_rate=0.5, random_state=SEED,
        ),
        "gradient_boosting": lambda: GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3,
            min_samples_leaf=20, random_state=SEED,
        ),
        "xgboost": lambda: XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1, tree_method="hist",
            scale_pos_weight=ratio, eval_metric="logloss", random_state=SEED, n_jobs=n_jobs,
        ),
        "lightgbm": lambda: LGBMClassifier(
            n_estimators=200, learning_rate=0.1, num_leaves=31, min_child_samples=50,
            scale_pos_weight=ratio, random_state=SEED, n_jobs=n_jobs, verbosity=-1,
            deterministic=True, force_col_wise=True,
        ),
        "catboost": lambda: CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.1, auto_class_weights="Balanced",
            random_seed=SEED, thread_count=n_jobs, verbose=False, allow_writing_files=False,
        ),
        "logistic_baseline": lambda: LogisticRegression(max_iter=2000, random_state=SEED),
        "pca_logistic": lambda: LogisticRegression(max_iter=2000, random_state=SEED),
        "pca_random_forest": lambda: _forest(n_jobs),
    }
    scaled = name in {"logistic_baseline", "pca_logistic", "pca_random_forest"}
    steps = [("preprocessor", linear_preprocessor() if scaled else tree_preprocessor())]
    if name.startswith("pca_"):
        # Full SVD permits a variance fraction; PCA is fitted inside the pipeline.
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full", random_state=SEED)))
    steps.append(("estimator", estimators[name]()))
    return Pipeline(steps)


MODEL_NAMES = (
    "decision_tree", "random_forest", "adaboost", "gradient_boosting", "xgboost",
    "lightgbm", "catboost", "pca_logistic", "pca_random_forest", "logistic_baseline",
)
PRESCRIBED_BOOSTERS = ("adaboost", "gradient_boosting", "xgboost")
EXTRA_BOOSTERS = ("lightgbm", "catboost")
MODEL_REGISTRY = {name: partial(_build, name) for name in MODEL_NAMES}
FAMILIES = {
    **dict.fromkeys(PRESCRIBED_BOOSTERS, "Boosting"),
    **dict.fromkeys(EXTRA_BOOSTERS, "Boosting (extra)"),
    "decision_tree": "Decision Tree", "random_forest": "Random Forest",
    "pca_logistic": "PCA", "pca_random_forest": "PCA", "logistic_baseline": "Reference baseline",
}
