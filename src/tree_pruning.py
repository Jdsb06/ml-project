"""Training-only candidates for lecture-aligned cost-complexity pruning."""

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .data import SEED
from .features import tree_preprocessor


def build_tree(criterion="entropy", alpha=0.0):
    return DecisionTreeClassifier(
        criterion=criterion, ccp_alpha=alpha, class_weight="balanced", random_state=SEED,
    )


def pruning_candidates(X, y, count, criterion="entropy"):
    """Keep zero and select path steps across leaf counts, excluding the root-only tree."""
    path = build_tree(criterion).cost_complexity_pruning_path(X, y)
    positive = np.unique(path.ccp_alphas[:-1])
    positive = positive[positive > 0]
    if len(positive) < count:
        return path, np.r_[0.0, positive]
    # Weakest-link steps are dense among large trees. Sample smaller trees more closely.
    remaining = np.geomspace(len(positive), 1, count - 1).round().astype(int)
    indices = len(positive) - remaining
    # Retain the declared budget when rounding produces duplicate indices.
    extra = np.setdiff1d(np.arange(len(positive)), indices)
    indices = np.sort(np.r_[np.unique(indices), extra[:count - 1 - len(np.unique(indices))]])
    return path, np.r_[0.0, positive[indices]]


def decision_tree_trials(fit, count):
    encoded = tree_preprocessor().fit_transform(fit.drop(columns="target"))
    _, alphas = pruning_candidates(encoded, fit.target, count)
    return [
        {f"estimator__{name}": value for name, value in build_tree(alpha=float(alpha)).get_params().items()}
        for alpha in alphas
    ]
