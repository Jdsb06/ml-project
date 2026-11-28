"""Local SHAP explanations for all saved LendingClub pipelines."""

import numpy as np

from .data import SEED
from .features import get_feature_names


def explain_prediction(pipeline, row, background):
    """Explain one default probability relative to encoded training reference loans."""
    import shap

    if len(row) != 1 or background.empty:
        raise ValueError("Provide one raw loan and a nonempty training background.")
    preprocess = pipeline.named_steps["preprocess"]
    estimator = pipeline[1:]  # Keep PCA inside the explained prediction function.
    positive_column = list(pipeline.classes_).index(1)
    encoded_row = preprocess.transform(row)
    encoded_background = preprocess.transform(background)
    names = [name.split("__", 1)[-1] for name in get_feature_names(preprocess)]

    def default_probability(encoded):
        return estimator.predict_proba(encoded)[:, positive_column]

    explainer = shap.Explainer(
        default_probability, encoded_background, algorithm="permutation",
        feature_names=names, seed=SEED,
    )
    evaluations = 2 * (2 * encoded_row.shape[1] + 1)
    explanation = explainer(encoded_row, max_evals=evaluations, silent=True)[0]
    if not np.isclose(explanation.base_values + explanation.values.sum(),
                      default_probability(encoded_row)[0], atol=1e-6):
        raise RuntimeError("SHAP contributions do not reconcile to the model probability.")
    return explanation
