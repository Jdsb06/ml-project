"""Serializable held-out probability maps; base pipelines remain accessible."""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .tune import positive_probability


class CalibratedPipeline:
    def __init__(self, base_pipeline, method="sigmoid"):
        if method not in {"sigmoid", "isotonic", "uncalibrated"}:
            raise ValueError("Unknown calibration method.")
        self.base_pipeline = base_pipeline
        self.method = method
        self.classes_ = np.array([0, 1])

    @staticmethod
    def logits(p):
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit_calibrator(self, X, y):
        """Fit only the mapping; never refit the already trained base pipeline."""
        if self.method == "uncalibrated":
            return self
        p = positive_probability(self.base_pipeline, X)
        if self.method == "sigmoid":
            self.calibrator = LogisticRegression(C=1e6, max_iter=2000, random_state=42)
            self.calibrator.fit(self.logits(p), y)
        elif self.method == "isotonic":
            self.calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
            self.calibrator.fit(p, y)
        return self

    def predict_proba(self, X):
        p = positive_probability(self.base_pipeline, X)
        if self.method == "sigmoid":
            p = positive_probability(self.calibrator, self.logits(p))
        elif self.method == "isotonic":
            p = self.calibrator.predict(p)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
