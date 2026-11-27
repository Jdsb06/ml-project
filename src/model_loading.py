"""Portable model loading and raw-input validation for subsequent analyses/UI."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .temporal import ROOT
from .tune import positive_probability
from .data import _excluded


class RawPredictor:
    def __init__(self, base_pipeline, schema):
        self.base_pipeline = base_pipeline
        self.schema = schema
        self.classes_ = np.array([0, 1])

    def validate(self, X):
        X = pd.DataFrame(X).copy()
        missing = set(self.schema["required_columns"]) - set(X.columns)
        if missing:
            raise ValueError(f"Missing required inputs: {sorted(missing)}")
        prohibited = [c for c in X if _excluded(c) or c in {"target", "loan_status", "row_hash", "issue_month"}]
        if prohibited:
            raise ValueError(f"Outcome, leakage or split-only fields must not be supplied to inference: {prohibited}")
        for c in self.schema["required_columns"]:
            if X[c].isna().any() or X[c].astype("string").str.strip().eq("").any():
                raise ValueError(f"Required input {c} contains missing values.")
        for group in self.schema.get("require_one_of", []):
            available = [c for c in group if c in X]
            observed = X[available].astype("string").apply(lambda s: s.str.strip()).replace("", pd.NA)
            if not available or not observed.notna().any(axis=1).all():
                raise ValueError(f"Supply at least one offer-stage field from {group}.")
            if set(group).issubset({"grade", "sub_grade"}):
                valid = pd.Series(False, index=X.index)
                if "grade" in observed:
                    valid |= observed.grade.str.upper().isin(list("ABCDEFG"))
                if "sub_grade" in observed:
                    valid |= observed.sub_grade.str.upper().str.fullmatch(r"[A-G][1-5]", na=False)
                if not valid.all():
                    raise ValueError("Supply a valid grade A–G or subgrade A1–G5.")
        for c, spec in self.schema["columns"].items():
            if c in X and spec["kind"] == "numeric":
                try:
                    values = pd.to_numeric(X[c], errors="raise")
                except (ValueError, TypeError) as error:
                    raise ValueError(f"Input {c} must be numeric.") from error
                if np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any():
                    raise ValueError(f"Input {c} must be finite or missing.")
                X[c] = values
        if "loan_amnt" in X and (X.loan_amnt <= 0).any():
            raise ValueError("loan_amnt must be positive.")
        if "annual_inc" in X and (X.annual_inc < 0).any():
            raise ValueError("annual_inc must be nonnegative.")
        if "int_rate" in X and (~X.int_rate.between(0, 100)).any():
            raise ValueError("int_rate must be between 0 and 100.")
        if "term" in X:
            term = X.term.astype("string").str.strip()
            if not term.isin(["36 months", "60 months", "36", "60"]).all():
                raise ValueError("term must represent 36 or 60 months.")
        if "earliest_cr_line" in X:
            dates = pd.to_datetime(X.earliest_cr_line, format="%b-%Y", errors="coerce")
            if dates.isna().any():
                raise ValueError("earliest_cr_line must use Mon-YYYY.")
        return X

    def predict_proba(self, X):
        p = positive_probability(self.base_pipeline, self.validate(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def load_model(model_id=None, *, root=ROOT):
    from .benchmark import _sha256

    root = Path(root)
    registry = json.loads((root / "models/model_registry.json").read_text(encoding="utf-8"))
    model_id = model_id or registry["selected_model"]
    entry = next(e for e in registry["models"] if e["model_id"] == model_id)
    path = root / entry["artifact_path"]
    if _sha256(path) != entry["artifact_sha256"]:
        raise ValueError(f"Artifact checksum mismatch: {model_id}")
    return joblib.load(path)
