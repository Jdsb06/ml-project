"""Build raw loan rows and score them with the saved benchmark pipelines."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.cost import decline_at

ROOT = Path(__file__).resolve().parents[1]
CATEGORICAL_INPUTS = ("term", "grade", "emp_length", "home_ownership", "purpose")
PERCENT_FIELDS = ("int_rate", "revol_util", "dti", "sec_app_revol_util")
COUNT_FIELDS = ("open_acc", "delinq_2yrs")


def read_registry(root=ROOT):
    return json.loads((root / "models" / "app_model_registry.json").read_text(encoding="utf-8"))


def load_pipeline(model_file, root=ROOT, checksum=None):
    path = root / "models" / model_file
    if checksum is not None:
        from src.benchmark import _sha256

        if _sha256(path) != checksum:
            raise ValueError(f"Model checksum failed for {model_file}.")
    return joblib.load(path)


def input_defaults(fit_data):
    """Compute numeric medians, text modes, and form choices on the fit cohort."""
    features = fit_data.drop(columns="target")
    numeric = tuple(features.select_dtypes(include="number").columns)
    defaults = features[list(numeric)].median().to_dict()
    for name in features.columns.difference(numeric):
        modes = features[name].dropna().astype(str).str.strip().mode()
        defaults[name] = modes.iloc[0] if not modes.empty else None

    choices = {
        name: sorted(features[name].dropna().astype(str).str.strip().unique())
        for name in CATEGORICAL_INPUTS
    }
    return pd.Series(defaults).reindex(features.columns), numeric, choices


def offer_bounds(fit_data):
    return {name: (float(fit_data[name].min()), float(fit_data[name].max()))
            for name in ("loan_amnt", "dti")}


def _check_field(invalid, name, expected):
    if invalid.any():
        rows = ", ".join(str(index + 2) for index in invalid[invalid].index[:5])
        raise ValueError(f"{name} must be {expected}. Check CSV or form row(s) {rows}.")


def _as_number(values, name):
    text = values.astype("string").str.strip()
    if name in PERCENT_FIELDS:
        text = text.str.removesuffix("%")
    numbers = pd.to_numeric(text, errors="coerce").astype(float)
    _check_field(values.notna() & ~np.isfinite(numbers), name, "a finite number")
    return numbers


def prepare_rows(raw, defaults, numeric_fields, choices, bounds=None):
    """Validate raw inputs, populate omitted columns, and preserve the fitted schema."""
    if raw.empty:
        raise ValueError("Provide at least one loan row.")
    if not raw.columns.intersection([*defaults.index, "fico"]).size:
        raise ValueError("Include a recognized input column, such as loan_amnt or annual_inc.")

    rows = raw.reindex(columns=defaults.index).reset_index(drop=True)
    for name in rows:
        text = rows[name].astype("string").str.strip()
        rows[name] = text.mask(text.eq(""), pd.NA)
    for name in numeric_fields:
        rows[name] = _as_number(rows[name], name)
    for name, (minimum, maximum) in (bounds or {}).items():
        values = rows[name]
        _check_field(values.notna() & ~values.between(minimum, maximum), name,
                     f"between {minimum:g} and {maximum:g}, the range observed in training")
    if "fico" in raw:
        fico = _as_number(raw["fico"].reset_index(drop=True).replace(r"^\s*$", pd.NA, regex=True), "fico")
        _check_field(fico.notna() & ~fico.between(300, 850), "fico", "between 300 and 850")
        _check_field(fico.notna() & rows[["fico_range_low", "fico_range_high"]].notna().any(axis=1),
                     "fico", "provided by itself or as both range endpoints")
        rows["fico_range_low"] = rows["fico_range_low"].combine_first(fico)
        rows["fico_range_high"] = rows["fico_range_high"].combine_first(fico)

    rows["term"] = rows["term"].str.replace(r"^(36|60)(\.0)?$", r"\1 months", regex=True)
    for name in ("grade", "sub_grade", "home_ownership"):
        rows[name] = rows[name].str.upper()
    rows["purpose"] = rows["purpose"].str.lower()
    rows["emp_length"] = rows["emp_length"].str.lower()
    for name, allowed in choices.items():
        values = rows[name]
        _check_field(values.notna() & ~values.isin(allowed), name, "one of " + ", ".join(allowed))
    subgrade = rows["sub_grade"]
    _check_field(subgrade.notna() & ~subgrade.str.fullmatch(r"[A-G][1-5]", na=False),
                 "sub_grade", "a value from A1 through G5")
    mismatch = subgrade.notna() & rows["grade"].notna() & subgrade.str[0].ne(rows["grade"])
    _check_field(mismatch, "sub_grade", "consistent with grade")
    # An explicitly supplied grade uses the fitted transformer's midpoint fallback.
    use_grade_midpoint = rows["grade"].notna() & subgrade.isna()
    rows["grade"] = rows["grade"].fillna(subgrade.str[0])

    _check_field(rows["loan_amnt"].le(0), "loan_amnt", "greater than zero")
    for name in ("annual_inc", "int_rate", "dti", "revol_util", *COUNT_FIELDS):
        _check_field(rows[name].lt(0), name, "zero or greater")
    _check_field(rows["int_rate"].gt(100), "int_rate", "between 0 and 100")
    for name in (*COUNT_FIELDS, "issue_year"):
        _check_field(rows[name].notna() & rows[name].mod(1).ne(0), name, "a whole number")
    _check_field(rows["issue_year"].notna() & ~rows["issue_year"].between(1900, 2100),
                 "issue_year", "a plausible four-digit year")
    low, high = rows["fico_range_low"], rows["fico_range_high"]
    _check_field(low.notna() ^ high.notna(), "FICO range", "provided with both endpoints")
    _check_field(low.notna() & (~low.between(300, 850) | ~high.between(300, 850) | low.gt(high)),
                 "FICO range", "ordered and between 300 and 850")

    for name, default in defaults.dropna().items():
        rows[name] = rows[name].fillna(default)
    rows.loc[use_grade_midpoint, "sub_grade"] = pd.NA
    return rows


def predict_default(pipeline, rows):
    """Return the real class-1 probabilities for a raw input DataFrame."""
    positive_column = list(pipeline.classes_).index(1)
    return pipeline.predict_proba(rows)[:, positive_column]


def risk_bands(probabilities):
    return np.select([probabilities < 0.10, probabilities < 0.25], ["Low", "Moderate"], default="High")


def prediction_output(probabilities, threshold):
    return pd.DataFrame({
        "default_probability": probabilities,
        "risk_band": risk_bands(probabilities),
        "decision": np.where(decline_at(probabilities, threshold), "Decline", "Approve"),
    })


def score_batch(pipeline, upload, threshold, defaults, numeric_fields, choices, bounds=None):
    """Append predictions to the original CSV data in its original row order."""
    rows = prepare_rows(upload, defaults, numeric_fields, choices, bounds)
    result = prediction_output(predict_default(pipeline, rows), threshold)
    if not upload.columns.intersection(result.columns).empty:
        raise ValueError("Remove existing default_probability, risk_band, or decision columns and retry.")
    return pd.concat([upload.reset_index(drop=True), result], axis=1)
