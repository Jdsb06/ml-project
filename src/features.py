"""LendingClub preprocessing for tree and scaled linear models."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

NEAR_CONSTANT_SHARE = 0.995
MISSING_INDICATOR_THRESHOLD = 0.05
HIGH_CARDINALITY = 20
GEOGRAPHY = {"zip_code", "addr_state"}
GRADES = {grade: i for i, grade in enumerate("ABCDEFG")}
SUBGRADES = {
    f"{grade}{level}": 5 * i + level - 1
    for grade, i in GRADES.items() for level in range(1, 6)
}

PREPROCESSING_EXCLUSIONS = {
    "funded_amnt": "Nearly duplicates requested amount and reflects lender funding",
    "funded_amnt_inv": "Nearly duplicates requested amount and reflects investor funding",
    "installment": "Calculated from amount, term and rate, so keep the underlying inputs",
    "num_sats": "Nearly duplicates open_acc, which is observed for more training loans",
    "initial_list_status": "Listing status may be assigned after the intake scoring point",
    "disbursement_method": "Loan-disbursement information and near-constant in training",
    "loan_status": "Outcome field",
    "target": "Outcome label",
    "issue_d": "Origination date source, represented by issue_year for credit age only",
}

REPLACED_FIELDS = {
    "term": "Parsed as term_months",
    "emp_length": "Parsed as emp_length_years",
    "earliest_cr_line": "Replaced by credit_history_years",
    "issue_year": "Used to calculate credit_history_years and omitted as a standalone predictor",
    "fico_range_low": "Combined into fico_average",
    "fico_range_high": "Combined into fico_average",
    "annual_inc": "Replaced by log_annual_inc",
    "grade": "Used only for the fallback in risk_grade_ordinal",
    "sub_grade": "Encoded as risk_grade_ordinal",
}


def _number_from_text(values: pd.Series, pattern: str) -> pd.Series:
    return pd.to_numeric(values.astype("string").str.strip().str.extract(pattern, expand=False))


def _engineer(X: pd.DataFrame) -> pd.DataFrame:
    """Convert loan fields using only information on the same row."""
    engineered = X.drop(columns=list(PREPROCESSING_EXCLUSIONS), errors="ignore").copy()
    if "emp_length" in X:
        employment = X["emp_length"].astype("string").str.strip()
        years = _number_from_text(employment, r"^(\d+)\+?(?:\s+years?)?$")
        engineered["emp_length_years"] = years.mask(employment.eq("< 1 year").fillna(False), 0)
    if "term" in X:
        engineered["term_months"] = _number_from_text(X["term"], r"^(\d+)(?:\s+months)?$")
    if {"earliest_cr_line", "issue_year"}.issubset(X.columns):
        opened = pd.to_datetime(X["earliest_cr_line"], format="%b-%Y", errors="coerce").dt.year
        age = pd.to_numeric(X["issue_year"], errors="coerce") - opened
        engineered["credit_history_years"] = age.where(age >= 0)
    if "annual_inc" in X:
        income = pd.to_numeric(X["annual_inc"], errors="coerce")
        engineered["log_annual_inc"] = np.log1p(income.where(income >= 0))
    if {"fico_range_low", "fico_range_high"}.issubset(X.columns):
        endpoints = X[["fico_range_low", "fico_range_high"]].apply(pd.to_numeric, errors="coerce")
        engineered["fico_average"] = endpoints.mean(axis=1, skipna=False)
    if "grade" in X or "sub_grade" in X:
        missing = pd.Series(pd.NA, index=X.index, dtype="string")
        grade = X.get("grade", missing).astype("string").str.strip().str.upper()
        subgrade = X.get("sub_grade", missing).astype("string").str.strip().str.upper()
        midpoint = grade.map(GRADES) * 5 + 2
        engineered["risk_grade_ordinal"] = subgrade.map(SUBGRADES).fillna(midpoint)
    return engineered.drop(columns=list(REPLACED_FIELDS), errors="ignore")


class LoanFeatureEngineering(TransformerMixin, BaseEstimator):
    """Apply row formulas and freeze train-only column exclusions."""

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = X.columns.to_numpy()
        engineered = _engineer(X)
        self.dropped_columns_ = {
            column: reason for column, reason in PREPROCESSING_EXCLUSIONS.items() if column in X
        }
        for column in engineered:
            values = engineered[column]
            dominant_share = values.value_counts(normalize=True, dropna=False).iloc[0]
            if values.isna().all():
                self.dropped_columns_[column] = "No observed values in training"
            elif dominant_share >= NEAR_CONSTANT_SHARE:
                self.dropped_columns_[column] = f"One value (including missing) covers {dominant_share:.2%} of training"
        self.output_features_ = engineered.columns.drop(list(self.dropped_columns_), errors="ignore")
        self.numeric_features_ = engineered[self.output_features_].select_dtypes(include="number").columns
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "output_features_")
        # Reindex to the fitted input schema so UI rows may omit optional fields.
        engineered = _engineer(X.reindex(columns=self.feature_names_in_))[self.output_features_]
        numeric = (
            engineered[self.numeric_features_]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .astype("float32")
        )
        categorical = engineered.drop(columns=self.numeric_features_).astype("string").apply(
            lambda values: values.str.strip().replace("", pd.NA)
        )
        return pd.concat([numeric, categorical], axis=1)[self.output_features_]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "output_features_")
        return self.output_features_.to_numpy(dtype=object)


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """Encode a category with its training frequency, with zero for unseen levels."""

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = X.columns.to_numpy()
        self.frequencies_ = {
            column: X[column].fillna("Unknown").value_counts(normalize=True)
            for column in self.feature_names_in_
        }
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "frequencies_")
        return np.column_stack([
            X[column].fillna("Unknown").map(rates).fillna(0).to_numpy(dtype=np.float32)
            for column, rates in self.frequencies_.items()
        ])

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "frequencies_")
        return self.feature_names_in_.copy()


def _numeric_columns(X: pd.DataFrame) -> list[str]:
    return X.select_dtypes(include="number").columns.tolist()


def _missing_columns(X: pd.DataFrame) -> list[str]:
    missing = X[_numeric_columns(X)].isna().mean()
    return missing.index[missing > MISSING_INDICATOR_THRESHOLD].tolist()


def _frequency_columns(X: pd.DataFrame) -> list[str]:
    categorical = X.select_dtypes(exclude="number")
    return [c for c in categorical if c in GEOGRAPHY or categorical[c].nunique() > HIGH_CARDINALITY]


def _onehot_columns(X: pd.DataFrame) -> list[str]:
    frequent = set(_frequency_columns(X))
    return [c for c in X.select_dtypes(exclude="number") if c not in frequent]


def _final_preprocessor(*, scale: bool) -> Pipeline:
    numeric_steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if scale:
        numeric_steps.append(StandardScaler())
    encode = ColumnTransformer([
        ("numeric", make_pipeline(*numeric_steps), _numeric_columns),
        ("missing", MissingIndicator(features="all"), _missing_columns),
        ("frequency", FrequencyEncoder(), _frequency_columns),
        (
            "categorical",
            make_pipeline(
                SimpleImputer(
                    strategy="constant", fill_value="Unknown", missing_values=pd.NA,
                    keep_empty_features=True,
                ),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
            ),
            _onehot_columns,
        ),
    ])
    return Pipeline([("engineer", LoanFeatureEngineering()), ("encode", encode)])


def tree_preprocessor() -> Pipeline:
    """Build the final unscaled transformer for decision trees and ensembles."""
    return _final_preprocessor(scale=False)


def linear_preprocessor() -> Pipeline:
    """Build the final transformer with numeric scaling for linear models and PCA."""
    return _final_preprocessor(scale=True)


def get_feature_names(preprocessor: Pipeline | ColumnTransformer) -> list[str]:
    """Return fitted output names in the same order as the transformed columns."""
    return preprocessor.get_feature_names_out().tolist()


def build_preprocessor(X_train: pd.DataFrame, *, scale: bool = False) -> ColumnTransformer:
    """Reproduce the original Checkpoint 1 baseline preprocessing."""
    numeric = X_train.select_dtypes(include="number")
    categorical = X_train.select_dtypes(exclude="number")
    missing_columns = numeric.columns[numeric.isna().mean() > 0.05].tolist()

    numeric_steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if scale:
        numeric_steps.append(StandardScaler())

    return ColumnTransformer([
        ("numeric", make_pipeline(*numeric_steps), numeric.columns.tolist()),
        ("missing", MissingIndicator(features="all"), missing_columns),
        (
            "categorical",
            make_pipeline(
                SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown",
                    missing_values=pd.NA,
                    keep_empty_features=True,
                ),
                OneHotEncoder(handle_unknown="ignore"),
            ),
            categorical.columns.tolist(),
        ),
    ])
