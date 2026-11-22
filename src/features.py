"""First-pass preprocessing for the Data lead to refine after EDA."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X_train: pd.DataFrame, *, scale: bool = False) -> ColumnTransformer:
    """Choose feature types and missing flags from training predictors only."""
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
