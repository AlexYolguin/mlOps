"""Simple price-regression estimators and evaluation in GBP."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _normalise_categorical_missing(frame: pd.DataFrame) -> pd.DataFrame:
    """Represent pandas string missing values as NumPy NaN for the imputer."""
    result = frame.astype(object)
    return result.where(result.notna(), np.nan)


def create_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Create unfitted preprocessing; fit only on the training partition.

    Median imputation avoids discarding rows with missing numeric features.
    Scaling makes numeric units comparable under Ridge's L2 penalty. It is
    optional for inspection or later estimators that do not need scaling.
    Categorical values are imputed and one-hot encoded without treating their
    names as ordered numbers. Previously unseen categories are accepted.
    """
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical = Pipeline(
        [
            (
                "normalise_missing",
                FunctionTransformer(
                    _normalise_categorical_missing,
                    feature_names_out="one-to-one",
                ),
            ),
            (
                "imputer",
                SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def create_regressor() -> Pipeline:
    """Return a fixed, deterministic Ridge model with its full preprocessing."""
    return Pipeline(
        [
            ("preprocessor", create_preprocessor(scale_numeric=True)),
            ("regressor", Ridge(alpha=1.0, solver="lsqr")),
        ]
    )


def create_baseline() -> DummyRegressor:
    """Predict the training median, a simple reference for MAE in GBP."""
    return DummyRegressor(strategy="median")


def evaluate_regression(y_true, y_pred) -> dict[str, float]:
    """Evaluate aligned one-dimensional targets and predictions in GBP.

    When both arguments are Series, their indices must match. Array predictions
    must already follow the target order; equal lengths alone cannot prove
    object alignment. At least two distinct target values are needed for R2.
    """
    if isinstance(y_true, pd.Series) and isinstance(y_pred, pd.Series):
        if not y_true.index.equals(y_pred.index):
            raise ValueError("Target and prediction indices must match in order")
    try:
        actual = np.asarray(y_true, dtype=float)
        predicted = np.asarray(y_pred, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Targets and predictions must contain numeric values") from None

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Targets and predictions must be one-dimensional")
    if actual.shape != predicted.shape:
        raise ValueError("Target and prediction lengths must match")
    if actual.size < 2:
        raise ValueError("At least two observations are required for these metrics")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Targets and predictions must be finite")
    if np.unique(actual).size < 2:
        raise ValueError("R2 requires at least two distinct target values")

    return {
        "MAE_GBP": float(mean_absolute_error(actual, predicted)),
        "RMSE_GBP": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }
