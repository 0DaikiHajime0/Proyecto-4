"""Feature engineering determinístico compatible con scikit-learn."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "errorBalanceOrig",
    "errorBalanceDest",
    "ratioAmountOrig",
    "isMerchantDest",
]
CATEGORICAL_FEATURES = ["type"]
SOURCE_NUMERIC = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]


class FraudFeatureBuilder(BaseEstimator, TransformerMixin):
    """Genera features; excluye identificadores y columnas target/flag por diseño."""

    def fit(self, X: pd.DataFrame, y: object = None) -> FraudFeatureBuilder:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()
        missing = sorted(set(SOURCE_NUMERIC + ["type", "nameDest"]) - set(frame.columns))
        if missing:
            raise ValueError(
                f"No se pueden generar features; faltan columnas: {', '.join(missing)}"
            )
        for column in SOURCE_NUMERIC:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        result = pd.DataFrame(index=frame.index)
        for column in SOURCE_NUMERIC:
            result[column] = frame[column]
        result["errorBalanceOrig"] = (
            frame["oldbalanceOrg"] - frame["amount"] - frame["newbalanceOrig"]
        )
        result["errorBalanceDest"] = (
            frame["oldbalanceDest"] + frame["amount"] - frame["newbalanceDest"]
        )
        denominator = frame["oldbalanceOrg"] + 1e-5
        result["ratioAmountOrig"] = frame["amount"] / denominator
        result["ratioAmountOrig"] = result["ratioAmountOrig"].replace([np.inf, -np.inf], np.nan)
        result["isMerchantDest"] = (
            frame["nameDest"].astype("string").str.startswith("M", na=False).astype(float)
        )
        result["type"] = frame["type"].astype("string").fillna("__MISSING__").astype(str)
        result[NUMERIC_FEATURES] = result[NUMERIC_FEATURES].replace([np.inf, -np.inf], np.nan)
        return result[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray(NUMERIC_FEATURES + CATEGORICAL_FEATURES, dtype=object)


def build_preprocessor(dense_output: bool = False) -> ColumnTransformer:
    """Construye imputación/codificación ajustables solo con el set de entrenamiento."""
    numeric = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0 if dense_output else 0.3,
        verbose_feature_names_out=True,
    )
