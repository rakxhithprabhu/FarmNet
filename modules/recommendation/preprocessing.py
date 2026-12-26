"""Validation and leakage-safe preprocessing for crop recommendation data."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

from modules.recommendation.data_loader import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERICAL_FEATURES,
    TARGET,
    load_recommendation_dataset,
)

# Compatibility aliases for callers that imported the previous names.
FEATURE_COLUMNS = FEATURES
TARGET_COLUMN = TARGET


# Compatibility alias for existing callers.
load_and_validate_dataset = load_recommendation_dataset


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return frame[FEATURES].copy(), frame[TARGET].astype(str)


def create_preprocessor(feature_columns: list[str] | None = None) -> ColumnTransformer:
    feature_columns = feature_columns or FEATURES
    numeric_features = [column for column in NUMERICAL_FEATURES if column in feature_columns]
    categorical_features = [column for column in CATEGORICAL_FEATURES if column in feature_columns]
    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_feature_frame(values: dict, feature_columns: list[str] | None = None) -> pd.DataFrame:
    feature_columns = feature_columns or FEATURES
    aliases = {
        "soil": "SOIL", "season": "SEASON", "water_source": "WATER_SOURCE",
        "soil_ph": "SOIL_PH", "temperature": "TEMP", "humidity": "RELATIVE_HUMIDITY",
        "nitrogen": "N", "phosphorus": "P", "potassium": "K",
    }
    values = {**values, **{target: values[source] for source, target in aliases.items() if source in values}}
    missing = [column for column in feature_columns if column not in values or values[column] is None]
    if missing:
        raise ValueError(f"Missing recommendation inputs: {', '.join(missing)}")
    frame = pd.DataFrame([{column: values[column] for column in feature_columns}])
    for column in feature_columns:
        if column in CATEGORICAL_FEATURES:
            continue
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Recommendation input '{column}' must be numeric") from exc
    for column in CATEGORICAL_FEATURES:
        if column in frame:
            frame[column] = frame[column].astype(str).str.strip()
            if not frame[column].iloc[0]:
                raise ValueError(f"Recommendation input '{column}' cannot be empty")
    return frame