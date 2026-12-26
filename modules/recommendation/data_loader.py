"""Load and validate the real crop recommendation training data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config.settings import RECOMMENDATION_DATASET_PATH

CATEGORICAL_FEATURES = ["SOIL", "SEASON", "WATER_SOURCE"]
NUMERICAL_FEATURES = ["SOIL_PH", "TEMP", "RELATIVE_HUMIDITY", "N", "P", "K"]
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET = "CROPS"


def load_recommendation_dataset(
    dataset_path: str | Path = RECOMMENDATION_DATASET_PATH,
) -> pd.DataFrame:
    """Load the configured local CSV and select its model-ready columns."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Crop recommendation dataset not found: {path}. "
            "Provide a real tabular dataset at the configured path."
        )

    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    missing = [column for column in FEATURES + [TARGET] if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Crop recommendation dataset is missing required columns: {', '.join(missing)}"
        )
    if frame.empty:
        raise ValueError(f"Crop recommendation dataset is empty: {path}")
    if frame[TARGET].isna().any():
        raise ValueError(
            f"Crop recommendation target column '{TARGET}' cannot contain missing values"
        )
    return frame[FEATURES + [TARGET]].copy()
