"""Train and run the crop recommendation classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.settings import RECOMMENDATION_DATASET_PATH, RECOMMENDATION_MODEL_PATH

CATEGORICAL_FEATURES = ["SOIL", "SEASON", "WATER_SOURCE"]
NUMERIC_FEATURES = ["SOIL_PH", "TEMP", "RELATIVE_HUMIDITY", "N", "P", "K"]
TARGET = "CROPS"
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

_MODEL_CACHE: dict[tuple[str, float], Pipeline] = {}


def _load_dataset(dataset_path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(dataset_path)
    required_columns = FEATURES + [TARGET]
    missing_columns = sorted(set(required_columns) - set(frame.columns))
    if missing_columns:
        raise ValueError(
            "Crop recommendation dataset is missing columns: "
            + ", ".join(missing_columns)
        )

    frame = frame[required_columns].copy()
    for column in CATEGORICAL_FEATURES + [TARGET]:
        frame[column] = (
            frame[column]
            .astype("string")
            .str.replace("\u00a0", " ", regex=False)
            .str.strip()
        )
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(subset=required_columns)
    if frame.empty:
        raise ValueError("Crop recommendation dataset has no complete training rows.")
    if frame[TARGET].nunique() < 2:
        raise ValueError("Crop recommendation dataset must contain at least two crops.")
    return frame


def _build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_leaf_nodes=128,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _load_model() -> Pipeline:
    """Load the saved pipeline, retraining in memory if pickled under another sklearn version."""
    model_path = Path(RECOMMENDATION_MODEL_PATH)
    dataset_path = Path(RECOMMENDATION_DATASET_PATH)

    if model_path.is_file():
        cache_key = (str(model_path.resolve()), model_path.stat().st_mtime)
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]
        try:
            model: Pipeline = joblib.load(model_path)
            _MODEL_CACHE.clear()
            _MODEL_CACHE[cache_key] = model
            return model
        except (TypeError, ValueError, AttributeError) as exc:
            if not dataset_path.is_file():
                raise RuntimeError(
                    f"Crop recommendation model is incompatible with installed scikit-learn: {exc}"
                ) from exc
            frame = _load_dataset(dataset_path)
            fallback_model = _build_pipeline()
            fallback_model.fit(frame[FEATURES], frame[TARGET])
            _MODEL_CACHE.clear()
            _MODEL_CACHE[cache_key] = fallback_model
            return fallback_model

    raise FileNotFoundError(
        f"Crop recommendation model not found: {RECOMMENDATION_MODEL_PATH}. "
        "Train it with `python -m training.train_recommendation`."
    )


def train_model(dataset_path: str | Path = RECOMMENDATION_DATASET_PATH) -> dict[str, Any]:
    """Train and save the crop recommendation model."""
    frame = _load_dataset(dataset_path)
    features = frame[FEATURES]
    target = frame[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    model = _build_pipeline()
    model.fit(x_train, y_train)
    accuracy = float(accuracy_score(y_test, model.predict(x_test)))

    RECOMMENDATION_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, RECOMMENDATION_MODEL_PATH)
    _MODEL_CACHE.clear()
    return {
        "dataset": str(Path(dataset_path).resolve()),
        "rows": len(frame),
        "crops": int(target.nunique()),
        "accuracy": accuracy,
        "model": str(RECOMMENDATION_MODEL_PATH),
    }


def recommend_crop(
    *,
    soil: str,
    season: str,
    water_source: str,
    soil_ph: float,
    temperature: float,
    humidity: float,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    top_k: int = 3,
) -> dict[str, Any]:
    """Return the most likely crop classes for the supplied farm conditions."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 20:
        raise ValueError("top_k must be an integer between 1 and 20.")

    model = _load_model()
    values = {
        "SOIL": soil.strip().replace("\u00a0", " "),
        "SEASON": season.strip().replace("\u00a0", " "),
        "WATER_SOURCE": water_source.strip().replace("\u00a0", " "),
        "SOIL_PH": soil_ph,
        "TEMP": temperature,
        "RELATIVE_HUMIDITY": humidity,
        "N": nitrogen,
        "P": phosphorus,
        "K": potassium,
    }
    probabilities = model.predict_proba(pd.DataFrame([values]))[0]
    classes = model.named_steps["classifier"].classes_
    ranked = sorted(
        zip(classes, probabilities),
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]
    recommendations = [
        {"crop": str(crop), "confidence": float(confidence)}
        for crop, confidence in ranked
    ]
    return {
        "crop": recommendations[0]["crop"],
        "recommendations": recommendations,
    }
