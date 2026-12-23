"""
Central configuration for the Smart Agriculture Platform.

All paths, hyperparameters, and feature definitions are kept here so that
every module imports from a single source of truth.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
load_dotenv(BASE_DIR / ".env")

YIELD_DATASET_PATH = DATA_DIR / "crop_yield.csv"
YIELD_MODEL_PATH = MODEL_DIR / "yield_model.joblib"

RECOMMENDATION_DATASET_PATH = DATA_DIR / "crop_recommendation.csv"
RECOMMENDATION_MODEL_PATH = MODEL_DIR / "crop_recommendation.joblib"
RECOMMENDATION_METADATA_PATH = MODEL_DIR / "crop_recommendation_metadata.json"

DISEASE_MODEL_PATH = MODEL_DIR / "disease_model.keras"
DISEASE_CLASS_NAMES_PATH = MODEL_DIR / "disease_classes.json"

# ---------------------------------------------------------------------------
# Yield Prediction – feature schema
# ---------------------------------------------------------------------------
YIELD_NUMERIC_FEATURES = [
    "rainfall_mm",
    "temperature_c",
    "humidity_pct",
    "area_hectares",
]
YIELD_CATEGORICAL_FEATURES = [
    "soil_type",
    "crop_type",
    "season",
]
YIELD_TARGET = "yield_tons_per_hectare"

# ---------------------------------------------------------------------------
# Yield Prediction – training hyper-parameters
# ---------------------------------------------------------------------------
YIELD_TEST_SIZE = 0.2
YIELD_CV_FOLDS = 5
YIELD_RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Disease Detection – training hyper-parameters
# ---------------------------------------------------------------------------
DISEASE_IMAGE_SIZE = (224, 224)
DISEASE_DATASET_DIR = DATA_DIR / "color"
DISEASE_BATCH_SIZE = 32
DISEASE_EPOCHS = 10
DISEASE_FINE_TUNE_EPOCHS = 10
DISEASE_LEARNING_RATE = 1e-3
DISEASE_FINE_TUNE_LEARNING_RATE = 1e-5
DISEASE_SEED = 42
DISEASE_NUM_CLASSES: int | None = None  # set dynamically during training

# ---------------------------------------------------------------------------
# Crop Recommendation - training hyper-parameters
# ---------------------------------------------------------------------------
RECOMMENDATION_RANDOM_STATE = 42
RECOMMENDATION_TEST_SIZE = 0.2
RECOMMENDATION_N_ESTIMATORS = 300
RECOMMENDATION_MAX_DEPTH: int | None = None
RECOMMENDATION_MIN_SAMPLES_SPLIT = 2
RECOMMENDATION_MIN_SAMPLES_LEAF = 1

# ---------------------------------------------------------------------------
# Weather API (placeholder – no IoT)
# ---------------------------------------------------------------------------
WEATHER_API_URL = os.getenv(
    "WEATHER_API_URL",
    "https://api.openweathermap.org/data/2.5/weather",
)
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "")
