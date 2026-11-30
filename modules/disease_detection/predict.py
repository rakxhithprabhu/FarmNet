"""Inference helpers for the EfficientNet-B0 disease classifier."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from config.settings import DISEASE_CLASS_NAMES_PATH, DISEASE_MODEL_PATH
from modules.disease_detection.disease_info import get_disease_details
from modules.disease_detection.preprocessing import preprocess_image

_MODEL_CACHE: dict[tuple[str, str, float, float], tuple[tf.keras.Model, list[str]]] = {}


def clear_model_cache() -> None:
    """Clear the cached disease classification model and class mapping."""
    _MODEL_CACHE.clear()


def _load_model() -> tuple[tf.keras.Model, list[str]]:
    model_path = Path(DISEASE_MODEL_PATH)
    classes_path = Path(DISEASE_CLASS_NAMES_PATH)
    if not model_path.exists():
        raise FileNotFoundError(f"Disease model file not found: {model_path}")
    if not classes_path.exists():
        raise FileNotFoundError(f"Disease class mapping file not found: {classes_path}")

    cache_key = (
        str(model_path.resolve()),
        str(classes_path.resolve()),
        model_path.stat().st_mtime,
        classes_path.stat().st_mtime,
    )
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    with open(classes_path, encoding="utf-8") as file:
        mapping = json.load(file)
    class_names = (
        [mapping[str(index)] for index in range(len(mapping))]
        if isinstance(mapping, dict)
        else list(mapping)
    )
    model = tf.keras.models.load_model(model_path)
    _MODEL_CACHE.clear()
    _MODEL_CACHE[cache_key] = (model, class_names)
    return model, class_names


def _predict_image(image: Image.Image) -> dict[str, Any]:
    model, class_names = _load_model()
    rgb_image = image.convert("RGB")
    image_array = np.asarray(rgb_image, dtype=np.uint8)
    tensor = preprocess_image(tf.convert_to_tensor(image_array), training=False)
    batch = tf.expand_dims(tensor, axis=0)
    probabilities = np.asarray(model(batch, training=False)[0], dtype=np.float32)

    ranked_indices = np.argsort(probabilities)[::-1]
    top_index = int(ranked_indices[0])
    top_class = class_names[top_index]
    details = get_disease_details(top_class)

    top_predictions: list[dict[str, Any]] = []
    for idx in ranked_indices[: min(3, len(class_names))]:
        cls_name = class_names[int(idx)]
        cls_details = get_disease_details(cls_name)
        top_predictions.append(
            {
                "disease_class": cls_name,
                "crop": cls_details.crop,
                "disease_name": cls_details.disease_name,
                "confidence": round(float(probabilities[int(idx)]), 4),
            }
        )

    return {
        "disease": top_class,
        "class": top_class,
        "confidence": round(float(probabilities[top_index]), 4),
        "crop": details.crop,
        "disease_name": details.disease_name,
        "is_healthy": details.is_healthy,
        "status": details.status,
        "description": details.description,
        "suggested_action": details.suggested_action,
        "top_predictions": top_predictions,
    }


def predict_disease(image_path: str) -> dict[str, Any]:
    """Classify one leaf image from a filesystem path."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    try:
        with Image.open(path) as image:
            image.load()
            return _predict_image(image)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {image_path}") from exc


def predict(image_bytes: bytes) -> dict[str, Any]:
    """Classify image bytes for the FastAPI disease endpoint."""
    if not image_bytes:
        raise ValueError("Uploaded image file is empty.")
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image.load()
            return _predict_image(image)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or corrupted image file. Please upload a valid leaf image.") from exc


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m modules.disease_detection.predict <image_path>")
    print(json.dumps(predict_disease(sys.argv[1]), indent=2))
