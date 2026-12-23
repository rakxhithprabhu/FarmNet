"""In-process prediction service for self-contained Streamlit deployments."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ui.api_client import FarmNetAPIError

ALLOWED_IMAGE_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/gif",
}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB


def configure_weather_api_key(secrets: Mapping[str, Any] | None = None) -> None:
    """Sync WEATHER_API_KEY from Streamlit secrets into env/settings when unset."""
    key = os.getenv("WEATHER_API_KEY", "").strip()
    if not key and secrets is not None:
        try:
            key = str(secrets.get("WEATHER_API_KEY", "")).strip()
        except Exception:
            key = ""
        if key:
            os.environ["WEATHER_API_KEY"] = key

    if key:
        from api.services import weather as weather_module
        from config import settings

        settings.WEATHER_API_KEY = key
        weather_module.WEATHER_API_KEY = key


def _get_weather(location: str) -> dict[str, float]:
    from api.services.weather import WeatherServiceError, get_weather

    try:
        return get_weather(location)
    except WeatherServiceError as exc:
        raise FarmNetAPIError(str(exc)) from exc


def predict_yield_local(data: dict[str, Any]) -> dict[str, Any]:
    """Run yield prediction directly in-process using the existing module."""
    from modules.yield_prediction.predict import predict

    values = dict(data)
    location = values.pop("location", None)
    weather: dict[str, float | None] = {
        "temperature": values.pop("temperature_c", None),
        "humidity": values.pop("humidity_pct", None),
        "rainfall": values.pop("rainfall_mm", None),
    }
    if any(value is None for value in weather.values()):
        if not isinstance(location, str) or not location.strip():
            raise FarmNetAPIError("Provide a farm location or all three weather values.")
        fetched_weather = _get_weather(location)
        for key, value in fetched_weather.items():
            if weather[key] is None:
                weather[key] = value

    resolved_weather = {
        "temperature": float(weather["temperature"]),  # type: ignore[arg-type]
        "humidity": float(weather["humidity"]),  # type: ignore[arg-type]
        "rainfall": float(weather["rainfall"]),  # type: ignore[arg-type]
    }
    values.update(
        {
            "temperature_c": resolved_weather["temperature"],
            "humidity_pct": resolved_weather["humidity"],
            "rainfall_mm": resolved_weather["rainfall"],
        }
    )
    try:
        result = predict(values)
    except FileNotFoundError as exc:
        raise FarmNetAPIError("Yield model file is missing from models/.") from exc
    except Exception as exc:
        raise FarmNetAPIError(f"Yield prediction failed: {exc}") from exc

    return {
        "predicted_yield": round(result, 4),
        "unit": "tons/hectare",
        "weather": resolved_weather,
    }


def recommend_crop_local(data: dict[str, Any]) -> dict[str, Any]:
    """Run crop recommendation directly in-process using the existing module."""
    from modules.recommendation.crop_predictor import recommend_crop

    temperature = data.get("temperature")
    humidity = data.get("humidity")
    location = data.get("location")

    if temperature is None or humidity is None:
        if not isinstance(location, str) or not location.strip():
            raise FarmNetAPIError(
                "Farm location is required when temperature and humidity are not provided."
            )
        fetched_weather = _get_weather(location)
        temperature = fetched_weather["temperature"]
        humidity = fetched_weather["humidity"]

    weather = {
        "temperature": float(temperature),
        "humidity": float(humidity),
    }

    try:
        result = recommend_crop(
            soil=str(data["soil"]),
            season=str(data["season"]),
            water_source=str(data["water_source"]),
            soil_ph=float(data["soil_ph"]),
            temperature=weather["temperature"],
            humidity=weather["humidity"],
            nitrogen=float(data["N"]),
            phosphorus=float(data["P"]),
            potassium=float(data["K"]),
            top_k=int(data.get("top_k", 3)),
        )
    except FileNotFoundError as exc:
        raise FarmNetAPIError("Crop recommendation model file is missing from models/.") from exc
    except ValueError as exc:
        raise FarmNetAPIError(str(exc)) from exc
    except Exception as exc:
        raise FarmNetAPIError(f"Crop recommendation failed: {exc}") from exc

    return {**result, "weather": weather}


def _validate_image(image_bytes: bytes, filename: str, content_type: str | None) -> None:
    normalized_type = (content_type or "").lower().split(";")[0].strip()
    suffix = Path(filename or "").suffix.lower()
    if normalized_type and normalized_type not in ALLOWED_IMAGE_CONTENT_TYPES:
        if not (normalized_type == "application/octet-stream" and suffix in ALLOWED_IMAGE_EXTENSIONS):
            raise FarmNetAPIError(
                "Unsupported file format. Upload a JPEG, PNG, WEBP, or GIF crop leaf image."
            )
    elif not normalized_type and suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise FarmNetAPIError(
            "Unsupported file format. Upload a JPEG, PNG, WEBP, or GIF crop leaf image."
        )
    if not image_bytes:
        raise FarmNetAPIError("Uploaded image file is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise FarmNetAPIError("Uploaded image exceeds the 15 MB size limit.")


def predict_disease_local(
    image_bytes: bytes,
    filename: str,
    content_type: str | None = None,
) -> dict[str, Any]:
    """Run disease classification directly in-process (lazy-loads TensorFlow)."""
    _validate_image(image_bytes, filename, content_type)
    from modules.disease_detection.predict import predict

    try:
        result = predict(image_bytes)
    except FileNotFoundError as exc:
        raise FarmNetAPIError("Disease model or class mapping file is missing from models/.") from exc
    except ValueError as exc:
        raise FarmNetAPIError(str(exc)) from exc
    except Exception as exc:
        raise FarmNetAPIError(f"Disease detection failed: {exc}") from exc

    return {
        "disease_class": result["class"],
        "confidence": result["confidence"],
        "crop": result["crop"],
        "disease_name": result["disease_name"],
        "is_healthy": result["is_healthy"],
        "status": result["status"],
        "description": result["description"],
        "suggested_action": result["suggested_action"],
        "top_predictions": list(result.get("top_predictions", [])),
    }
