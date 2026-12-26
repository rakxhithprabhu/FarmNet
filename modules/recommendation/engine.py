"""
Recommendation Engine for Fertiliser and Medicine suggestions.

This module uses a **rule-based** approach that combines:
* Predicted disease class (from disease detection)
* Predicted yield level (from yield prediction)
* Current weather conditions (temperature, humidity)

The rules are intentionally transparent so that domain experts can audit
and extend them without retraining a model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_RULES: dict[str, Any] = json.loads(
    Path(__file__).with_name("rules_kb.json").read_text(encoding="utf-8")
)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class Recommendation:
    """Container for a single recommendation."""
    fertilizer: str
    medicine: str
    notes: str = ""


# ---------------------------------------------------------------------------
# Disease → medicine mapping
# ---------------------------------------------------------------------------
DISEASE_MEDICINE_MAP: dict[str, str] = _RULES["disease_treatments"]

# ---------------------------------------------------------------------------
# Yield-level thresholds (tons / hectare)
# ---------------------------------------------------------------------------
LOW_YIELD_THRESHOLD = _RULES["yield_thresholds"]["low"]
HIGH_YIELD_THRESHOLD = _RULES["yield_thresholds"]["high"]


def recommend_crop(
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
) -> dict:
    """Delegate crop prediction to the trained recommendation pipeline."""
    from modules.recommendation.predict import recommend_crop as predict_crop

    return predict_crop(
        soil=soil,
        season=season,
        water_source=water_source,
        soil_ph=soil_ph,
        temperature=temperature,
        humidity=humidity,
        nitrogen=nitrogen,
        phosphorus=phosphorus,
        potassium=potassium,
        top_k=top_k,
    )


def _classify_yield(yield_value: float) -> str:
    if yield_value < LOW_YIELD_THRESHOLD:
        return "low"
    elif yield_value < HIGH_YIELD_THRESHOLD:
        return "medium"
    return "high"


# ---------------------------------------------------------------------------
# Fertiliser recommendation rules
# ---------------------------------------------------------------------------

def _recommend_fertilizer(
    yield_level: str,
    temperature: float | None = None,
    humidity: float | None = None,
    soil_type: str | None = None,
) -> str:
    """Simple rule-based fertiliser recommendation."""
    base = _RULES["fertilizer_by_yield"][yield_level]

    # Weather adjustments
    if temperature is not None and temperature > 35:
        base += _RULES["adjustments"]["temperature_above_35"]
    if humidity is not None and humidity > 80:
        base += _RULES["adjustments"]["humidity_above_80"]
    if soil_type and soil_type.lower() in ("sandy", "loamy sand"):
        base += _RULES["adjustments"]["sandy_soil"]

    return base


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def recommend(
    disease_class: str | None = None,
    predicted_yield: float | None = None,
    temperature: float | None = None,
    humidity: float | None = None,
    soil_type: str | None = None,
) -> Recommendation:
    """
    Generate fertiliser and medicine recommendations.

    Parameters
    ----------
    disease_class : str, optional
        Disease class name from the disease detection model.
    predicted_yield : float, optional
        Predicted crop yield in tons/hectare.
    temperature : float, optional
        Current temperature in °C.
    humidity : float, optional
        Current relative humidity (%).
    soil_type : str, optional
        Soil type string (e.g., "clay", "sandy").

    Returns
    -------
    Recommendation
    """
    # Medicine
    medicine = "No specific medicine recommended"
    if disease_class:
        medicine = DISEASE_MEDICINE_MAP.get(
            disease_class,
            f"Consult local agronomist for '{disease_class}'",
        )

    # Fertiliser
    yield_level = _classify_yield(predicted_yield) if predicted_yield is not None else "medium"
    fertilizer = _recommend_fertilizer(yield_level, temperature, humidity, soil_type)

    notes_parts: list[str] = []
    if predicted_yield is not None:
        notes_parts.append(f"Yield level: {yield_level} ({predicted_yield:.2f} t/ha)")
    if disease_class:
        notes_parts.append(f"Detected disease: {disease_class}")
    if temperature is not None:
        notes_parts.append(f"Temperature: {temperature}°C")
    if humidity is not None:
        notes_parts.append(f"Humidity: {humidity}%")

    return Recommendation(
        fertilizer=fertilizer,
        medicine=medicine,
        notes=" | ".join(notes_parts) if notes_parts else "General recommendation",
    )
