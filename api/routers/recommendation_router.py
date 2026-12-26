"""
Router for the Recommendation API.

Endpoints
---------
POST /api/recommend/
    Accept disease class, yield, and weather data; return suggestions.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from fastapi import HTTPException
from pydantic import BaseModel, Field

from api.services.weather import WeatherServiceError, get_weather
from modules.recommendation.predict import recommend_crop as _predict_crop
from modules.recommendation.engine import recommend, Recommendation

router = APIRouter()


def recommend_crop(**values: Any) -> dict[str, Any]:
    """Use saved recommendation artifacts while preserving API confidence units."""
    result = _predict_crop(**values)
    return {
        **result,
        "recommendations": [
            {**item, "confidence": round(float(item["confidence"]) / 100, 4)}
            for item in result["recommendations"]
        ],
    }


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class RecommendationInput(BaseModel):
    """Inputs for generating recommendations."""
    disease_class: str | None = Field(None, json_schema_extra={"example": "Tomato___Late_blight"})
    predicted_yield: float | None = Field(None, ge=0, json_schema_extra={"example": 3.5})
    temperature: float | None = Field(None, json_schema_extra={"example": 30.0})
    humidity: float | None = Field(None, ge=0, le=100, json_schema_extra={"example": 70.0})
    soil_type: str | None = Field(None, json_schema_extra={"example": "clay"})


class RecommendationOutput(BaseModel):
    fertilizer: str
    medicine: str
    notes: str


class CropRecommendationInput(BaseModel):
    """Inputs for the trained crop recommendation model."""

    soil: str = Field(..., min_length=1)
    season: str = Field(..., min_length=1)
    water_source: str = Field(..., min_length=1)
    soil_ph: float = Field(..., ge=0, le=14)
    N: float = Field(..., ge=0)
    P: float = Field(..., ge=0)
    K: float = Field(..., ge=0)
    location: str | None = Field(None, min_length=1)
    temperature: float | None = None
    humidity: float | None = Field(None, ge=0, le=100)
    top_k: int = Field(3, ge=1, le=20)


class CropRecommendationOutput(BaseModel):
    crop: str
    recommendations: list[dict[str, str | float]]
    weather: dict[str, float] | None = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/", response_model=RecommendationOutput)
async def get_recommendation(data: RecommendationInput):
    """Return fertiliser and medicine recommendations."""
    rec: Recommendation = recommend(
        disease_class=data.disease_class,
        predicted_yield=data.predicted_yield,
        temperature=data.temperature,
        humidity=data.humidity,
        soil_type=data.soil_type,
    )
    return RecommendationOutput(
        fertilizer=rec.fertilizer,
        medicine=rec.medicine,
        notes=rec.notes,
    )


@router.post("/crop", response_model=CropRecommendationOutput)
def get_crop_recommendation(data: CropRecommendationInput):
    """Return ranked crop recommendations using farm and weather conditions."""
    temperature = data.temperature
    humidity = data.humidity
    weather: dict[str, float] | None = None

    if temperature is None or humidity is None:
        if not data.location:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Farm location is required when temperature and humidity "
                    "are not provided."
                ),
            )
        try:
            fetched_weather = get_weather(data.location)
        except WeatherServiceError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        temperature = fetched_weather["temperature"]
        humidity = fetched_weather["humidity"]
        weather = {
            "temperature": temperature,
            "humidity": humidity,
        }
    else:
        weather = {
            "temperature": temperature,
            "humidity": humidity,
        }

    try:
        result = recommend_crop(
            soil=data.soil,
            season=data.season,
            water_source=data.water_source,
            soil_ph=data.soil_ph,
            temperature=temperature,
            humidity=humidity,
            nitrogen=data.N,
            phosphorus=data.P,
            potassium=data.K,
            top_k=data.top_k,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return CropRecommendationOutput(**result, weather=weather)
