"""
Router for the Crop Disease Detection API.

Endpoints
---------
POST /api/disease/predict
    Accept an image upload and return the predicted disease class and details.
POST /api/disease/train
    Trigger model training on a given dataset path.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from config.settings import DISEASE_DATASET_DIR

router = APIRouter()

ALLOWED_IMAGE_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------

class TopPrediction(BaseModel):
    disease_class: str
    crop: str
    disease_name: str
    confidence: float


class DiseaseOutput(BaseModel):
    disease_class: str
    confidence: float
    crop: str
    disease_name: str
    is_healthy: bool
    status: str
    description: str
    suggested_action: str
    top_predictions: list[TopPrediction] = []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_upload_metadata(file: UploadFile) -> None:
    content_type = (file.content_type or "").lower().split(";")[0].strip()
    suffix = Path(file.filename or "").suffix.lower()

    if content_type in ALLOWED_IMAGE_CONTENT_TYPES:
        return
    if content_type in {"", "application/octet-stream"} and suffix in ALLOWED_IMAGE_EXTENSIONS:
        return
    raise HTTPException(
        status_code=415,
        detail="Unsupported file format. Upload a JPEG, PNG, WEBP, or GIF crop leaf image.",
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/predict", response_model=DiseaseOutput)
async def predict_disease(file: UploadFile = File(...)):
<<<<<<< Updated upstream
    """Classify a crop leaf image and return the disease class."""
=======
    """Classify a crop leaf image and return the disease class and management details."""
    _validate_upload_metadata(file)
>>>>>>> Stashed changes
    try:
        from modules.disease_detection.predict import predict

        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
        if len(contents) > MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Uploaded image exceeds the 15 MB size limit.",
            )

        result = predict(contents)
        return DiseaseOutput(
            disease_class=result["class"],
            confidence=result["confidence"],
            crop=result["crop"],
            disease_name=result["disease_name"],
            is_healthy=result["is_healthy"],
            status=result["status"],
            description=result["description"],
            suggested_action=result["suggested_action"],
            top_predictions=[
                TopPrediction(**item) for item in result.get("top_predictions", [])
            ],
        )
    except HTTPException:
        raise
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Disease model not trained yet. Call POST /api/disease/train first.",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/train")
async def train_disease_model(dataset_root: str = str(DISEASE_DATASET_DIR)):
    """
    Train the disease detection model.

    Parameters
    ----------
    dataset_root : str
        Server-side path to PlantVillage dataset root.
    """
    try:
        from modules.disease_detection.predict import clear_model_cache
        from modules.disease_detection.train import train

        summary = train(dataset_root)
        clear_model_cache()
        return {
            k: v
            for k, v in summary.items()
            if k not in {"confusion_matrix", "per_class_report"}
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
