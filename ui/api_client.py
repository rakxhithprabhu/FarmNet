"""HTTP client for the FarmNet FastAPI backend."""

from __future__ import annotations

import mimetypes
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import requests

DEFAULT_API_URL = "http://127.0.0.1:8000"


def resolve_api_url(
    secrets: Mapping[str, Any] | None = None,
    default: str | None = None,
) -> str | None:
    """Resolve the backend API URL from env var, Streamlit secrets, or default."""
    env_url = os.getenv("FARMNET_API_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    if secrets is not None:
        try:
            secret_url = str(secrets.get("FARMNET_API_URL", "")).strip()
        except Exception:
            secret_url = ""
        if secret_url:
            return secret_url.rstrip("/")
    return default.rstrip("/") if default else None


class FarmNetAPIError(RuntimeError):
    """A user-safe error raised when the backend request cannot be completed."""


_IMAGE_MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def _infer_image_mime_type(filename: str, content_type: str | None = None) -> str:
    if content_type and content_type.startswith("image/"):
        return content_type
    suffix = Path(filename).suffix.lower()
    if suffix in _IMAGE_MIME_TYPES:
        return _IMAGE_MIME_TYPES[suffix]
    guessed, _ = mimetypes.guess_type(filename)
    if guessed and guessed.startswith("image/"):
        return guessed
    return "image/jpeg"


def _post(base_url: str, endpoint: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}{endpoint}"
    try:
        response = requests.post(url, json=payload, timeout=timeout)
    except requests.Timeout as exc:
        raise FarmNetAPIError(
            f"The FarmNet service at {url} took too long to respond."
        ) from exc
    except requests.ConnectionError as exc:
        raise FarmNetAPIError(
            f"Unable to connect to the FarmNet prediction service at {url}. "
            "Please start the backend with the documented command."
        ) from exc
    except requests.RequestException as exc:
        raise FarmNetAPIError(
            f"The FarmNet service request to {url} could not be completed."
        ) from exc

    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", "The backend rejected the request.")
        except ValueError:
            detail = "The backend rejected the request."
        raise FarmNetAPIError(f"FarmNet returned HTTP {response.status_code}: {detail}")
    try:
        result = response.json()
    except ValueError as exc:
        raise FarmNetAPIError("The backend returned an invalid response.") from exc
    if not isinstance(result, dict):
        raise FarmNetAPIError("The backend returned an invalid response.")
    return result


def predict_yield(data: dict[str, Any], base_url: str, timeout: float = 10.0) -> dict[str, Any]:
    """Call the existing yield prediction endpoint."""
    return _post(base_url, "/api/yield/predict", data, timeout)


def recommend_crop(data: dict[str, Any], base_url: str, timeout: float = 10.0) -> dict[str, Any]:
    """Call the existing trained crop recommendation endpoint."""
    return _post(base_url, "/api/recommend/crop", data, timeout)


def predict_disease(
    image_bytes: bytes,
    filename: str,
    base_url: str,
    timeout: float = 30.0,
    content_type: str | None = None,
) -> dict[str, Any]:
    """Upload one crop image to the existing disease endpoint."""
    url = f"{base_url.rstrip('/')}/api/disease/predict"
    mime_type = _infer_image_mime_type(filename, content_type)
    try:
        response = requests.post(
            url,
            files={"file": (filename, image_bytes, mime_type)},
            timeout=timeout,
        )
    except requests.Timeout as exc:
        raise FarmNetAPIError("Disease detection took too long to respond.") from exc
    except requests.ConnectionError as exc:
        raise FarmNetAPIError(
            f"Unable to connect to the FarmNet disease service at {url}. "
            "Please start the backend with the documented command."
        ) from exc
    except requests.RequestException as exc:
        raise FarmNetAPIError("The disease detection service could not be reached.") from exc
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", "The image could not be processed.")
        except ValueError:
            detail = "The image could not be processed."
        raise FarmNetAPIError(f"FarmNet returned HTTP {response.status_code}: {detail}")
    try:
        result = response.json()
    except ValueError as exc:
        raise FarmNetAPIError("The disease service returned an invalid response.") from exc
    if not isinstance(result, dict):
        raise FarmNetAPIError("The disease service returned an invalid response.")
    return result
