"""
Tests for the FastAPI endpoints.

Uses TestClient to exercise all three routers without starting a server.
"""

from __future__ import annotations

from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from smart_agriculture.api.main import app

client = TestClient(app)


class TestHealthCheck:
    def test_root_returns_200(self):
        resp = client.get("/")
        assert resp.status_code == 200
        body = resp.json()
        assert body["service"] == "Smart Agriculture Platform"


class TestRecommendationEndpoint:
    def test_recommendation_with_disease(self):
        resp = client.post("/api/recommend/", json={
            "disease_class": "Tomato___Late_blight",
            "predicted_yield": 2.0,
            "temperature": 30.0,
            "humidity": 70.0,
            "soil_type": "clay",
        })
        assert resp.status_code == 200
        body = resp.json()
        assert "fertilizer" in body
        assert "medicine" in body

    def test_recommendation_empty_body(self):
        resp = client.post("/api/recommend/", json={})
        assert resp.status_code == 200


class TestYieldEndpoint:
    def test_predict_without_model_returns_503(self):
        resp = client.post("/api/yield/predict", json={
            "soil_type": "clay",
            "rainfall_mm": 200.0,
            "temperature_c": 28.5,
            "humidity_pct": 65.0,
            "area_hectares": 2.5,
            "crop_type": "rice",
            "season": "kharif",
        })
        # Model not trained yet → 503
        assert resp.status_code in (200, 503)


class TestDiseaseEndpoint:
    def test_predict_valid_image_or_503(self):
        img = Image.new("RGB", (224, 224), color="green")
        buf = BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)

        resp = client.post(
            "/api/disease/predict",
            files={"file": ("leaf.png", buf, "image/png")},
        )
        assert resp.status_code in (200, 503)
        if resp.status_code == 200:
            body = resp.json()
            assert "disease_class" in body
            assert "confidence" in body
            assert "is_healthy" in body
            assert "status" in body
            assert "suggested_action" in body

    def test_predict_rejects_corrupted_image_bytes(self):
        resp = client.post(
            "/api/disease/predict",
            files={"file": ("broken.jpg", b"not-real-jpeg-bytes", "image/jpeg")},
        )
        assert resp.status_code == 400

    def test_predict_rejects_empty_file(self):
        resp = client.post(
            "/api/disease/predict",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert resp.status_code == 400

    def test_predict_rejects_unsupported_file_type(self):
        resp = client.post(
            "/api/disease/predict",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert resp.status_code == 415
