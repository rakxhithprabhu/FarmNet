"""
Tests for the FastAPI endpoints.

Uses TestClient to exercise all three routers without starting a server.
"""

from __future__ import annotations

from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app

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

    def test_crop_recommendation_uses_location_weather(self, monkeypatch):
        from api.routers import recommendation_router

        calls = {}
        monkeypatch.setattr(
            recommendation_router,
            "get_weather",
            lambda location: {"temperature": 28.5, "humidity": 65.0, "rainfall": 0.0},
        )

        def fake_recommend_crop(**values):
            calls.update(values)
            return {
                "crop": "rice",
                "recommendations": [{"crop": "rice", "confidence": 0.9}],
            }

        monkeypatch.setattr(recommendation_router, "recommend_crop", fake_recommend_crop)
        response = client.post("/api/recommend/crop", json={
            "soil": "Alluvial soil",
            "season": "kharif",
            "water_source": "irrigated",
            "soil_ph": 6.5,
            "N": 90,
            "P": 42,
            "K": 43,
            "location": "Bengaluru",
        })

        assert response.status_code == 200
        assert response.json()["crop"] == "rice"
        assert response.json()["weather"] == {
            "temperature": 28.5,
            "humidity": 65.0,
        }
        assert calls["temperature"] == 28.5
        assert calls["humidity"] == 65.0
        assert calls["nitrogen"] == 90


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

    def test_predict_with_location_fetches_missing_weather(self, monkeypatch):
        import importlib

        yield_router = importlib.import_module("api.routers.yield_router")
        predictor = importlib.import_module("modules.yield_prediction.predict")
        weather = {"temperature": 28.5, "humidity": 65.0, "rainfall": 200.0}
        model_inputs = {}

        monkeypatch.setattr(yield_router, "get_weather", lambda location: weather)
        def fake_predict(values):
            model_inputs.update(values)
            return 4.2

        monkeypatch.setattr(predictor, "predict", fake_predict)

        response = client.post("/api/yield/predict", json={
            "soil_type": "clay",
            "location": "Karnataka",
            "area_hectares": 2.5,
            "crop_type": "rice",
            "season": "kharif",
        })

        assert response.status_code == 200
        assert response.json()["weather"] == weather
        assert model_inputs["rainfall_mm"] == 200.0
        assert model_inputs["temperature_c"] == 28.5
        assert model_inputs["humidity_pct"] == 65.0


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
