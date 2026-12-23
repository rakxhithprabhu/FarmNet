from __future__ import annotations

import pytest
import requests

from ui.api_client import FarmNetAPIError, _post, predict_disease, resolve_api_url


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self.payload = payload

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def test_api_client_posts_payload(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured.update(url=url, json=json, timeout=timeout)
        return FakeResponse(payload={"predicted_yield": 4.2, "unit": "tons/hectare"})

    monkeypatch.setattr("ui.api_client.requests.post", fake_post)
    result = _post("http://localhost:8000/", "/api/yield/predict", {"crop_type": "rice"}, 5)
    assert result["predicted_yield"] == 4.2
    assert captured == {
        "url": "http://localhost:8000/api/yield/predict",
        "json": {"crop_type": "rice"},
        "timeout": 5,
    }


def test_api_client_handles_connection_error(monkeypatch):
    def fake_post(*args, **kwargs):
        raise requests.ConnectionError

    monkeypatch.setattr("ui.api_client.requests.post", fake_post)
    with pytest.raises(FarmNetAPIError, match="Unable to connect"):
        _post("http://localhost:8000", "/api/recommend/crop", {}, 5)


def test_api_client_handles_invalid_response(monkeypatch):
    monkeypatch.setattr("ui.api_client.requests.post", lambda *args, **kwargs: FakeResponse(payload=[]))
    with pytest.raises(FarmNetAPIError, match="invalid response"):
        _post("http://localhost:8000", "/api/recommend/crop", {}, 5)


def test_predict_disease_client_infers_mime_and_parses_result(monkeypatch):
    captured = {}

    def fake_post(url, files, timeout):
        captured.update(url=url, files=files, timeout=timeout)
        return FakeResponse(
            payload={
                "disease_class": "Tomato___healthy",
                "confidence": 0.98,
                "is_healthy": True,
                "status": "Healthy",
            }
        )

    monkeypatch.setattr("ui.api_client.requests.post", fake_post)
    result = predict_disease(b"pngbytes", "leaf.png", "http://localhost:8000/")
    assert result["disease_class"] == "Tomato___healthy"
    assert captured["url"] == "http://localhost:8000/api/disease/predict"
    assert captured["files"]["file"] == ("leaf.png", b"pngbytes", "image/png")


class _DummyCtx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _RecordingStreamlit:
    def __init__(self):
        self.markdown_calls: list[str] = []
        self.error_calls: list[str] = []
        self.info_calls: list[str] = []
        self.write_calls: list[str] = []

    def markdown(self, body: str, unsafe_allow_html: bool = False):
        self.markdown_calls.append(body)

    def error(self, message: str):
        self.error_calls.append(message)

    def info(self, message: str):
        self.info_calls.append(message)

    def write(self, message: str):
        self.write_calls.append(message)

    def container(self, **kwargs):
        return _DummyCtx()

    def expander(self, label: str):
        return _DummyCtx()


def _assert_clean_html_blocks(calls: list[str]) -> None:
    for body in calls:
        lines = body.splitlines()
        assert lines, "Expected non-empty HTML block"
        assert all(line.strip() for line in lines), f"Blank line found in HTML block: {body!r}"
        assert all(not line.startswith("    ") for line in lines), (
            f"Indented line found in HTML block: {body!r}"
        )


def test_show_yield_result_renders_actual_r2_only_when_present(monkeypatch):
    from ui import components

    fake_st = _RecordingStreamlit()
    monkeypatch.setattr(components, "st", fake_st)

    components.show_yield_result(
        {
            "predicted_yield": 4.02,
            "unit": "tons/hectare",
            "weather": {"temperature": 28.0, "humidity": 65.0, "rainfall": 12.0},
        }
    )
    _assert_clean_html_blocks(fake_st.markdown_calls)
    rendered_without_r2 = "\n".join(fake_st.markdown_calls)
    assert "4.02 tons/hectare" in rendered_without_r2
    assert "R² Score" not in rendered_without_r2
    assert "28.0 °C" in rendered_without_r2

    fake_st.markdown_calls.clear()
    components.show_yield_result({"predicted_yield": 4.02, "unit": "tons/hectare", "r2_score": 0.912})
    _assert_clean_html_blocks(fake_st.markdown_calls)
    assert "R² Score: 0.912" in "\n".join(fake_st.markdown_calls)


def test_show_recommendations_and_weather_card(monkeypatch):
    from ui import components

    fake_st = _RecordingStreamlit()
    monkeypatch.setattr(components, "st", fake_st)

    components.render_weather_card({"temperature": 28.5, "humidity": 65.0, "rainfall": 0.0})
    _assert_clean_html_blocks(fake_st.markdown_calls)
    assert "28.5°C" in fake_st.markdown_calls[-1]
    assert "65% Humidity" in fake_st.markdown_calls[-1]

    components.show_recommendations(
        {
            "crop": "rice",
            "recommendations": [
                {"crop": "rice", "confidence": 0.91},
                {"crop": "maize", "confidence": 0.06},
                {"crop": "cotton", "confidence": 0.03},
            ],
            "weather": {"temperature": 28.5, "humidity": 65.0},
        }
    )
    _assert_clean_html_blocks(fake_st.markdown_calls)
    rendered = "\n".join(fake_st.markdown_calls)
    assert "Rice" in rendered
    assert "91.0% match" in rendered


def test_show_disease_result_renders_status_and_confidence(monkeypatch):
    from ui import components

    fake_st = _RecordingStreamlit()
    monkeypatch.setattr(components, "st", fake_st)

    components.show_disease_result(
        {
            "disease_class": "Tomato___Late_blight",
            "confidence": 0.9661,
            "crop": "Tomato",
            "disease_name": "Late blight",
            "is_healthy": False,
            "status": "Diseased",
            "description": "Oomycete disease.",
            "suggested_action": "Apply Mancozeb.",
            "top_predictions": [
                {"crop": "Tomato", "disease_name": "Late blight", "confidence": 0.9661},
                {"crop": "Potato", "disease_name": "Late blight", "confidence": 0.0148},
            ],
        }
    )
    _assert_clean_html_blocks([fake_st.markdown_calls[0]])
    rendered = "\n".join(fake_st.markdown_calls)
    assert "Tomato — Late blight" in rendered
    assert "96.6%" in rendered
    assert fake_st.info_calls == ["Apply Mancozeb."]
    assert len(fake_st.write_calls) == 3


def test_resolve_api_url_precedence(monkeypatch):
    monkeypatch.delenv("FARMNET_API_URL", raising=False)
    assert resolve_api_url({}) is None
    assert (
        resolve_api_url({"FARMNET_API_URL": " https://farmnet-api.onrender.com/ "})
        == "https://farmnet-api.onrender.com"
    )

    class BrokenSecrets:
        def get(self, key, default=None):
            raise FileNotFoundError("no secrets.toml")

    assert resolve_api_url(BrokenSecrets()) is None
    assert resolve_api_url({}, default="http://127.0.0.1:8000") == "http://127.0.0.1:8000"

    monkeypatch.setenv("FARMNET_API_URL", "https://env-backend.example.com/")
    assert (
        resolve_api_url({"FARMNET_API_URL": "https://secret-backend.example.com"})
        == "https://env-backend.example.com"
    )


def test_configure_weather_api_key_from_secrets(monkeypatch):
    from api.services import weather
    from config import settings
    from ui.local_service import configure_weather_api_key

    monkeypatch.delenv("WEATHER_API_KEY", raising=False)
    monkeypatch.setattr(settings, "WEATHER_API_KEY", "")
    monkeypatch.setattr(weather, "WEATHER_API_KEY", "")

    configure_weather_api_key({"WEATHER_API_KEY": "  test-secret-key  "})
    assert settings.WEATHER_API_KEY == "test-secret-key"
    assert weather.WEATHER_API_KEY == "test-secret-key"


def test_local_service_yield_and_crop(monkeypatch):
    from ui import local_service

    monkeypatch.setattr(
        local_service,
        "_get_weather",
        lambda location: {"temperature": 28.0, "humidity": 70.0, "rainfall": 120.0},
    )

    yield_res = local_service.predict_yield_local(
        {
            "soil_type": "clay",
            "area_hectares": 2.5,
            "crop_type": "rice",
            "season": "kharif",
            "location": "Bengaluru",
        }
    )
    assert isinstance(yield_res["predicted_yield"], float)
    assert yield_res["unit"] == "tons/hectare"
    assert yield_res["weather"] == {"temperature": 28.0, "humidity": 70.0, "rainfall": 120.0}

    crop_res = local_service.recommend_crop_local(
        {
            "soil": "Alluvial soil",
            "season": "kharif",
            "water_source": "irrigated",
            "soil_ph": 6.8,
            "N": 90,
            "P": 42,
            "K": 43,
            "location": "Bengaluru",
            "top_k": 3,
        }
    )
    assert isinstance(crop_res["crop"], str)
    assert len(crop_res["recommendations"]) == 3
    assert all(0 <= item["confidence"] <= 1 for item in crop_res["recommendations"])
    assert crop_res["weather"] == {"temperature": 28.0, "humidity": 70.0}


def test_local_service_disease_validation():
    from ui.local_service import predict_disease_local

    with pytest.raises(FarmNetAPIError, match="Unsupported file format"):
        predict_disease_local(b"hello", "notes.txt", "text/plain")
    with pytest.raises(FarmNetAPIError, match="empty"):
        predict_disease_local(b"", "leaf.png", "image/png")


def test_crop_predictor_recovers_from_sklearn_pickle_mismatch(tmp_path, monkeypatch):
    import pandas as pd

    from modules.recommendation import crop_predictor

    fake_model = tmp_path / "crop_recommendation.joblib"
    fake_model.write_bytes(b"incompatible-pickle")
    fake_csv = tmp_path / "crop_recommendation.csv"
    pd.DataFrame(
        [
            {
                "SOIL": "Alluvial soil",
                "SEASON": "kharif",
                "WATER_SOURCE": "irrigated",
                "SOIL_PH": 6.5,
                "TEMP": 28.0,
                "RELATIVE_HUMIDITY": 70.0,
                "N": 90.0,
                "P": 42.0,
                "K": 43.0,
                "CROPS": "rice",
            },
            {
                "SOIL": "Sandy soil",
                "SEASON": "rabi",
                "WATER_SOURCE": "rainfed",
                "SOIL_PH": 7.2,
                "TEMP": 20.0,
                "RELATIVE_HUMIDITY": 45.0,
                "N": 40.0,
                "P": 25.0,
                "K": 20.0,
                "CROPS": "wheat",
            },
        ]
    ).to_csv(fake_csv, index=False)

    monkeypatch.setattr(crop_predictor, "RECOMMENDATION_MODEL_PATH", fake_model)
    monkeypatch.setattr(crop_predictor, "RECOMMENDATION_DATASET_PATH", fake_csv)
    crop_predictor._MODEL_CACHE.clear()

    def raise_cinit(_path):
        raise TypeError("cinit() takes exactly 4 positional arguments (3 given)")

    monkeypatch.setattr(crop_predictor.joblib, "load", raise_cinit)

    result = crop_predictor.recommend_crop(
        soil="Alluvial soil",
        season="kharif",
        water_source="irrigated",
        soil_ph=6.5,
        temperature=28.0,
        humidity=70.0,
        nitrogen=90.0,
        phosphorus=42.0,
        potassium=43.0,
        top_k=2,
    )
    assert result["crop"] in {"rice", "wheat"}
    assert len(result["recommendations"]) == 2
    assert all(0 <= item["confidence"] <= 1 for item in result["recommendations"])
    crop_predictor._MODEL_CACHE.clear()

