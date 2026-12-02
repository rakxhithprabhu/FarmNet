from __future__ import annotations

import pytest

from api.services import weather


def test_get_weather_requires_api_key(monkeypatch):
    monkeypatch.setattr(weather, "WEATHER_API_KEY", "")

    with pytest.raises(weather.WeatherServiceError, match="WEATHER_API_KEY is missing"):
        weather.get_weather("Karnataka")


def test_get_weather_maps_openweather_response(monkeypatch):
    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "main": {"temp": 28.5, "humidity": 65},
                "rain": {"1h": 3.2},
            }

    monkeypatch.setattr(weather, "WEATHER_API_KEY", "test-key")
    monkeypatch.setattr(weather.requests, "get", lambda *args, **kwargs: FakeResponse())

    assert weather.get_weather("Karnataka") == {
        "temperature": 28.5,
        "humidity": 65.0,
        "rainfall": 3.2,
    }
