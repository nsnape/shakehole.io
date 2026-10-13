from fastapi.testclient import TestClient

from shakehole_detector.pipeline import Detection
from shakehole_detector.webapp.app import app

client = TestClient(app)


def test_index_serves_html():
    response = client.get("/")
    assert response.status_code == 200
    assert "Shakehole Detector" in response.text


def test_config_endpoint_omits_key_when_unset(monkeypatch):
    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    response = client.get("/api/config")
    assert response.status_code == 200
    assert response.json() == {"google_maps_browser_key": None}


def test_config_endpoint_returns_key_when_set(monkeypatch):
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "fake-key-for-test")
    response = client.get("/api/config")
    assert response.status_code == 200
    assert response.json() == {"google_maps_browser_key": "fake-key-for-test"}


def test_detect_endpoint_returns_geojson(monkeypatch):
    def fake_run_detection(
        min_lat, min_lng, max_lat, max_lng, provider, zoom=None, detector=None, large_params=None, small_params=None
    ):
        return [
            Detection(
                lat=54.1,
                lng=-2.1,
                diameter_m=10.0,
                label="large",
                bbox=(54.0999, -2.1001, 54.1001, -2.0999),
            )
        ]

    import shakehole_detector.webapp.app as app_module

    monkeypatch.setattr(app_module, "run_detection", fake_run_detection)
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "fake-key-for-test")

    response = client.post(
        "/api/detect",
        json={"min_lat": 54.0, "min_lng": -2.2, "max_lat": 54.2, "max_lng": -2.0},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "FeatureCollection"
    assert len(body["features"]) == 1
    assert body["features"][0]["properties"]["label"] == "large"


def test_detect_endpoint_rejects_unknown_provider():
    response = client.post(
        "/api/detect",
        json={
            "min_lat": 54.0,
            "min_lng": -2.2,
            "max_lat": 54.2,
            "max_lng": -2.0,
            "provider": "not-a-real-provider",
        },
    )
    assert response.status_code == 400


def test_detect_endpoint_requires_api_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    response = client.post(
        "/api/detect",
        json={"min_lat": 54.0, "min_lng": -2.2, "max_lat": 54.2, "max_lng": -2.0},
    )
    assert response.status_code == 400
