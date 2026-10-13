from fastapi.testclient import TestClient

from shakehole_detector.pipeline import Detection
from shakehole_detector.providers.base import ProviderError
from shakehole_detector.webapp.app import app

client = TestClient(app)


def test_index_serves_html():
    response = client.get("/")
    assert response.status_code == 200
    assert "Shakehole Detector" in response.text


def test_preview_endpoint_returns_stitched_image(monkeypatch):
    def fake_fetch_preview_image(min_lat, min_lng, max_lat, max_lng, provider, zoom=None):
        return b"fake-jpeg-bytes", (54.09, -2.11, 54.11, -2.09)

    import shakehole_detector.webapp.app as app_module

    monkeypatch.setattr(app_module, "fetch_preview_image", fake_fetch_preview_image)
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "fake-key-for-test")

    response = client.post(
        "/api/preview",
        json={"min_lat": 54.0, "min_lng": -2.2, "max_lat": 54.2, "max_lng": -2.0},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["image_data_url"].startswith("data:image/jpeg;base64,")
    assert body["bounds"] == {"south": 54.09, "west": -2.11, "north": 54.11, "east": -2.09}


def test_preview_endpoint_requires_api_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    response = client.post(
        "/api/preview",
        json={"min_lat": 54.0, "min_lng": -2.2, "max_lat": 54.2, "max_lng": -2.0},
    )
    assert response.status_code == 400


def test_detect_endpoint_returns_geojson(monkeypatch):
    def fake_run_detection(
        min_lat,
        min_lng,
        max_lat,
        max_lng,
        provider,
        zoom=None,
        detector=None,
        large_params=None,
        small_params=None,
        enabled_labels=None,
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


def test_detect_endpoint_rejects_both_detectors_disabled(monkeypatch):
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "fake-key-for-test")
    response = client.post(
        "/api/detect",
        json={
            "min_lat": 54.0,
            "min_lng": -2.2,
            "max_lat": 54.2,
            "max_lng": -2.0,
            "large_enabled": False,
            "small_enabled": False,
        },
    )
    assert response.status_code == 400
    assert "at least one detector" in response.json()["detail"]


def test_detect_endpoint_passes_enabled_labels_to_pipeline(monkeypatch):
    captured = {}

    def fake_run_detection(
        min_lat,
        min_lng,
        max_lat,
        max_lng,
        provider,
        zoom=None,
        detector=None,
        large_params=None,
        small_params=None,
        enabled_labels=None,
    ):
        captured["enabled_labels"] = enabled_labels
        return []

    import shakehole_detector.webapp.app as app_module

    monkeypatch.setattr(app_module, "run_detection", fake_run_detection)
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "fake-key-for-test")

    response = client.post(
        "/api/detect",
        json={
            "min_lat": 54.0,
            "min_lng": -2.2,
            "max_lat": 54.2,
            "max_lng": -2.0,
            "large_enabled": False,
            "small_enabled": True,
        },
    )

    assert response.status_code == 200
    assert captured["enabled_labels"] == {"small"}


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


def test_detect_endpoint_rejects_oversized_area_as_400_not_bare_500(monkeypatch):
    # Uses the real (unmocked) pipeline: a bbox this large exceeds MAX_TILES
    # and should fail fast, before ever reaching the network/provider.
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "fake-key-for-test")
    response = client.post(
        "/api/detect",
        json={"min_lat": 54.0, "min_lng": -3.0, "max_lat": 55.0, "max_lng": -1.0},
    )
    assert response.status_code == 400
    assert "exceeds the safety limit" in response.json()["detail"]


def test_detect_endpoint_surfaces_provider_error_as_400_not_bare_500(monkeypatch):
    def fake_run_detection(
        min_lat,
        min_lng,
        max_lat,
        max_lng,
        provider,
        zoom=None,
        detector=None,
        large_params=None,
        small_params=None,
        enabled_labels=None,
    ):
        raise ProviderError("Google Static Maps request failed (HTTP 403): not authorized")

    import shakehole_detector.webapp.app as app_module

    monkeypatch.setattr(app_module, "run_detection", fake_run_detection)
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "fake-key-for-test")

    response = client.post(
        "/api/detect",
        json={"min_lat": 54.0, "min_lng": -2.2, "max_lat": 54.2, "max_lng": -2.0},
    )

    assert response.status_code == 400
    assert "not authorized" in response.json()["detail"]


def test_preview_endpoint_surfaces_provider_error_as_400_not_bare_500(monkeypatch):
    def fake_fetch_preview_image(min_lat, min_lng, max_lat, max_lng, provider, zoom=None):
        raise ProviderError("Google Static Maps request failed (HTTP 403): not authorized")

    import shakehole_detector.webapp.app as app_module

    monkeypatch.setattr(app_module, "fetch_preview_image", fake_fetch_preview_image)
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "fake-key-for-test")

    response = client.post(
        "/api/preview",
        json={"min_lat": 54.0, "min_lng": -2.2, "max_lat": 54.2, "max_lng": -2.0},
    )

    assert response.status_code == 400
    assert "not authorized" in response.json()["detail"]
