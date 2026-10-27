import pytest
from fastapi.testclient import TestClient

from shakehole_detector import sets as sets_store
from shakehole_detector.pipeline import Detection
from shakehole_detector.providers.base import ProviderError
from shakehole_detector.webapp.app import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolated_sets_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(sets_store.SETS_DIR_ENV_VAR, str(tmp_path / "sets"))
    yield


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


def _sample_feature(label="large", lat=54.1, lng=-2.1, diameter_m=10.0):
    return {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[lng - 0.0001, lat - 0.0001], [lng + 0.0001, lat - 0.0001],
                             [lng + 0.0001, lat + 0.0001], [lng - 0.0001, lat + 0.0001],
                             [lng - 0.0001, lat - 0.0001]]],
        },
        "properties": {"label": label, "diameter_m": diameter_m, "center": [lng, lat]},
    }


def test_sets_crud_lifecycle_via_api():
    assert client.get("/api/sets").json() == []

    created = client.post("/api/sets", json={"name": "My set 1"}).json()
    assert created["name"] == "My set 1"
    assert created["count"] == 0

    listed = client.get("/api/sets").json()
    assert len(listed) == 1 and listed[0]["id"] == created["id"]

    add_response = client.post(
        f"/api/sets/{created['id']}/features", json={"features": [_sample_feature(), _sample_feature()]}
    )
    assert add_response.status_code == 200
    body = add_response.json()
    assert body["added"] == 1 and body["skipped"] == 1  # second is a duplicate of the first
    assert body["count"] == 1

    fetched = client.get(f"/api/sets/{created['id']}").json()
    assert len(fetched["features"]) == 1

    renamed = client.patch(f"/api/sets/{created['id']}", json={"name": "Renamed"}).json()
    assert renamed["name"] == "Renamed"

    delete_response = client.delete(f"/api/sets/{created['id']}")
    assert delete_response.status_code == 200
    assert client.get("/api/sets").json() == []


def test_get_rename_delete_unknown_set_returns_404():
    assert client.get("/api/sets/unknown").status_code == 404
    assert client.patch("/api/sets/unknown", json={"name": "x"}).status_code == 404
    assert client.delete("/api/sets/unknown").status_code == 404
    assert client.post("/api/sets/unknown/features", json={"features": []}).status_code == 404


def test_export_sets_as_geojson():
    created = client.post("/api/sets", json={"name": "Set"}).json()
    client.post(f"/api/sets/{created['id']}/features", json={"features": [_sample_feature()]})

    response = client.get("/api/sets/export", params={"ids": created["id"], "format": "geojson"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/geo+json")
    body = response.json()
    assert body["type"] == "FeatureCollection"
    assert len(body["features"]) == 1


def test_export_sets_as_kmz():
    created = client.post("/api/sets", json={"name": "Set"}).json()
    client.post(f"/api/sets/{created['id']}/features", json={"features": [_sample_feature()]})

    response = client.get("/api/sets/export", params={"ids": created["id"], "format": "kmz"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/vnd.google-earth.kmz"
    assert response.content[:2] == b"PK"  # zip file signature


def test_export_sets_rejects_unknown_format():
    created = client.post("/api/sets", json={"name": "Set"}).json()
    response = client.get("/api/sets/export", params={"ids": created["id"], "format": "shapefile"})
    assert response.status_code == 400


def test_import_set_from_geojson_upload():
    import json

    content = json.dumps({"type": "FeatureCollection", "features": [_sample_feature()]}).encode("utf-8")
    response = client.post(
        "/api/sets/import",
        data={"name": "Imported"},
        files={"file": ("upload.geojson", content, "application/geo+json")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "Imported"
    assert body["count"] == 1


def test_import_set_rejects_unsupported_file_type():
    response = client.post(
        "/api/sets/import",
        data={"name": "Imported"},
        files={"file": ("upload.txt", b"not geojson", "text/plain")},
    )
    assert response.status_code == 400


def test_remove_by_bbox_removes_intersecting_features_only():
    created = client.post("/api/sets", json={"name": "Set"}).json()
    client.post(
        f"/api/sets/{created['id']}/features",
        json={"features": [_sample_feature(lat=54.1, lng=-2.1), _sample_feature(lat=54.5, lng=-2.5)]},
    )

    response = client.post(
        f"/api/sets/{created['id']}/remove-by-bbox",
        json={"min_lat": 54.0995, "min_lng": -2.1005, "max_lat": 54.1005, "max_lng": -2.0995},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["removed"] == 1
    assert body["count"] == 1
    assert len(body["removed_features"]) == 1
    assert body["removed_features"][0]["properties"]["center"] == [-2.1, 54.1]

    remaining = client.get(f"/api/sets/{created['id']}").json()
    assert len(remaining["features"]) == 1
    assert remaining["features"][0]["properties"]["center"] == [-2.5, 54.5]

    # The removed features can be restored by re-adding them (undo).
    undo = client.post(
        f"/api/sets/{created['id']}/features", json={"features": body["removed_features"]}
    ).json()
    assert undo["added"] == 1 and undo["count"] == 2


def test_remove_by_bbox_unknown_set_returns_404():
    response = client.post(
        "/api/sets/unknown/remove-by-bbox",
        json={"min_lat": 0, "min_lng": 0, "max_lat": 1, "max_lng": 1},
    )
    assert response.status_code == 404
