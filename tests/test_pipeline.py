import cv2
import numpy as np

from shakehole_detector.detection import RawDetection
from shakehole_detector.pipeline import (Detection, _dedupe, run_detection,
                                         to_geojson)
from shakehole_detector.providers.base import ImageProvider, ImageTile


class _StubProvider(ImageProvider):
    """Returns a blank encoded image for any tile request."""

    def fetch(self, tile: ImageTile) -> bytes:
        blank = np.zeros((640, 640, 3), dtype=np.uint8)
        success, encoded = cv2.imencode(".jpg", blank)
        assert success
        return encoded.tobytes()


class _StubDetector:
    """Always finds one 'large' shakehole dead centre of the tile."""

    def detect(self, image):
        return [RawDetection(x=310, y=304, width=20, height=20, label="large")]


def test_dedupe_merges_nearby_same_label_detections():
    detections = [
        Detection(lat=54.1, lng=-2.1, diameter_m=10, label="large"),
        Detection(lat=54.1000001, lng=-2.1000001, diameter_m=10, label="large"),  # ~0.1m away
        Detection(lat=54.2, lng=-2.2, diameter_m=10, label="large"),  # far away
        Detection(lat=54.1000001, lng=-2.1000001, diameter_m=5, label="small"),  # different label
    ]
    deduped = _dedupe(detections)
    assert len(deduped) == 3


def test_run_detection_and_geojson_roundtrip():
    # A small bbox; the stub detector finds one detection per tile fetched.
    detections = run_detection(
        min_lat=54.1950,
        min_lng=-2.1130,
        max_lat=54.1960,
        max_lng=-2.1120,
        provider=_StubProvider(),
        detector=_StubDetector(),
    )
    assert len(detections) > 0
    assert all(d.label == "large" for d in detections)

    geojson = to_geojson(detections)
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == len(detections)
    feature = geojson["features"][0]
    assert feature["geometry"]["type"] == "Point"
    assert feature["properties"]["label"] == "large"
    assert "diameter_m" in feature["properties"]
