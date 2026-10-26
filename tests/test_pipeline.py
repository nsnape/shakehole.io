import cv2
import numpy as np
import pytest

from shakehole_detector.detection import RawDetection
from shakehole_detector.pipeline import (Detection, _dedupe,
                                         fetch_preview_image, run_detection,
                                         to_geojson)
from shakehole_detector.providers.base import ImageProvider, ImageTile
from shakehole_detector.tiling import (MAX_TILES, REQUEST_SIZE_PX,
                                       TRAINING_ZOOM, USABLE_HEIGHT_PX,
                                       tiles_for_bbox)


class _StubProvider(ImageProvider):
    """Returns a blank encoded image for any tile request."""

    def fetch(self, tile: ImageTile) -> bytes:
        blank = np.zeros((640, 640, 3), dtype=np.uint8)
        success, encoded = cv2.imencode(".jpg", blank)
        assert success
        return encoded.tobytes()


class _CountingStubProvider(_StubProvider):
    """Same as _StubProvider, but counts how many times fetch() is called."""

    def __init__(self):
        self.fetch_count = 0

    def fetch(self, tile: ImageTile) -> bytes:
        self.fetch_count += 1
        return super().fetch(tile)


class _StubDetector:
    """Always finds one 'large' shakehole dead centre of the tile."""

    def detect(self, image):
        return [RawDetection(x=310, y=304, width=20, height=20, label="large")]


_DUMMY_BBOX = (54.0, -2.2, 54.0001, -2.1999)


def test_dedupe_merges_nearby_same_label_detections():
    detections = [
        Detection(lat=54.1, lng=-2.1, diameter_m=10, label="large", bbox=_DUMMY_BBOX),
        Detection(lat=54.1000001, lng=-2.1000001, diameter_m=10, label="large", bbox=_DUMMY_BBOX),  # ~0.1m away
        Detection(lat=54.2, lng=-2.2, diameter_m=10, label="large", bbox=_DUMMY_BBOX),  # far away
        Detection(lat=54.1000001, lng=-2.1000001, diameter_m=5, label="small", bbox=_DUMMY_BBOX),  # different label
    ]
    deduped = _dedupe(detections)
    assert len(deduped) == 3


def test_run_detection_and_geojson_roundtrip():
    # Use the exact bounds of a single grid-aligned tile as the requested bbox,
    # so the stub detector's centred detection is guaranteed to fall inside it
    # (an arbitrary hand-picked bbox wouldn't necessarily overlap the tile grid).
    tile = tiles_for_bbox(54.1950, -2.1130, 54.1960, -2.1120, zoom=TRAINING_ZOOM)[0]
    min_lat, min_lng, max_lat, max_lng = tile.bounds

    detections = run_detection(
        min_lat=min_lat,
        min_lng=min_lng,
        max_lat=max_lat,
        max_lng=max_lng,
        provider=_StubProvider(),
        detector=_StubDetector(),
    )
    assert len(detections) > 0
    assert all(d.label == "large" for d in detections)

    geojson = to_geojson(detections)
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == len(detections)
    feature = geojson["features"][0]
    assert feature["geometry"]["type"] == "Polygon"
    assert feature["properties"]["label"] == "large"
    assert "diameter_m" in feature["properties"]
    assert "center" in feature["properties"]


def test_run_detection_drops_detections_outside_requested_bbox():
    # The grid-aligned tile is bigger than this tiny bbox carved out of one
    # corner, so the stub's centred detection should be filtered out.
    tile = tiles_for_bbox(54.1950, -2.1130, 54.1960, -2.1120, zoom=TRAINING_ZOOM)[0]
    min_lat, min_lng, max_lat, max_lng = tile.bounds
    tiny_max_lat = min_lat + (max_lat - min_lat) * 0.01
    tiny_max_lng = min_lng + (max_lng - min_lng) * 0.01

    detections = run_detection(
        min_lat=min_lat,
        min_lng=min_lng,
        max_lat=tiny_max_lat,
        max_lng=tiny_max_lng,
        provider=_StubProvider(),
        detector=_StubDetector(),
    )
    assert detections == []


def test_fetch_preview_image_stitches_tiles_and_returns_bounds():
    # A bbox spanning 2 columns x 1 row of tiles.
    first_tile = tiles_for_bbox(54.1950, -2.1130, 54.1960, -2.1120, zoom=TRAINING_ZOOM)[0]
    min_lat, min_lng, max_lat, _ = first_tile.bounds
    # Extend east far enough to require a second tile column.
    max_lng = first_tile.bounds[3] + (first_tile.bounds[3] - min_lng)

    image_bytes, bounds = fetch_preview_image(
        min_lat=min_lat,
        min_lng=min_lng,
        max_lat=max_lat,
        max_lng=max_lng,
        provider=_StubProvider(),
    )

    assert isinstance(image_bytes, bytes)
    assert len(image_bytes) > 0
    # The stitched image is cropped back to exactly the requested bbox, so
    # the overlay lines up with the rectangle the user drew (rather than the
    # larger, grid-snapped area actually fetched).
    assert bounds == (min_lat, min_lng, max_lat, max_lng)


def test_fetch_preview_image_crops_canvas_to_requested_bbox_not_full_grid():
    tile = tiles_for_bbox(54.1950, -2.1130, 54.1960, -2.1120, zoom=TRAINING_ZOOM)[0]
    min_lat, min_lng, max_lat, max_lng = tile.bounds
    # A tiny sub-region of the single tile actually fetched.
    tiny_max_lat = min_lat + (max_lat - min_lat) * 0.1
    tiny_max_lng = min_lng + (max_lng - min_lng) * 0.1

    image_bytes, bounds = fetch_preview_image(
        min_lat=min_lat,
        min_lng=min_lng,
        max_lat=tiny_max_lat,
        max_lng=tiny_max_lng,
        provider=_StubProvider(),
    )

    assert bounds == (min_lat, min_lng, tiny_max_lat, tiny_max_lng)
    decoded = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    # Cropped image should be much smaller than a full, uncropped tile.
    assert decoded.shape[0] < USABLE_HEIGHT_PX
    assert decoded.shape[1] < REQUEST_SIZE_PX


def test_detect_reuses_imagery_already_fetched_by_a_preview_for_the_same_box():
    tile = tiles_for_bbox(54.1950, -2.1130, 54.1960, -2.1120, zoom=TRAINING_ZOOM)[0]
    bounds_min_lat, bounds_min_lng, bounds_max_lat, bounds_max_lng = tile.bounds
    # A box safely interior to the single tile (reusing the exact tile
    # bounds can land on a tile-grid boundary and spill into neighbours).
    min_lat = bounds_min_lat + (bounds_max_lat - bounds_min_lat) * 0.1
    max_lat = bounds_min_lat + (bounds_max_lat - bounds_min_lat) * 0.9
    min_lng = bounds_min_lng + (bounds_max_lng - bounds_min_lng) * 0.1
    max_lng = bounds_min_lng + (bounds_max_lng - bounds_min_lng) * 0.9
    provider = _CountingStubProvider()

    fetch_preview_image(min_lat, min_lng, max_lat, max_lng, provider=provider)
    assert provider.fetch_count == 1

    run_detection(min_lat, min_lng, max_lat, max_lng, provider=provider, detector=_StubDetector())
    # Same bbox -> same tile grid cell -> served from cache, no second fetch.
    assert provider.fetch_count == 1


def test_different_api_keys_do_not_share_cached_imagery():
    tile = tiles_for_bbox(54.1950, -2.1130, 54.1960, -2.1120, zoom=TRAINING_ZOOM)[0]
    bounds_min_lat, bounds_min_lng, bounds_max_lat, bounds_max_lng = tile.bounds
    min_lat = bounds_min_lat + (bounds_max_lat - bounds_min_lat) * 0.1
    max_lat = bounds_min_lat + (bounds_max_lat - bounds_min_lat) * 0.9
    min_lng = bounds_min_lng + (bounds_max_lng - bounds_min_lng) * 0.1
    max_lng = bounds_min_lng + (bounds_max_lng - bounds_min_lng) * 0.9

    class _KeyedProvider(_CountingStubProvider):
        def __init__(self, api_key):
            super().__init__()
            self.api_key = api_key

    provider_a = _KeyedProvider("key-a")
    provider_b = _KeyedProvider("key-b")

    fetch_preview_image(min_lat, min_lng, max_lat, max_lng, provider=provider_a)
    fetch_preview_image(min_lat, min_lng, max_lat, max_lng, provider=provider_b)

    assert provider_a.fetch_count == 1
    assert provider_b.fetch_count == 1


def test_fetch_preview_image_prefers_providers_fast_preview_when_available():
    # A provider offering the optional fetch_preview_fast() capability (e.g.
    # Esri) should have it used for Preview instead of the slow tiles_for_bbox
    # + fetch() path that actual detection always uses.
    class _FastPreviewProvider(_CountingStubProvider):
        def __init__(self):
            super().__init__()
            self.fast_preview_calls = []

        def fetch_preview_fast(self, min_lat, min_lng, max_lat, max_lng, zoom):
            self.fast_preview_calls.append((min_lat, min_lng, max_lat, max_lng, zoom))
            blank = np.zeros((10, 10, 3), dtype=np.uint8)
            success, encoded = cv2.imencode(".jpg", blank)
            assert success
            return encoded.tobytes()

    provider = _FastPreviewProvider()
    image_bytes, bounds = fetch_preview_image(54.195, -2.113, 54.196, -2.112, provider=provider)

    assert len(provider.fast_preview_calls) == 1
    assert provider.fetch_count == 0  # the slow fetch() path was never used
    assert bounds == (54.195, -2.113, 54.196, -2.112)
    decoded = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None


def _oversized_bbox_for_default_max_tiles():
    # Needs 72 tiles at the default zoom - more than the default
    # tiling.MAX_TILES (64), but comfortably within 3x that (an Esri-like
    # override of 192).
    return 54.195471, -2.114841, 54.205455, -2.079113


def test_run_detection_honours_a_providers_larger_max_tiles_override():
    class _BigAllowanceProvider(_CountingStubProvider):
        max_tiles = MAX_TILES * 3

    min_lat, min_lng, max_lat, max_lng = _oversized_bbox_for_default_max_tiles()
    # The default-limit stub provider rejects this bbox...
    with pytest.raises(ValueError, match="exceeds the safety limit"):
        run_detection(min_lat, min_lng, max_lat, max_lng, provider=_StubProvider(), detector=_StubDetector())
    # ...but a provider opting into a larger max_tiles allows it through.
    run_detection(min_lat, min_lng, max_lat, max_lng, provider=_BigAllowanceProvider(), detector=_StubDetector())


def test_fetch_preview_image_honours_a_providers_larger_max_tiles_override():
    class _BigAllowanceProvider(_CountingStubProvider):
        max_tiles = MAX_TILES * 3

    min_lat, min_lng, max_lat, max_lng = _oversized_bbox_for_default_max_tiles()
    with pytest.raises(ValueError, match="exceeds the safety limit"):
        fetch_preview_image(min_lat, min_lng, max_lat, max_lng, provider=_StubProvider())
    fetch_preview_image(min_lat, min_lng, max_lat, max_lng, provider=_BigAllowanceProvider())
