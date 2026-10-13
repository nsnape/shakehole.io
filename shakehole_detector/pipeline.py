"""Orchestrates: bbox -> tiles -> fetch imagery -> detect -> geocode -> GeoJSON."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from shakehole_detector.detection import CascadeParams, ShakeholeDetector
from shakehole_detector.providers.base import ImageProvider
from shakehole_detector.tiling import (REQUEST_SIZE_PX, USABLE_HEIGHT_PX, Tile,
                                       tiles_for_bbox)

# Standard Web Mercator ground resolution at the equator, zoom 0 (metres/pixel).
_EQUATOR_METERS_PER_PIXEL_ZOOM0 = 156543.03392

# Minimum separation (in metres) below which two detections of the same label
# are considered the same shakehole, picked up twice across adjacent tiles.
_DEDUPE_DISTANCE_M = 5.0


@dataclass(frozen=True)
class Detection:
    lat: float
    lng: float
    diameter_m: float
    label: str
    bbox: tuple[float, float, float, float]  # (min_lat, min_lng, max_lat, max_lng)


def _meters_per_pixel(lat: float, zoom: int) -> float:
    return _EQUATOR_METERS_PER_PIXEL_ZOOM0 * math.cos(math.radians(lat)) / (2**zoom)


def _decode_image(image_bytes: bytes) -> np.ndarray:
    array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image bytes returned by provider")
    # Crop off the Google logo strip, matching the training imagery exactly.
    return image[:USABLE_HEIGHT_PX, :]


def _detections_for_tile(tile: Tile, provider: ImageProvider, detector: ShakeholeDetector) -> list[Detection]:
    image_bytes = provider.fetch(tile.to_image_tile())
    image = _decode_image(image_bytes)
    results = []
    for raw in detector.detect(image):
        cx, cy = raw.center
        lat, lng = tile.pixel_to_latlng(cx, cy)
        corner_a_lat, corner_a_lng = tile.pixel_to_latlng(raw.x, raw.y)
        corner_b_lat, corner_b_lng = tile.pixel_to_latlng(raw.x + raw.width, raw.y + raw.height)
        bbox = (
            min(corner_a_lat, corner_b_lat),
            min(corner_a_lng, corner_b_lng),
            max(corner_a_lat, corner_b_lat),
            max(corner_a_lng, corner_b_lng),
        )
        diameter_m = raw.width * _meters_per_pixel(lat, tile.zoom)
        results.append(Detection(lat=lat, lng=lng, diameter_m=diameter_m, label=raw.label, bbox=bbox))
    return results


def _haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _dedupe(detections: list[Detection]) -> list[Detection]:
    """Merges near-duplicate detections (same label) picked up across tile seams."""
    kept: list[Detection] = []
    for detection in detections:
        if any(
            d.label == detection.label and _haversine_m(d.lat, d.lng, detection.lat, detection.lng) < _DEDUPE_DISTANCE_M
            for d in kept
        ):
            continue
        kept.append(detection)
    return kept


def run_detection(
    min_lat: float,
    min_lng: float,
    max_lat: float,
    max_lng: float,
    provider: ImageProvider,
    zoom: int | None = None,
    detector: ShakeholeDetector | None = None,
    large_params: CascadeParams | None = None,
    small_params: CascadeParams | None = None,
) -> list[Detection]:
    detector = detector or ShakeholeDetector(large_params=large_params, small_params=small_params)
    tiles = tiles_for_bbox(min_lat, min_lng, max_lat, max_lng, **({"zoom": zoom} if zoom else {}))

    all_detections: list[Detection] = []
    for tile in tiles:
        all_detections.extend(_detections_for_tile(tile, provider, detector))
    deduped = _dedupe(all_detections)
    # Tiles are snapped to a fixed grid and necessarily extend past the exact
    # requested bbox; drop anything whose centre falls outside what was asked for.
    return [d for d in deduped if min_lat <= d.lat <= max_lat and min_lng <= d.lng <= max_lng]


def to_geojson(detections: list[Detection]) -> dict:
    features = []
    for d in detections:
        box_min_lat, box_min_lng, box_max_lat, box_max_lng = d.bbox
        ring = [
            [box_min_lng, box_min_lat],
            [box_max_lng, box_min_lat],
            [box_max_lng, box_max_lat],
            [box_min_lng, box_max_lat],
            [box_min_lng, box_min_lat],
        ]
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {
                    "label": d.label,
                    "diameter_m": round(d.diameter_m, 2),
                    "center": [d.lng, d.lat],
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def fetch_preview_image(
    min_lat: float,
    min_lng: float,
    max_lat: float,
    max_lng: float,
    provider: ImageProvider,
    zoom: int | None = None,
) -> tuple[bytes, tuple[float, float, float, float]]:
    """Stitches the exact tiles `run_detection` would fetch into one JPEG.

    Lets the browser preview literally the imagery the detector analyses,
    instead of a generic basemap - without needing any browser-side Google
    API key or a live pannable tile layer. Returns (jpeg_bytes, bounds) where
    bounds is (min_lat, min_lng, max_lat, max_lng) of the *stitched grid*,
    which may extend slightly past the requested bbox (same grid-snapping
    `run_detection` uses).
    """
    tiles = tiles_for_bbox(min_lat, min_lng, max_lat, max_lng, **({"zoom": zoom} if zoom else {}))
    if not tiles:
        raise ValueError("bbox produced no tiles")

    cols = sorted({t.col for t in tiles})
    rows = sorted({t.row for t in tiles})
    col_index = {c: i for i, c in enumerate(cols)}
    row_index = {r: i for i, r in enumerate(rows)}

    canvas = np.zeros((len(rows) * USABLE_HEIGHT_PX, len(cols) * REQUEST_SIZE_PX, 3), dtype=np.uint8)
    for tile in tiles:
        image = _decode_image(provider.fetch(tile.to_image_tile()))
        r, c = row_index[tile.row], col_index[tile.col]
        canvas[r * USABLE_HEIGHT_PX : (r + 1) * USABLE_HEIGHT_PX, c * REQUEST_SIZE_PX : (c + 1) * REQUEST_SIZE_PX] = (
            image
        )

    top_left_tile = next(t for t in tiles if t.row == rows[0] and t.col == cols[0])
    bottom_right_tile = next(t for t in tiles if t.row == rows[-1] and t.col == cols[-1])
    _, west, north, _ = top_left_tile.bounds
    south, _, _, east = bottom_right_tile.bounds

    success, encoded = cv2.imencode(".jpg", canvas)
    if not success:
        raise ValueError("Could not encode stitched preview image")
    return encoded.tobytes(), (south, west, north, east)
