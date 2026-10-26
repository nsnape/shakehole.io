"""Orchestrates: bbox -> tiles -> fetch imagery -> detect -> geocode -> GeoJSON."""

from __future__ import annotations

import concurrent.futures
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np

from shakehole_detector.detection import CascadeParams, ShakeholeDetector
from shakehole_detector.providers.base import ImageProvider
from shakehole_detector.tiling import (MAX_TILES, REQUEST_SIZE_PX,
                                       USABLE_HEIGHT_PX, Tile,
                                       latlng_to_world_px, tiles_for_bbox)

# Standard Web Mercator ground resolution at the equator, zoom 0 (metres/pixel).
_EQUATOR_METERS_PER_PIXEL_ZOOM0 = 156543.03392

# Minimum separation (in metres) below which two detections of the same label
# are considered the same shakehole, picked up twice across adjacent tiles.
_DEDUPE_DISTANCE_M = 5.0

# Tile fetches are network I/O bound (one Google Static Maps request each),
# so fetching several at once is a straightforward, large speedup for boxes
# spanning more than one tile. 8 is a conservative cap to avoid hammering the
# API with bursts on very large boxes.
_MAX_CONCURRENT_FETCHES = 8

# In-process cache of raw fetched tile bytes, so e.g. clicking "Preview
# imagery" then "Detect shakeholes" over the same box re-uses the already
# -fetched imagery instead of re-calling the (billed) provider for every
# tile a second time. Keyed by provider identity + exact tile grid cell, so
# different API keys/providers or overlapping-but-different boxes never
# collide. Cleared automatically on server restart; no TTL since Google's
# satellite imagery for a given tile doesn't change on short timescales.
_TILE_CACHE_MAX_ENTRIES = 256
_tile_cache: "OrderedDict[tuple, bytes]" = OrderedDict()
_tile_cache_lock = threading.Lock()


def _tile_cache_key(tile: Tile, provider: ImageProvider) -> tuple:
    return (type(provider).__name__, getattr(provider, "api_key", None), tile.col, tile.row, tile.zoom)


def _fetch_tile_bytes_cached(tile: Tile, provider: ImageProvider) -> bytes:
    key = _tile_cache_key(tile, provider)
    with _tile_cache_lock:
        cached = _tile_cache.get(key)
        if cached is not None:
            _tile_cache.move_to_end(key)
            return cached

    image_bytes = provider.fetch(tile.to_image_tile())

    with _tile_cache_lock:
        _tile_cache[key] = image_bytes
        _tile_cache.move_to_end(key)
        while len(_tile_cache) > _TILE_CACHE_MAX_ENTRIES:
            _tile_cache.popitem(last=False)

    return image_bytes


def _clear_tile_cache() -> None:
    """Test helper: reset the module-level tile cache between test cases."""
    with _tile_cache_lock:
        _tile_cache.clear()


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


def _fetch_tile_image(tile: Tile, provider: ImageProvider) -> tuple[Tile, np.ndarray]:
    image_bytes = _fetch_tile_bytes_cached(tile, provider)
    return tile, _decode_image(image_bytes)


def _fetch_tiles_concurrently(tiles: list[Tile], provider: ImageProvider) -> dict[Tile, np.ndarray]:
    """Fetches and decodes imagery for all given tiles concurrently.

    Each fetch is an independent, network-bound HTTP request, so running
    several in parallel threads is a safe, large speedup over fetching tiles
    one at a time (the GIL is released during both the HTTP I/O and the
    OpenCV decode call).
    """
    images: dict[Tile, np.ndarray] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(_MAX_CONCURRENT_FETCHES, len(tiles))) as executor:
        for tile, image in executor.map(lambda tile: _fetch_tile_image(tile, provider), tiles):
            images[tile] = image
    return images


def _detections_for_tile(tile: Tile, image: np.ndarray, detector: ShakeholeDetector) -> list[Detection]:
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


def _max_tiles_for(provider: ImageProvider) -> int:
    """Providers may opt into a larger tile-count safety limit than the
    tiling.MAX_TILES default (e.g. Esri, which is free/unmetered) via an
    optional `max_tiles` attribute."""
    return getattr(provider, "max_tiles", MAX_TILES)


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
    enabled_labels: set[str] | None = None,
) -> list[Detection]:
    detector = detector or ShakeholeDetector(
        large_params=large_params, small_params=small_params, enabled_labels=enabled_labels
    )
    tiles = tiles_for_bbox(
        min_lat, min_lng, max_lat, max_lng, max_tiles=_max_tiles_for(provider), **({"zoom": zoom} if zoom else {})
    )
    images = _fetch_tiles_concurrently(tiles, provider)

    all_detections: list[Detection] = []
    for tile in tiles:
        all_detections.extend(_detections_for_tile(tile, images[tile], detector))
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
    bounds is (min_lat, min_lng, max_lat, max_lng). Tiles are snapped to a
    fixed grid and necessarily cover a slightly larger area than requested
    (same grid-snapping `run_detection` uses to decide which tiles to fetch),
    so the stitched canvas is cropped back down to exactly the requested
    bbox before being returned, matching what `run_detection` actually keeps.

    If the provider implements an optional `fetch_preview_fast(min_lat,
    min_lng, max_lat, max_lng, zoom) -> bytes` method, that's used instead of
    the path below - it's for providers (currently just Esri) that can serve
    a fast, CDN-cached *approximate* preview instead of the slow per-tile
    `fetch()`/`export` calls `run_detection` itself must use. This only
    affects what the Preview button shows; `run_detection` is unaffected.
    """
    # Always run the same tile-count safety check `run_detection` enforces
    # (raises ValueError for an oversized bbox) before doing any imagery
    # fetch at all - including via the fast path below, which must not be
    # used as a way to bypass that limit.
    tiles = tiles_for_bbox(
        min_lat, min_lng, max_lat, max_lng, max_tiles=_max_tiles_for(provider), **({"zoom": zoom} if zoom else {})
    )
    if not tiles:
        raise ValueError("bbox produced no tiles")

    fast_preview = getattr(provider, "fetch_preview_fast", None)
    if callable(fast_preview):
        image_bytes = fast_preview(min_lat, min_lng, max_lat, max_lng, tiles[0].zoom)
        return image_bytes, (min_lat, min_lng, max_lat, max_lng)

    effective_zoom = tiles[0].zoom
    cols = sorted({t.col for t in tiles})
    rows = sorted({t.row for t in tiles})
    col_index = {c: i for i, c in enumerate(cols)}
    row_index = {r: i for i, r in enumerate(rows)}

    canvas = np.zeros((len(rows) * USABLE_HEIGHT_PX, len(cols) * REQUEST_SIZE_PX, 3), dtype=np.uint8)
    images = _fetch_tiles_concurrently(tiles, provider)
    for tile in tiles:
        image = images[tile]
        r, c = row_index[tile.row], col_index[tile.col]
        canvas[r * USABLE_HEIGHT_PX : (r + 1) * USABLE_HEIGHT_PX, c * REQUEST_SIZE_PX : (c + 1) * REQUEST_SIZE_PX] = (
            image
        )

    # Crop the stitched grid down to exactly the requested bbox, in world-pixel
    # space, so the returned image/overlay lines up with the drawn rectangle.
    canvas_origin_x = cols[0] * REQUEST_SIZE_PX
    canvas_origin_y = rows[0] * USABLE_HEIGHT_PX
    top_left_x, top_left_y = latlng_to_world_px(max_lat, min_lng, effective_zoom)
    bottom_right_x, bottom_right_y = latlng_to_world_px(min_lat, max_lng, effective_zoom)

    canvas_height, canvas_width = canvas.shape[:2]
    crop_left = min(max(round(top_left_x - canvas_origin_x), 0), canvas_width)
    crop_top = min(max(round(top_left_y - canvas_origin_y), 0), canvas_height)
    crop_right = min(max(round(bottom_right_x - canvas_origin_x), crop_left), canvas_width)
    crop_bottom = min(max(round(bottom_right_y - canvas_origin_y), crop_top), canvas_height)
    canvas = canvas[crop_top:crop_bottom, crop_left:crop_right]

    success, encoded = cv2.imencode(".jpg", canvas)
    if not success:
        raise ValueError("Could not encode stitched preview image")
    return encoded.tobytes(), (min_lat, min_lng, max_lat, max_lng)
