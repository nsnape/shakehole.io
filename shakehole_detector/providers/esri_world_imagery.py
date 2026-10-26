"""Esri World Imagery provider (free, no API key required).

This is the same tile source used for the "Satellite (Esri, no key needed)"
basemap layer in the web UI, exposed here as a detection imagery source too.
The bundled cascades were trained exclusively on Google Static Maps imagery
(see google_static_maps.py), so detection accuracy against this provider is
unverified - treat it as experimental.

Also implements the optional `fetch_preview_fast()` capability (see
pipeline.fetch_preview_image) for a much faster, CDN-cached "Preview
imagery" experience - see that method's docstring for details.
"""

from __future__ import annotations

import concurrent.futures
import math

import cv2
import numpy as np
import requests

from shakehole_detector.providers.base import ImageProvider, ImageTile, ProviderError
from shakehole_detector.tiling import latlng_to_world_px, world_px_to_latlng

EXPORT_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export"

# Esri's pre-rendered, CDN-cached tile pyramid - the same endpoint used for
# the "Satellite (Esri)" basemap layer in index.html. Used by
# fetch_preview_fast() below as a fast alternative to the (slow, uncached)
# `export` endpoint fetch() uses.
TILE_URL_TEMPLATE = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
_NATIVE_TILE_PX = 256
# Previews can need hundreds of these small, CDN-cached tiles (e.g. ~900 for
# a box near Esri's tripled max area), so this needs much higher concurrency
# than the few, large (slow, uncached) `export` requests fetch() makes - 8
# was fine for dozens of tiles but left large previews bottlenecked on
# round-trip latency (~900 tiles / 8 concurrent ~= 113 sequential round
# trips, ~36s measured). requests.Session (below) reuses connections across
# all of them too, rather than opening a new one per tile.
_MAX_CONCURRENT_PREVIEW_FETCHES = 32
_preview_tile_session = requests.Session()
# Default pool_maxsize (10) would itself bottleneck _MAX_CONCURRENT_PREVIEW_FETCHES
# concurrent requests to the same host, forcing extra connections to be
# opened/closed per batch instead of reused.
_preview_tile_session.mount(
    "https://", requests.adapters.HTTPAdapter(pool_maxsize=_MAX_CONCURRENT_PREVIEW_FETCHES)
)

# ArcGIS's numeric code for Web Mercator (equivalent to EPSG:3857/102100). The
# bbox is supplied in WGS84 degrees (bboxSR=4326) for convenience, but the
# *output* raster must be requested in this same Web Mercator SR that the
# source service is natively tiled in - our tiling/pixel math (tiling.py's
# latlng_to_world_px/world_px_to_latlng) assumes pixels are evenly spaced in
# Web Mercator x/y. Requesting imageSR=4326 instead previously caused Esri to
# reproject the raster into an equirectangular grid, which is evenly spaced
# in degrees rather than Mercator meters - this skewed/sheared the returned
# image relative to what the lat/lng bounds said it covered.
_WEB_MERCATOR_SR = 102100


class EsriWorldImageryProvider(ImageProvider):
    # tiling.MAX_TILES (currently 64) exists to bound (billed) Google Static
    # Maps requests. Esri's imagery is free/unmetered, so this provider can
    # safely allow a much larger drawn area - tripled here. Read via
    # getattr() by pipeline.run_detection/fetch_preview_image, so Google
    # (which has no override) keeps the conservative default.
    #
    # Not importing tiling.MAX_TILES directly: tiling.py imports from
    # shakehole_detector.providers.base, which (via this package's __init__)
    # transitively imports this module - importing MAX_TILES here would
    # create a circular import that only fails depending on which module
    # happens to be imported first. Keep this value in sync with
    # tiling.MAX_TILES if that ever changes.
    max_tiles = 64 * 3

    def fetch(self, tile: ImageTile) -> bytes:
        center_x, center_y = latlng_to_world_px(tile.center_lat, tile.center_lng, tile.zoom)
        half_w, half_h = tile.width_px / 2, tile.height_px / 2
        min_lat, min_lng = world_px_to_latlng(center_x - half_w, center_y + half_h, tile.zoom)
        max_lat, max_lng = world_px_to_latlng(center_x + half_w, center_y - half_h, tile.zoom)

        response = requests.get(
            EXPORT_URL,
            params={
                "bbox": f"{min_lng},{min_lat},{max_lng},{max_lat}",
                "bboxSR": 4326,
                "imageSR": _WEB_MERCATOR_SR,
                "size": f"{tile.width_px},{tile.height_px}",
                "format": "jpg",
                "f": "image",
            },
            timeout=30,
        )
        if not response.ok:
            raise ProviderError(
                f"Esri World Imagery request failed (HTTP {response.status_code}): {response.text.strip()[:500]}"
            )
        return response.content

    def fetch_preview_fast(self, min_lat: float, min_lng: float, max_lat: float, max_lng: float, zoom: int) -> bytes:
        """Fast, approximate preview using Esri's pre-rendered tile pyramid
        (TILE_URL_TEMPLATE above) instead of fetch()'s `export` endpoint.

        `export` dynamically rasterizes/reprojects a custom bbox+size on
        every call - there's no caching, and render time scales with the
        requested pixel area (measured ~4.6s for one 640x640 request,
        ~75s for one 2560x2472 request - splitting that area into several
        smaller concurrent `export` calls, which is what fetch() does for
        real detection, doesn't help: the total server-side render work is
        the same). That's fine for the handful of tiles an actual detection
        run fetches, but far too slow for a "quick look" preview over a
        larger box. This is for the Preview button only - it returns the
        same underlying imagery via the CDN-cached tile pyramid instead, so
        it won't be byte-identical to what fetch() returns for the same
        area, but is visually equivalent and dramatically faster. Actual
        detection always goes through fetch()/`export`, unaffected by this.
        """
        top_left_x, top_left_y = latlng_to_world_px(max_lat, min_lng, zoom)
        bottom_right_x, bottom_right_y = latlng_to_world_px(min_lat, max_lng, zoom)

        first_col = math.floor(top_left_x / _NATIVE_TILE_PX)
        last_col = math.floor((bottom_right_x - 1e-9) / _NATIVE_TILE_PX)
        first_row = math.floor(top_left_y / _NATIVE_TILE_PX)
        last_row = math.floor((bottom_right_y - 1e-9) / _NATIVE_TILE_PX)
        cols = list(range(first_col, last_col + 1))
        rows = list(range(first_row, last_row + 1))

        def fetch_one(row_col: tuple[int, int]) -> tuple[int, int, np.ndarray]:
            row, col = row_col
            response = _preview_tile_session.get(TILE_URL_TEMPLATE.format(z=zoom, y=row, x=col), timeout=15)
            if not response.ok:
                raise ProviderError(f"Esri tile request failed (HTTP {response.status_code})")
            array = np.frombuffer(response.content, dtype=np.uint8)
            image = cv2.imdecode(array, cv2.IMREAD_COLOR)
            if image is None:
                raise ProviderError("Could not decode Esri preview tile")
            return row, col, image

        canvas = np.zeros((len(rows) * _NATIVE_TILE_PX, len(cols) * _NATIVE_TILE_PX, 3), dtype=np.uint8)
        cells = [(row, col) for row in rows for col in cols]
        max_workers = min(_MAX_CONCURRENT_PREVIEW_FETCHES, len(cells))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            for row, col, image in executor.map(fetch_one, cells):
                r_idx, c_idx = rows.index(row), cols.index(col)
                canvas[
                    r_idx * _NATIVE_TILE_PX : (r_idx + 1) * _NATIVE_TILE_PX,
                    c_idx * _NATIVE_TILE_PX : (c_idx + 1) * _NATIVE_TILE_PX,
                ] = image

        canvas_origin_x, canvas_origin_y = cols[0] * _NATIVE_TILE_PX, rows[0] * _NATIVE_TILE_PX
        canvas_h, canvas_w = canvas.shape[:2]
        crop_left = min(max(round(top_left_x - canvas_origin_x), 0), canvas_w)
        crop_top = min(max(round(top_left_y - canvas_origin_y), 0), canvas_h)
        crop_right = min(max(round(bottom_right_x - canvas_origin_x), crop_left), canvas_w)
        crop_bottom = min(max(round(bottom_right_y - canvas_origin_y), crop_top), canvas_h)
        cropped = canvas[crop_top:crop_bottom, crop_left:crop_right]

        success, encoded = cv2.imencode(".jpg", cropped)
        if not success:
            raise ProviderError("Could not encode stitched Esri preview image")
        return encoded.tobytes()
