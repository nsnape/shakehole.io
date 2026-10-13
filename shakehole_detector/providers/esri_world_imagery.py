"""Esri World Imagery provider (free, no API key required).

This is the same tile source used for the "Satellite (Esri, no key needed)"
basemap layer in the web UI, exposed here as a detection imagery source too.
The bundled cascades were trained exclusively on Google Static Maps imagery
(see google_static_maps.py), so detection accuracy against this provider is
unverified - treat it as experimental.
"""

from __future__ import annotations

import requests

from shakehole_detector.providers.base import ImageProvider, ImageTile, ProviderError
from shakehole_detector.tiling import latlng_to_world_px, world_px_to_latlng

EXPORT_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export"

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
