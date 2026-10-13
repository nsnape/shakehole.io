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
                "imageSR": 4326,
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
