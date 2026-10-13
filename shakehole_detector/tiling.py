"""Deterministic, overlap-free tiling over a geographic bounding box.

Replaces the old "snap grid" (an arbitrary hardcoded origin + a fixed
degrees-per-tile constant only valid near one latitude). Tiles are instead
aligned to the standard Web Mercator world-pixel grid at a given zoom level,
so pixel<->coordinate conversion is exact at any latitude, and re-running the
same bbox always yields the same tile boundaries (useful for caching/dedup).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from shakehole_detector.providers.base import ImageTile

# Google (and most web maps) render a 256x256 world map at zoom 0, doubling
# per zoom level, using the standard Web Mercator projection.
_BASE_TILE_PX = 256

# Google Maps Static API crops its logo off the bottom of returned images.
# The cascades were trained on post-crop 640x618 images (NS note, image_collection.py).
REQUEST_SIZE_PX = 640
LOGO_CROP_PX = 22
USABLE_HEIGHT_PX = REQUEST_SIZE_PX - LOGO_CROP_PX  # 618
TRAINING_ZOOM = 18

# Safety cap on how many imagery tiles a single request may fetch. Each tile
# is a separate (billed) Google Static Maps API call, so without a limit an
# overly large drawn box or an accidentally low zoom could trigger dozens or
# hundreds of requests and a very slow response. 64 tiles is an 8x8 grid -
# generous for normal use, small enough to fail fast instead.
MAX_TILES = 64


def latlng_to_world_px(lat: float, lng: float, zoom: int) -> tuple[float, float]:
    """Convert a WGS84 coordinate to continuous world-pixel space at `zoom`."""
    siny = min(max(math.sin(math.radians(lat)), -0.9999), 0.9999)
    scale = _BASE_TILE_PX * (2**zoom)
    x = scale * (0.5 + lng / 360)
    y = scale * (0.5 - math.log((1 + siny) / (1 - siny)) / (4 * math.pi))
    return x, y


def world_px_to_latlng(x: float, y: float, zoom: int) -> tuple[float, float]:
    """Inverse of `latlng_to_world_px`."""
    scale = _BASE_TILE_PX * (2**zoom)
    lng = (x / scale - 0.5) * 360
    n = math.pi - (2 * math.pi * y / scale)
    lat = math.degrees(math.atan(math.sinh(n)))
    return lat, lng


@dataclass(frozen=True)
class Tile:
    """A single grid cell, in both world-pixel and geographic space."""

    col: int
    row: int
    zoom: int
    left_px: float
    top_px: float

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(min_lat, min_lng, max_lat, max_lng) of the usable (post-crop) area."""
        top_lat, left_lng = world_px_to_latlng(self.left_px, self.top_px, self.zoom)
        bottom_lat, right_lng = world_px_to_latlng(
            self.left_px + REQUEST_SIZE_PX, self.top_px + USABLE_HEIGHT_PX, self.zoom
        )
        return bottom_lat, left_lng, top_lat, right_lng

    def to_image_tile(self) -> ImageTile:
        """The Google Static Maps request needed to cover this tile.

        The request is centred on the full 640x640 square whose top 618 rows,
        once the logo is cropped, exactly match this tile's bounds.
        """
        center_x = self.left_px + REQUEST_SIZE_PX / 2
        center_y = self.top_px + REQUEST_SIZE_PX / 2
        center_lat, center_lng = world_px_to_latlng(center_x, center_y, self.zoom)
        return ImageTile(
            center_lat=center_lat,
            center_lng=center_lng,
            zoom=self.zoom,
            width_px=REQUEST_SIZE_PX,
            height_px=REQUEST_SIZE_PX,
        )

    def pixel_to_latlng(self, px: float, py: float) -> tuple[float, float]:
        """Convert a pixel coordinate within this tile's usable image to WGS84."""
        return world_px_to_latlng(self.left_px + px, self.top_px + py, self.zoom)


def tiles_for_bbox(
    min_lat: float,
    min_lng: float,
    max_lat: float,
    max_lng: float,
    zoom: int = TRAINING_ZOOM,
    max_tiles: int = MAX_TILES,
) -> list[Tile]:
    """Compute the minimal, non-overlapping set of tiles covering a bbox."""
    if min_lat >= max_lat or min_lng >= max_lng:
        raise ValueError("bbox requires min_lat < max_lat and min_lng < max_lng")

    top_left_x, top_left_y = latlng_to_world_px(max_lat, min_lng, zoom)
    bottom_right_x, bottom_right_y = latlng_to_world_px(min_lat, max_lng, zoom)

    first_col = math.floor(top_left_x / REQUEST_SIZE_PX)
    last_col = math.floor((bottom_right_x - 1e-9) / REQUEST_SIZE_PX)
    first_row = math.floor(top_left_y / USABLE_HEIGHT_PX)
    last_row = math.floor((bottom_right_y - 1e-9) / USABLE_HEIGHT_PX)

    num_tiles = (last_col - first_col + 1) * (last_row - first_row + 1)
    if num_tiles > max_tiles:
        raise ValueError(
            f"Requested area needs {num_tiles} imagery tiles at zoom {zoom}, "
            f"which exceeds the safety limit of {max_tiles}. Draw a smaller "
            "area or use a lower zoom level."
        )

    tiles = []
    for row in range(first_row, last_row + 1):
        for col in range(first_col, last_col + 1):
            tiles.append(
                Tile(
                    col=col,
                    row=row,
                    zoom=zoom,
                    left_px=col * REQUEST_SIZE_PX,
                    top_px=row * USABLE_HEIGHT_PX,
                )
            )
    return tiles
