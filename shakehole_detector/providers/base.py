"""Pluggable imagery provider interface.

A provider is responsible for turning a tile request (centre coordinate, zoom
and pixel size) into raw satellite image bytes. Swapping providers should
never require changes to the tiling, detection, or pipeline code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class ImageTile:
    """A single imagery tile to fetch, defined by its request centre."""

    center_lat: float
    center_lng: float
    zoom: int
    width_px: int
    height_px: int


class ImageProvider(ABC):
    """Base class for satellite/aerial imagery sources."""

    @abstractmethod
    def fetch(self, tile: ImageTile) -> bytes:
        """Return raw encoded image bytes (e.g. JPEG/PNG) for the given tile."""
