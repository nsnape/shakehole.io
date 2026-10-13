"""Wraps the two trained OpenCV Haar cascades used to find shakeholes.

Detection parameters (scaleFactor/minNeighbors/min-max size) are carried over
from the original ``combined_detector.py`` script, which tuned them by hand
against these specific cascades.
"""

from __future__ import annotations

import importlib.resources
from dataclasses import dataclass

import cv2
import numpy as np

_CASCADES_PACKAGE = "shakehole_detector.cascades"

# (cascade filename, label, detectMultiScale kwargs)
_CASCADE_CONFIG = [
    (
        "cascade_8_s12_pos733.xml",
        "large",
        dict(scaleFactor=1.9, minNeighbors=20, minSize=(50, 50), maxSize=(150, 150)),
    ),
    (
        "cascade_8_s19_pos600.xml",
        "small",
        dict(scaleFactor=2, minNeighbors=2, minSize=(2, 2), maxSize=(49, 49)),
    ),
]


@dataclass(frozen=True)
class RawDetection:
    """A detection in the pixel space of a single tile image."""

    x: int
    y: int
    width: int
    height: int
    label: str

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.width / 2, self.y + self.height / 2


class ShakeholeDetector:
    """Loads both bundled cascades and runs them over a tile image."""

    def __init__(self):
        self._cascades = []
        for filename, label, kwargs in _CASCADE_CONFIG:
            with importlib.resources.path(_CASCADES_PACKAGE, filename) as cascade_path:
                cascade = cv2.CascadeClassifier(str(cascade_path))
            if cascade.empty():
                raise RuntimeError(f"Failed to load cascade: {filename}")
            self._cascades.append((cascade, label, kwargs))

    def detect(self, image: np.ndarray) -> list[RawDetection]:
        detections = []
        for cascade, label, kwargs in self._cascades:
            for x, y, w, h in cascade.detectMultiScale(image, **kwargs):
                detections.append(RawDetection(int(x), int(y), int(w), int(h), label))
        return detections
