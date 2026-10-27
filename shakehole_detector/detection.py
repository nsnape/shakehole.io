"""Wraps the two trained OpenCV Haar cascades used to find shakeholes.

Detection parameters (scaleFactor/minNeighbors/min-max size) are carried over
from the original ``combined_detector.py`` script, which tuned them by hand
against these specific cascades. They're exposed as overridable ``CascadeParams``
(with those original values as defaults) rather than being fixed in code, since
they often need retuning per area/imagery.
"""

from __future__ import annotations

import importlib.resources
from dataclasses import dataclass

import cv2
import numpy as np

# Haar cascade detection gains nothing from OpenCL here, and leaving it
# enabled can trigger a harmless-but-noisy OpenCV/OpenCL teardown crash
# ("CL_INVALID_OPERATION ... clReleaseDevice") on interpreter exit (e.g.
# Ctrl+C) on some Windows/driver combinations. Disabling it avoids an
# OpenCL context ever being created, so there's nothing to tear down.
cv2.ocl.setUseOpenCL(False)

_CASCADES_PACKAGE = "shakehole_detector.cascades"

_CASCADE_FILES = {
    "large": "cascade_8_s12_pos733.xml",
    "small": "cascade_8_s19_pos600.xml",
}


@dataclass(frozen=True)
class CascadeParams:
    """Tunable ``detectMultiScale`` parameters for one cascade."""

    scale_factor: float
    min_neighbors: int
    min_size: tuple[int, int]
    max_size: tuple[int, int]

    def to_kwargs(self) -> dict:
        return dict(
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            maxSize=self.max_size,
        )


# Original hand-tuned values from the old project's combined_detector.py,
# except: small's min_size (both bundled cascades were trained on 20x20
# windows - see each cascade XML's <width>/<height> - and OpenCV's
# detectMultiScale silently clamps minSize up to that native window size, so
# the original (2, 2) had no actual effect and is corrected to (20, 20) here
# to reflect what the cascade can actually do), and small's scale_factor
# (2.0 skips too many scales on this cascade in practice; 1.2 finds more
# genuine small shakeholes without the excessive noise of very low values).
DEFAULT_LARGE_PARAMS = CascadeParams(scale_factor=1.9, min_neighbors=20, min_size=(50, 50), max_size=(150, 150))
DEFAULT_SMALL_PARAMS = CascadeParams(scale_factor=1.2, min_neighbors=2, min_size=(20, 20), max_size=(49, 49))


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

    def __init__(
        self,
        large_params: CascadeParams | None = None,
        small_params: CascadeParams | None = None,
        enabled_labels: set[str] | None = None,
    ):
        enabled_labels = enabled_labels if enabled_labels is not None else set(_CASCADE_FILES)
        params_by_label = {
            "large": large_params or DEFAULT_LARGE_PARAMS,
            "small": small_params or DEFAULT_SMALL_PARAMS,
        }
        self._cascades = []
        for label, filename in _CASCADE_FILES.items():
            if label not in enabled_labels:
                continue
            with importlib.resources.path(_CASCADES_PACKAGE, filename) as cascade_path:
                cascade = cv2.CascadeClassifier(str(cascade_path))
            if cascade.empty():
                raise RuntimeError(f"Failed to load cascade: {filename}")
            self._cascades.append((cascade, label, params_by_label[label].to_kwargs()))

    def detect(self, image: np.ndarray) -> list[RawDetection]:
        # The cascades were trained on greyscale-derived imagery (the original
        # project saved images as single-channel JPEGs before detection); running
        # detectMultiScale directly on a BGR image gives it meaningless byte
        # layout instead of luminance, which silently wrecks accuracy.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        detections = []
        for cascade, label, kwargs in self._cascades:
            for x, y, w, h in cascade.detectMultiScale(gray, **kwargs):
                detections.append(RawDetection(int(x), int(y), int(w), int(h), label))
        return detections
