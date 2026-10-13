"""Local-only web UI: a small FastAPI app wrapping the detection pipeline.

Not designed to be deployed/hosted publicly. The Google Maps API key is read
server-side from the environment (or passed via CLI) and used for the actual
detection imagery fetches without ever reaching the browser. The optional
"Preview imagery" feature re-uses this same server-side fetch to stitch and
return a one-off JPEG of the exact tiles that would be analysed, so the
browser never needs its own Google Maps JavaScript API key.
"""

from __future__ import annotations

import base64
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from shakehole_detector.detection import (DEFAULT_LARGE_PARAMS,
                                          DEFAULT_SMALL_PARAMS, CascadeParams)
from shakehole_detector.pipeline import (fetch_preview_image, run_detection,
                                         to_geojson)
from shakehole_detector.providers import PROVIDERS
from shakehole_detector.providers.base import ProviderError
from shakehole_detector.tiling import TRAINING_ZOOM

_STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Shakehole Detector (local)")
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


class BBoxRequest(BaseModel):
    min_lat: float
    min_lng: float
    max_lat: float
    max_lng: float
    provider: str = "google"
    zoom: int = TRAINING_ZOOM


class CascadeParamsRequest(BaseModel):
    scale_factor: float
    min_neighbors: int
    min_size: tuple[int, int]
    max_size: tuple[int, int]

    def to_cascade_params(self) -> CascadeParams:
        return CascadeParams(self.scale_factor, self.min_neighbors, self.min_size, self.max_size)


class DetectRequest(BBoxRequest):
    large_enabled: bool = True
    small_enabled: bool = True
    large_params: CascadeParamsRequest = CascadeParamsRequest(
        scale_factor=DEFAULT_LARGE_PARAMS.scale_factor,
        min_neighbors=DEFAULT_LARGE_PARAMS.min_neighbors,
        min_size=DEFAULT_LARGE_PARAMS.min_size,
        max_size=DEFAULT_LARGE_PARAMS.max_size,
    )
    small_params: CascadeParamsRequest = CascadeParamsRequest(
        scale_factor=DEFAULT_SMALL_PARAMS.scale_factor,
        min_neighbors=DEFAULT_SMALL_PARAMS.min_neighbors,
        min_size=DEFAULT_SMALL_PARAMS.min_size,
        max_size=DEFAULT_SMALL_PARAMS.max_size,
    )


def _build_provider(name: str):
    if name not in PROVIDERS:
        raise HTTPException(400, f"Unknown provider '{name}'. Choose from: {', '.join(PROVIDERS)}")
    try:
        return PROVIDERS[name]()
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/")
def index() -> FileResponse:
    return FileResponse(_STATIC_DIR / "index.html")


@app.post("/api/detect")
def detect(request: DetectRequest) -> dict:
    if not request.large_enabled and not request.small_enabled:
        raise HTTPException(400, "Select at least one detector (large or small).")

    provider = _build_provider(request.provider)
    enabled_labels = {label for label, on in [("large", request.large_enabled), ("small", request.small_enabled)] if on}
    try:
        detections = run_detection(
            request.min_lat,
            request.min_lng,
            request.max_lat,
            request.max_lng,
            provider=provider,
            zoom=request.zoom,
            large_params=request.large_params.to_cascade_params(),
            small_params=request.small_params.to_cascade_params(),
            enabled_labels=enabled_labels,
        )
    except (ValueError, ProviderError) as e:
        raise HTTPException(400, str(e)) from e

    return to_geojson(detections)


@app.post("/api/preview")
def preview(request: BBoxRequest) -> dict:
    provider = _build_provider(request.provider)
    try:
        image_bytes, (south, west, north, east) = fetch_preview_image(
            request.min_lat,
            request.min_lng,
            request.max_lat,
            request.max_lng,
            provider=provider,
            zoom=request.zoom,
        )
    except (ValueError, ProviderError) as e:
        raise HTTPException(400, str(e)) from e

    encoded = base64.b64encode(image_bytes).decode("ascii")
    return {
        "image_data_url": f"data:image/jpeg;base64,{encoded}",
        "bounds": {"south": south, "west": west, "north": north, "east": east},
    }
