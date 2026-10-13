"""Local-only web UI: a small FastAPI app wrapping the detection pipeline.

Not designed to be deployed/hosted publicly. The Google Maps API key is read
server-side from the environment (or passed via CLI) and never sent to the
browser; the frontend only talks to this local backend.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from shakehole_detector.detection import (DEFAULT_LARGE_PARAMS,
                                          DEFAULT_SMALL_PARAMS, CascadeParams)
from shakehole_detector.pipeline import run_detection, to_geojson
from shakehole_detector.providers import PROVIDERS
from shakehole_detector.tiling import TRAINING_ZOOM

_STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Shakehole Detector (local)")
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


class CascadeParamsRequest(BaseModel):
    scale_factor: float
    min_neighbors: int
    min_size: tuple[int, int]
    max_size: tuple[int, int]

    def to_cascade_params(self) -> CascadeParams:
        return CascadeParams(self.scale_factor, self.min_neighbors, self.min_size, self.max_size)


class DetectRequest(BaseModel):
    min_lat: float
    min_lng: float
    max_lat: float
    max_lng: float
    provider: str = "google"
    zoom: int = TRAINING_ZOOM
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


@app.get("/")
def index() -> FileResponse:
    return FileResponse(_STATIC_DIR / "index.html")


@app.post("/api/detect")
def detect(request: DetectRequest) -> dict:
    if request.provider not in PROVIDERS:
        raise HTTPException(400, f"Unknown provider '{request.provider}'. Choose from: {', '.join(PROVIDERS)}")
    try:
        provider = PROVIDERS[request.provider]()
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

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
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    return to_geojson(detections)
