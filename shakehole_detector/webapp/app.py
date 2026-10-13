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

from shakehole_detector.pipeline import run_detection, to_geojson
from shakehole_detector.providers import PROVIDERS
from shakehole_detector.tiling import TRAINING_ZOOM

_STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Shakehole Detector (local)")
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


class DetectRequest(BaseModel):
    min_lat: float
    min_lng: float
    max_lat: float
    max_lng: float
    provider: str = "google"
    zoom: int = TRAINING_ZOOM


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
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    return to_geojson(detections)
