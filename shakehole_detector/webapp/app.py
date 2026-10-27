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
import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from shakehole_detector import sets as sets_store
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
    provider: str = "esri"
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


class CreateSetRequest(BaseModel):
    name: str


class RenameSetRequest(BaseModel):
    name: str


class AddFeaturesRequest(BaseModel):
    features: list[dict]


class RemoveByBboxRequest(BaseModel):
    min_lat: float
    min_lng: float
    max_lat: float
    max_lng: float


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


@app.get("/api/sets")
def list_sets() -> list[dict]:
    return sets_store.list_sets()


@app.post("/api/sets")
def create_set(request: CreateSetRequest) -> dict:
    try:
        return sets_store.create_set(request.name).summary()
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/api/sets/export")
def export_sets(ids: str, format: str = "geojson") -> Response:
    set_ids = [i for i in ids.split(",") if i]
    if not set_ids:
        raise HTTPException(400, "No set ids given to export.")
    try:
        if format == "geojson":
            geojson = sets_store.combined_geojson(set_ids)
            return Response(
                content=json.dumps(geojson, indent=2),
                media_type="application/geo+json",
                headers={"Content-Disposition": "attachment; filename=shakeholes.geojson"},
            )
        if format == "kmz":
            kmz_bytes = sets_store.combined_kmz(set_ids)
            return Response(
                content=kmz_bytes,
                media_type="application/vnd.google-earth.kmz",
                headers={"Content-Disposition": "attachment; filename=shakeholes.kmz"},
            )
    except sets_store.SetNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    raise HTTPException(400, "format must be 'geojson' or 'kmz'")


@app.post("/api/sets/import")
async def import_set(name: str = Form(...), file: UploadFile = File(...)) -> dict:
    content = await file.read()
    try:
        return sets_store.import_set(name, file.filename or "upload", content).summary()
    except (ValueError, sets_store.SetImportError) as e:
        raise HTTPException(400, str(e)) from e


@app.get("/api/sets/{set_id}")
def get_set(set_id: str) -> dict:
    try:
        saved_set = sets_store.get_set(set_id)
    except sets_store.SetNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    return {**saved_set.summary(), "features": saved_set.features}


@app.patch("/api/sets/{set_id}")
def rename_set(set_id: str, request: RenameSetRequest) -> dict:
    try:
        return sets_store.rename_set(set_id, request.name).summary()
    except sets_store.SetNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.delete("/api/sets/{set_id}")
def delete_set(set_id: str) -> dict:
    try:
        sets_store.delete_set(set_id)
    except sets_store.SetNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    return {"deleted": set_id}


@app.post("/api/sets/{set_id}/features")
def add_features(set_id: str, request: AddFeaturesRequest) -> dict:
    try:
        saved_set, added, skipped = sets_store.add_features(set_id, request.features)
    except sets_store.SetNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    return {**saved_set.summary(), "added": added, "skipped": skipped}


@app.post("/api/sets/{set_id}/remove-by-bbox")
def remove_by_bbox(set_id: str, request: RemoveByBboxRequest) -> dict:
    try:
        saved_set, removed_features = sets_store.remove_features_in_bbox(
            set_id, request.min_lat, request.min_lng, request.max_lat, request.max_lng
        )
    except sets_store.SetNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    # `removed_features` lets the caller offer an "undo" by re-adding them
    # (e.g. via POST /api/sets/{id}/features) without the backend needing to
    # keep its own undo history.
    return {**saved_set.summary(), "removed": len(removed_features), "removed_features": removed_features}
