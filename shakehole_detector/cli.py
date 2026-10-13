"""CLI entrypoint: ``shakehole detect --min-lat ... --output out.geojson``."""

from __future__ import annotations

import json

import typer

from shakehole_detector.pipeline import run_detection, to_geojson
from shakehole_detector.providers import PROVIDERS
from shakehole_detector.tiling import TRAINING_ZOOM

app = typer.Typer(help="Detect shakeholes in satellite imagery over a bounding box.")


@app.command()
def detect(
    min_lat: float = typer.Option(..., help="Southern edge of the bounding box"),
    min_lng: float = typer.Option(..., help="Western edge of the bounding box"),
    max_lat: float = typer.Option(..., help="Northern edge of the bounding box"),
    max_lng: float = typer.Option(..., help="Eastern edge of the bounding box"),
    output: str = typer.Option("shakeholes.geojson", help="Output GeoJSON file path"),
    provider_name: str = typer.Option("google", "--provider", help=f"One of: {', '.join(PROVIDERS)}"),
    api_key: str = typer.Option(None, help="Imagery provider API key (falls back to env var)"),
    zoom: int = typer.Option(TRAINING_ZOOM, help="Imagery zoom level (18 matches the trained cascades)"),
):
    if provider_name not in PROVIDERS:
        raise typer.BadParameter(f"Unknown provider '{provider_name}'. Choose from: {', '.join(PROVIDERS)}")

    provider = PROVIDERS[provider_name](api_key=api_key) if api_key else PROVIDERS[provider_name]()

    detections = run_detection(min_lat, min_lng, max_lat, max_lng, provider=provider, zoom=zoom)
    with open(output, "w") as f:
        json.dump(to_geojson(detections), f, indent=2)

    typer.echo(f"Found {len(detections)} shakeholes. Written to {output}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind address (keep this to localhost only)"),
    port: int = typer.Option(8000, help="Port to listen on"),
):
    """Run the local web UI: draw a box on a map and run detection from the browser."""
    import uvicorn

    typer.echo(f"Serving locally at http://{host}:{port} (Ctrl+C to stop)")
    uvicorn.run("shakehole_detector.webapp.app:app", host=host, port=port)


if __name__ == "__main__":
    app()
