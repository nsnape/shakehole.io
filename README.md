# shakehole.io

A local web app and CLI for finding possible shakeholes (sinkholes) in aerial imagery using two bundled OpenCV Haar cascades. Detections are candidates for review, not verified survey results.

## Run locally

From the repository root, create a Python virtual environment (Python 3.11 or newer):

```bash
python -m venv .venv
```

Activate it in your shell:

| Shell | Command |
| --- | --- |
| Git Bash on Windows | `source .venv/Scripts/activate` |
| PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| Linux, macOS or WSL Bash | `source .venv/bin/activate` |

Use `python3` if `python` is unavailable before activation. Create the virtual environment inside the OS where you'll run it; don't reuse a Windows venv in WSL.

```bash
python -m pip install -r requirements.in
python -m pip install -e .
shakehole serve
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/). Keep the terminal open; press `Ctrl+C` to stop the server. Use `shakehole serve --port 8123` if port 8000 is in use, and open the corresponding URL. Keep the default loopback bind; this app is not intended for public hosting.

## Web UI

Click **Draw area**, drag a small rectangle, then use **Preview imagery** or **Detect shakeholes**. The map opens near the original Pennines test area on a fresh browser profile. The basemap (OpenStreetMap or Esri) is separate from the **Imagery source** used for preview and detection.

- **Esri World Imagery** is the web default and doesn't need an API key. Detection accuracy on Esri is unverified. Esri preview uses a fast tiled path; it is not guaranteed pixel-identical to the Esri imagery used for detection.
- **Google Static Maps** at zoom 18 is the cascades' training source. To use it, set `GOOGLE_MAPS_API_KEY` in the server's environment before launching (in Bash: `export GOOGLE_MAPS_API_KEY='your-key-here'`). Requests can incur charges. Never put a real key in the repo or browser.
- **Advanced detection settings** lets you toggle and tune the two cascades independently. **Saved sets** keeps results separately from the latest detection run. Tick saved sets to display them or export them as GeoJSON or KMZ.

Saved sets are JSON files under `~/.shakehole_detector/sets` by default. To run against a separate dataset, set `SHAKEHOLE_SETS_DIR` before starting the server. If testing updated frontend code in an already-open tab, reload it; check the port or hard-refresh if the UI still looks old.

## CLI

```bash
shakehole detect --provider esri --min-lat 54.1950 --min-lng -2.1130 --max-lat 54.1960 --max-lng -2.1120 --output shakeholes.geojson
```

The CLI defaults to Google if `--provider` is omitted. See `shakehole detect --help` for zoom, cascade toggles and tuning flags.

## Development

In the activated environment, install development dependencies and the editable package:

```bash
python -m pip install -r requirements-dev.in
python -m pip install -e .
python -m pytest -q
python -m flake8 shakehole_detector tests
```

Dependency inputs are the `.in` files. The generated `.txt` snapshots were compiled at different times with different Python versions; use the `.in` setup above for development and regenerate snapshots with `pip-compile` when updating pins.

Start with [AGENTS.md](AGENTS.md) for a code map and development guardrails, [REQUIREMENTS.md](REQUIREMENTS.md) for implemented behavior, and [the training notes](docs/training.md) for model provenance and future plans. If your AI harness doesn't automatically read `AGENTS.md`, point it there explicitly.
