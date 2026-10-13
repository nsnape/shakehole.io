# shakehole.io


## Setup
* Install Python 3.11
(Instructions assume python 3 is installed on your PATH as `python` but may be `python3` on OSX)

Check your python version starts with 3.11 i.e.
```
python --version

Python 3.11.2
```

### Create the virtual environment

From top level repo directory:

```
python -m venv .venv
```

...or if using PyCharm **when importing project**, create venv and set local python interpreter to use it:

In Pycharm:
1) File -> New Project... :
2) Select 'New environment using' -> Virtualenv
3) Set 'location' to top level of project folder
4) Base interpreter should be set to global Python install.


### Enter the virtual environment

...either macOS using bash/zsh:

    source .venv/bin/activate

...or if on Windows using Command Prompt:

    .venv\Scripts\activate.bat

...or if using Pycharm, if venv not set up during project import:

1) settings -> project -> python interpreter -> add interpreter -> add local interpreter
2) **If not previously created** -> Environment -> New -> select path to top level of project
3) **If previously created** -> Environment -> Existing -> Select path to local venv/scripts/python.exe
4) Do not inherit global site packages

To check if Pycharm is running local interpreter (rather than global):

    pip -V    #check the resultant path points to virtual env folder in project

Add pip tools:
```
python -m pip install pip-tools
```

Install dependencies:
```
python -m pip install --upgrade pip && pip install -r requirements-dev.txt
```
NOTE: requirements-dev.txt and requirements.txt are updated using [pip-tools pip-compile](https://github.com/jazzband/pip-tools)
To update requirements please manually add the dependencies in the .in files (not the requirements.txt files)
Then run:

    pip-compile requirements.in

    pip-compile requirements-dev.in

### Setup pre-commit checks

* [Install pre-commit globally](https://pre-commit.com/#installation)
* From your checkout directory run `pre-commit install`

## Usage

Install the package (editable mode, for development):
```
pip install -e .
```

Set your Google Maps API key (the bundled cascades were trained on Google
Static Maps imagery at zoom 18 — other imagery sources are not yet validated):
```
set GOOGLE_MAPS_API_KEY=your-key-here
```

An Esri World Imagery provider is also available (`--provider esri`), free
and requiring no API key — useful for experimenting, but since the cascades
were only trained on Google imagery, treat its detection accuracy as unverified.

Run a detection over a bounding box:
```
shakehole detect --min-lat 54.1950 --min-lng -2.1130 --max-lat 54.1960 --max-lng -2.1120 --output shakeholes.geojson
```

This downloads the minimal set of non-overlapping imagery tiles covering the
box, runs both the "large" and "small" shakehole cascades over each, and
writes detections (lat/lng + estimated diameter) as a GeoJSON file. Tiles are
fetched concurrently (up to 8 at once), and successfully fetched tile bytes
are cached in-process for the lifetime of the server — so e.g. clicking
"Preview imagery" then "Detect shakeholes" over the same (unchanged) box only
fetches each tile from the provider once. As a safety guard against an
accidentally huge box or very high zoom triggering dozens of billed API
calls, a single request is capped at `MAX_TILES` (64, an 8x8 grid) in
`tiling.py`; drawing a smaller area or lowering `--zoom` reduces the tile
count for the same area.

### Tuning detection sensitivity

Each cascade's `detectMultiScale` parameters (`scaleFactor`, `minNeighbors`,
`minSize`, `maxSize`) are hardcoded in the original project and had to be
hand-tuned per run. They're exposed here as CLI flags, defaulting to the
original tuned values:
```
shakehole detect --min-lat 54.1950 --min-lng -2.1130 --max-lat 54.1960 --max-lng -2.1120 \
  --large-scale-factor 1.9 --large-min-neighbors 20 --large-min-size 50 50 --large-max-size 150 150 \
  --small-scale-factor 2.0 --small-min-neighbors 2 --small-min-size 2 2 --small-max-size 49 49
```
Run `shakehole detect --help` for the full list. The same parameters are
available as `large_params`/`small_params` fields on the `/api/detect` web
endpoint, and as an "Advanced detection settings" panel in the web UI.

## Architecture

* `shakehole_detector/providers/` — pluggable imagery sources (`ImageProvider`
  interface). `GoogleStaticMapsProvider` (the cascades' training source) and
  `EsriWorldImageryProvider` (free, no key, unvalidated accuracy) are
  implemented today; add new providers here without touching
  tiling/detection/pipeline code.
* `shakehole_detector/tiling.py` — deterministic, overlap-free tiling over a
  bounding box using standard Web Mercator math (replaces the old project's
  hardcoded, latitude-locked "snap grid").
* `shakehole_detector/detection.py` — loads the two trained Haar cascades and
  runs `detectMultiScale` with the tuned parameters from the original
  `combined_detector.py` prototype.
* `shakehole_detector/pipeline.py` — orchestrates tiling → fetch → detect →
  geocode → dedupe → GeoJSON.
* `shakehole_detector/cli.py` — Typer CLI entrypoint (`shakehole detect`).

A browser UI (draw a box on an embedded map, trigger detection, view results)
is planned as a thin FastAPI + Leaflet layer on top of this same pipeline.

## Web UI (local only)

Run a local-only web server with a draw-a-box map UI:
```
set GOOGLE_MAPS_API_KEY=your-key-here
shakehole serve
```
Then open http://127.0.0.1:8000 in your browser, click "Draw area", drag a
rectangle, and click "Detect shakeholes". This is not designed to be hosted
publicly; keep `--host` as the default `127.0.0.1`.

### Basemap layers

Use the layers control (bottom-left of the map) to switch what's shown while
you draw the box — this is purely a visual aid for drawing and never changes
what imagery detection runs on:
* **Street (OpenStreetMap)** — default, no key needed.
* **Satellite (Esri, no key needed)** — free satellite imagery, a reasonable
  visual stand-in for what the detector sees.

Separately, the **"Imagery source"** dropdown above the Preview/Detect
buttons controls which provider is actually fetched and analysed — **Google
Static Maps** (default, matches what the cascades were trained on) or **Esri**
(free, no key needed, but unvalidated accuracy since the cascades were never
trained on it). "Preview imagery" always shows the imagery from whichever
source is currently selected there.

### Enabling/disabling detectors

Each of the "large" and "small" cascades has its own checkbox in "Advanced
detection settings" (checked by default). Untick one to run detection with
only the other — useful if one cascade is producing too many false positives
for a given area, or you just want a faster, single-cascade run.

### Previewing the real detection imagery

After drawing a box, click **"Preview imagery"** to fetch and overlay the
actual Google Static Maps tiles the detector will analyse for that area —
this calls your server-side API key via `/api/preview` and stitches the
result into one image, so the browser never needs its own Google Maps
JavaScript API key (an earlier version tried embedding a live Google
satellite layer via the unofficial `Leaflet.GoogleMutant` plugin, which
proved unreliable against current versions of the Google Maps JS API and
was removed).
