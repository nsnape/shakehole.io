# Shakehole Detector — Requirements & Acceptance Criteria

This document describes what the application actually does today, derived
from the current implementation. It's intended as a reference for future
changes (what must keep working) and as a spec for anyone rebuilding or
extending a part of the system. It is **not** a roadmap or wishlist.

## 1. Purpose

Detect shakeholes (sinkholes) in satellite/aerial imagery over a
user-specified geographic bounding box, using two pre-trained OpenCV Haar
cascade classifiers ("large" and "small" shakehole models), and report each
detection as a geocoded point with an estimated diameter. Available as both
a command-line tool and a local-only browser UI.

## 2. Scope & non-goals

- **Local-only tool**, run on a user's own machine. Not designed, hardened,
  or intended to be deployed as a public/multi-user service.
- No user accounts or authentication. Persistence is limited to a local
  browser's `localStorage` (map view, detection settings, ticked sets), an
  in-process imagery cache (cleared on restart), and server-side saved-sets
  files on disk (see §6.1) — there is no database.
- Detection accuracy is only validated against Google Static Maps imagery at
  zoom 18 (the cascades' training source). Other providers/zoom levels are
  explicitly unvalidated/experimental.
- No retraining, labelling, or model-improvement workflow — the two bundled
  cascade `.xml` files are fixed inputs, used as-is.

## 3. Core domain requirements

### 3.1 Bounding box tiling (`tiling.py`)

- **R1.** Given a bounding box (`min_lat`, `min_lng`, `max_lat`, `max_lng`)
  and a zoom level, the system must compute the minimal, non-overlapping set
  of imagery tiles that together fully cover the box, aligned to the
  standard Web Mercator world-pixel grid at that zoom.
  - **AC:** Tiles are deterministic — the same bbox + zoom always produces
    the same tile grid (same `col`/`row` values), regardless of how many
    times it's requested.
  - **AC:** `min_lat < max_lat` and `min_lng < max_lng` must hold; otherwise
    the request is rejected with a clear `ValueError`.
- **R2.** Each tile request must match the exact pixel dimensions
  (640×640, with the bottom 22px logo strip cropped to 640×618 usable) that
  the bundled cascades were trained against, so coordinate math (pixel →
  lat/lng) stays exact at any latitude.
  - **AC:** `Tile.bounds` and `Tile.pixel_to_latlng(...)` round-trip
    correctly against `latlng_to_world_px`/`world_px_to_latlng`.
- **R3.** A single tiling request must be rejected if it would require more
  imagery tiles than a safety limit, to prevent an oversized box or
  accidentally low zoom from triggering an excessive number of (potentially
  billed) provider requests.
  - **AC:** Default limit is 64 tiles (8×8 grid) for providers that don't
    override it (e.g. Google Static Maps, which bills per request).
  - **AC:** A provider may opt into a larger limit via an optional
    `max_tiles` attribute (Esri World Imagery sets 192 — 3× default — since
    it's free/unmetered).
  - **AC:** Exceeding the limit raises a `ValueError` with a message stating
    the tile count needed, the limit, and that a smaller area or lower zoom
    will help — before any imagery is fetched.

### 3.2 Detection (`detection.py`)

- **R4.** The system must load both bundled Haar cascades
  (`cascade_8_s12_pos733.xml` "large", `cascade_8_s19_pos600.xml` "small")
  and run OpenCV `detectMultiScale` against each tile's image.
  - **AC:** Either cascade can be independently enabled/disabled per
    detection run; running with zero cascades enabled is rejected (see R10).
- **R5.** Each cascade's `detectMultiScale` parameters (`scaleFactor`,
  `minNeighbors`, `minSize`, `maxSize`) must be overridable per run, not
  hardcoded, since they are empirically tuned and may need adjusting per
  area/imagery.
  - **AC:** Defaults match the original hand-tuned values: large
    (`scaleFactor=1.9`, `minNeighbors=20`, `minSize=(50,50)`,
    `maxSize=(150,150)`); small (`scaleFactor=1.2`, `minNeighbors=2`,
    `minSize=(20,20)`, `maxSize=(49,49)`).
  - **AC:** Both cascades were trained on 20×20 windows, so a `minSize`
    below `(20, 20)` has no effect (OpenCV clamps it up internally) —
    documented, not silently "fixed" by the code.
- **R6.** Detection must run on a greyscale conversion of each tile image
  (the cascades were trained on greyscale-derived imagery); running on raw
  BGR bytes must not happen, as it silently degrades accuracy.

### 3.3 Pipeline orchestration (`pipeline.py`)

- **R7.** `run_detection(...)` must, for a given bbox + provider:
  1. Compute the tile grid for the bbox (honouring the provider's
     `max_tiles` override, if any).
  2. Fetch all tiles' imagery concurrently (bounded by a max-concurrency
     limit; 8 for `run_detection`'s normal per-tile fetch path).
  3. Run both enabled cascades over every tile.
  4. Convert each raw pixel detection to a geocoded `Detection`
     (lat/lng centre, bbox corners, estimated diameter in metres, label).
  5. De-duplicate detections of the same label whose centres are within 5m
     of each other (handles the same shakehole being picked up twice across
     adjacent, overlapping-edge tiles).
  6. Filter out any detection whose centre falls outside the originally
     requested bbox (tiles are grid-snapped and necessarily extend slightly
     past the exact request).
  - **AC:** Diameter estimation accounts for latitude (Web Mercator's
    metres-per-pixel scale shrinks moving away from the equator).
  - **AC:** Output is returned as a list of `Detection` objects convertible
    to a GeoJSON `FeatureCollection` via `to_geojson(...)`, with `label`,
    `diameter_m` (rounded to 2dp), and `center` (`[lng, lat]`) properties,
    and a polygon geometry matching each detection's pixel bounding box.
- **R8.** Successfully fetched tile imagery bytes must be cached in-process,
  keyed by provider type + API key + exact tile grid cell, so that running
  Preview then Detect (or Detect twice) over the same unchanged box/provider
  only fetches each tile from the provider once.
  - **AC:** Cache is bounded (256 entries, LRU eviction) and cleared on
    server restart; no other invalidation (satellite imagery for a given
    tile doesn't change on short timescales).
  - **AC:** Different providers or API keys never share cache entries, even
    for the same tile grid cell.
- **R9.** `fetch_preview_image(...)` must return exactly the imagery
  `run_detection` would analyse for the same bbox/provider/zoom, stitched
  into one cropped JPEG plus the exact bounds it covers — **unless** the
  provider implements an optional `fetch_preview_fast(...)` method, in which
  case that fast path is used instead for preview purposes only (detection
  itself is never affected by this).
  - **AC:** The same tile-count safety check `run_detection` enforces (R3)
    must also be enforced here, before any imagery fetch — including via the
    fast path, which must not be usable to bypass the limit.
  - **AC:** For Esri, `fetch_preview_fast` fetches from Esri's pre-rendered,
    CDN-cached tile pyramid (not the slow, uncached `export` endpoint used
    for real detection) for a fast approximate preview; it is visually
    equivalent but not necessarily byte-identical to the `export`-based
    image for the same area.

## 4. Imagery providers (`providers/`)

- **R10.** Providers must be pluggable behind a common `ImageProvider`
  interface (`fetch(tile) -> bytes`), so tiling/detection/pipeline code
  never needs to change to add a new source.
- **R11. Google Static Maps provider** (`GoogleStaticMapsProvider`):
  - **AC:** Requires an API key, supplied via constructor arg or the
    `GOOGLE_MAPS_API_KEY` environment variable; missing key raises a clear
    `ValueError` before any network call.
  - **AC:** This is the cascades' training imagery source — the recommended
    default for trustworthy detection accuracy.
  - **AC:** Request failures are surfaced as a `ProviderError` with a
    human-readable reason, distinguishing text/JSON error bodies (included
    verbatim, truncated) from binary error images (replaced with a
    guidance message, e.g. "likely a quota/billing limit" for HTTP 403).
- **R12. Esri World Imagery provider** (`EsriWorldImageryProvider`):
  - **AC:** No API key required.
  - **AC:** Detection imagery is requested in Web Mercator (`imageSR` =
    102100) even though the bbox is supplied in WGS84 (`bboxSR` = 4326), so
    the returned raster isn't skewed/sheared relative to the tiling math's
    assumptions.
  - **AC:** `max_tiles` is 3× the default safety limit (192 vs 64), since
    this provider is free/unmetered.
  - **AC:** Implements the fast-preview path (R9) using the tile pyramid
    endpoint with a shared, connection-pooled `requests.Session` and up to
    32 concurrent tile fetches, so large previews remain fast even near the
    tripled area limit.
  - **AC:** Detection accuracy against this provider is explicitly
    documented as unverified/experimental (cascades were trained only on
    Google imagery).

## 5. Command-line interface (`cli.py`)

- **R13.** `shakehole detect --min-lat ... --min-lng ... --max-lat ...
  --max-lng ... [--output FILE] [--provider NAME] [--api-key KEY] [--zoom N]
  [cascade param flags...]` must run detection over the given bbox and
  write a GeoJSON `FeatureCollection` to `--output` (default
  `shakeholes.geojson`).
  - **AC:** `--provider` accepts any registered provider name; an unknown
    name is rejected with the list of valid choices.
  - **AC:** All cascade `detectMultiScale` parameters (large/small ×
    scaleFactor/minNeighbors/minSize/maxSize) are exposed as flags,
    defaulting to the tuned defaults (R5).
  - **AC:** `--zoom` defaults to 18 (`TRAINING_ZOOM`, matching the cascades'
    training imagery).
  - **AC:** Provider/tiling errors (`ProviderError`, `ValueError`) are
    surfaced as a CLI parameter error with the underlying message, not a
    raw stack trace.
  - **AC:** On success, prints the number of detections found and the
    output file path.
- **R14.** `shakehole serve [--host 127.0.0.1] [--port 8000]` must start the
  local web UI (FastAPI app) via `uvicorn`.
  - **AC:** Default bind address is `127.0.0.1` (localhost-only); the help
    text explicitly recommends keeping it that way.

## 6. Web UI — backend API (`webapp/app.py`)

- **R15. `POST /api/detect`** — body: bbox, `provider` (default `esri`),
  `zoom` (default 18), `large_enabled`/`small_enabled` (default both
  `true`), `large_params`/`small_params` (each scaleFactor/minNeighbors/
  minSize/maxSize, defaulting to the tuned defaults).
  - **AC:** Rejects (HTTP 400) if both `large_enabled` and `small_enabled`
    are `false`, with a clear message.
  - **AC:** Rejects (HTTP 400) an unknown `provider` name, listing valid
    choices.
  - **AC:** Surfaces pipeline `ValueError`/`ProviderError` as HTTP 400 with
    the underlying message (e.g. oversized bbox, provider request failure).
  - **AC:** Returns a GeoJSON `FeatureCollection` of detections on success.
- **R16. `POST /api/preview`** — body: bbox, `provider`, `zoom`.
  - **AC:** Returns `image_data_url` (a base64 `data:image/jpeg;base64,...`
    string) and `bounds` (`south`/`west`/`north`/`east`) for the exact
    imagery the given bbox/provider/zoom would be detected against (or the
    fast-path equivalent, R9).
  - **AC:** Same error handling as `/api/detect` for unknown providers and
    pipeline errors.
- **R17. `GET /`** serves the single-page web UI (`index.html`); static
  assets are served under `/static/`.

### 6.1 Saved sets API (`sets.py` + `webapp/app.py`)

- **R31.** Detected shakeholes may be persisted into named **sets**, stored
  server-side as one GeoJSON-backed JSON file per set under
  `~/.shakehole_detector/sets` (overridable via the `SHAKEHOLE_SETS_DIR`
  environment variable).
  - **AC:** `GET /api/sets` lists all sets (`id`, `name`, `count`,
    `created_at`, `updated_at`), without their full feature payload.
  - **AC:** `POST /api/sets` creates a new, empty, named set; rejects
    (HTTP 400) an empty/whitespace-only name.
  - **AC:** `GET /api/sets/{id}` returns a single set's full detail,
    including its features. `PATCH /api/sets/{id}` renames it.
    `DELETE /api/sets/{id}` removes it permanently. All three return
    HTTP 404 for an unknown id.
- **R32.** `POST /api/sets/{id}/features` adds a batch of GeoJSON features
  (as produced by `/api/detect`) to a set, **de-duplicating** against both
  the set's existing features and other features in the same batch.
  - **AC:** Two features are considered duplicates if **either**: (a) one
    feature's box lies entirely inside (or exactly matches) the other's —
    regardless of label or diameter, since this is almost always the same
    real-world shakehole re-detected at a different estimated size (e.g.
    after changing detector settings) — in which case the one already
    present (the "original") is kept, whichever is bigger or smaller; or
    (b) they share the same `label` **and** their centres are within ~0.5m
    (haversine distance) **and** their `diameter_m` values differ by
    ~0.5m or less.
  - **AC:** The response reports `added` and `skipped` counts, plus the
    set's updated `count`, so the UI can tell the user how many were new.
- **R33.** `GET /api/sets/export?ids=<id1,id2,...>&format=geojson|kmz`
  returns a single combined, de-duplicated export (using the same dedup
  rule as R32) across all of the given sets' features.
  - **AC:** `format=geojson` returns a `FeatureCollection` with an
    `application/geo+json` content type and an `attachment`
    `Content-Disposition` (so a browser link triggers a file download).
  - **AC:** `format=kmz` returns a zipped KML (`application/vnd.google-
    earth.kmz`) containing one `<Placemark>` polygon per feature, with a
    name/description built from its label and diameter.
  - **AC:** Rejects (HTTP 400) a missing/empty `ids` list or an
    unrecognised `format`; HTTP 404 if any given set id doesn't exist.
- **R34.** `POST /api/sets/import` (multipart form: `name`, `file`) creates
  a new set from an uploaded file.
  - **AC:** Accepts this app's own export formats: GeoJSON
    (`.geojson`/`.json`) and KML/KMZ (`.kml`/`.kmz`, including this app's
    own `ExtendedData`/polygon convention from R33). Other extensions are
    rejected with HTTP 400.
  - **AC:** Imported features are parsed back into the same internal
    feature shape used elsewhere (label, diameter_m, center, polygon ring).
- **R39.** `POST /api/sets/{id}/remove-by-bbox` (JSON body: `min_lat`,
  `min_lng`, `max_lat`, `max_lng`) permanently removes every feature in
  the given set whose own bounding box intersects the query box (e.g. for
  discarding false positives).
  - **AC:** Uses rectangle-overlap (intersection), not just
    centre-containment, so a feature only partially inside the query box
    is still removed.
  - **AC:** Returns the set's updated summary plus a `removed` count and
    the `removed_features` themselves (so a caller can offer an undo by
    re-adding them); HTTP 404 if the set id doesn't exist.
  - **AC:** A feature with no usable polygon geometry is never removed.
  - **AC:** If nothing matches, the set is left unmodified (its
    `updated_at` is not bumped).

## 7. Web UI — browser behaviour (`webapp/static/index.html`)

### 7.1 Map & drawing

- **R18.** The map must default to a fixed starting view (Pennines area,
  zoom 15) matching the original project's test area, but **remember the
  user's last map position/zoom across page refreshes** via `localStorage`.
  - **AC:** On load, if a valid saved `{lat, lng, zoom}` exists, it's used
    instead of the default; corrupt/missing storage silently falls back to
    the default (no error shown to the user).
  - **AC:** The saved view updates on every map pan/zoom (`moveend`).
- **R19.** Two basemap layers must be selectable via a layers control
  (bottom-left): **Street (OpenStreetMap)** (default, shown on load) and
  **Satellite (Esri, no key needed)**. Switching basemap layers is purely
  visual and never changes what imagery is fetched for detection.
- **R20.** A **"Draw area"** button must start rectangle-drawing mode
  (in addition to/instead of relying on the default Leaflet.draw toolbar
  icon, which is easy to miss). Drawing a new rectangle replaces any
  previously drawn box.
- **R42.** Map panning is done exclusively with the **right or middle
  mouse button** (click-and-drag), in every mode, leaving the left button
  free for drawing (detect/preview/removal boxes) and any future
  click-based interactions (e.g. feature inspection). This applies
  consistently whether or not a box-drawing mode is currently armed.
  - **AC:** Left-click-drag never pans the map.
  - **AC:** Right-click-drag and middle-click-drag both pan the map even
    while a rectangle draw handler (normal "Draw area" or removal mode,
    R40) is armed, and do **not** start/extend a box or otherwise cancel
    the armed draw mode — only a left-click-drag does that.
  - **AC:** The browser's native right-click context menu is suppressed
    over the map so it doesn't interfere with the drag gesture.
  - **AC:** The cursor is a "grab" hand over the map by default, and a
    "grabbing" hand while a pan drag is in progress; while a draw mode is
    armed the cursor instead shows a crosshair (as leaflet-draw already
    provides) except during an active pan drag, after which it correctly
    reverts to whichever cursor applies (grab, or draw's crosshair if
    still armed).
- **R21.** While a rectangle is actively being dragged (before the mouse is
  released), it must be **live-restyled red** if its current size would
  exceed the current provider's tile-count safety limit, and restyled back
  to the normal colour if it's reduced back under the limit — i.e. the user
  sees the "too big" state dynamically while resizing, not only after
  releasing the mouse or submitting a request.
  - **AC:** The same restyle (and the Preview/Detect button disabled state)
    also applies to the box **after** it's finished being drawn, and
    updates live if the **imagery source is changed** afterwards (since the
    tile-count limit is provider-specific) — the box doesn't need to be
    redrawn to reflect a provider change.

### 7.2 Imagery source selection

- **R22.** An **"Imagery source"** dropdown (Esri default, Google Static
  Maps alternative) controls which provider is actually fetched/analysed
  for Preview and Detect — independent of the basemap layer shown while
  drawing (R19).
- **R23.** Each provider has its own maximum drawable area, mirrored
  client-side from the backend's per-provider `max_tiles` (R3): Esri allows
  3× the tiles Google does. The UI must reject (grey out + explain via
  tooltip) an oversized box *before* calling the backend, using the same
  tile-count math as `tiling.py`.

### 7.3 Preview imagery

- **R24.** A **"Preview imagery"** button, enabled only when a valid
  (non-oversized) box is drawn, must fetch and overlay the actual imagery
  the detector would analyse for the current box + imagery source, via
  `/api/preview` — so the user can verify what will be analysed without
  needing any Google Maps JavaScript API key in the browser.
- **R25.** Once a preview has successfully loaded for the box's exact
  bounds + currently selected imagery source, the Preview button must
  become disabled (with an explanatory tooltip) to prevent redundant
  re-fetches of identical imagery, and must **automatically re-enable** if
  the box is redrawn or the imagery source is changed.

### 7.4 Detection

- **R26.** A **"Detect shakeholes"** button, enabled only when: a valid
  (non-oversized) box is drawn, at least one cascade is enabled, and all
  visible detection-setting inputs are valid, must call `/api/detect` with
  the current box, imagery source, and cascade settings, and render
  returned detections on the map as a "new detections" layer, visually
  distinct from saved-set features (R35/R41): bright red polygons for
  "large", bright yellow for "small" (chosen for visibility against
  typically-green satellite imagery); clicking a polygon's popup shows
  its label and estimated diameter.
  - **AC:** Both cascade checkboxes unchecked disables the button with an
    explanatory tooltip (mirrors backend rejection, R15).
  - **AC:** Any invalid detection-setting input (see R28) disables the
    button with an explanatory tooltip, taking priority appropriately
    alongside the other disabled reasons.
- **R27.** Once detection has successfully completed for the box's exact
  bounds + currently selected imagery source **and** the exact cascade
  enabled flags + all cascade parameters used, the Detect button must
  become disabled (with an explanatory tooltip) to prevent redundant
  re-runs of an identical request, and must **automatically re-enable** if
  any of the following change: the drawn box, the imagery source, either
  cascade's enabled state, or any cascade parameter value.
  - **AC:** A failed detect attempt must not incorrectly leave the button
    permanently disabled or permanently enabled — button/tooltip state
    after an error must reflect the same live rules as any other state
    change (i.e. re-evaluated via the same central disabled/title
    computation used elsewhere, not a hardcoded reset).

### 7.5 Advanced detection settings

- **R28.** An expandable "Advanced detection settings" panel must expose,
  per cascade (large/small): an enabled checkbox, and numeric inputs for
  `scaleFactor`, `minNeighbors`, `minSize`, `maxSize` — each with an
  explanatory tooltip and basic client-side validation (e.g. `scaleFactor
  > 1`, sizes `>= 20`).
  - **AC:** An invalid input is visually flagged (red border) and blocks
    detection (R26) until corrected.
- **R29.** Three preset buttons — **"Set to low"**, **"Set to medium"**,
  **"Set to high"** — must each apply a fixed combination of small-cascade
  `scaleFactor`/`minNeighbors` values in one click (large cascade is
  identical across all three presets): high = `scaleFactor 1.2`,
  `minNeighbors 2` (the original tuned defaults, R5); medium =
  `scaleFactor 2`, `minNeighbors 3`; low = `scaleFactor 2.3`,
  `minNeighbors 4`. `minSize`/`maxSize` are unaffected by preset choice for
  either cascade.
  - **AC:** Applying a preset re-validates and re-persists (R30) the newly
    applied values immediately.
- **R30.** All cascade enabled flags and parameter values must be
  **persisted to `localStorage`** on every change and restored on page
  load, so a user's custom tuning survives a page refresh.
  - **AC:** Persistence must correctly capture a preset-button click too —
    reloading after applying a preset must show that preset's values, not
    silently revert to whatever custom values were set before it.
  - **AC:** Corrupt/missing storage silently falls back to the
    hardcoded defaults (no error shown to the user), consistent with map
    view persistence (R18).

### 7.6 Saved sets panel

- **R35.** A **"Saved sets"** panel is displayed on the left side of the
  map, directly below the Leaflet zoom controls, listing every saved set
  (R31) as a row with: a tick-box, the set's name and feature count, a
  rename control, and a delete control.
  - **AC:** Ticking a set's box fetches and displays all of its features
    on the map as a distinct layer, coloured differently from the live
    "new detections" layer so saved shakeholes are always visually
    distinguishable at a glance from pending/unsaved ones (R41):
    magenta=large, cyan=small (vs. bright red/yellow for new detections,
    R26).
  - **AC:** Multiple sets may be ticked simultaneously; each contributes
    its own map layer, and unticking one removes only that set's layer.
  - **AC:** Ticked sets' layers persist across drawing a new box and
    running Preview/Detect — they are not cleared by `resultsLayer`
    updates, only by unticking.
  - **AC:** Renaming prompts for a new name and calls `PATCH
    /api/sets/{id}`; deleting asks for confirmation and calls `DELETE
    /api/sets/{id}`, then removes that set's row and map layer (and its
    ticked state) immediately.
- **R36.** When one or more sets are ticked, a **download** control
  becomes available, offering **GeoJSON** or **KMZ** output, which
  triggers a browser download of the combined, de-duplicated export (R33)
  for exactly the ticked sets.
  - **AC:** The download control is hidden/unavailable whenever zero sets
    are ticked.
- **R37.** A **"+ New set"** button creates an empty named set (prompts
  for a name); an **"Import set…"** control lets the user pick a local
  `.geojson`/`.json`/`.kml`/`.kmz` file and a name, and imports it via
  `POST /api/sets/import` (R34).
- **R38.** After a successful detection run (R26/R27) that found at least
  one shakehole, an **"Add to set…"** button becomes available in the
  right-hand detect panel.
  - **AC:** Clicking it opens a picker listing existing sets (by name and
    count) plus a "+ Create new set" option (with a name field) and a
    "Cancel" option; choosing an existing set or creating a new one adds
    the just-detected features to it via `POST /api/sets/{id}/features`
    (R32), and the resulting added/skipped counts are shown to the user.
  - **AC:** The button is hidden again as soon as a new detect run starts,
    and re-shown only once that run completes with ≥1 result.
- **R41.** Once shakeholes from a detect run are added to a set (R38),
  they are no longer shown on the "new detections" layer — they are now
  saved, so showing them as still-pending would be misleading.
  - **AC:** Immediately after a successful "Add to set…", the current
    detect run's results are cleared from the map and the "Add to
    set…" button is hidden again.
  - **AC:** If the target set is ticked for display, the just-added
    features reappear immediately in the saved-set colour scheme (R35)
    instead, via the existing ticked-set refresh (R35's "ticked sets'
    layers persist" behaviour reruns on every add). If the target set is
    not ticked, the features simply disappear from the map until that
    set is ticked.
- **R40.** When one or more sets are ticked, a **"Remove shakeholes…"**
  control becomes available (alongside the download controls of R36) that
  lets the user delete matching shakeholes from the displayed set(s), via
  either a single click or a dragged rectangle, both calling `POST
  /api/sets/{id}/remove-by-bbox` (R39) - a click is simply sent as a
  zero-size box at the clicked point, so it naturally removes every
  feature whose box contains that point (e.g. all of them, if several
  overlap there), reusing the exact same backend logic as a drag.
  - **AC:** Clicking the control arms a distinctly-styled (red) rectangle
    draw mode, separate from the normal detect/preview "Draw area" box.
  - **AC:** While removal mode is active, the cursor over the map is a
    custom red crosshair (not the baseline grab-hand or leaflet-draw's
    plain black crosshair), so it's obvious at a glance - without looking
    at the button - that clicking/dragging on the map will delete
    shakeholes. Reverts to the normal cursor the moment removal mode is
    turned off, and is correctly replaced by the usual "grabbing" hand
    cursor while a right/middle-click pan drag is in progress (R42).
  - **AC:** A plain click (mouse down and up with negligible movement) on
    the map removes every shakehole in the ticked set(s) whose box
    contains the clicked point - including all of them at once if
    multiple overlap at that point - without needing to drag out a box
    for a single feature.
  - **AC:** A real drag (mouse down, moved, then released) still draws
    and processes a rectangle exactly as before; the click-removal and
    drag-removal paths don't interfere with each other.
  - **AC:** Click vs. drag is decided purely by how far the pointer moves
    between mouse down and mouse up (a small pixel threshold), never by
    what's underneath the pointer. In particular, starting a drag on top
    of a shakehole's polygon still draws and processes a rectangle (not
    an instant single-feature click-removal) - the only way to get the
    click-removal behaviour is a genuine click (negligible movement),
    whether that's on empty map or directly on a shakehole.
  - **AC:** The removal draw mode stays active across multiple
    clicks/boxes - each one is processed and the tool is ready for the
    next click or drag immediately - until the user clicks the control
    again to turn it off, so several removals can be made in a row
    without re-clicking it each time. Clicking "Draw area" also turns it
    off. Pressing Escape mid-drag cancels that one in-progress box
    without performing a removal, leaving removal mode itself active.
  - **AC:** On completing each click or rectangle, the removal request is
    sent to every currently-ticked set (not just one), and the total
    removed count across all of them is reported to the user (or a "no
    shakeholes intersected" message if zero were removed).
  - **AC:** Ticked sets' map layers and displayed counts refresh
    immediately to reflect the removal, without requiring the user to
    untick/retick.
  - **AC:** The control is hidden/unavailable whenever zero sets are
    ticked, matching R36.
  - **AC:** An **"Undo last removal"** control appears after a click or
    removal box actually deletes at least one feature, and restores
    exactly those features (re-added per-set via `POST
    /api/sets/{id}/features`, so the normal dedup rule applies). Up to
    the last **20** removals are kept as an undo stack (most recent
    first) - each click of the control pops and restores one entry, so
    several removals in a row can each be undone individually; beyond 20,
    the oldest entry is dropped. The control's label shows a count (e.g.
    "Undo last removal (3)") whenever more than one entry is pending.
    Adding features to a set (e.g. via R38's "Add to set…") does **not**
    clear this stack, since restoring an older entry is always
    dedup-safe regardless of what else has since been added.

## 8. Non-functional requirements

- **NFR1 (Performance — tile fetch concurrency).** Imagery tile fetches for
  both real detection and (non-fast-path) preview stitching must run
  concurrently, not sequentially, since each is an independent network-bound
  request.
- **NFR2 (Performance — Esri preview).** The Esri fast-preview path must
  remain usably fast (low single-digit seconds) even for boxes near the
  provider's tripled area limit, via HTTP connection reuse (shared
  `requests.Session` with a pool sized to match fetch concurrency) and
  sufficient concurrency (32) — a "fast path" sized for a smaller limit must
  be re-benchmarked whenever that limit increases, since costs don't
  necessarily scale linearly.
- **NFR3 (Safety).** No feature may allow a single UI action or CLI
  invocation to bypass the per-provider tile-count safety limit (R3),
  including via the fast-preview path.
- **NFR4 (Local-only).** The web server binds to `127.0.0.1` by default and
  is explicitly documented as not intended for public/multi-user hosting;
  the only secret (Google Maps API key) is read server-side only and never
  sent to the browser.
- **NFR5 (Graceful degradation).** Corrupt or missing `localStorage` data
  (map view, detection settings) must never crash the UI — always fall back
  to hardcoded defaults silently.
- **NFR6 (Code quality gates).** All Python changes must pass the existing
  `pytest` suite and `flake8 shakehole_detector tests` with no new failures
  before being considered complete.
- **NFR7 (Explicit backend-down indicator).** The UI must never silently
  look fully functional while its own backend is unreachable (distinct
  from a normal HTTP error response, which means the server is up) - the
  base map tiles come directly from OpenStreetMap/Esri regardless of the
  backend's state, so this isn't otherwise obvious until a detect/preview/
  sets action is attempted. A global `fetch()` wrapper shows a persistent,
  fixed-position banner ("Can't reach the backend server…") the moment any
  request to the backend fails at the network level, covering every call
  site (including the initial page-load `loadSets()` call, which previously
  had no error handling at all and failed as a silent unhandled rejection).
  While the banner is shown, a background health-check (pinging
  `/api/sets` every 3s) auto-hides it and refreshes saved sets as soon as
  the backend becomes reachable again, with no page reload required.
  Existing per-action error messages (e.g. `statusEl`/`setsStatusEl` text)
  are unaffected — the banner supplements them rather than replacing them.
- **NFR8 (Performance — set merge/export at scale).** Deduplicating and
  combining saved-set features (`merge_features`, used by `add_features`
  and set export/import) must use a spatial grid index rather than
  comparing every feature against every other one - a naive O(n²) check
  took ~28s to export a single ~6000-feature set. Exporting a single set
  never re-runs dedup at all (it's already guaranteed duplicate-free by
  `add_features`); combining multiple sets for export still dedupes across
  them, but via the grid index so it stays fast as sets grow into the
  thousands.

## 9. Explicitly out of scope / known limitations

- Detection accuracy is unverified for any imagery source other than Google
  Static Maps at zoom 18, and for any provider/zoom not used in the
  cascades' original training.
- No automated accuracy/precision-recall evaluation harness exists; cascade
  tuning is manual, via the exposed `detectMultiScale` parameters.
- No multi-user concurrency guarantees beyond what FastAPI/Starlette provide
  by default — not a target usage pattern for a local-only tool.
- No mobile/responsive design target beyond the existing panel's
  `max-width` accommodation for narrow viewports.
