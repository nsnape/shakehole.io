# Developing shakehole.io

Start with [README.md](README.md) to install and run the local app. Use [REQUIREMENTS.md](REQUIREMENTS.md) for acceptance criteria; verify behavior against the code and tests on your checkout. The repository does not require access to any previous chat, private legacy repo or AI harness.

## Code map

| Area | Entry points |
| --- | --- |
| CLI and web server startup | `shakehole_detector\cli.py` |
| Tile planning and coordinate math | `shakehole_detector\tiling.py` |
| Imagery retrieval | `shakehole_detector\providers\` |
| Cascade inference and defaults | `shakehole_detector\detection.py`, `shakehole_detector\cascades\` |
| Fetch, detect, geocode, deduplicate and emit GeoJSON | `shakehole_detector\pipeline.py` |
| Saved-set persistence, duplicate rules, import and export | `shakehole_detector\sets.py` |
| FastAPI endpoints and single-page Leaflet UI | `shakehole_detector\webapp\app.py`, `shakehole_detector\webapp\static\index.html` |
| Tests | `tests\test_{detection,pipeline,providers,sets,tiling,webapp}.py` |

## Guardrails

- Keep the server local-only and Google credentials server-side. Don't make billable Google requests for routine verification. Basemap selection is independent of the detection provider; the web UI defaults to Esri, the CLI to Google.
- Preserve the provider-specific tile caps (Google 64, Esri 192), including preview. When changing tile math or defaults, check backend enforcement and UI estimates together. Esri's fast preview and its detection retrieval use different paths.
- Preserve the bundled cascade XMLs and the distinction between tuning inference and training a model. OpenCL is disabled in the detector because OpenCV could crash during Windows shutdown on `Ctrl+C`.
- Keep live detections distinct from saved sets. Adding detections clears the live overlay; visibility of the saved overlay follows its checkbox. For removal, left click removes hits at the point, left drag selects an area, and right/middle drag still pans. Undo is an in-memory stack of up to 20 removals.
- Saved-set dedup keeps the original when one box contains the other or the existing tight center/diameter rule matches. For changes to dedup or export, verify identity, order and counts as well as timing on both single and combined sets. Include spatial-boundary cases if changing the index.

## Verify changes

Use focused tests under `tests\`, then run `python -m pytest -q` and `python -m flake8 shakehole_detector tests` as appropriate. Don't rely on the current GitHub workflow to run pytest. Use test doubles for imagery and isolated saved-set storage.

For browser work, follow the [local smoke-test skill](.agents/skills/shakehole-smoke-test/SKILL.md) as a plain checklist if your harness doesn't discover skills. For model changes or labeling work, read the [model and training notes](docs/training.md); the training proposals there are not shipped behavior.
