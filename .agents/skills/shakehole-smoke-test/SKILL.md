---
name: shakehole-smoke-test
description: Run targeted local smoke checks for the Shakehole Detector web UI, imagery, saved sets, exports or backend connectivity.
---

# Shakehole browser smoke test

1. Follow `README.md` to install the app. In the shell that will run the server, set `SHAKEHOLE_SETS_DIR` to a new temporary directory so the test won't read or modify real saved sets. Start `shakehole serve --port <unused-port>` and confirm the server responds on that port. Leave any existing server alone.
2. Open the corresponding loopback URL in a fresh tab. Confirm the page is from the intended checkout and port before debugging stale controls. Use Esri and a small area if you need live imagery; for saved-set checks import a small synthetic GeoJSON fixture instead. Use mocked providers for repeatable imagery tests.
3. Exercise only the relevant flows:
   - **Preview/detect:** Draw an area, check the selected imagery source and provider cap, then preview and detect. Verify an oversized area is rejected without fetching imagery. Don't assume preview speed or imagery accuracy is a proxy for detection accuracy.
   - **Saved sets:** Tick a fixture set, verify it appears, then test click inside/outside a feature, an overlap click, and dragging from both inside and outside a feature. Check right/middle panning and Escape during a removal drag. Undo the changes and verify both rendered and persisted results.
   - **Export:** Tick the intended sets and try both formats. If downloads are ambiguous in an embedded browser, check `/api/sets/export` separately: verify HTTP status, attachment header, and the GeoJSON features or zipped KML placemarks. For large sets time generation separately from browser download and rendering.
   - **Connectivity:** With the page already loaded, stop only the temporary server and trigger an API action. Verify the unreachable banner appears, then restart on the same port and check that it clears without a page reload. A normal HTTP error should remain an action error, not be reported as a missing server.
4. Stop the temporary server and remove only the synthetic fixtures you created. Record what you actually observed, distinguishing API results from browser behavior.
