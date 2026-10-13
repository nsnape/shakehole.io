"""Google Maps Static API imagery provider.

The bundled cascades (``cascade_8_s12_pos733.xml`` / ``cascade_8_s19_pos600.xml``)
were trained on imagery from this exact API at zoom 18, so this is the
recommended default provider until the models are retrained/validated on
other sources.
"""

from __future__ import annotations

import os

import requests

from shakehole_detector.providers.base import ImageProvider, ImageTile, ProviderError

STATIC_MAPS_URL = "https://maps.googleapis.com/maps/api/staticmap"
API_KEY_ENV_VAR = "GOOGLE_MAPS_API_KEY"


class GoogleStaticMapsProvider(ImageProvider):
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get(API_KEY_ENV_VAR)
        if not self.api_key:
            raise ValueError(
                f"Google Maps API key required: pass api_key= or set the " f"{API_KEY_ENV_VAR} environment variable."
            )

    def fetch(self, tile: ImageTile) -> bytes:
        response = requests.get(
            STATIC_MAPS_URL,
            params={
                "maptype": "satellite",
                "center": f"{tile.center_lat},{tile.center_lng}",
                "zoom": tile.zoom,
                "size": f"{tile.width_px}x{tile.height_px}",
                "key": self.api_key,
            },
            timeout=30,
        )
        if not response.ok:
            # Google returns the real reason (invalid key, API not enabled,
            # over quota, referrer/IP restricted, etc.) as text/JSON for most
            # errors, but for some failures (e.g. daily quota exceeded) it
            # returns a binary "error" image instead - dumping that raw into
            # an exception message produces unreadable garbage, so only
            # include the body when it's actually text.
            content_type = response.headers.get("Content-Type", "")
            if content_type.startswith(("text/", "application/json")):
                reason = response.text.strip()[:500]
            else:
                reason = (
                    "no further detail returned (likely a quota/billing limit - "
                    "check your API usage/quota in Google Cloud Console)"
                    if response.status_code == 403
                    else f"non-text response ({content_type or 'unknown content type'})"
                )
            raise ProviderError(f"Google Static Maps request failed (HTTP {response.status_code}): {reason}")
        return response.content
