from unittest.mock import Mock, patch

import pytest

from shakehole_detector.providers.base import ImageTile, ProviderError
from shakehole_detector.providers.esri_world_imagery import EsriWorldImageryProvider
from shakehole_detector.providers.google_static_maps import GoogleStaticMapsProvider


def _tile() -> ImageTile:
    return ImageTile(center_lat=54.1, center_lng=-2.1, zoom=18, width_px=640, height_px=640)


def test_fetch_returns_bytes_on_success():
    provider = GoogleStaticMapsProvider(api_key="fake-key")
    fake_response = Mock(ok=True, content=b"fake-image-bytes")
    with patch("shakehole_detector.providers.google_static_maps.requests.get", return_value=fake_response):
        assert provider.fetch(_tile()) == b"fake-image-bytes"


def test_fetch_raises_provider_error_with_reason_on_rejected_request():
    provider = GoogleStaticMapsProvider(api_key="invalid-key")
    fake_response = Mock(
        ok=False,
        status_code=403,
        headers={"Content-Type": "application/json"},
        text="This API project is not authorized to use this API.",
    )
    with patch("shakehole_detector.providers.google_static_maps.requests.get", return_value=fake_response):
        with pytest.raises(ProviderError, match="not authorized"):
            provider.fetch(_tile())


def test_fetch_raises_friendly_error_on_binary_error_response():
    # Google returns a binary PNG "error tile" instead of text/JSON for some
    # failures (e.g. quota exceeded) - the error message must not dump raw
    # binary bytes, and should hint it's likely a quota/billing issue.
    provider = GoogleStaticMapsProvider(api_key="fake-key")
    fake_response = Mock(
        ok=False,
        status_code=403,
        headers={"Content-Type": "image/png"},
        content=b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
    )
    with patch("shakehole_detector.providers.google_static_maps.requests.get", return_value=fake_response):
        with pytest.raises(ProviderError, match="quota"):
            provider.fetch(_tile())


def test_esri_fetch_returns_bytes_on_success():
    provider = EsriWorldImageryProvider()
    fake_response = Mock(ok=True, content=b"fake-esri-image-bytes")
    with patch(
        "shakehole_detector.providers.esri_world_imagery.requests.get", return_value=fake_response
    ) as mock_get:
        assert provider.fetch(_tile()) == b"fake-esri-image-bytes"
        params = mock_get.call_args.kwargs["params"]
        assert params["size"] == "640,640"
        # Output raster must be requested in Web Mercator (matching our
        # pixel<->latlng math), not the bbox's own WGS84 SR, or the image
        # comes back reprojected/skewed relative to the stated bounds.
        assert params["bboxSR"] == 4326
        assert params["imageSR"] == 102100


def test_esri_fetch_raises_provider_error_on_rejected_request():
    provider = EsriWorldImageryProvider()
    fake_response = Mock(ok=False, status_code=500, text="Internal Server Error")
    with patch("shakehole_detector.providers.esri_world_imagery.requests.get", return_value=fake_response):
        with pytest.raises(ProviderError, match="Esri World Imagery"):
            provider.fetch(_tile())
