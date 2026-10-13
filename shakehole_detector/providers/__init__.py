from shakehole_detector.providers.base import ImageProvider, ImageTile
from shakehole_detector.providers.google_static_maps import \
    GoogleStaticMapsProvider

PROVIDERS: dict[str, type[ImageProvider]] = {
    "google": GoogleStaticMapsProvider,
}

__all__ = ["ImageProvider", "ImageTile", "GoogleStaticMapsProvider", "PROVIDERS"]
