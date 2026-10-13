from shakehole_detector.providers.base import ImageProvider, ImageTile
from shakehole_detector.providers.esri_world_imagery import \
    EsriWorldImageryProvider
from shakehole_detector.providers.google_static_maps import \
    GoogleStaticMapsProvider

PROVIDERS: dict[str, type[ImageProvider]] = {
    "google": GoogleStaticMapsProvider,
    "esri": EsriWorldImageryProvider,
}

__all__ = [
    "ImageProvider",
    "ImageTile",
    "GoogleStaticMapsProvider",
    "EsriWorldImageryProvider",
    "PROVIDERS",
]
