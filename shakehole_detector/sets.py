"""Saved "sets" of detected shakeholes: persisted, named GeoJSON collections
a user builds up over multiple detection runs (possibly over separate areas,
sessions, or imagery sources), with de-duplication, rename/delete, and
combined GeoJSON/KMZ export.

Each set is stored as a single JSON file on disk, so it's a real, inspectable
(and back-up-able) artefact - not something tucked away in browser storage.
Deliberately simple (one small JSON file per set, no database): the expected
scale is a handful of sets with up to a few thousand features each, well
within what reading/writing a whole file at once handles fine.
"""

from __future__ import annotations

import json
import math
import os
import uuid
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

# Overridable so tests (and advanced users) can point this elsewhere; default
# lives under the user's home directory rather than inside the installed
# package (which may not be writable) or the current working directory
# (which varies depending on where `shakehole serve` is launched from).
SETS_DIR_ENV_VAR = "SHAKEHOLE_SETS_DIR"
DEFAULT_SETS_DIR = Path.home() / ".shakehole_detector" / "sets"

# Two features (within a set, or being merged into one) are considered the
# same real-world shakehole - and the incoming one is skipped rather than
# added again - if they share a label and their centres and diameters are
# both within this tolerance. Deliberately tight: this is for catching exact
# re-detections (e.g. re-running detection over the same/overlapping area),
# not for merging genuinely distinct nearby shakeholes.
_DEDUPE_DISTANCE_M = 0.5
_DEDUPE_DIAMETER_TOLERANCE_M = 0.5

# A tiny slack (in degrees) applied when checking whether one feature's box
# is entirely inside another's, so two boxes that are geometrically
# identical (or differ only by floating-point noise) still count as one
# containing the other, rather than neither containing the other.
_CONTAINMENT_EPSILON_DEG = 1e-9

# Cell size (in degrees) for the spatial index merge_features() uses to
# avoid comparing every incoming feature against every already-kept one
# (O(n^2), which made exporting/merging sets with thousands of features
# take tens of seconds). ~0.01 deg is roughly 1km even at high latitudes -
# comfortably larger than any realistic single shakehole's extent plus
# _DEDUPE_DISTANCE_M, so two features that could possibly be duplicates of
# one another are always either in the same grid cell or an adjacent one.
_DEDUPE_GRID_DEG = 0.01


def _sets_dir() -> Path:
    """Re-reads the configured directory on every call (rather than caching
    it at import time) so tests can point `SETS_DIR_ENV_VAR`/monkeypatch
    `DEFAULT_SETS_DIR` and have it take effect immediately."""
    override = os.environ.get(SETS_DIR_ENV_VAR)
    directory = Path(override) if override else DEFAULT_SETS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    return directory


class SetNotFoundError(Exception):
    """Raised when a set id doesn't correspond to any saved set."""


class SetImportError(Exception):
    """Raised when an uploaded file can't be parsed as a supported format
    (GeoJSON or this app's own KML/KMZ export format)."""


@dataclass
class SavedSet:
    id: str
    name: str
    created_at: str
    updated_at: str
    features: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "count": len(self.features),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def to_geojson(self) -> dict:
        return {"type": "FeatureCollection", "features": self.features}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path_for(set_id: str) -> Path:
    return _sets_dir() / f"{set_id}.json"


def _load(set_id: str) -> SavedSet:
    path = _path_for(set_id)
    if not path.exists():
        raise SetNotFoundError(f"No saved set with id '{set_id}'")
    data = json.loads(path.read_text(encoding="utf-8"))
    return SavedSet(
        id=data["id"],
        name=data["name"],
        created_at=data["created_at"],
        updated_at=data["updated_at"],
        features=data.get("features", []),
    )


def _save(saved_set: SavedSet) -> None:
    path = _path_for(saved_set.id)
    path.write_text(
        json.dumps(
            {
                "id": saved_set.id,
                "name": saved_set.name,
                "created_at": saved_set.created_at,
                "updated_at": saved_set.updated_at,
                "features": saved_set.features,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def list_sets() -> list[dict]:
    summaries = []
    for path in sorted(_sets_dir().glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue  # Skip unreadable/corrupt files rather than failing the whole list.
        summaries.append(
            {
                "id": data["id"],
                "name": data["name"],
                "count": len(data.get("features", [])),
                "created_at": data["created_at"],
                "updated_at": data["updated_at"],
            }
        )
    summaries.sort(key=lambda s: s["created_at"])
    return summaries


def get_set(set_id: str) -> SavedSet:
    return _load(set_id)


def create_set(name: str) -> SavedSet:
    name = name.strip()
    if not name:
        raise ValueError("Set name must not be empty")
    now = _now()
    saved_set = SavedSet(id=uuid.uuid4().hex, name=name, created_at=now, updated_at=now, features=[])
    _save(saved_set)
    return saved_set


def rename_set(set_id: str, name: str) -> SavedSet:
    name = name.strip()
    if not name:
        raise ValueError("Set name must not be empty")
    saved_set = _load(set_id)
    saved_set.name = name
    saved_set.updated_at = _now()
    _save(saved_set)
    return saved_set


def delete_set(set_id: str) -> None:
    path = _path_for(set_id)
    if not path.exists():
        raise SetNotFoundError(f"No saved set with id '{set_id}'")
    path.unlink()


def _feature_center(feature: dict) -> tuple[float, float] | None:
    center = feature.get("properties", {}).get("center")
    if not center or len(center) != 2:
        return None
    lng, lat = center
    return lat, lng


def _haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    # Mirrors pipeline._dedupe's distance check; duplicated rather than
    # imported since this module operates on persisted GeoJSON feature
    # dicts (the import/export/storage boundary), not pipeline.Detection
    # objects, and shouldn't otherwise depend on pipeline internals.
    r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _feature_bbox(feature: dict) -> tuple[float, float, float, float] | None:
    """Returns (min_lat, min_lng, max_lat, max_lng) for a feature's polygon
    ring, or None if it has no usable polygon geometry."""
    geometry = feature.get("geometry", {})
    coords = geometry.get("coordinates")
    if geometry.get("type") != "Polygon" or not coords or not coords[0]:
        return None
    ring = coords[0]
    lngs = [point[0] for point in ring]
    lats = [point[1] for point in ring]
    return min(lats), min(lngs), max(lats), max(lngs)


def _bbox_contains(outer: tuple[float, float, float, float], inner: tuple[float, float, float, float]) -> bool:
    """Whether the `inner` box lies entirely within (or exactly matches)
    the `outer` box, allowing a tiny epsilon for floating-point noise."""
    o_min_lat, o_min_lng, o_max_lat, o_max_lng = outer
    i_min_lat, i_min_lng, i_max_lat, i_max_lng = inner
    eps = _CONTAINMENT_EPSILON_DEG
    return (
        o_min_lat - eps <= i_min_lat
        and i_max_lat <= o_max_lat + eps
        and o_min_lng - eps <= i_min_lng
        and i_max_lng <= o_max_lng + eps
    )


def _is_duplicate(existing: dict, candidate: dict) -> bool:
    # Regardless of label or diameter, if one feature's box is entirely
    # inside the other's, they're almost certainly the same real-world
    # shakehole re-detected with a slightly different estimated size (e.g.
    # after changing detector settings) - keep whichever is already in the
    # set (the "original") and drop the new one, rather than keeping both.
    existing_bbox, candidate_bbox = _feature_bbox(existing), _feature_bbox(candidate)
    if existing_bbox is not None and candidate_bbox is not None:
        if _bbox_contains(existing_bbox, candidate_bbox) or _bbox_contains(candidate_bbox, existing_bbox):
            return True

    existing_props, candidate_props = existing.get("properties", {}), candidate.get("properties", {})
    if existing_props.get("label") != candidate_props.get("label"):
        return False
    existing_center, candidate_center = _feature_center(existing), _feature_center(candidate)
    if existing_center is None or candidate_center is None:
        return False
    if _haversine_m(*existing_center, *candidate_center) > _DEDUPE_DISTANCE_M:
        return False
    existing_diameter = existing_props.get("diameter_m")
    candidate_diameter = candidate_props.get("diameter_m")
    if existing_diameter is None or candidate_diameter is None:
        return False
    return abs(existing_diameter - candidate_diameter) <= _DEDUPE_DIAMETER_TOLERANCE_M


def _feature_grid_point(feature: dict) -> tuple[float, float] | None:
    """A (lat, lng) point used only to place a feature in the spatial index
    below - its detection center when available (set by the pipeline, see
    pipeline.to_geojson), else its bbox midpoint. None if the feature has
    neither, in which case `_is_duplicate` can never match it against
    anything anyway (it needs a bbox or a center on both sides), so it's
    safe to skip indexing/checking it entirely."""
    center = _feature_center(feature)
    if center is not None:
        return center
    bbox = _feature_bbox(feature)
    if bbox is None:
        return None
    min_lat, min_lng, max_lat, max_lng = bbox
    return (min_lat + max_lat) / 2, (min_lng + max_lng) / 2


def _grid_cell(lat: float, lng: float) -> tuple[int, int]:
    return (math.floor(lat / _DEDUPE_GRID_DEG), math.floor(lng / _DEDUPE_GRID_DEG))


def merge_features(existing: list[dict], incoming: list[dict]) -> tuple[list[dict], int, int]:
    """Returns (merged_features, added_count, skipped_count), skipping any
    incoming feature whose box is entirely inside (or exactly matches) one
    already kept, or that's otherwise a near-identical re-detection (see
    `_is_duplicate`), of one already in `existing` or already added from
    `incoming` itself.

    Uses a spatial grid index (see _DEDUPE_GRID_DEG) rather than comparing
    every candidate against every kept feature - with thousands of features
    in a set, a naive O(n^2) check took tens of seconds (e.g. exporting a
    single ~6000-feature set)."""
    merged = list(existing)
    index: dict[tuple[int, int], list[int]] = {}

    def _index_feature(idx: int, feature: dict) -> None:
        point = _feature_grid_point(feature)
        if point is None:
            return  # Can never be a duplicate of anything - see _feature_grid_point.
        index.setdefault(_grid_cell(*point), []).append(idx)

    for i, feature in enumerate(merged):
        _index_feature(i, feature)

    added = skipped = 0
    for candidate in incoming:
        point = _feature_grid_point(candidate)
        if point is None:
            nearby_indices: list[int] = []  # Never a duplicate of anything - always keep.
        else:
            cell_lat, cell_lng = _grid_cell(*point)
            nearby_indices = [
                i
                for d_lat in (-1, 0, 1)
                for d_lng in (-1, 0, 1)
                for i in index.get((cell_lat + d_lat, cell_lng + d_lng), [])
            ]
        if any(_is_duplicate(merged[i], candidate) for i in nearby_indices):
            skipped += 1
            continue
        merged.append(candidate)
        _index_feature(len(merged) - 1, candidate)
        added += 1
    return merged, added, skipped


def add_features(set_id: str, features: list[dict]) -> tuple[SavedSet, int, int]:
    saved_set = _load(set_id)
    merged, added, skipped = merge_features(saved_set.features, features)
    saved_set.features = merged
    saved_set.updated_at = _now()
    _save(saved_set)
    return saved_set, added, skipped


def _bbox_intersects(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    a_min_lat, a_min_lng, a_max_lat, a_max_lng = a
    b_min_lat, b_min_lng, b_max_lat, b_max_lng = b
    return a_min_lat <= b_max_lat and a_max_lat >= b_min_lat and a_min_lng <= b_max_lng and a_max_lng >= b_min_lng


def remove_features_in_bbox(
    set_id: str, min_lat: float, min_lng: float, max_lat: float, max_lng: float
) -> tuple[SavedSet, list[dict]]:
    """Removes (and permanently discards) every feature in the set whose
    bounding box intersects the given query box - e.g. for a user drawing a
    box over false positives they want to delete. Returns the updated set
    and the list of features that were removed (so a caller can undo by
    re-adding them via ``add_features``).

    A feature with no usable polygon geometry is always kept (never matches
    a query box), rather than being treated as an unconditional match."""
    saved_set = _load(set_id)
    query_bbox = (min_lat, min_lng, max_lat, max_lng)
    kept, removed = [], []
    for feature in saved_set.features:
        bbox = _feature_bbox(feature)
        if bbox is not None and _bbox_intersects(bbox, query_bbox):
            removed.append(feature)
            continue
        kept.append(feature)
    if removed:
        saved_set.features = kept
        saved_set.updated_at = _now()
        _save(saved_set)
    return saved_set, removed


def combined_geojson(set_ids: list[str]) -> dict:
    """Combines one or more sets' features into a single FeatureCollection,
    de-duplicating across the selected sets (not just within each one)."""
    if len(set_ids) == 1:
        # A single set is already internally de-duplicated (every addition
        # already goes through merge_features, see add_features), so there
        # is nothing to re-check here - skip straight to its features
        # rather than needlessly re-running merge_features over them.
        return {"type": "FeatureCollection", "features": list(_load(set_ids[0]).features)}
    combined: list[dict] = []
    for set_id in set_ids:
        saved_set = _load(set_id)
        combined, _, _ = merge_features(combined, saved_set.features)
    return {"type": "FeatureCollection", "features": combined}


def _kml_placemark(feature: dict) -> ET.Element:
    props = feature.get("properties", {})
    label = props.get("label", "shakehole")
    diameter = props.get("diameter_m")
    placemark = ET.Element("Placemark")
    ET.SubElement(placemark, "name").text = f"{label} shakehole" + (f" (~{diameter}m)" if diameter is not None else "")
    extended_data = ET.SubElement(placemark, "ExtendedData")
    for key in ("label", "diameter_m"):
        if key in props:
            data = ET.SubElement(extended_data, "Data", {"name": key})
            ET.SubElement(data, "value").text = str(props[key])

    geometry = feature.get("geometry", {})
    coords = geometry.get("coordinates")
    if geometry.get("type") == "Polygon" and coords:
        polygon = ET.SubElement(placemark, "Polygon")
        outer = ET.SubElement(polygon, "outerBoundaryIs")
        ring = ET.SubElement(outer, "LinearRing")
        coord_text = " ".join(f"{lng},{lat},0" for lng, lat in coords[0])
        ET.SubElement(ring, "coordinates").text = coord_text
    return placemark


def combined_kmz(set_ids: list[str], document_name: str = "Shakeholes") -> bytes:
    """Builds a .kmz (zipped KML) of every (de-duplicated, see
    `combined_geojson`) feature across the given sets, as polygons matching
    each detection's bounding box."""
    geojson = combined_geojson(set_ids)

    kml = ET.Element("kml", {"xmlns": "http://www.opengis.net/kml/2.2"})
    document = ET.SubElement(kml, "Document")
    ET.SubElement(document, "name").text = document_name
    for feature in geojson["features"]:
        document.append(_kml_placemark(feature))

    kml_bytes = ET.tostring(kml, encoding="utf-8", xml_declaration=True)
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("doc.kml", kml_bytes)
    return buffer.getvalue()


def _features_from_kml_bytes(kml_bytes: bytes) -> list[dict]:
    root = ET.fromstring(kml_bytes)
    ns = {"k": "http://www.opengis.net/kml/2.2"}
    features = []
    for placemark in root.findall(".//k:Placemark", ns):
        extended_data = {
            data.get("name"): (data.findtext("k:value", default=None, namespaces=ns) or data.findtext("value"))
            for data in placemark.findall(".//k:Data", ns) or placemark.findall(".//Data")
        }
        label = extended_data.get("label", "large")
        diameter_m = float(extended_data["diameter_m"]) if extended_data.get("diameter_m") else None

        coords_text = placemark.findtext(".//k:outerBoundaryIs/k:LinearRing/k:coordinates", namespaces=ns)
        if coords_text is None:
            coords_text = placemark.findtext(".//outerBoundaryIs/LinearRing/coordinates")
        if not coords_text:
            continue
        ring = []
        lngs, lats = [], []
        for triple in coords_text.split():
            lng, lat, *_ = triple.split(",")
            lng, lat = float(lng), float(lat)
            ring.append([lng, lat])
            lngs.append(lng)
            lats.append(lat)
        center_lng = (min(lngs) + max(lngs)) / 2
        center_lat = (min(lats) + max(lats)) / 2

        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {"label": label, "diameter_m": diameter_m, "center": [center_lng, center_lat]},
            }
        )
    return features


def features_from_upload(filename: str, content: bytes) -> list[dict]:
    """Parses an uploaded file into a list of GeoJSON feature dicts, for
    `import_set`. Supports GeoJSON (.geojson/.json) and this app's own
    KML/KMZ export format (.kml/.kmz) - not arbitrary third-party KML."""
    lower = filename.lower()
    try:
        if lower.endswith(".kmz"):
            with zipfile.ZipFile(BytesIO(content)) as zf:
                kml_name = next((n for n in zf.namelist() if n.lower().endswith(".kml")), None)
                if kml_name is None:
                    raise SetImportError("KMZ file does not contain a .kml document")
                return _features_from_kml_bytes(zf.read(kml_name))
        if lower.endswith(".kml"):
            return _features_from_kml_bytes(content)
        if lower.endswith(".geojson") or lower.endswith(".json"):
            data = json.loads(content.decode("utf-8"))
            if data.get("type") == "FeatureCollection":
                return data.get("features", [])
            if data.get("type") == "Feature":
                return [data]
            raise SetImportError("GeoJSON file must be a Feature or FeatureCollection")
    except SetImportError:
        raise
    except Exception as e:
        raise SetImportError(f"Could not parse '{filename}': {e}") from e
    raise SetImportError(f"Unsupported file type for '{filename}' - use .geojson, .json, .kml, or .kmz")


def import_set(name: str, filename: str, content: bytes) -> SavedSet:
    features = features_from_upload(filename, content)
    saved_set = create_set(name)
    saved_set, _, _ = add_features(saved_set.id, features)
    return saved_set
