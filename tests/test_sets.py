import pytest

from shakehole_detector import sets as sets_store


@pytest.fixture(autouse=True)
def _isolated_sets_dir(tmp_path, monkeypatch):
    """Every test gets its own empty sets directory, so tests never see
    each other's (or a real user's) saved sets."""
    monkeypatch.setenv(sets_store.SETS_DIR_ENV_VAR, str(tmp_path / "sets"))
    yield


def _feature(label="large", lat=54.1, lng=-2.1, diameter_m=10.0, half_width_deg=None):
    # Ties the box's actual size to diameter_m (like the real pipeline
    # does) so tests can exercise bbox-containment de-duplication, rather
    # than always producing an identically-sized box regardless of the
    # requested diameter.
    if half_width_deg is None:
        half_width_deg = diameter_m * 0.00001
    return {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[lng - half_width_deg, lat - half_width_deg], [lng + half_width_deg, lat - half_width_deg],
                             [lng + half_width_deg, lat + half_width_deg], [lng - half_width_deg, lat + half_width_deg],
                             [lng - half_width_deg, lat - half_width_deg]]],
        },
        "properties": {"label": label, "diameter_m": diameter_m, "center": [lng, lat]},
    }


def test_create_list_rename_delete_set():
    created = sets_store.create_set("  My set 1  ")
    assert created.name == "My set 1"
    assert created.features == []

    [summary] = sets_store.list_sets()
    assert summary["id"] == created.id
    assert summary["name"] == "My set 1"
    assert summary["count"] == 0

    renamed = sets_store.rename_set(created.id, "Renamed")
    assert renamed.name == "Renamed"
    assert sets_store.list_sets()[0]["name"] == "Renamed"

    sets_store.delete_set(created.id)
    assert sets_store.list_sets() == []


def test_create_set_rejects_empty_name():
    with pytest.raises(ValueError):
        sets_store.create_set("   ")


def test_get_rename_delete_unknown_set_raises_not_found():
    with pytest.raises(sets_store.SetNotFoundError):
        sets_store.get_set("does-not-exist")
    with pytest.raises(sets_store.SetNotFoundError):
        sets_store.rename_set("does-not-exist", "x")
    with pytest.raises(sets_store.SetNotFoundError):
        sets_store.delete_set("does-not-exist")


def test_add_features_dedupes_near_identical_detections():
    created = sets_store.create_set("Set")
    # Two genuinely distinct features at different locations (a "small"
    # box at a different spot, not overlapping the "large" one at all).
    saved, added, skipped = sets_store.add_features(
        created.id, [_feature(), _feature(label="small", lat=54.9, lng=-2.9)]
    )
    assert added == 2 and skipped == 0
    assert len(saved.features) == 2

    # A near-identical re-detection (tiny jitter well within the 0.5m
    # tolerance) of the same "large" feature must be skipped, not added.
    jittered = _feature(lat=54.1 + 1e-8, diameter_m=10.1)
    saved, added, skipped = sets_store.add_features(created.id, [jittered])
    assert added == 0 and skipped == 1
    assert len(saved.features) == 2


def test_add_features_keeps_genuinely_different_detections():
    created = sets_store.create_set("Set")
    sets_store.add_features(created.id, [_feature()])
    # Same label but clearly a different location.
    saved, added, skipped = sets_store.add_features(created.id, [_feature(lat=54.5, lng=-2.5)])
    assert added == 1 and skipped == 0
    assert len(saved.features) == 2

    # Overlaps the first feature's box but neither box is entirely inside
    # the other (e.g. two close-but-distinct real shakeholes) - not a
    # containment match, and the centres/diameters are too far apart for
    # the near-identical-detection check either, so it's kept.
    overlapping = _feature(lng=-2.1 + 0.00015)
    saved, added, skipped = sets_store.add_features(created.id, [overlapping])
    assert added == 1 and skipped == 0
    assert len(saved.features) == 3


def test_add_features_dedupes_when_one_box_is_entirely_inside_another():
    created = sets_store.create_set("Set")
    sets_store.add_features(created.id, [_feature(diameter_m=10.0)])

    # Same location, a much bigger box (e.g. re-detected after changing
    # detector settings): the existing box sits entirely inside this new
    # one, so it's treated as the same real-world shakehole - skipped,
    # keeping the original rather than adding a second, bigger copy.
    saved, added, skipped = sets_store.add_features(created.id, [_feature(diameter_m=50.0)])
    assert added == 0 and skipped == 1
    assert len(saved.features) == 1
    assert saved.features[0]["properties"]["diameter_m"] == 10.0


def test_add_features_dedupes_containment_regardless_of_label():
    created = sets_store.create_set("Set")
    sets_store.add_features(created.id, [_feature(label="small", diameter_m=5.0)])

    # Containment wins even when the label and diameter both differ a lot
    # - a differently-labelled, differently-sized re-detection of the same
    # spot is still the same real-world feature.
    saved, added, skipped = sets_store.add_features(created.id, [_feature(label="large", diameter_m=50.0)])
    assert added == 0 and skipped == 1
    assert len(saved.features) == 1
    assert saved.features[0]["properties"]["label"] == "small"


def test_combined_geojson_merges_and_dedupes_across_sets():
    set_a = sets_store.create_set("A")
    set_b = sets_store.create_set("B")
    sets_store.add_features(set_a.id, [_feature()])
    sets_store.add_features(set_b.id, [_feature(), _feature(lat=54.9, lng=-2.9)])

    combined = sets_store.combined_geojson([set_a.id, set_b.id])
    assert combined["type"] == "FeatureCollection"
    assert len(combined["features"]) == 2  # the shared feature is de-duplicated


def test_combined_kmz_contains_a_placemark_per_feature():
    import zipfile
    from io import BytesIO

    created = sets_store.create_set("Set")
    sets_store.add_features(created.id, [_feature(), _feature(label="small", lat=54.5, lng=-2.5)])

    kmz_bytes = sets_store.combined_kmz([created.id])
    with zipfile.ZipFile(BytesIO(kmz_bytes)) as zf:
        assert "doc.kml" in zf.namelist()
        kml_text = zf.read("doc.kml").decode("utf-8")
    assert kml_text.count("<Placemark>") == 2
    assert "large shakehole" in kml_text
    assert "small shakehole" in kml_text


def test_features_from_upload_parses_geojson():
    import json

    content = json.dumps({"type": "FeatureCollection", "features": [_feature()]}).encode("utf-8")
    features = sets_store.features_from_upload("import.geojson", content)
    assert len(features) == 1
    assert features[0]["properties"]["label"] == "large"


def test_features_from_upload_rejects_unsupported_extension():
    with pytest.raises(sets_store.SetImportError):
        sets_store.features_from_upload("import.txt", b"not geojson")


def test_import_set_roundtrips_its_own_kmz_export():
    created = sets_store.create_set("Original")
    sets_store.add_features(created.id, [_feature(), _feature(label="small", lat=54.5, lng=-2.5)])
    kmz_bytes = sets_store.combined_kmz([created.id])

    imported = sets_store.import_set("Imported", "export.kmz", kmz_bytes)
    assert imported.name == "Imported"
    assert len(imported.features) == 2
    labels = {f["properties"]["label"] for f in imported.features}
    assert labels == {"large", "small"}


def test_remove_features_in_bbox_removes_only_intersecting_features():
    created = sets_store.create_set("Set")
    sets_store.add_features(created.id, [_feature(lat=54.1, lng=-2.1), _feature(lat=54.5, lng=-2.5)])

    # A query box tightly around the first feature only.
    saved, removed = sets_store.remove_features_in_bbox(created.id, 54.0995, -2.1005, 54.1005, -2.0995)
    assert len(removed) == 1
    assert removed[0]["properties"]["center"] == [-2.1, 54.1]
    assert len(saved.features) == 1
    assert saved.features[0]["properties"]["center"] == [-2.5, 54.5]

    # Persisted to disk too.
    reloaded = sets_store.get_set(created.id)
    assert len(reloaded.features) == 1


def test_remove_features_in_bbox_keeps_features_outside_box():
    created = sets_store.create_set("Set")
    sets_store.add_features(created.id, [_feature(lat=54.1, lng=-2.1)])

    saved, removed = sets_store.remove_features_in_bbox(created.id, 10.0, 10.0, 11.0, 11.0)
    assert removed == []
    assert len(saved.features) == 1


def test_remove_features_in_bbox_unknown_set_raises_not_found():
    with pytest.raises(sets_store.SetNotFoundError):
        sets_store.remove_features_in_bbox("does-not-exist", 0, 0, 1, 1)


def test_removed_features_can_be_restored_via_add_features_for_undo():
    created = sets_store.create_set("Set")
    sets_store.add_features(created.id, [_feature(lat=54.1, lng=-2.1), _feature(lat=54.5, lng=-2.5)])

    saved, removed = sets_store.remove_features_in_bbox(created.id, 54.0995, -2.1005, 54.1005, -2.0995)
    assert len(saved.features) == 1

    restored, added, skipped = sets_store.add_features(created.id, removed)
    assert added == 1 and skipped == 0
    assert len(restored.features) == 2
    centers = {tuple(f["properties"]["center"]) for f in restored.features}
    assert centers == {(-2.1, 54.1), (-2.5, 54.5)}
