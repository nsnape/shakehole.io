import pytest

from shakehole_detector.tiling import (REQUEST_SIZE_PX, USABLE_HEIGHT_PX,
                                       latlng_to_world_px, tiles_for_bbox,
                                       world_px_to_latlng)


@pytest.mark.parametrize(
    "lat,lng,zoom",
    [
        (54.554292, -2.281712, 18),  # original hardcoded Pennines origin
        (0.0, 0.0, 10),
        (51.5074, -0.1278, 15),  # London
        (-33.8688, 151.2093, 12),  # Sydney (southern hemisphere sanity check)
    ],
)
def test_latlng_pixel_roundtrip(lat, lng, zoom):
    x, y = latlng_to_world_px(lat, lng, zoom)
    round_trip_lat, round_trip_lng = world_px_to_latlng(x, y, zoom)
    assert round_trip_lat == pytest.approx(lat, abs=1e-6)
    assert round_trip_lng == pytest.approx(lng, abs=1e-6)


def test_tiles_for_bbox_is_deterministic():
    bbox = (54.195471, -2.114841, 54.196719, -2.110375)
    first = tiles_for_bbox(*bbox)
    second = tiles_for_bbox(*bbox)
    assert first == second


def test_tiles_for_bbox_covers_requested_area():
    min_lat, min_lng, max_lat, max_lng = 54.195471, -2.114841, 54.196719, -2.110375
    tiles = tiles_for_bbox(min_lat, min_lng, max_lat, max_lng)

    assert len(tiles) >= 1
    overall_min_lat = min(t.bounds[0] for t in tiles)
    overall_min_lng = min(t.bounds[1] for t in tiles)
    overall_max_lat = max(t.bounds[2] for t in tiles)
    overall_max_lng = max(t.bounds[3] for t in tiles)
    assert overall_min_lat <= min_lat
    assert overall_min_lng <= min_lng
    assert overall_max_lat >= max_lat
    assert overall_max_lng >= max_lng


def test_adjacent_tiles_do_not_overlap_in_pixel_space():
    tiles = tiles_for_bbox(54.195471, -2.114841, 54.196719, -2.110375)
    by_row_col = {(t.row, t.col): t for t in tiles}
    for (row, col), tile in by_row_col.items():
        right = by_row_col.get((row, col + 1))
        if right:
            assert tile.left_px + REQUEST_SIZE_PX == right.left_px
        below = by_row_col.get((row + 1, col))
        if below:
            assert tile.top_px + USABLE_HEIGHT_PX == below.top_px


def test_invalid_bbox_raises():
    with pytest.raises(ValueError):
        tiles_for_bbox(min_lat=10, min_lng=10, max_lat=5, max_lng=20)


def test_tiles_for_bbox_rejects_area_exceeding_max_tiles():
    # A large enough bbox at full zoom to need more than a tiny max_tiles cap.
    min_lat, min_lng, max_lat, max_lng = 54.0, -3.0, 55.0, -1.0
    with pytest.raises(ValueError, match="exceeds the safety limit"):
        tiles_for_bbox(min_lat, min_lng, max_lat, max_lng, max_tiles=4)


def test_tiles_for_bbox_allows_area_within_max_tiles():
    min_lat, min_lng, max_lat, max_lng = 54.195471, -2.114841, 54.196719, -2.110375
    tiles = tiles_for_bbox(min_lat, min_lng, max_lat, max_lng, max_tiles=4)
    assert 1 <= len(tiles) <= 4
