import pytest

from shakehole_detector.pipeline import _clear_tile_cache


@pytest.fixture(autouse=True)
def _reset_tile_cache():
    """Each test should see fresh imagery fetches, not another test's cached
    bytes - the cache key doesn't distinguish between different stub
    providers sharing the same (lack of an) api_key attribute."""
    _clear_tile_cache()
    yield
    _clear_tile_cache()
