from shakehole_detector.detection import (DEFAULT_LARGE_PARAMS,
                                          DEFAULT_SMALL_PARAMS, CascadeParams,
                                          ShakeholeDetector)


def test_cascades_load_without_error():
    detector = ShakeholeDetector()
    assert len(detector._cascades) == 2


def test_detect_on_blank_image_returns_list():
    import numpy as np

    detector = ShakeholeDetector()
    blank = np.zeros((618, 640, 3), dtype=np.uint8)
    detections = detector.detect(blank)
    assert isinstance(detections, list)


def test_default_params_match_original_combined_detector_values():
    assert DEFAULT_LARGE_PARAMS == CascadeParams(
        scale_factor=1.9, min_neighbors=20, min_size=(50, 50), max_size=(150, 150)
    )
    # Small's defaults differ from the original combined_detector.py's values:
    # min_size (2, 2) was a no-op since both cascades are trained on 20x20
    # windows and OpenCV clamps minSize up to that, so it's corrected to
    # (20, 20); scale_factor 2.0 skipped too many scales in practice and was
    # retuned to 1.2.
    assert DEFAULT_SMALL_PARAMS == CascadeParams(
        scale_factor=1.2, min_neighbors=2, min_size=(20, 20), max_size=(49, 49)
    )


def test_custom_params_are_applied_to_cascades():
    large = CascadeParams(scale_factor=1.5, min_neighbors=5, min_size=(10, 10), max_size=(100, 100))
    small = CascadeParams(scale_factor=1.2, min_neighbors=1, min_size=(1, 1), max_size=(30, 30))
    detector = ShakeholeDetector(large_params=large, small_params=small)

    kwargs_by_label = {label: kwargs for _, label, kwargs in detector._cascades}
    assert kwargs_by_label["large"] == large.to_kwargs()
    assert kwargs_by_label["small"] == small.to_kwargs()


def test_enabled_labels_restricts_which_cascades_load():
    detector = ShakeholeDetector(enabled_labels={"small"})
    labels = {label for _, label, _ in detector._cascades}
    assert labels == {"small"}


def test_enabled_labels_defaults_to_both():
    detector = ShakeholeDetector()
    labels = {label for _, label, _ in detector._cascades}
    assert labels == {"large", "small"}
