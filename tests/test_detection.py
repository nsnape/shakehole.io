from shakehole_detector.detection import ShakeholeDetector


def test_cascades_load_without_error():
    detector = ShakeholeDetector()
    assert len(detector._cascades) == 2


def test_detect_on_blank_image_returns_list():
    import numpy as np

    detector = ShakeholeDetector()
    blank = np.zeros((618, 640, 3), dtype=np.uint8)
    detections = detector.detect(blank)
    assert isinstance(detections, list)
