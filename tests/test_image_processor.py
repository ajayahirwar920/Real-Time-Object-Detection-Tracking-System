import numpy as np
import pytest

from src.image_processor import ImageError, annotate, decode_image, detect_image, detections_frame, encode_png


class FakeDetector:
    conf_thres = 0.9
    agnostic_nms = True

    def __init__(self):
        self.seen = None

    def detect(self, frame):
        self.seen = (self.conf_thres, self.agnostic_nms, frame.shape)
        return np.array([[10, 10, 60, 60, 0.8, 0], [70, 70, 120, 120, 0.7, 56]], dtype=np.float32)


def test_settings_applied_then_restored():
    det = FakeDetector()
    detect_image(det, np.zeros((100, 100, 3), np.uint8), conf=0.3)
    assert det.seen[:2] == (0.3, False)                  # used the image settings
    assert det.conf_thres == 0.9 and det.agnostic_nms is True   # live settings restored


def test_class_filter():
    _, dets = detect_image(FakeDetector(), np.zeros((100, 100, 3), np.uint8), 0.3, classes=[56])
    assert len(dets) == 1 and int(dets[0, 5]) == 56


def test_large_image_is_downscaled():
    det = FakeDetector()
    img, _ = detect_image(det, np.zeros((1000, 2000, 3), np.uint8), 0.3)
    assert det.seen[2] == (640, 1280, 3)


def test_garbage_bytes_raise_friendly_error():
    with pytest.raises(ImageError):
        decode_image(b"not an image")
    with pytest.raises(ImageError):
        decode_image(b"")


def test_annotate_draws_and_respects_toggles():
    dets = np.array([[10, 10, 60, 60, 0.8, 0]], dtype=np.float32)
    drawn = annotate(np.zeros((100, 100, 3), np.uint8), dets)
    blank = annotate(np.zeros((100, 100, 3), np.uint8), dets, False, False, False)
    assert drawn.any() and not blank.any()


def test_png_encoding_and_table():
    assert encode_png(np.zeros((10, 10, 3), np.uint8))[:4] == b"\x89PNG"
    dets = np.array([[10, 10, 60, 60, 0.8, 0]], dtype=np.float32)
    assert list(detections_frame(dets)["class"]) == ["person"]