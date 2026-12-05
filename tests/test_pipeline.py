import numpy as np

from src.pipeline import Pipeline
from src.settings import Settings


class FakeDetector:
    conf_thres = 0.2

    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        # one person at x~150 and one chair at x~350 (640x480 frame)
        return np.array([[100, 100, 200, 200, 0.9, 0],
                         [300, 100, 400, 200, 0.9, 56]], dtype=np.float32)


FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


def run(settings, n=6):
    det = FakeDetector()
    p = Pipeline(det)
    for _ in range(n):
        p.process(FRAME.copy(), settings)
    return p, det


def test_class_filter_changes_real_output():
    p, _ = run(Settings(classes=[0], log_csv=False))
    snap = p.snapshot()
    assert snap["unique_total"] == 1 and snap["unique_by_class"] == {"person": 1}


def test_all_classes_without_filter():
    p, _ = run(Settings(log_csv=False))
    assert p.snapshot()["unique_total"] == 2


def test_frame_skipping_reduces_detector_calls():
    _, det = run(Settings(detect_every=3, log_csv=False), n=6)
    assert det.calls == 2                       # frames 1 and 4


def test_roi_limits_visible_in_roi():
    p, _ = run(Settings(roi_on=True, roi_x=(0, 30), roi_y=(0, 100), log_csv=False))
    snap = p.snapshot()
    assert snap["visible"] == 2 and snap["visible_in_roi"] == 1