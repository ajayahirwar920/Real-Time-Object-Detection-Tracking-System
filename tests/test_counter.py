import numpy as np
from src.counter import LineCounter, SessionCounter


def make_track(x, y, tid, cls=0, size=20):
    return [x - size, y - size, x + size, y + size, tid, 0.9, cls]


def test_crossing_counted_once_despite_jitter():
    c = SessionCounter(line=LineCounter((0, 100), (200, 100), deadband=6))
    ys = [50, 50, 98, 102, 98, 102, 150]            # jitters right on the line, then really crosses
    for y in ys:
        c.update(np.array([make_track(100, y, tid=1)], dtype=np.float32))
    assert c.line_in == 1 and c.line_out == 0


def test_opposite_direction_is_out():
    c = SessionCounter(line=LineCounter((0, 100), (200, 100)))
    for y in [150, 140, 60]:
        c.update(np.array([make_track(100, y, tid=1)], dtype=np.float32))
    assert c.line_out == 1 and c.line_in == 0


def test_no_count_without_crossing():
    c = SessionCounter(line=LineCounter((0, 100), (200, 100)))
    for y in [20, 30, 40, 50]:
        c.update(np.array([make_track(100, y, tid=1)], dtype=np.float32))
    assert c.line_in == 0 and c.line_out == 0


def test_crossing_outside_segment_ignored():
    c = SessionCounter(line=LineCounter((0, 100), (200, 100)))
    for y in [50, 150]:                              # x = 500 is far beyond the line's end point
        c.update(np.array([make_track(500, y, tid=1)], dtype=np.float32))
    assert c.line_in == 0 and c.line_out == 0


def test_unique_counts_each_id_once():
    c = SessionCounter(class_names=["person", "chair"])
    for _ in range(50):
        c.update(np.array([make_track(100, 100, tid=1, cls=0)], dtype=np.float32))
    s = c.stats()
    assert s["unique_total"] == 1 and s["observations"] == 50
    assert s["unique_by_class"] == {"person": 1}


def test_class_change_does_not_double_count():
    c = SessionCounter(class_names=["person", "chair"])
    c.update(np.array([make_track(100, 100, tid=1, cls=0)], dtype=np.float32))
    c.update(np.array([make_track(100, 100, tid=1, cls=1)], dtype=np.float32))
    assert c.stats()["unique_by_class"] == {"chair": 1}


def test_roi_filtering():
    roi = [(0, 0), (100, 0), (100, 100), (0, 100)]
    c = SessionCounter(roi=roi)
    flags, _ = c.update(np.array([make_track(50, 50, 1), make_track(300, 300, 2)], dtype=np.float32))
    assert list(flags) == [True, False]
    s = c.stats()
    assert s["visible"] == 2 and s["visible_in_roi"] == 1 and s["unique_in_roi"] == 1