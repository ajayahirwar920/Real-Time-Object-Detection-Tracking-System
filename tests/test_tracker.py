import numpy as np

from src.tracker import ByteTrackLite


def det(x, y, conf=0.9, cls=0, size=60):
    return [x, y, x + size, y + size, conf, cls]


def feed(tr, frames):
    for f in frames:
        tr.update(np.array(f, dtype=np.float32).reshape(-1, 6))


def test_one_object_gets_one_id():
    tr = ByteTrackLite()
    feed(tr, [[det(100, 100)]] * 8)
    assert tr.total_tracks == 1


def test_two_objects_get_two_ids():
    tr = ByteTrackLite()
    feed(tr, [[det(50, 50), det(300, 200)]] * 8)
    assert tr.total_tracks == 2


def test_single_frame_false_detection_gets_no_id():
    tr = ByteTrackLite()
    feed(tr, [[det(50, 50)], [], [], []])
    assert tr.total_tracks == 0


def test_short_occlusion_keeps_same_id():
    tr = ByteTrackLite()
    feed(tr, [[det(100, 100)]] * 8 + [[]] * 6 + [[det(100, 100)]] * 3)
    assert tr.total_tracks == 1


def test_reset_clears_everything():
    tr = ByteTrackLite()
    feed(tr, [[det(100, 100)]] * 8)
    tr.reset()
    assert tr.total_tracks == 0 and tr.tracks == []