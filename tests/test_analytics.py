import numpy as np

from src.analytics import _gap_split, build_figures, session_summary
from src.pipeline import Pipeline
from src.settings import Settings


class FakeDetector:
    conf_thres = 0.2

    def detect(self, frame):
        return np.array([[100, 100, 200, 200, 0.9, 0],
                         [300, 100, 400, 200, 0.9, 56]], dtype=np.float32)


FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


def run(n):
    p = Pipeline(FakeDetector())
    for _ in range(n):
        p.process(FRAME.copy(), Settings(log_csv=False))
    return p


def test_empty_session_builds_all_figures():
    p = Pipeline(FakeDetector())
    figs = build_figures(p.snapshot(), p)
    assert set(figs) == {"bar", "donut", "activity", "perf", "cross"}


def test_bar_chart_matches_counter():
    p = run(6)
    snap = p.snapshot()
    bar = build_figures(snap, p)["bar"]
    assert sum(bar.data[0].y) == snap["unique_total"] == 2
    assert set(bar.data[0].x) == {"person", "chair"}


def test_summary_comes_from_real_counts():
    p = run(6)
    s = session_summary(p.snapshot(), p)
    assert s["Frames processed"] == 6
    assert s["Unique objects tracked"] == 2
    assert s["Peak simultaneous objects"] == 2


def test_gap_split_breaks_line_at_pause():
    rows = _gap_split([(0, 1), (1, 1), (30, 2)])
    assert any(r[1] is None for r in rows)