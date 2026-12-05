import time
from collections import defaultdict, deque

import cv2
import numpy as np

from src.counter import LineCounter, SessionCounter
from src.detector import COCO_CLASSES
from src.export import SessionLogger
from src.tracker import ByteTrackLite
from src.utils import FPSMeter


def _color(tid):
    return ((tid * 37) % 200 + 55, (tid * 91) % 200 + 55, (tid * 151) % 200 + 55)


class Pipeline:
    """Detect -> track -> count -> log -> draw. Contains no UI code."""

    def __init__(self, detector, log_dir="outputs"):
        self.detector = detector
        self.log_dir = log_dir
        self.logger = None
        self.reset()

    def reset(self):
        self.close_logger()
        self.tracker = ByteTrackLite()
        self.counter = SessionCounter(class_names=COCO_CLASSES)
        self.trails = defaultdict(lambda: deque(maxlen=40))
        self.trail_seen = {}
        self.fps_meter = FPSMeter()
        self.detect_ms = 0.0
        self.frame_no = 0
        self.perf = deque(maxlen=3600)           # (second, fps, detect_ms), used by charts
        self._t0 = time.perf_counter()
        self._last_perf = -1
        self._geo_key = None

    def close_logger(self):
        if self.logger is not None:
            self.logger.close()
            self.logger = None

    def flush(self):
        if self.logger is not None:
            self.logger.flush()

    @property
    def csv_path(self):
        return getattr(self.logger, "det_path", None)

    @property
    def events_path(self):
        return getattr(self.logger, "evt_path", None)

    # ---------- settings -> actual processing ----------
    def _apply_settings(self, s, W, H):
        conf = min(max(s.conf, 0.05), 0.95)                          # validate input
        self.tracker.high_thresh = conf
        self.tracker.low_thresh = max(0.10, round(conf * 0.45, 2))
        self.tracker.max_age = max(5, int(s.max_age))
        self.detector.conf_thres = self.tracker.low_thresh           # detector must pass the weak boxes too

        key = (W, H, s.line_on, s.line_pos, s.line_flip, s.roi_on, tuple(s.roi_x), tuple(s.roi_y))
        if key != self._geo_key:                                     # rebuild only when geometry changed
            self._geo_key = key
            y = int(H * s.line_pos / 100)
            self.counter.line = LineCounter((0, y), (W, y), deadband=8, flip=s.line_flip) if s.line_on else None
            if s.roi_on:
                x1, x2 = int(W * s.roi_x[0] / 100), int(W * s.roi_x[1] / 100)
                y1, y2 = int(H * s.roi_y[0] / 100), int(H * s.roi_y[1] / 100)
                self.counter.roi = np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
                                            dtype=np.int32).reshape(-1, 1, 2)
            else:
                self.counter.roi = None

    # ---------- main entry ----------
    def process(self, frame, s):
        H, W = frame.shape[:2]
        self._apply_settings(s, W, H)
        self.frame_no += 1

        if (self.frame_no - 1) % max(1, int(s.detect_every)) == 0:
            t0 = time.perf_counter()
            dets = self.detector.detect(frame)
            self.detect_ms = (time.perf_counter() - t0) * 1000.0
            if s.classes:
                dets = dets[np.isin(dets[:, 5].astype(int), s.classes)]
            tracks = self.tracker.update(dets)
        else:
            tracks = self.tracker.coast()                            # frame skipping

        flags, events = self.counter.update(tracks)

        if s.log_csv:
            if self.logger is None:
                self.logger = SessionLogger(self.log_dir)
            self.logger.log_frame(self.counter.frame, tracks, flags, COCO_CLASSES)
            self.logger.log_events(self.counter.frame, events)

        fps = self.fps_meter.tick()
        sec = int(time.perf_counter() - self._t0)
        if sec != self._last_perf:
            self._last_perf = sec
            self.perf.append((sec, round(fps, 1), round(self.detect_ms, 1)))

        self._draw(frame, tracks, flags, s)
        return frame

    def _draw(self, frame, tracks, flags, s):
        self.counter.draw_geometry(frame)
        for (x1, y1, x2, y2, tid, conf, cls), inside in zip(tracks, flags):
            tid = int(tid)
            color = _color(tid) if inside else (130, 130, 130)       # gray = outside the ROI
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            self.trails[tid].append((cx, cy))
            self.trail_seen[tid] = self.frame_no

            if s.show_boxes:
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            text = f"#{tid}"
            if s.show_labels:
                text += f" {COCO_CLASSES[int(cls)]}"
            if s.show_conf:
                text += f" {conf:.2f}"
            cv2.putText(frame, text, (int(x1), max(int(y1) - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            if s.show_trails and len(self.trails[tid]) > 1:
                pts = np.array(self.trails[tid], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame, [pts], False, color, 2)

        if self.frame_no % 100 == 0:                                 # free memory of old trails
            for tid in [k for k, v in self.trail_seen.items() if self.frame_no - v > 60]:
                self.trails.pop(tid, None)
                self.trail_seen.pop(tid)

    def snapshot(self):
        st_ = self.counter.stats()
        st_.update(fps=self.fps_meter.fps, detect_ms=self.detect_ms,
                   classes=len(st_["unique_by_class"]))
        return st_