import time
from collections import Counter, defaultdict, deque

import cv2
import numpy as np


class LineCounter:
    """Counts crossings of a line segment, with direction, jitter protection."""

    def __init__(self, p1, p2, deadband=6, flip=False):
        self.a = np.array(p1, dtype=np.float64)
        self.b = np.array(p2, dtype=np.float64)
        self.ab = self.b - self.a
        self.length = float(np.linalg.norm(self.ab))
        if self.length < 1:
            raise ValueError("Counting line needs two different points.")
        self.deadband = deadband
        self.flip = flip
        self.side = {}                      # track id -> last confirmed side (+1 / -1)

    def reset(self):
        self.side.clear()

    def forget(self, tid):
        self.side.pop(tid, None)

    def update(self, tid, point):
        """Returns "in", "out" or None for this track at this position."""
        ap = np.asarray(point, dtype=np.float64) - self.a
        dist = (self.ab[0] * ap[1] - self.ab[1] * ap[0]) / self.length   # signed distance (px)
        if abs(dist) < self.deadband:       # too close to the line: could be jitter, ignore
            return None

        side = 1 if dist > 0 else -1
        prev = self.side.get(tid)
        self.side[tid] = side
        if prev is None or prev == side:
            return None

        t = float(ap @ self.ab) / (self.length ** 2)    # where along the segment (0 = A, 1 = B)
        if not (-0.05 <= t <= 1.05):                    # crossed the extension, not the segment
            return None

        going_in = prev < side
        return "in" if going_in != self.flip else "out"


class SessionCounter:
    """Turns tracker output into statistics: visible, unique, per class, ROI, line crossings."""

    def __init__(self, roi=None, line=None, class_names=None, forget_after=300):
        self.roi = None if roi is None else np.array(roi, dtype=np.int32).reshape(-1, 1, 2)
        self.line = line
        self.names = class_names
        self.forget_after = forget_after
        self.reset()

    def reset(self):
        self.frame = 0
        self.t0 = time.perf_counter()
        self.id_class = {}                  # id -> latest class (each ID counted once)
        self.roi_ids = set()                # ids that were ever inside the ROI
        self.last_seen = {}
        self.observations = 0               # "track-frames"
        self.visible = 0
        self.peak_visible = 0
        self.visible_roi = 0
        self.line_in = 0
        self.line_out = 0
        self.line_by_class = defaultdict(lambda: {"in": 0, "out": 0})
        self.timeline = deque(maxlen=3600)  # (seconds, visible, visible_in_roi), 1 point per second
        self._last_tl = -1
        if self.line is not None:
            self.line.reset()

    def _name(self, cls):
        return self.names[cls] if self.names and 0 <= cls < len(self.names) else str(cls)

    def update(self, tracks):
        """tracks: (K,7) [x1,y1,x2,y2,id,conf,cls]. Returns (in_roi_flags, crossing_events)."""
        self.frame += 1
        flags = np.ones(len(tracks), dtype=bool)
        events = []

        for i, (x1, y1, x2, y2, tid, conf, cls) in enumerate(tracks):
            tid, cls = int(tid), int(cls)
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            if self.roi is not None:
                flags[i] = cv2.pointPolygonTest(self.roi, (float(cx), float(cy)), False) >= 0

            self.id_class[tid] = cls
            self.last_seen[tid] = self.frame
            if flags[i]:
                self.roi_ids.add(tid)

            if self.line is not None:
                direction = self.line.update(tid, (cx, cy))
                if direction:
                    if direction == "in":
                        self.line_in += 1
                    else:
                        self.line_out += 1
                    self.line_by_class[self._name(cls)][direction] += 1
                    events.append({"frame": self.frame, "id": tid,
                                   "class": self._name(cls), "direction": direction})

        self.visible = len(tracks)
        self.peak_visible = max(self.peak_visible, self.visible)
        self.visible_roi = int(flags.sum())
        self.observations += self.visible

        elapsed = int(time.perf_counter() - self.t0)
        if elapsed != self._last_tl:
            self._last_tl = elapsed
            self.timeline.append((elapsed, self.visible, self.visible_roi))

        if self.frame % 100 == 0:                       # memory cleanup
            for tid in [k for k, v in self.last_seen.items() if self.frame - v > self.forget_after]:
                del self.last_seen[tid]
                if self.line is not None:
                    self.line.forget(tid)
        return flags, events

    def unique_by_class(self, roi_only=False):
        ids = self.roi_ids if roi_only else self.id_class.keys()
        counts = Counter(self.id_class[i] for i in ids)
        return {self._name(c): n for c, n in counts.most_common()}

    def stats(self):
        return {
            "visible": self.visible,
            "peak_visible": self.peak_visible,
            "visible_in_roi": self.visible_roi,
            "unique_total": len(self.id_class),
            "unique_in_roi": len(self.roi_ids),
            "observations": self.observations,
            "unique_by_class": self.unique_by_class(),
            "unique_by_class_roi": self.unique_by_class(roi_only=True),
            "line_in": self.line_in,
            "line_out": self.line_out,
            "line_by_class": {k: dict(v) for k, v in self.line_by_class.items()},
        }

    def draw_geometry(self, frame):
        if self.roi is not None:
            cv2.polylines(frame, [self.roi], True, (255, 160, 0), 2)
        if self.line is not None:
            a = tuple(int(v) for v in self.line.a)
            b = tuple(int(v) for v in self.line.b)
            cv2.line(frame, a, b, (0, 0, 255), 2)
            cv2.putText(frame, "COUNT LINE", (a[0] + 5, max(a[1] - 8, 14)),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)