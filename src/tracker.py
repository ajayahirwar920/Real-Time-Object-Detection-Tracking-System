from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.detector import COCO_CLASSES

TENTATIVE, CONFIRMED = 0, 1


def COCO_NAME(i):
    return COCO_CLASSES[i] if 0 <= i < len(COCO_CLASSES) else str(i)


# ---------------- helpers ----------------
def iou_matrix(a, b):
    """IoU between every box in a (N,4) and every box in b (M,4) -> (N,M)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def associate(tracks, dets, min_iou):
    """Hungarian matching on IoU. Returns (matches, unmatched_track_idx, unmatched_det_idx)."""
    if not tracks or len(dets) == 0:
        return [], list(range(len(tracks))), list(range(len(dets)))

    t_boxes = np.array([t.box for t in tracks], dtype=np.float32)
    cost = 1.0 - iou_matrix(t_boxes, dets[:, :4])
    t_cls = np.array([t.cls for t in tracks])
    mismatch = t_cls[:, None] != dets[None, :, 5].astype(int)
    cost[mismatch] += 0.30            # different class: allowed, but needs a much higher IoU

    rows, cols = linear_sum_assignment(cost)
    matches, un_t, un_d = [], set(range(len(tracks))), set(range(len(dets)))
    for r, c in zip(rows, cols):
        if cost[r, c] <= 1.0 - min_iou:
            matches.append((r, c))
            un_t.discard(r)
            un_d.discard(c)
    return matches, sorted(un_t), sorted(un_d)


def associate_by_distance(tracks, dets, max_ratio=1.5):
    """Rescue match: same class, center within max_ratio x the track's size."""
    if not tracks or len(dets) == 0:
        return [], list(range(len(tracks))), list(range(len(dets)))

    tb = np.array([t.box for t in tracks], dtype=np.float32)
    t_c = np.stack([(tb[:, 0] + tb[:, 2]) / 2, (tb[:, 1] + tb[:, 3]) / 2], axis=1)
    t_size = np.maximum(np.maximum(tb[:, 2] - tb[:, 0], tb[:, 3] - tb[:, 1]), 1.0)
    d_c = np.stack([(dets[:, 0] + dets[:, 2]) / 2, (dets[:, 1] + dets[:, 3]) / 2], axis=1)

    dist = np.linalg.norm(t_c[:, None, :] - d_c[None, :, :], axis=2) / t_size[:, None]
    t_cls = np.array([t.cls for t in tracks])
    dist[t_cls[:, None] != dets[None, :, 5].astype(int)] = 99.0

    rows, cols = linear_sum_assignment(dist)
    matches, un_t, un_d = [], set(range(len(tracks))), set(range(len(dets)))
    for r, c in zip(rows, cols):
        if dist[r, c] <= max_ratio:
            matches.append((r, c))
            un_t.discard(r)
            un_d.discard(c)
    return matches, sorted(un_t), sorted(un_d)


# ---------------- Kalman filter ----------------
class KalmanBoxFilter:
    """Constant-velocity Kalman filter. State: [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, box):
        x1, y1, x2, y2 = box
        self.x = np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 0, 0, 0, 0], dtype=np.float64)
        self.P = np.diag([10, 10, 10, 10, 1000, 1000, 1000, 1000]).astype(np.float64)
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)
        self.Q = np.diag([1, 1, 1, 1, 0.1, 0.1, 0.1, 0.1])
        self.R = np.diag([10, 10, 20, 20])

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)

    def update(self, box):
        x1, y1, x2, y2 = box
        z = np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P

    @property
    def box(self):
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)


# ---------------- Track ----------------
class Track:
    def __init__(self, det):
        self.kf = KalmanBoxFilter(det[:4])
        self.conf = float(det[4])
        self.cls_hist = deque([int(det[5])], maxlen=10)
        self.cls = int(det[5])
        self.id = None
        self.state = TENTATIVE
        self.hits = 1
        self.time_since_update = 0

    @property
    def box(self):
        return self.kf.box

    def predict(self):
        if self.time_since_update > 0:        # already lost: slow the drift down
            self.kf.x[4:] *= 0.7
        self.kf.predict()
        self.time_since_update += 1

    def update(self, det):
        self.kf.update(det[:4])
        self.conf = float(det[4])
        self.cls_hist.append(int(det[5]))
        self.cls = max(set(self.cls_hist), key=self.cls_hist.count)
        self.hits += 1
        self.time_since_update = 0


# ---------------- Tracker ----------------
class ByteTrackLite:
    def __init__(self, high_thresh=0.50, low_thresh=0.20, match_iou=0.30,
                 low_match_iou=0.40, min_hits=3, max_age=60, debug=False):
        self.high_thresh, self.low_thresh = high_thresh, low_thresh
        self.match_iou, self.low_match_iou = match_iou, low_match_iou
        self.min_hits, self.max_age = min_hits, max_age
        self.debug = debug
        self.tracks = []
        self._next_id = 1
        self._frame = 0

    @property
    def total_tracks(self):
        return self._next_id - 1

    def reset(self):
        self.tracks, self._next_id, self._frame = [], 1, 0

    def _log(self, msg):
        if self.debug:
            print(f"[frame {self._frame}] {msg}")

    def coast(self):
        """Frame-skip support: move tracks using only the Kalman prediction (no detections)."""
        for t in self.tracks:
            if t.time_since_update > 0:
                t.predict()
            else:
                t.kf.predict()
        out = [[*t.box, t.id, t.conf, t.cls] for t in self.tracks
               if t.state == CONFIRMED and t.time_since_update == 0]
        return np.array(out, dtype=np.float32).reshape(-1, 7)

    def update(self, dets):
        """dets: (N,6). Returns (K,7): x1,y1,x2,y2,id,conf,cls (visible confirmed tracks only)."""
        self._frame += 1
        dets = np.asarray(dets, dtype=np.float32).reshape(-1, 6)
        high = dets[dets[:, 4] >= self.high_thresh]
        low = dets[(dets[:, 4] >= self.low_thresh) & (dets[:, 4] < self.high_thresh)]

        for t in self.tracks:                                            # 1. predict
            t.predict()

        m1, un_tracks, un_high = associate(self.tracks, high, self.match_iou)   # 2. round 1
        for ti, di in m1:
            self.tracks[ti].update(high[di])

        cand = [self.tracks[i] for i in un_tracks if self.tracks[i].state == CONFIRMED]
        m2, un_c2, _ = associate(cand, low, self.low_match_iou)                 # 3. round 2
        for ci, di in m2:
            cand[ci].update(low[di])

        lost = [cand[i] for i in un_c2]                                          # 4. rescue round
        rest = high[un_high] if len(un_high) else np.empty((0, 6), dtype=np.float32)
        m3, _, un_rest = associate_by_distance(lost, rest)
        for li, di in m3:
            lost[li].update(rest[di])
            self._log(f"rescued track #{lost[li].id} by distance")

        for di in un_rest:                                                       # 5. new tentative tracks
            self.tracks.append(Track(rest[di]))

        for t in self.tracks:                                                    # 6. confirm, give IDs
            if t.state == TENTATIVE and t.hits >= self.min_hits:
                t.state, t.id = CONFIRMED, self._next_id
                self._next_id += 1
                self._log(f"NEW id #{t.id} class={COCO_NAME(t.cls)}")

        alive = []                                                               # 7. delete dead tracks
        for t in self.tracks:
            if t.state == TENTATIVE and t.time_since_update > 0:
                continue
            if t.time_since_update > self.max_age:
                self._log(f"DELETED id #{t.id} (lost for {t.time_since_update} frames)")
                continue
            alive.append(t)
        self.tracks = alive

        out = [[*t.box, t.id, t.conf, t.cls] for t in self.tracks
               if t.state == CONFIRMED and t.time_since_update == 0]
        return np.array(out, dtype=np.float32).reshape(-1, 7)