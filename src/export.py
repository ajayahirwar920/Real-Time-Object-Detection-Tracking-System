import csv
import os
from datetime import datetime


class SessionLogger:
    """Streams real tracking data to CSV files (boxes and IDs only, never images)."""

    DET_COLS = ["session_id", "timestamp", "frame", "track_id", "class", "confidence",
                "x1", "y1", "x2", "y2", "in_roi"]
    EVT_COLS = ["session_id", "timestamp", "frame", "track_id", "class", "direction"]

    def __init__(self, out_dir="outputs", log_every=1):
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_every = max(1, log_every)
        self._dead = False
        try:
            os.makedirs(out_dir, exist_ok=True)
            self.det_path = os.path.join(out_dir, f"detections_{self.session_id}.csv")
            self.evt_path = os.path.join(out_dir, f"crossings_{self.session_id}.csv")
            self._det_f = open(self.det_path, "w", newline="", encoding="utf-8")
            self._evt_f = open(self.evt_path, "w", newline="", encoding="utf-8")
            self._det_w, self._evt_w = csv.writer(self._det_f), csv.writer(self._evt_f)
            self._det_w.writerow(self.DET_COLS)
            self._evt_w.writerow(self.EVT_COLS)
        except OSError as e:
            print(f"[export] Cannot create log files: {e}. Logging disabled.")
            self._dead = True

    def flush(self):
        if self._dead:
            return
        for f in (self._det_f, self._evt_f):
            try:
                f.flush()
            except OSError:
                pass
            
            
    def log_frame(self, frame_idx, tracks, in_roi, names):
        if self._dead or frame_idx % self.log_every:
            return
        ts = datetime.now().isoformat(timespec="milliseconds")
        try:
            for (x1, y1, x2, y2, tid, conf, cls), inside in zip(tracks, in_roi):
                self._det_w.writerow([self.session_id, ts, frame_idx, int(tid), names[int(cls)],
                                      round(float(conf), 3), int(x1), int(y1), int(x2), int(y2),
                                      int(inside)])
            if frame_idx % 50 == 0:
                self._det_f.flush()
        except OSError as e:
            print(f"[export] Write failed: {e}. Logging disabled.")
            self._dead = True

    def log_events(self, frame_idx, events):
        if self._dead:
            return
        ts = datetime.now().isoformat(timespec="milliseconds")
        try:
            for e in events:
                self._evt_w.writerow([self.session_id, ts, e["frame"], e["id"], e["class"], e["direction"]])
            self._evt_f.flush()
        except OSError as err:
            print(f"[export] Write failed: {err}. Logging disabled.")
            self._dead = True

    def close(self):
        if self._dead:
            return
        for f in (self._det_f, self._evt_f):
            try:
                f.close()
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()