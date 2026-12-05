import time
from collections import defaultdict
from contextlib import contextmanager

import numpy as np

class FPSMeter:
    """Smoothed FPS using a precise, monotonic clock."""

    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.fps = 0.0
        self._prev = None

    def tick(self):
        now = time.perf_counter()
        if self._prev is not None and now > self._prev:
            inst = 1.0 / (now - self._prev)
            self.fps = inst if self.fps == 0 else (1 - self.alpha) * self.fps + self.alpha * inst
        self._prev = now
        return self.fps
        
class StageTimer:
    """Collects per-stage timings(ms) and counts."""
    
    @contextmanager
    def stage(self, name):
        t0 = time.perf_counter()
        yield
        self.data[name].append((time.perf_counter()-t0)*1000.0)
    
    def mean(self, name):
        v = self.data.get(name)
        return float(np.mean(v)) if v else 0.0
    
    def p95(self, name):
        v = self.data.get(name)
        return float(np.percentile(v,95)) if v else 0.0
    
def read_bytes(path):
    """Read a file for a download button. Returns b'' if it is missing or unreadable."""
    if not path:
        return b""
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return b""