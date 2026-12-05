import threading

import cv2

from src.utils import FPSMeter


def _open(source, width, height):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera/source {source!r}. Close other apps using the camera "
            "and check Windows Settings > Privacy > Camera."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # ask for a 1-frame queue (some backends ignore this)
    return cap


class SimpleCamera:
    """Baseline: read directly in the main loop, the way most tutorials do."""

    def __init__(self, source=0, width=640, height=480):
        self.cap = _open(source, width, height)
        self._id = 0
        self.fps = None

    def start(self):
        return self

    def read(self, last_id=0, timeout=None):
        ok, frame = self.cap.read()
        if not ok:
            return None, last_id
        self._id += 1
        return frame, self._id

    def stop(self):
        self.cap.release()


class ThreadedCamera:
    """A background thread always keeps the newest frame; read() returns it."""

    def __init__(self, source=0, width=640, height=480):
        self.cap = _open(source, width, height)
        self.fps = 0.0                          # real camera FPS, measured in the thread
        self._frame = None
        self._frame_id = 0
        self._error = False
        self._stopped = threading.Event()
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()
        frame, _ = self.read(0, timeout=5.0)    # confirm the camera really delivers frames
        if frame is None:
            self.stop()
            raise RuntimeError("Camera opened but delivered no frames within 5 seconds.")
        return self

    def _loop(self):
        meter = FPSMeter()
        while not self._stopped.is_set():
            ok, frame = self.cap.read()
            if not ok:
                with self._cond:
                    self._error = True
                    self._cond.notify_all()
                break
            self.fps = meter.tick()
            with self._cond:
                self._frame = frame             # replace the reference, never edit in place
                self._frame_id += 1
                self._cond.notify_all()

    def read(self, last_id=0, timeout=2.0):
        """Wait for a frame newer than last_id. Returns (frame, frame_id) or (None, last_id)."""
        with self._cond:
            self._cond.wait_for(
                lambda: self._frame_id != last_id or self._error or self._stopped.is_set(),
                timeout=timeout,
            )
            if self._frame_id == last_id:
                return None, last_id
            return self._frame, self._frame_id

    def stop(self):
        self._stopped.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.cap.release()