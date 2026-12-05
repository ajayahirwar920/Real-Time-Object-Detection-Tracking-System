import cv2
import numpy as np
import pytest

from src.pipeline import Pipeline
from src.settings import Settings
from src.video_processor import VideoError, new_info, probe, process_video, safe_remove, save_upload


class FakeDetector:
    conf_thres = 0.2

    def detect(self, frame):
        return np.array([[40, 40, 100, 100, 0.9, 0], [150, 40, 210, 100, 0.9, 56]], dtype=np.float32)


class FakeUpload:
    def __init__(self, name, data=b"x", size=None):
        self.name, self._d = name, data
        self.size = len(data) if size is None else size

    def getbuffer(self):
        return self._d


def make_video(path, n=12, size=(320, 240), fps=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), i * 10, dtype=np.uint8))
    w.release()


def read_back(path):
    cap, n, shape = cv2.VideoCapture(path), 0, None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        n, shape = n + 1, f.shape
    cap.release()
    return n, shape


def run_job(src, stop_at=None, max_width=640):
    info = new_info("t.avi", probe(src))
    pipe = Pipeline(FakeDetector())

    def on_frame(done, total, frame):
        if stop_at and done == stop_at:
            raise KeyboardInterrupt                      # stands in for Streamlit's Stop

    try:
        process_video(src, pipe, Settings(log_csv=False), max_width, info, on_frame)
    except KeyboardInterrupt:
        pass
    return info, pipe


def test_every_frame_processed_and_ids_persist(tmp_path):
    src = tmp_path / "in.avi"
    make_video(src, n=12)
    info, pipe = run_job(str(src))
    assert info["status"] == "done" and info["frames_done"] == 12
    assert read_back(info["out_path"])[0] == 12
    assert pipe.snapshot()["unique_total"] == 2          # same two objects, IDs persisted
    safe_remove(info["out_path"])


def test_downscale_changes_output_size(tmp_path):
    src = tmp_path / "in.avi"
    make_video(src, n=4)
    info, _ = run_job(str(src), max_width=160)
    n, shape = read_back(info["out_path"])
    assert (shape[1], shape[0]) == (160, 120)
    safe_remove(info["out_path"])


def test_stop_keeps_a_valid_partial_file(tmp_path):
    src = tmp_path / "in.avi"
    make_video(src, n=12)
    info, _ = run_job(str(src), stop_at=5)
    assert info["status"] == "stopped" and info["frames_done"] == 5
    assert read_back(info["out_path"])[0] == 5
    safe_remove(info["out_path"])


def test_corrupt_file_gives_friendly_error(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(VideoError):
        probe(str(bad))


def test_bad_extension_rejected():
    with pytest.raises(VideoError):
        save_upload(FakeUpload("notes.txt"))


def test_oversized_upload_rejected():
    with pytest.raises(VideoError):
        save_upload(FakeUpload("big.mp4", size=300 * 1024 * 1024))