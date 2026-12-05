import os
import tempfile
import time

import cv2

ALLOWED_EXT = {".mp4", ".avi", ".mov"}
MAX_UPLOAD_MB = 200


class VideoError(Exception):
    """A problem the user can understand and act on."""


def safe_remove(path):
    if path:
        try:
            os.remove(path)
        except OSError:
            pass


def save_upload(uploaded, max_mb=MAX_UPLOAD_MB):
    """Validate an uploaded file and save it to a temp file. Returns the temp path."""
    ext = os.path.splitext(uploaded.name)[1].lower()
    if ext not in ALLOWED_EXT:
        raise VideoError(f"Unsupported file type '{ext}'. Please upload MP4, AVI or MOV.")
    if uploaded.size > max_mb * 1024 * 1024:
        raise VideoError(f"File is {uploaded.size / 1e6:.0f} MB. The limit is {max_mb} MB "
                         "(this laptop has little RAM). Trim or compress the video first.")
    fd, path = tempfile.mkstemp(suffix=ext, prefix="visiontrack_in_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(uploaded.getbuffer())
    except OSError as e:
        safe_remove(path)
        raise VideoError(f"Could not save the upload to a temporary file: {e}") from e
    return path


def probe(path):
    """Open the video, read one frame to prove it decodes, and return its basic info."""
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise VideoError("The video could not be opened. The file may be corrupt or use a "
                             "codec this OpenCV build does not support. Try re-encoding it as H.264 MP4.")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, _ = cap.read()
        if not ok or w <= 0 or h <= 0:
            raise VideoError("The video opened but no frames could be decoded (unsupported codec "
                             "or corrupt file).")
    finally:
        cap.release()
    if fps != fps or fps < 1 or fps > 240:              # NaN / nonsense -> sensible default
        fps = 25.0
    n = n if n > 0 else 0                               # some containers do not report a count
    return {"width": w, "height": h, "fps": fps, "frames": n,
            "duration": (n / fps) if n else None}


def new_info(name, meta):
    """The status dictionary shared between the processing loop and the UI."""
    return {"name": name, "status": "running", "frames_done": 0, "total": meta["frames"],
            "elapsed": 0.0, "out_path": None, "meta": meta, "size": None,
            "note": None, "error": None, "csv": None, "events": None}


def open_writer(fps, size):
    """Try MPEG-4 (.mp4) first, then Motion-JPEG (.avi). Returns (writer, path)."""
    stamp = int(time.time() * 1000)
    for ext, code in ((".mp4", "mp4v"), (".avi", "MJPG")):
        path = os.path.join(tempfile.gettempdir(), f"visiontrack_out_{stamp}{ext}")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*code), fps, size)
        if writer.isOpened():
            return writer, path
        writer.release()
        safe_remove(path)
    raise VideoError("Could not create the output video (no usable video encoder). "
                     "The tracking data CSV is still available.")


def process_video(src, pipe, settings, max_width, info, on_frame=None):
    """Process EVERY frame sequentially. Mutates `info` so the UI can read progress,
    even if Streamlit interrupts us (Stop button). Resources are always released."""
    meta = info["meta"]
    scale = min(1.0, max_width / meta["width"])
    size = (max(2, int(meta["width"] * scale) // 2 * 2),        # even numbers: safest for encoders
            max(2, int(meta["height"] * scale) // 2 * 2))
    info["size"] = size

    cap = cv2.VideoCapture(src)
    writer = None
    t0 = time.perf_counter()
    try:
        if not cap.isOpened():
            raise VideoError("The video could not be re-opened for processing.")
        writer, info["out_path"] = open_writer(meta["fps"], size)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if (frame.shape[1], frame.shape[0]) != size:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            out = pipe.process(frame, settings)                  # detect -> track -> count -> draw
            writer.write(out)
            info["frames_done"] += 1
            info["elapsed"] = time.perf_counter() - t0
            if on_frame is not None:
                on_frame(info["frames_done"], info["total"], out)

        info["status"] = "done"
        if info["total"] and info["frames_done"] < 0.9 * info["total"]:
            info["note"] = (f"The video ended after {info['frames_done']} of about {info['total']} "
                            "frames. The file may be truncated or corrupt (or its frame count "
                            "metadata is inaccurate).")
    except Exception as e:                                       # real errors; Stop is a BaseException
        info["status"] = "error"
        info["error"] = str(e)
        raise
    finally:
        cap.release()
        if writer is not None:
            writer.release()                                     # finalises the file, even on Stop
        info["elapsed"] = time.perf_counter() - t0
        if info["status"] == "running":                          # interrupted by Stop
            info["status"] = "stopped"
    return info