import cv2
import numpy as np
import pandas as pd

from src.detector import COCO_CLASSES

MAX_IMAGE_MB = 20
FONT = cv2.FONT_HERSHEY_SIMPLEX


class ImageError(Exception):
    """A problem the user can understand and act on."""


def class_color(cls):
    return ((cls * 53) % 200 + 55, (cls * 97) % 200 + 55, (cls * 29) % 200 + 55)


def decode_image(data):
    if not data:
        raise ImageError("The file is empty.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ImageError("This file could not be read as an image. Use JPG, PNG, BMP or WEBP.")
    return img


def detect_image(detector, img, conf, classes=None, max_side=1280):
    """Class-aware NMS, no tracker. Returns (possibly downscaled image, detections (N,6))."""
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    old_conf = detector.conf_thres
    old_agn = getattr(detector, "agnostic_nms", None)
    detector.conf_thres = conf
    if old_agn is not None:
        detector.agnostic_nms = False              # different classes may overlap in a still photo
    try:
        dets = detector.detect(img)
    finally:                                       # restore: the live pipeline shares this detector
        detector.conf_thres = old_conf
        if old_agn is not None:
            detector.agnostic_nms = old_agn

    if classes:
        dets = dets[np.isin(dets[:, 5].astype(int), classes)]
    return img, dets


def annotate(img, dets, show_boxes=True, show_labels=True, show_conf=True):
    """Draw in place and return the same image. No IDs: a single image has no tracking."""
    h, w = img.shape[:2]
    fs = max(0.5, max(h, w) / 1000 * 0.5)
    th_line = max(1, int(round(fs * 2)))
    for x1, y1, x2, y2, conf, cls in dets:
        cls = int(cls)
        color = class_color(cls)
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        if show_boxes:
            cv2.rectangle(img, p1, p2, color, th_line)
        parts = []
        if show_labels:
            parts.append(COCO_CLASSES[cls])
        if show_conf:
            parts.append(f"{conf:.2f}")
        if parts:
            text = " ".join(parts)
            (tw, th), base = cv2.getTextSize(text, FONT, fs, 1)
            top = max(p1[1] - th - base - 4, 0)
            cv2.rectangle(img, (p1[0], top), (p1[0] + tw + 6, top + th + base + 4), color, -1)
            cv2.putText(img, text, (p1[0] + 3, top + th + 2), FONT, fs, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def encode_png(img):
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ImageError("Could not encode the annotated image for download.")
    return buf.tobytes()


def detections_frame(dets):
    return pd.DataFrame({
        "class": [COCO_CLASSES[int(c)] for c in dets[:, 5]],
        "confidence": [round(float(c), 3) for c in dets[:, 4]],
        "x1": dets[:, 0].astype(int), "y1": dets[:, 1].astype(int),
        "x2": dets[:, 2].astype(int), "y2": dets[:, 3].astype(int),
    })