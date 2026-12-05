import cv2
import numpy as np

from src.capture import ThreadedCamera
from src.counter import LineCounter, SessionCounter
from src.detector import COCO_CLASSES, Detector
from src.export import SessionLogger
from src.tracker import ByteTrackLite
from src.utils import FPSMeter

detector = Detector("models/yolov8n.onnx", conf_thres=0.20, iou_thres=0.50, threads=2)
detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))          # warm-up
tracker = ByteTrackLite()
meter = FPSMeter()

cam = ThreadedCamera().start()
frame, last_id = cam.read(0)
H, W = frame.shape[:2]                                           # use the real frame size

# Geometry is defined relative to the frame, so it works at any resolution
line = LineCounter((0, H // 2), (W, H // 2), deadband=8)
roi = [(int(W * .15), int(H * .12)), (int(W * .85), int(H * .12)),
       (int(W * .85), int(H * .90)), (int(W * .15), int(H * .90))]
counter = SessionCounter(roi=roi, line=line, class_names=COCO_CLASSES)
logger = SessionLogger()
print("Logging to:", logger.det_path)

try:
    while True:
        frame, last_id = cam.read(last_id)
        if frame is None:
            print("Camera stopped.")
            break

        tracks = tracker.update(detector.detect(frame))
        flags, events = counter.update(tracks)
        logger.log_frame(counter.frame, tracks, flags, COCO_CLASSES)
        logger.log_events(counter.frame, events)

        counter.draw_geometry(frame)
        for (x1, y1, x2, y2, tid, conf, cls), inside in zip(tracks, flags):
            color = (0, 255, 0) if inside else (140, 140, 140)       # gray = outside the ROI
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, f"#{int(tid)} {COCO_CLASSES[int(cls)]} {conf:.2f}",
                        (int(x1), max(int(y1) - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        s = counter.stats()
        lines = [f"FPS {meter.tick():.1f} | visible {s['visible']} (in ROI {s['visible_in_roi']})",
                 f"unique {s['unique_total']} (in ROI {s['unique_in_roi']})",
                 f"LINE  in {s['line_in']}  out {s['line_out']}"]
        cv2.rectangle(frame, (0, 0), (W, 62), (30, 30, 30), -1)
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (10, 18 + i * 19), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 255), 1)

        cv2.imshow("Phase 6 - Counting", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):                                          # reset session
            logger.close()
            tracker.reset()
            counter.reset()
            logger = SessionLogger()
finally:
    cam.stop()
    logger.close()
    cv2.destroyAllWindows()

print("\nFinal stats:", counter.stats())
print("Detections CSV:", logger.det_path)