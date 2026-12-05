import cv2
import numpy as np

from src.capture import ThreadedCamera
from src.detector import COCO_CLASSES, Detector
from src.tracker import ByteTrackLite

detector = Detector("models/yolov8n.onnx", conf_thres=0.20, iou_thres=0.50, threads=2)
detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
tracker = ByteTrackLite(debug=True)          # prints NEW / rescued / DELETED events

cam = ThreadedCamera().start()
last_id = 0
try:
    while True:
        frame, last_id = cam.read(last_id)
        if frame is None:
            break
        tracks = tracker.update(detector.detect(frame))

        for t in tracker.tracks:             # gray box = lost track, still being predicted
            if t.state == 1 and t.time_since_update > 0:
                b = t.box.astype(int)
                cv2.rectangle(frame, (b[0], b[1]), (b[2], b[3]), (140, 140, 140), 1)
                cv2.putText(frame, f"lost #{t.id} ({t.time_since_update})", (b[0], max(b[1] - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        for x1, y1, x2, y2, tid, conf, cls in tracks:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, f"#{int(tid)} {COCO_CLASSES[int(cls)]} {conf:.2f}",
                        (int(x1), max(int(y1) - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.putText(frame, f"visible {len(tracks)} | total IDs {tracker.total_tracks}", (10, 465),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Stage 3 - Tracker", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cam.stop()
    cv2.destroyAllWindows()