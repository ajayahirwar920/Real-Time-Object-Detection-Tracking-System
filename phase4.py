import time
from collections import defaultdict, deque

import cv2
import numpy as np

from src.detector import Detector, COCO_CLASSES
from src.centroid_tracker import CentroidTracker
from src.tracker import ByteTrackLite

MODE = "bytetrack"  # change to "centroid" and compare

detector = Detector("models/yolov8n.onnx", conf_thres = 0.20, iou_thres = 0.50, threads = 2)
tracker = ByteTrackLite() if MODE == "bytetrack" else CentroidTracker()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

trails = defaultdict(lambda: deque(maxlen=30))
last_seen = {}
fps, prev, frame_idx = 0.0, time.time(), 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    
    frame_idx += 1
    
    dets = detector.detect(frame)
    if MODE == "centroid":
        dets = dets[dets[:, 4] >= 0.50]
        
    t0 = time.time()
    tracks = tracker.update(dets)
    track_ms = (time.time() - t0) * 1000
    
    for x1, y1, x2, y2, tid, conf, cls in tracks:
        tid = int(tid)
        color = ((tid * 37) % 200 + 55, (tid * 91) % 200 + 55, (tid * 151) % 200 + 55)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(frame, f"#{tid} {COCO_CLASSES[int(cls)]} {conf:.2f}",(int(x1), max(int(y1) - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        trails[tid].append((int((x1 + x2) / 2), int((y1 + y2) / 2)))
        last_seen[tid] = frame_idx
        if len(trails[tid]) > 1:
            pts = np.array(trails[tid], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], False, color, 2)
            
    for tid in [k for k, v in last_seen.items() if frame_idx - v > 60]:
        trails.pop(tid, None)
        last_seen.pop(tid)
        
    now = time.time()
    fps = 0.9 * fps + 0.1 * (1 / (now - prev))
    prev = now
    
    cv2.putText(frame, f"{MODE} | FPS {fps:.1f} | track {track_ms:.1f} ms | " f"visible {len(tracks)} | total {tracker.total_tracks}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0),2)
    
    cv2.imshow("Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    
cap.release()
cv2.destroyAllWindows()         