import time
import cv2
from src.detector import Detector, COCO_CLASSES

detector = Detector("models/yolov8n.onnx", conf_thres = 0.40, iou_thres = 0.50, threads = 2)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

fps, prev = 0.0, time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    
    t0 = time.time()
    dets = detector.detect(frame)
    infer_ms = (time.time() - t0) * 1000
    
    for x1, y1, x2, y2, conf, cls in dets:
        label = f"{COCO_CLASSES[int(cls)]} {conf:.2f}"
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(frame, label, (int(x1), max(int(y1) - 6, 12)),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        
    now = time.time()
    fps = 0.9 * fps + 0.1 * (1 / (now - prev))
    prev = now
    cv2.putText(frame, f"FPS: {fps:.2f} | detect {infer_ms:.0f} ms | objects {len(dets)}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    cv2.imshow("Phase 3 - Object Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
cap.release()
cv2.destroyAllWindows()

