import argparse
import cv2
import os
import time

import csv
import numpy as np

from src.capture import SimpleCamera, ThreadedCamera
from src.detector import Detector, COCO_CLASSES
from src.tracker import ByteTrackLite
from src.utils import FPSMeter, StageTimer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["simple", "threaded"], default="threaded")
    p.add_argument("--skip", type=int, default = 1, help = "run detector every N frame (1 = every frame)")
    p.add_argument("--frames", type= int, default = 300, help = "stop automatically after this many frames")
    p.add_argument("--threads", type=int, default=2, help="ONNX Runtime CPU thread")
    return p.parse_args()

def draw(frame, tracks):
    for x1,y1,x2,y2, tid, conf, cls in tracks:
        tid = int(tid)
        color = ((tid * 37) % 200 + 55, (tid * 91) % 200 + 55, (tid * 151) % 200 + 55)
        cv2.rectangle(frame, (int(x1), int(y1)),(int(x2), int(y2)), color, 2)
        cv2.putText(frame, f"#{tid} {COCO_CLASSES[int(cls)]} {conf:.2f}",(int(x1),max(int(y1)-6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        
def main():
    args = parse_args()
    args.skip = max(1, args.skip)
    
    detector = Detector("models/yolov8n.onnx", conf_thres=0.20, iou_thres=0.50, threads=args.threads)
    detector.detect(np.zeros((480,640, 3), dtype=np.uint8))
    tracker = ByteTrackLite(debug=False)
    
    cam = (ThreadedCamera() if args.mode == "threaded" else SimpleCamera()).start()
    timer, meter = StageTimer(), FPSMeter()
    last_id, n, dropped, detect_calls = 0,0,0,0
    t_start = time.perf_counter()
    
    try:
        while n < args.frames:
            with timer.stage("read"):
                frame, fid = cam.read(last_id)
                
            if frame is None:
                print("Camera stopped delivering frames.")
                break
            
            dropped += max(0, fid - last_id - 1)
            last_id = fid
            n += 1
            
            
            if (n-1) % args.skip == 0:
                with timer.stage("detect"):
                    dets = detector.detect(frame)
                    
                with timer.stage("track"):
                    tracks = tracker.update(dets)
                detect_calls += 1
                
            else:
                with timer.stage("coast"):
                    tracks = tracker.coast()
                    
            with time.stage("draw"):
                draw(frame, tracks)
                cv2.putText(frame, f"{args.mode} skip = {args.skip} | FPS {meter.tick():.1f} | " f"visible {len(tracks)} | total {tracker.total_tracks}", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                
            with timer.stage("show"):
                cv2.imshow("Phase 5 - Benchmark", frame)
                key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        wall = time.perf_counter() - t_start
        cam_fps = cam.fps
        cam.stop()
        cv2.destroyAllWindows()
        
    if n == 0:
        return
    
    fps = n / wall
    print("\n=========== BENCHMARK RESULT ===========")
    print(f"mode={args.mode}  skip={args.skip}  onnx_threads={args.threads}  frames={n}")
    print(f"Pipeline FPS (frames / wall time): {fps:.1f}")
    if cam_fps:
        print(f"Camera's own FPS (capture thread):  {cam_fps:.1f}")
    print(f"Camera frames dropped: {dropped}")
    print(f"{'stage':<8}{'mean ms':>10}{'p95 ms':>10}")
    for s in ["read", "detect", "track", "coast", "draw", "show"]:
        if s in timer.data:
            print(f"{s:<8}{timer.mean(s):>10.1f}{timer.p95(s):>10.1f}")

    os.makedirs("outputs", exist_ok=True)
    path = "outputs/benchmark.csv"
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["mode", "skip", "onnx_threads", "frames", "pipeline_fps", "camera_fps",
                        "dropped", "read_ms", "detect_ms", "track_ms", "coast_ms", "draw_ms", "show_ms"])
        w.writerow([args.mode, args.skip, args.threads, n, round(fps, 1),
                    round(cam_fps, 1) if cam_fps else "", dropped,
                    *[round(timer.mean(s), 1) for s in ["read", "detect", "track", "coast", "draw", "show"]]])
    print(f"Saved a row to {path}")


if __name__ == "__main__":
    main()