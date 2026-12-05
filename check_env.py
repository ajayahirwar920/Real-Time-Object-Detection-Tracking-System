import importlib
import os
import platform
import sys

print("Python :", sys.version.split()[0], "|", platform.machine(), "|", platform.system())

print("\n--- Libraries ---")
for name in ["cv2", "numpy", "onnxruntime", "scipy", "streamlit",
             "plotly", "pandas", "yaml", "pytest"]:
    try:
        m = importlib.import_module(name)
        print(f"OK    {name:<12}{getattr(m, '__version__', '?')}")
    except Exception as e:
        print(f"FAIL  {name:<12}{type(e).__name__}: {e}")

print("\n--- Model file ---")
p = "models/yolov8n.onnx"
if os.path.exists(p):
    print(f"OK    {p}  ({os.path.getsize(p) / 1e6:.1f} MB)")
else:
    print(f"FAIL  {p} not found (run this from the project root folder)")

print("\n--- Our modules ---")
for mod in ["detector", "tracker", "centroid_tracker", "counter", "export", "utils",
            "capture", "pipeline", "analytics", "settings", "video_processor",
            "image_processor", "ui", "ui_media"]:
    try:
        importlib.import_module(f"src.{mod}")
        print(f"OK    src.{mod}")
    except Exception as e:
        print(f"FAIL  src.{mod}  ->  {type(e).__name__}: {e}")

print("\n--- Camera ---")
try:
    import cv2
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("FAIL  camera 0 could not be opened")
    else:
        ok, frame = cap.read()
        print("OK   " if ok else "FAIL ", "frame shape:", frame.shape if ok else None,
              "| driver-reported FPS:", cap.get(cv2.CAP_PROP_FPS))
    cap.release()
except Exception as e:
    print(f"FAIL  camera test  ->  {type(e).__name__}: {e}")