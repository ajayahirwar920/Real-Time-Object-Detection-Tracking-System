---
title: VisionTrack
emoji: 🎯
sdk: static
pinned: false
---


# VisionTrack: Real-Time Object Detection & Tracking (CPU-only)

Detects, tracks and counts objects from a webcam, video file or image, on a **low-end laptop
(Intel i3-U, 4 GB RAM, no GPU)**. Runs fully locally.

## Why this project
Most tutorials call `model.track()` on a GPU. This project is built for constrained hardware:
a hand-written ONNX inference pipeline, a ByteTrack-style tracker written from scratch,
line/ROI counting, and a Streamlit dashboard, with every number measured rather than assumed.

## Features
- Live webcam detection with persistent IDs, trajectories, FPS
- Video upload: every frame processed, progress/ETA, Stop, annotated video download
- Image detection with class-aware NMS and annotated download
- Counting: visible now, unique IDs per class, ROI counts, directional line crossing
- Class filter, confidence slider, display toggles (all affect real processing)
- Plotly analytics + session report + CSV export (coordinates and labels only)
- Config file, logging, error handling, unit tests

## Architecture
```mermaid
flowchart LR
  UI[Streamlit UI] --> P[Pipeline]
  CAM[Threaded camera / video file] --> P
  P --> D[Detector: letterbox, ONNX Runtime, NMS]
  D --> T[Tracker: Kalman + Hungarian + 2-pass matching]
  T --> C[Counter: ROI, line crossing]
  C --> A[Analytics + CSV export]
  A --> UI
```
`Pipeline` contains no UI code, so it is unit-tested with a fake detector.

## Tech stack
Python [version], OpenCV, NumPy, ONNX Runtime (CPU), SciPy (Hungarian), Streamlit, Plotly, Pandas.
**No PyTorch at runtime.** The model is exported once (Colab) and run with ONNX Runtime.

## Setup
Windows:
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Linux/macOS:
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Model
Export on Google Colab (free), then put the file at `models/yolov8n.onnx`:
`scripts/export_model.py` (YOLOv8n, 320 px, opset 12). The model is never downloaded at runtime.

## Run
```
streamlit run app.py
```
Use the tabs: Live camera, Video file, Image. Tests: `python -m pytest tests -q`.

## Configuration
`config.yaml` sets the model path, ONNX threads, camera size, tracker settings and detector
frame-skip. Missing or invalid values fall back to defaults.

## Measured performance (Intel i3-6xxxU, 4 GB RAM, CPU only)
| Configuration | Pipeline FPS | Detector ms (mean / p95) |
|---|---|---|
| Model only, 320 px, ONNX | [MEASURE] | 41.7 mean (measured, zero image) |
| Simple camera loop | [MEASURE] | [MEASURE] |
| Threaded camera | [MEASURE] | [MEASURE] |
| Threaded + detect every 2 frames | [MEASURE] | [MEASURE] |
| Streamlit dashboard | [MEASURE] | [MEASURE] |

Peak RAM: [MEASURE]. Results depend on hardware, input size, lighting (webcam FPS drops in
dim light) and power mode. This is not a claim of real-time performance on other machines.

## Tracker evaluation (my own tests)
| Test | Result |
|---|---|
| Object crossing another | [MEASURE] |
| 1 s / 2 s / 4 s occlusion keeps ID | [MEASURE] |
| IDs created holding an out-of-vocabulary object for 10 s | [MEASURE] |
| Centroid tracker vs ByteTrack-style, total IDs created | [MEASURE] |

## Privacy
Video is processed locally. Nothing is uploaded. Webcam frames are not saved. Uploaded videos
are deleted after processing. CSVs contain only box coordinates, IDs, classes and timestamps.
No face recognition or identification of people.

## Limitations (honest list)
- Closed-set detector: only the 80 COCO classes. Unknown objects are mapped to the nearest class.
- YOLOv8n is the smallest model: weaker on small, distant or partly hidden objects.
- IDs change after long occlusion, leaving and re-entering the frame, or session reset
  (no appearance Re-ID).
- Changing a sidebar setting restarts the live loop and reopens the camera (state is preserved).
- Annotated video is MPEG-4: download it, browsers cannot preview it.
- Docker image serves video/image tabs only; webcams are not passed through on Windows.
- Counting accuracy is bounded by tracking accuracy (an ID switch mid-crossing is missed).

## Future work (NOT implemented)
Custom-trained classes, appearance Re-ID, INT8 quantization benchmark, multi-camera, heatmaps,
REST API, database, edge devices (Raspberry Pi/Jetson), GPU/TensorRT.

## Licensing
Code: [your licence]. Model weights derive from Ultralytics YOLOv8 (AGPL-3.0). Check the
licence terms before any commercial use. Apache-licensed alternatives exist (e.g. YOLOX).