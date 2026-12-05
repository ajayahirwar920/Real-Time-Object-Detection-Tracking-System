import time

import numpy as np
import streamlit as st

from src.capture import ThreadedCamera
from src.detector import COCO_CLASSES, Detector
from src.pipeline import Pipeline
from src.settings import Settings, load_config
from src.ui import cards_html, draw_charts, header_html, inject_css, report_section, side_html
from src.ui_media import image_tab, video_result
from src.video_processor import (VideoError, new_info, probe, process_video,
                                 safe_remove, save_upload)

import os

st.set_page_config(page_title="VisionTrack", page_icon="🎯", layout="wide")
CFG = load_config()
inject_css()


@st.cache_resource(show_spinner="Loading model...")
def load_detector(path, threads):
    det = Detector(path, conf_thres=0.20, iou_thres=0.50, threads=threads)
    det.detect(np.zeros((480, 640, 3), dtype="uint8"))              # warm-up
    return det


model_path = CFG["model"]["path"]
if not os.path.exists(model_path):
    st.error(f"Model file not found: `{model_path}`. Export yolov8n.onnx on Colab "
             "(see the README) and place it in the models/ folder.")
    st.stop()
try:
    detector = load_detector(model_path, CFG["model"]["onnx_threads"])
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()

ss = st.session_state
if "pipe" not in ss:
    ss.pipe = Pipeline(detector)
    ss.running = False
ss.setdefault("vid_running", False)
ss.setdefault("vid_info", None)
ss.setdefault("vid_pipe", None)
ss.setdefault("img_result", None)
pipe = ss.pipe


def clear_video_result():
    if ss.vid_info:
        safe_remove(ss.vid_info.get("out_path"))                   # delete the temp output video
    ss.vid_info, ss.vid_pipe = None, None


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    cam_index = st.selectbox("Camera index", [0, 1, 2], help="0 is the built-in webcam.")
    conf = st.slider("Confidence threshold", 0.10, 0.90, float(CFG["tracking"]["conf"]), 0.05)
    names = st.multiselect("Only detect these classes (empty = all)", COCO_CLASSES)
    detect_every = st.select_slider("Run detector every N frames", [1, 2, 3, 4],
                                    value=int(CFG["processing"]["detect_every"]))
    st.caption("Higher N = faster, but new objects appear later.")

    st.subheader("Display")
    show_boxes = st.checkbox("Bounding boxes", True)
    show_labels = st.checkbox("Class labels", True)
    show_conf = st.checkbox("Confidence scores", True)
    show_trails = st.checkbox("Trajectories", True)

    st.subheader("Line counter")
    line_on = st.checkbox("Enable counting line", False)
    line_pos = st.slider("Line position (% of height)", 5, 95, 50, disabled=not line_on)
    line_flip = st.checkbox("Swap IN / OUT", False, disabled=not line_on)

    st.subheader("Region of interest")
    roi_on = st.checkbox("Enable ROI", False)
    roi_x = st.slider("ROI horizontal range (%)", 0, 100, (15, 85), disabled=not roi_on)
    roi_y = st.slider("ROI vertical range (%)", 0, 100, (12, 90), disabled=not roi_on)

    st.subheader("Data")
    log_csv = st.checkbox("Save tracking data to CSV", True,
                          help="Stores only box coordinates, IDs and labels. Never video or images.")
    st.caption("🔒 Video is processed locally and never uploaded.")

settings = Settings(
    conf=conf, classes=[COCO_CLASSES.index(n) for n in names], detect_every=detect_every,
    max_age=int(CFG["tracking"]["max_age"]), show_boxes=show_boxes, show_labels=show_labels,
    show_conf=show_conf, show_trails=show_trails, line_on=line_on, line_pos=line_pos,
    line_flip=line_flip, roi_on=roi_on, roi_x=roi_x, roi_y=roi_y, log_csv=log_csv,
)

# ---------------- page skeleton ----------------
header = st.empty()
tab_live, tab_video, tab_image = st.tabs(["🎥 Live camera", "🎞 Video file", "🖼 Image"])

# ----- live tab (widgets + placeholders only; the loop runs at the bottom) -----
with tab_live:
    b1, b2, b3, _ = st.columns([1, 1, 1, 3])
    if b1.button("▶ Start", type="primary", disabled=ss.running):
        ss.running, ss.vid_running = True, False
    if b2.button("■ Stop", disabled=not ss.running):
        ss.running = False
    if b3.button("↺ Reset session"):
        pipe.reset()
    cards = st.empty()
    video_col, side_col = st.columns([3, 1])
    frame_slot = video_col.empty()
    side_slot = side_col.empty()
    st.markdown("### Analytics")
    ca, cb = st.columns(2)
    cc, cd = st.columns(2)
    chart_slots = [ca.empty(), cb.empty(), cc.empty(), cd.empty(), st.empty()]
    report_area = st.container()

# ----- video tab -----
with tab_video:
    st.caption("Upload MP4, AVI or MOV (max 200 MB). Every frame is processed in order, so IDs "
               "stay consistent. The file is processed locally and deleted afterwards.")
    up = st.file_uploader("Video file", type=["mp4", "avi", "mov"], key="vid_up")
    max_w = st.select_slider("Processing width (px)", [320, 480, 640, 960], value=640,
                             help="Frames are shrunk to this width first. Smaller = faster.")
    v1, v2, v3, _ = st.columns([1.3, 1, 1.3, 3])
    if v1.button("▶ Process video", type="primary", disabled=(up is None) or ss.vid_running):
        clear_video_result()
        ss.vid_running, ss.running = True, False
    if v2.button("■ Stop", disabled=not ss.vid_running, key="vid_stop"):
        ss.vid_running = False
    if v3.button("🗑 Clear result", disabled=ss.vid_running or ss.vid_info is None):
        clear_video_result()
    vprog = st.empty()
    vstat = st.empty()
    vframe = st.empty()
    vresult = st.container()

# ----- image tab (single detection, no loop) -----
with tab_image:
    image_tab(detector, settings)

# ---------------- video job ----------------
if ss.vid_running and up is None:
    ss.vid_running = False

if ss.vid_running:
    header.markdown(header_html(True), unsafe_allow_html=True)
    src, vpipe = None, None
    try:
        src = save_upload(up)
        meta = probe(src)
        info = new_info(up.name, meta)
        ss.vid_info = info
        vstat.info(f"{up.name}: {meta['width']}×{meta['height']}, {meta['fps']:.1f} fps, "
                   f"{meta['frames'] or 'unknown number of'} frames")
        vpipe = Pipeline(detector)
        ss.vid_pipe = vpipe
        ui_state = {"t": 0.0}

        def on_frame(done, total, frame):
            now = time.perf_counter()
            if now - ui_state["t"] < 0.3:                  # refresh the preview ~3 times a second
                return
            ui_state["t"] = now
            vframe.image(frame, channels="BGR", output_format="JPEG")
            if total > 0:
                eta = info["elapsed"] / done * (total - done)
                vprog.progress(min(done / total, 1.0), text=f"{done}/{total} frames · ETA {eta:.0f} s")
            else:
                vprog.caption(f"{done} frames processed")

        process_video(src, vpipe, settings, max_w, info, on_frame)
    except VideoError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"Processing error: {e}")
    finally:
        safe_remove(src)                                   # never keep the uploaded video on disk
        if vpipe is not None:
            if ss.vid_info is not None:
                ss.vid_info["csv"], ss.vid_info["events"] = vpipe.csv_path, vpipe.events_path
            vpipe.close_logger()                           # flush and close the CSV files
    ss.vid_running = False
    vprog.empty()

if ss.vid_info is not None and not ss.vid_running:
    with vresult:
        video_result(ss.vid_info, ss.vid_pipe)

# ---------------- live loop (blocks, so it goes last) ----------------
header.markdown(header_html(ss.running or ss.vid_running), unsafe_allow_html=True)

if ss.running:
    cam = None
    try:
        cam = ThreadedCamera(cam_index, CFG["camera"]["width"], CFG["camera"]["height"]).start()
        last_id, last_ui, last_chart, n_chart = 0, 0.0, 0.0, 0
        while True:
            frame, last_id = cam.read(last_id)
            if frame is None:
                st.warning("The camera stopped delivering frames.")
                ss.running = False
                break
            out = pipe.process(frame, settings)
            frame_slot.image(out, channels="BGR", output_format="JPEG")
            now = time.perf_counter()
            if now - last_ui > 0.5:
                snap = pipe.snapshot()
                cards.markdown(cards_html(snap), unsafe_allow_html=True)
                side_slot.markdown(side_html(snap), unsafe_allow_html=True)
                last_ui = now
            if now - last_chart > 2.0:
                n_chart += 1
                draw_charts(chart_slots, pipe.snapshot(), pipe, f"live{n_chart}")
                last_chart = now
    except RuntimeError as e:
        ss.running = False
        st.error(f"Camera problem: {e}")
    except Exception as e:
        ss.running = False
        st.error(f"Processing error: {e}")
    finally:
        if cam is not None:
            cam.stop()
        pipe.flush()
else:
    frame_slot.info("Press ▶ Start to begin. The camera is used only while detection is running.")
    snap = pipe.snapshot()
    cards.markdown(cards_html(snap), unsafe_allow_html=True)
    side_slot.markdown(side_html(snap), unsafe_allow_html=True)
    draw_charts(chart_slots, snap, pipe, "idle")
    with report_area:
        report_section(pipe, snap)