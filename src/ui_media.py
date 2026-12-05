import os
import time
from collections import Counter

import streamlit as st

from src import analytics
from src.image_processor import (MAX_IMAGE_MB, ImageError, annotate, decode_image,
                                 detect_image, detections_frame, encode_png)
from src.utils import read_bytes


# ---------------- video result ----------------
def video_result(info, vpipe):
    status, done = info["status"], info["frames_done"]
    speed = done / max(info["elapsed"], 1e-9)
    if status == "done":
        st.success(f"Finished: {done} frames in {info['elapsed']:.0f} s ({speed:.1f} frames/s).")
    elif status == "stopped":
        st.warning(f"Stopped at frame {done}. The partial video is complete up to that point.")
    elif status == "error":
        st.error(f"Processing failed: {info.get('error') or 'unknown error'}")
    if info.get("note"):
        st.warning(info["note"])
    if done == 0 or vpipe is None:
        return

    out = info.get("out_path")
    snap = vpipe.snapshot()
    summary = analytics.session_summary(snap, vpipe)

    left, right = st.columns([3, 2])
    left.dataframe(analytics.summary_frame(summary), hide_index=True, use_container_width=True)
    if out and os.path.exists(out):
        ext = os.path.splitext(out)[1]
        right.download_button("⬇ Annotated video", read_bytes(out), file_name=f"annotated{ext}",
                              mime="video/mp4" if ext == ".mp4" else "video/x-msvideo", key="vdl_video")
    right.download_button("⬇ Tracking data (CSV)", read_bytes(info.get("csv")), file_name="video_tracking.csv",
                          mime="text/csv", disabled=not info.get("csv"), key="vdl_csv")
    right.download_button("⬇ Line crossings (CSV)", read_bytes(info.get("events")),
                          file_name="video_crossings.csv", mime="text/csv",
                          disabled=not info.get("events"), key="vdl_evt")
    right.caption("The annotated video uses the MPEG-4 codec: play it in VLC or a desktop player "
                  "(browsers cannot preview it). Chart time axes show *processing* seconds, not video time.")

    figs = analytics.build_figures(snap, vpipe)
    a, b = st.columns(2)
    a.plotly_chart(figs["bar"], use_container_width=True, key="v_bar")
    b.plotly_chart(figs["donut"], use_container_width=True, key="v_donut")
    c, d = st.columns(2)
    c.plotly_chart(figs["activity"], use_container_width=True, key="v_act")
    d.plotly_chart(figs["perf"], use_container_width=True, key="v_perf")
    if snap["line_by_class"]:
        st.plotly_chart(figs["cross"], use_container_width=True, key="v_cross")


# ---------------- image tab ----------------
def image_tab(detector, s):
    ss = st.session_state
    st.caption("Single-image detection. Tracking IDs are not shown, because tracking needs a video "
               "sequence. Uses the confidence, class and display settings from the sidebar.")
    up = st.file_uploader("Image", type=["jpg", "jpeg", "png", "bmp", "webp"], key="img_up")
    if up is None:
        ss.img_result = None
        st.info("Upload an image to begin.")
        return

    key = (up.name, up.size)
    if st.button("🔍 Detect objects", type="primary", key="img_go"):
        ss.running = False                                   # do not leave the camera running
        ss.vid_running = False
        try:
            if up.size > MAX_IMAGE_MB * 1024 * 1024:
                raise ImageError(f"Image is larger than {MAX_IMAGE_MB} MB. Please use a smaller file.")
            img = decode_image(up.getvalue())
            t0 = time.perf_counter()
            img, dets = detect_image(detector, img, s.conf, s.classes)
            ms = (time.perf_counter() - t0) * 1000.0
            annotate(img, dets, s.show_boxes, s.show_labels, s.show_conf)
            counts = Counter(int(c) for c in dets[:, 5])
            ss.img_result = {"key": key, "png": encode_png(img), "ms": ms, "n": len(dets),
                             "shape": img.shape, "table": detections_frame(dets), "counts": counts}
        except ImageError as e:
            ss.img_result = None
            st.error(str(e))
        except Exception as e:
            ss.img_result = None
            st.error(f"Detection failed: {e}")

    res = ss.get("img_result")
    if not res or res["key"] != key:
        return

    from src.detector import COCO_CLASSES
    st.image(res["png"], caption=f"{res['shape'][1]}×{res['shape'][0]} px · detected in {res['ms']:.0f} ms")
    c1, c2 = st.columns(2)
    c1.metric("Total objects detected", res["n"])
    c2.metric("Classes found", len(res["counts"]))
    if res["n"] == 0:
        st.info("Nothing was detected at this confidence. Try lowering the threshold in the sidebar.")
        return
    import pandas as pd
    st.dataframe(pd.DataFrame({"class": [COCO_CLASSES[c] for c, _ in res["counts"].most_common()],
                               "count": [n for _, n in res["counts"].most_common()]}),
                 hide_index=True, use_container_width=True)
    d1, d2 = st.columns(2)
    d1.download_button("⬇ Annotated image (PNG)", res["png"], file_name="annotated.png",
                       mime="image/png", key="idl_png")
    d2.download_button("⬇ Detections (CSV)", res["table"].to_csv(index=False).encode(),
                       file_name="image_detections.csv", mime="text/csv", key="idl_csv")
    st.caption("Box coordinates refer to the (possibly downscaled) image shown above.")