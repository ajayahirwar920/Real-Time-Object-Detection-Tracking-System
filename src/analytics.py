import glob
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

TEAL = "#0D9488"
AMBER = "#F59E0B"
PALETTE = ["#0D9488", "#38BDF8", "#A78BFA", "#F59E0B", "#F472B6", "#34D399", "#F87171", "#94A3B8"]


def _style(fig, title, height=300):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#E5E7EB")),
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=height, margin=dict(l=10, r=10, t=45, b=10),
        font=dict(color="#CBD5E1"), legend=dict(orientation="h", y=-0.2),
    )
    fig.update_xaxes(gridcolor="#1F2A44")
    fig.update_yaxes(gridcolor="#1F2A44")
    return fig


def _empty(title, msg="No data yet"):
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False, xref="paper", yref="paper",
                       x=0.5, y=0.5, font=dict(color="#64748B", size=14))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _style(fig, title)


def _gap_split(rows, gap=2):
    """Insert a None row where more than `gap` seconds are missing, so lines break at pauses."""
    out, prev = [], None
    for r in rows:
        if prev is not None and r[0] - prev > gap:
            out.append((prev + 1,) + (None,) * (len(r) - 1))
        out.append(r)
        prev = r[0]
    return out


# ---------------- the five charts ----------------
def class_bar(unique_by_class):
    title = "Unique objects by class"
    items = list(unique_by_class.items())[:10]
    if not items:
        return _empty(title, "No objects tracked yet")
    names, counts = [k for k, _ in items], [v for _, v in items]
    fig = go.Figure(go.Bar(x=names, y=counts, marker_color=TEAL, text=counts, textposition="outside"))
    fig.update_yaxes(tickformat="d", rangemode="tozero")
    return _style(fig, title)


def class_donut(unique_by_class):
    title = "Class distribution"
    items = list(unique_by_class.items())
    if not items:
        return _empty(title, "No objects tracked yet")
    if len(items) > 8:                                   # keep the donut readable
        other = sum(v for _, v in items[7:])
        items = items[:7] + [("other", other)]
    fig = go.Figure(go.Pie(labels=[k for k, _ in items], values=[v for _, v in items], hole=0.55,
                           marker=dict(colors=PALETTE), textinfo="label+percent"))
    fig.update_layout(showlegend=False)
    return _style(fig, title)


def activity_line(timeline):
    title = "Objects in view over time"
    if len(timeline) < 2:
        return _empty(title, "Collecting data...")
    rows = _gap_split(list(timeline))
    x = [r[0] for r in rows]
    vis = [r[1] for r in rows]
    roi = [r[2] for r in rows]
    fig = go.Figure(go.Scatter(x=x, y=vis, name="Visible", mode="lines", line=dict(color=TEAL, width=2),
                               fill="tozeroy", fillcolor="rgba(13,148,136,0.15)"))
    if any(a is not None and a != b for a, b in zip(vis, roi)):      # only when ROI changes something
        fig.add_trace(go.Scatter(x=x, y=roi, name="Inside ROI", mode="lines",
                                 line=dict(color="#38BDF8", width=2, dash="dot")))
    fig.update_xaxes(title="seconds since session start")
    fig.update_yaxes(tickformat="d", rangemode="tozero")
    return _style(fig, title)


def perf_chart(perf):
    title = "Performance"
    if len(perf) < 2:
        return _empty(title, "Collecting data...")
    rows = _gap_split(list(perf))
    x = [r[0] for r in rows]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=x, y=[r[1] for r in rows], name="FPS", mode="lines",
                             line=dict(color=TEAL, width=2)), secondary_y=False)
    fig.add_trace(go.Scatter(x=x, y=[r[2] for r in rows], name="Detector ms", mode="lines",
                             line=dict(color=AMBER, width=2, dash="dot")), secondary_y=True)
    fig.update_xaxes(title="seconds since session start")
    fig.update_yaxes(title_text="FPS", rangemode="tozero", secondary_y=False)
    fig.update_yaxes(title_text="Detector ms", rangemode="tozero", showgrid=False, secondary_y=True)
    return _style(fig, title)


def crossings_chart(line_by_class):
    title = "Line crossings by class"
    if not line_by_class:
        return _empty(title, "Enable the counting line and move an object across it")
    names = list(line_by_class.keys())
    fig = go.Figure([
        go.Bar(name="IN", x=names, y=[line_by_class[n].get("in", 0) for n in names], marker_color=TEAL),
        go.Bar(name="OUT", x=names, y=[line_by_class[n].get("out", 0) for n in names], marker_color=AMBER),
    ])
    fig.update_layout(barmode="group")
    fig.update_yaxes(tickformat="d", rangemode="tozero")
    return _style(fig, title)


def build_figures(snap, pipe):
    return {
        "bar": class_bar(snap["unique_by_class"]),
        "donut": class_donut(snap["unique_by_class"]),
        "activity": activity_line(pipe.counter.timeline),
        "perf": perf_chart(pipe.perf),
        "cross": crossings_chart(snap["line_by_class"]),
    }


# ---------------- summary + history ----------------
def session_summary(snap, pipe):
    perf = list(pipe.perf)
    fps = [p[1] for p in perf]
    det = [p[2] for p in perf]
    return {
        "Active time (s)": len(perf),                       # one sample per active second
        "Frames processed": pipe.counter.frame,
        "Average FPS": round(float(np.mean(fps)), 1) if fps else 0.0,
        "Detector ms (mean)": round(float(np.mean(det)), 1) if det else 0.0,
        "Detector ms (p95)": round(float(np.percentile(det, 95)), 1) if det else 0.0,
        "Peak simultaneous objects": snap["peak_visible"],
        "Unique objects tracked": snap["unique_total"],
        "Most common class": next(iter(snap["unique_by_class"]), "-"),
        "Line IN": snap["line_in"],
        "Line OUT": snap["line_out"],
    }


def summary_frame(summary):
    return pd.DataFrame({"Metric": list(summary.keys()), "Value": [str(v) for v in summary.values()]})


def class_counts_frame(unique_by_class):
    return pd.DataFrame({"class": list(unique_by_class.keys()),
                         "unique_objects": list(unique_by_class.values())})


def list_sessions(out_dir="outputs", limit=20):
    rows = []
    for p in sorted(glob.glob(os.path.join(out_dir, "detections_*.csv")), reverse=True)[:limit]:
        try:
            with open(p, "rb") as f:
                n = sum(1 for _ in f) - 1                   # minus the header row
            rows.append({"session": os.path.basename(p)[11:-4], "track_frames": max(n, 0),
                         "size_kb": round(os.path.getsize(p) / 1024, 1)})
        except OSError:
            continue
    return pd.DataFrame(rows, columns=["session", "track_frames", "size_kb"])