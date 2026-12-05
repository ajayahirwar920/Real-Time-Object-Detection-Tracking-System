import os
from src import analytics


import streamlit as st

# NOTE: Streamlit's markdown treats a blank line as the end of an HTML block, so no blank lines here.
CSS = """<style>
.block-container{padding-top:1.5rem;max-width:1400px}
#MainMenu,footer{visibility:hidden}
.hdr{display:flex;justify-content:space-between;align-items:center;padding:14px 20px;border-radius:14px;background:linear-gradient(90deg,#111A2E,#0F2A33);border:1px solid #1F2A44;margin-bottom:14px}
.brand{font-size:1.35rem;font-weight:700;letter-spacing:.3px;color:#F1F5F9}
.brand span{color:#0D9488}
.tag{color:#94A3B8;font-size:.8rem;margin-left:10px;font-weight:400}
.pill{padding:4px 12px;border-radius:999px;font-size:.78rem;font-weight:600;margin-left:8px}
.pill.live{background:rgba(13,148,136,.18);color:#2DD4BF}
.pill.idle{background:rgba(148,163,184,.15);color:#94A3B8}
.pill.sys{background:rgba(56,189,248,.12);color:#7DD3FC}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:8px 0 14px}
.card,.panel{background:#111A2E;border:1px solid #1F2A44;border-radius:14px;padding:14px 16px}
.lbl{color:#94A3B8;font-size:.76rem;text-transform:uppercase;letter-spacing:.8px}
.val{color:#F1F5F9;font-size:2rem;font-weight:700;line-height:1.25}
.sub{color:#64748B;font-size:.78rem}
.row{display:flex;justify-content:space-between;font-size:.85rem;color:#CBD5E1;margin-top:10px}
.bar{height:6px;border-radius:4px;background:#1F2A44;margin-top:3px}
.bar>div{height:6px;border-radius:4px;background:#0D9488}
@media(max-width:900px){.cards{grid-template-columns:repeat(2,1fr)}}
</style>"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def header_html(running):
    pill = '<span class="pill live">● DETECTING</span>' if running else '<span class="pill idle">● IDLE</span>'
    return ('<div class="hdr"><div><span class="brand">Vision<span>Track</span></span>'
            '<span class="tag">Real-time object detection &amp; tracking</span></div>'
            f'<div><span class="pill sys">ONNX Runtime · CPU</span>{pill}</div></div>')


def _card(label, value, sub=""):
    return f'<div class="card"><div class="lbl">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div>'


def cards_html(s):
    return ('<div class="cards">'
            + _card("Live Objects", s["visible"], f'{s["visible_in_roi"]} inside ROI')
            + _card("Total Tracked", s["unique_total"], "unique IDs this session")
            + _card("FPS", f'{s["fps"]:.1f}', f'detector {s["detect_ms"]:.0f} ms / run')
            + _card("Classes Detected", s["classes"], "distinct classes seen")
            + '</div>')


def side_html(s):
    rows = ""
    items = list(s["unique_by_class"].items())[:8]
    top = max([n for _, n in items], default=1)
    for name, n in items:
        rows += (f'<div class="row"><span>{name}</span><b>{n}</b></div>'
                 f'<div class="bar"><div style="width:{100 * n / top:.0f}%"></div></div>')
    if not rows:
        rows = '<div class="sub">No objects tracked yet.</div>'
    return ('<div class="panel"><div class="lbl">Unique objects by class</div>' + rows
            + '</div><div style="height:12px"></div>'
            '<div class="panel"><div class="lbl">Line crossings</div>'
            f'<div class="row"><span>IN</span><b>{s["line_in"]}</b></div>'
            f'<div class="row"><span>OUT</span><b>{s["line_out"]}</b></div>'
            f'<div class="sub" style="margin-top:8px">Track-frames: {s["observations"]}</div></div>')
    
def draw_charts(slots, snap, pipe, tag):
    """Render the 5 figures into their placeholders. `tag` makes each key unique per refresh."""
    figs = analytics.build_figures(snap, pipe)
    for slot, (name, fig) in zip(slots, figs.items()):
        slot.plotly_chart(fig, use_container_width=True, key=f"{name}_{tag}")


def _read(path):
    if not path:
        return b""
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return b""


def report_section(pipe, snap):
    st.markdown("### Session report")
    summary = analytics.session_summary(snap, pipe)
    left, right = st.columns([3, 2])
    left.dataframe(analytics.summary_frame(summary), hide_index=True, use_container_width=True)

    det, evt = _read(pipe.csv_path), _read(pipe.events_path)
    right.download_button("⬇ Tracking data (CSV)", det, file_name="tracking_data.csv",
                          mime="text/csv", disabled=not det, key="dl_det")
    right.download_button("⬇ Line crossings (CSV)", evt, file_name="line_crossings.csv",
                          mime="text/csv", disabled=not evt, key="dl_evt")
    right.download_button("⬇ Summary (CSV)", analytics.summary_frame(summary).to_csv(index=False).encode(),
                          file_name="session_summary.csv", mime="text/csv", key="dl_sum")
    right.download_button("⬇ Class counts (CSV)",
                          analytics.class_counts_frame(snap["unique_by_class"]).to_csv(index=False).encode(),
                          file_name="class_counts.csv", mime="text/csv", key="dl_cls")
    right.caption("Files contain box coordinates, IDs and labels only. Never video.")

    with st.expander("Past sessions saved in outputs/"):
        hist = analytics.list_sessions()
        if hist.empty:
            st.caption("No saved sessions yet.")
        else:
            st.dataframe(hist, hide_index=True, use_container_width=True)
        st.caption("Everything stays on this computer. Delete files in outputs/ to remove history.")