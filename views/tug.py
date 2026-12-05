from __future__ import annotations

import hashlib
import tempfile

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import theme as T
from core.config import DATA
from projects.tug import analyze as A
from projects.tug import pose

DEMO = DATA / "tug" / "cdc_tug_test.mp4"
LEVEL = {"high": "red", "watch": "amber", "ok": "green", "info": "grey"}


@st.cache_resource(show_spinner=False, max_entries=4)
def _track(key: str, path: str) -> dict:
    return pose.track(path)


def render() -> None:
    T.header("04 · Healthy ageing", "Fall-Risk Walk Test",
             "Film an older adult doing the Timed Up and Go test: stand up from a chair, walk 3 metres, turn, walk back and sit down. "
             "It tracks 33 points on the body, times the test, and flags unsteady movement using the CDC's STEADI guidance.",
             ["MediaPipe Pose", "OpenCV", "SciPy", "CDC STEADI"])
    T.warn("A screening aid, not a diagnosis. Falls have many causes (medicines, eyesight, home hazards); a doctor or physiotherapist should "
           "review anyone who takes 12 seconds or more, feels unsteady, or has fallen in the past year. Always have someone stand close by during the test.")
    t_run, t_how = st.tabs(["Run the test", "How it works"])
    with t_run:
        _run()
    with t_how:
        st.markdown(A.__doc__)
        T.note("Checked on a simulated body track with a known answer (9.0 s → measured 9.2 s; 14.0 s → 14.2 s) and on the CDC's own "
               "demonstration video (measured 11.4 s; stands up at 0:51.0, sits back down at 1:02.4).")
        st.markdown("**How to film it**\n- Phone on a shelf or tripod, side-on, about 4 m away, whole body in view the entire time\n"
                    "- A chair with arms against a wall, and a line on the floor 3 m (10 ft) away\n"
                    "- Start the video with the person seated, back against the chair; say \"Go\"; stop once they're seated again\n"
                    "- They wear normal shoes and use their usual walking aid")


def _run() -> None:
    src = st.radio("Video", ["CDC demonstration video", "Upload a video"], horizontal=True, label_visibility="collapsed")
    if src == "Upload a video":
        f = st.file_uploader("Video (mp4, mov, webm)", type=["mp4", "mov", "m4v", "webm", "avi"])
        if not f:
            return
        raw = f.getvalue()
        key = hashlib.sha1(raw).hexdigest()
        tmp = tempfile.NamedTemporaryFile(suffix="." + f.name.rsplit(".", 1)[-1], delete=False)
        tmp.write(raw)
        tmp.close()
        path, offset = tmp.name, 0.0
    else:
        if not DEMO.exists():
            st.info("Demo video not downloaded. See README.")
            return
        path, key, offset = str(DEMO), "cdc-demo", 47.5
        st.caption("Source: CDC STEADI, “The Timed Up and Go (TUG) Test” (public domain), 0:47–1:05. A clinician walks beside the patient, which the tracker has to ignore.")
    with st.spinner("Tracking the body frame by frame…"):
        T_ = _track(key, path)
    if len(T_["landmarks"]) == 0:
        st.error("Couldn't read that video.")
        return
    r = A.analyze(T_["landmarks"], T_["t"], T_["fps"])
    if not r["valid"]:
        st.error(r.get("problem", "Couldn't analyse this video."))
        _timeline(r, T_, offset)
        return
    risky = r["tug_s"] >= A.CDC_CUTOFF
    T.cards([T.card("Timed Up and Go", f"{r['tug_s']:.1f} s", "≥ 12 s = higher fall risk (CDC)", "red" if risky else "green"),
             T.card("Stand up", f"{r['rise_s']:.1f} s", "chair to upright"),
             T.card("Walk + turn", f"{r['walk_s']:.1f} s", f"{len(r['turns_at'])} turn(s) detected"),
             T.card("Sit down", f"{r['sit_s']:.1f} s", "upright to seated"),
             T.card("Steps", f"{r['steps']}" if r["side_view"] else "—", f"{r['cadence']:.0f} per minute" if r["side_view"] else "film side-on to count")])
    c1, c2 = st.columns([1.25, 1])
    with c1:
        _timeline(r, T_, offset)
    with c2:
        st.markdown('<div class="ml-eyebrow" style="margin-bottom:6px">What it noticed</div>', unsafe_allow_html=True)
        for level, title, detail in r["flags"]:
            st.markdown(f'<div class="ml-panel" style="padding:10px 14px;margin-bottom:8px">{T.badge(level if level != "ok" else "ok", LEVEL[level])} '
                        f'<b>{T.e(title)}</b><div class="ml-muted" style="margin-top:3px">{T.e(detail)}</div></div>', unsafe_allow_html=True)
        st.caption(f"Trunk lean {r['lean_deg']:.0f}° · wobble {r['sway_deg']:.1f}° · arm swing {r['arm_swing']:.2f} body-heights · "
                   f"video analysed at {T_['fps']:.0f} frames/s")
    _keyframes(r, T_)
    with st.expander("Watch the clip"):
        st.video(path, start_time=int(offset) if src != "Upload a video" else 0)


def _timeline(r: dict, T_: dict, offset: float) -> None:
    t = T_["t"] + offset
    f = go.Figure()
    f.add_scatter(x=t, y=r["knee"], name="knee angle", line=dict(color=T.C["teal"], width=2.4))
    if r["valid"]:
        for a, b, name, col in ((r["i_start"], r["i_stand"], "stand up", T.C["blue_soft"]), (r["i_stand"], r["i_lastup"], "walk + turn", T.C["teal_soft"]),
                                (r["i_lastup"], r["i_end"], "sit down", T.C["blue_soft"])):
            f.add_vrect(x0=t[a], x1=t[b], fillcolor=col, opacity=.8, line_width=0, layer="below",
                        **({"annotation_text": name, "annotation_position": "top left", "annotation_font": dict(size=10, color=T.C["muted"])} if name == "walk + turn" else {}))
        for tt in r["turns_at"]:
            f.add_vline(x=tt + offset, line=dict(color=T.C["amber"], dash="dot"))
        f.add_annotation(x=t[r["i_end"]], y=r["seated_deg"], text=f"{r['tug_s']:.1f} s", showarrow=False, yshift=-14, font=dict(color=T.C["ink"], size=12))
    f.update_layout(title="Knee angle: low = seated, high = standing", xaxis_title="video time (s) · dotted lines = turns", yaxis_title="degrees")
    T.fig(f, 330)


def _keyframes(r: dict, T_: dict) -> None:
    frames = T_["frames"]
    if not frames:
        return
    ks = sorted(frames)
    want = [("Seated", r["i_start"]), ("Standing", r["i_stand"] + 2), ("Turning", int(np.searchsorted(T_["t"], r["turns_at"][0])) if r["turns_at"] else r["i_stand"] + 20),
            ("Seated again", r["i_end"])]
    cols = st.columns(4)
    h = T_["size"][1]
    for col, (name, i) in zip(cols, want):
        k = min(ks, key=lambda x: abs(x - i))
        img = pose.draw(frames[k], T_["landmarks"][k], 360 / h)
        col.image(img, caption=f"{name} · {T_['t'][k]:.1f} s", use_container_width=True)
