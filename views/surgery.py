from __future__ import annotations

import json
import tempfile
import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import theme as T
from projects.surgery import model as M
from projects.surgery import simulate as SIM

PCOL = ["#93a9b1", "#0f8b8d", "#c98a12", "#2f6fde", "#7357c9", "#d64550", "#23966a"]


def _res(tag: str) -> dict:
    p = M.OUT / f"{tag}_results.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_resource(show_spinner=False)
def _lstm(tag: str):
    return M.PhaseLSTM.load(M.OUT / f"{tag}_lstm.pt")


@st.cache_resource(show_spinner=False)
def _demo_video():
    r = _res("demo")
    return SIM.video(1000 + r.get("train_videos", 12))  # first held-out video


def render() -> None:
    real = (M.OUT / "cholec80_lstm.pt").exists()
    T.header("01 · Surgical AI", "Surgery Phase Recognizer",
             "Watches operation video and labels which of the 7 steps of a gallbladder removal is happening, second by second. A CNN reads "
             "each frame; an LSTM remembers what came before, so it can tell apart steps that look alike.",
             ["PyTorch", "ResNet-18 (CNN)", "LSTM", "OpenCV", "Cholec80 phases"])
    if not real:
        T.warn("Running on simulated footage. Real labelled surgery video (Cholec80) is free for research but needs a signed request to the "
               "CAMMA lab, University of Strasbourg. The code is ready for it (one command, see Method). Until then, the demo uses drawn stand-in "
               "video with the same 7 phases, to show the pipeline works. It is not surgery, and these scores say nothing about real operations.")
    if not _res("demo"):
        st.error("Run  python -m projects.surgery.model --demo  first.")
        return
    t_live, t_res, t_up, t_how = st.tabs(["Live demo", "Results", "Your video", "Method"])
    with t_live:
        _live()
    with t_res:
        _results("cholec80" if real else "demo")
    with t_up:
        _upload(real)
    with t_how:
        st.markdown(M.__doc__ + "\n\n" + SIM.__doc__)
        st.code("python -m projects.surgery.model --cholec80 /path/to/cholec80   # 40 train / 40 test videos, 1 frame per second", language="bash")


def _ribbon(y: np.ndarray | None, rows: dict, upto: int | None = None) -> go.Figure:
    f = go.Figure()
    names = list(rows)
    for r, name in enumerate(names):
        seq = rows[name][: upto] if upto else rows[name]
        starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
        ends = np.r_[starts[1:], len(seq)]
        for s, e in zip(starts, ends):
            ph = int(seq[s])
            f.add_bar(x=[e - s], y=[name], base=[s], orientation="h", marker_color=PCOL[ph], showlegend=False,
                      hovertemplate=f"{SIM.PHASES[ph]}<br>{s}–{e} s<extra></extra>", width=.7)
    for ph, nm in enumerate(SIM.PHASES):
        f.add_bar(x=[None], y=[names[0]], marker_color=PCOL[ph], name=nm)
    total = len(next(iter(rows.values())))
    f.update_layout(barmode="overlay", xaxis=dict(range=[0, total], title="seconds"), yaxis=dict(autorange="reversed"),
                    legend=dict(y=-.62), bargap=.2, margin=dict(b=20))
    return f


def _live() -> None:
    frames, y = _demo_video()
    ex = np.load(M.OUT / "demo_example.npz")
    probs, frame_pred = ex["lstm"], ex["frame"]
    lstm_pred = probs.argmax(1)
    n = len(y)
    st.markdown('<div class="ml-muted">A held-out simulated operation the model never saw. Press play to watch it label each second as it arrives '
                '(it only uses the past, like it would in a real theatre).</div>', unsafe_allow_html=True)
    c0, c1 = st.columns([1, 4])
    play = c0.button("▶ Play", type="primary")
    pos = c1.slider("Second", 0, n - 1, st.session_state.get("surg_pos", 0), label_visibility="collapsed")
    view = st.empty()

    def show(i: int) -> None:
        with view.container():
            a, b = st.columns([1, 2.2])
            a.image(frames[i], caption=f"t = {i} s", use_container_width=True)
            ph = int(lstm_pred[i])
            ok = ph == y[i]
            b.markdown(f'<div class="ml-eyebrow">Now</div><div style="font-size:1.5rem;font-weight:700;color:{PCOL[ph]}">{SIM.PHASES[ph]}</div>'
                       f'<div class="ml-muted">confidence {probs[i, ph]:.0%} · {T.badge("matches label" if ok else "label: " + SIM.PHASES[y[i]], "green" if ok else "red")}</div>',
                       unsafe_allow_html=True)
            f = go.Figure(go.Bar(x=SIM.PHASES, y=probs[i], marker_color=PCOL))
            f.update_layout(yaxis_range=[0, 1], yaxis_tickformat=".0%", margin=dict(t=10), xaxis_tickangle=-25)
            f.update_layout(template="medlab", height=210)
            b.plotly_chart(f, use_container_width=True, config={"displayModeBar": False}, key=f"surg_p_{i}")
            T.fig(_ribbon(y, {"Labels": y, "CNN only": frame_pred, "CNN + LSTM": lstm_pred}, upto=i + 1), 290, key=f"surg_r_{i}")

    if play:
        for i in range(pos, n, 4):
            show(i)
            time.sleep(0.06)
        st.session_state["surg_pos"] = n - 1
    else:
        show(pos)


def _results(tag: str) -> None:
    r = _res(tag)
    a, b = r["Per-frame CNN (no memory)"], r["CNN + LSTM (causal)"]
    T.cards([T.card("Frame accuracy, CNN only", f"{a['accuracy']:.0%}", f"macro-F1 {a['macro_f1']:.2f}"),
             T.card("Frame accuracy, CNN + LSTM", f"{b['accuracy']:.0%}", f"macro-F1 {b['macro_f1']:.2f}", "teal"),
             T.card("Test videos", f"{r['test_videos']}", f"{r['test_frames']:,} seconds of video"),
             T.card("Data", "Cholec80" if tag == "cholec80" else "Simulated", "real surgery" if tag == "cholec80" else "pipeline test only", "" if tag == "cholec80" else "amber")])
    f = go.Figure()
    f.add_bar(x=SIM.PHASES, y=list(a["per_phase_f1"].values()), name="CNN only", marker_color=T.C["line2"])
    f.add_bar(x=SIM.PHASES, y=list(b["per_phase_f1"].values()), name="CNN + LSTM", marker_color=T.C["teal"])
    f.update_layout(barmode="group", title="F1 score per phase", yaxis_range=[0, 1.05], xaxis_tickangle=-20)
    T.fig(f, 340)
    worst = min(a["per_phase_f1"], key=a["per_phase_f1"].get)
    T.note(f"Where memory helped most: {worst} (F1 {a['per_phase_f1'][worst]:.2f} → {b['per_phase_f1'][worst]:.2f}). When the hook briefly leaves the view, "
           "a single frame of dissection looks like preparation; the LSTM remembers the hook was just there. "
           + ("The simulated footage is far easier than real surgery, so these scores only show the pipeline works. " if tag == "demo" else "")
           + "Published models on real Cholec80 reach roughly 85–90% frame accuracy; matching that on real video is the real test.")


def _upload(real: bool) -> None:
    if not real:
        st.info("Uploading real footage is switched off until the model is trained on real surgery (Cholec80). A model trained on drawings would "
                "give confident nonsense on real video, so it's better not to show any result.")
        return
    f = st.file_uploader("Laparoscopic video", type=["mp4", "mov", "avi", "mkv"])
    if not f:
        return
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.write(f.getvalue())
    tmp.close()
    with st.spinner("Reading 1 frame per second…"):
        frames, ts = M.video_frames(tmp.name)
        p = _lstm("cholec80").predict(M.features(frames))
    T.fig(_ribbon(None, {"Predicted": p.argmax(1)}), 200)
