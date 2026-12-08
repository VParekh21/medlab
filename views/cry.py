from __future__ import annotations

import json

import librosa
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import theme as T
from projects.cry import model as M

COLORS = {"hungry": T.C["amber"], "tired": T.C["violet"], "pain": T.C["red"], "burping": T.C["blue"], "discomfort": T.C["teal"]}


def _results() -> dict:
    p = M.OUT / "results.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_resource(show_spinner=False)
def _cnn():
    return M.load_model()


@st.cache_resource(show_spinner=False)
def _ast_clf():
    import joblib

    p = M.OUT / "ast_clf.joblib"
    return joblib.load(p) if p.exists() else None


def render() -> None:
    T.header("02 · Infant care", "Baby Cry Translator",
             "Record or upload a baby crying. It turns the sound into a spectrogram (a picture of pitch over time) and estimates "
             "whether the baby is hungry, tired, in pain, needs to burp, or is uncomfortable.",
             ["librosa", "log-mel spectrograms", "PyTorch CNN", "Audio Spectrogram Transformer", "Donate-a-Cry corpus"])
    res = _results()
    best = max(res.get("models", {}).items(), key=lambda kv: kv[1]["balanced_accuracy"], default=(None, None))
    if best[1]:
        T.warn(f"Honest result: tested properly, the best model gets the reason right {best[1]['balanced_accuracy']:.0%} of the time on average "
               f"across the five reasons, where guessing gets 20%. Treat the answer as a hint, not a translation. Parents usually know best, "
               "and a cry with fever, breathing trouble or that won't settle needs a doctor.")
    if not (M.OUT / "model.pt").exists():
        st.error("Model not trained yet. Run:  python -m projects.cry.model")
        return
    t_listen, t_eval, t_how = st.tabs(["Listen", "How well does it work?", "Method"])
    with t_listen:
        _listen()
    with t_eval:
        _evaluation(res)
    with t_how:
        st.markdown(M.__doc__)
        T.note("Why it's hard: parents tagged the clips themselves after the fact, the same baby can appear many times, and 'hungry' makes up 84% of "
               "the data. Many online demos on this dataset report about 90% accuracy, but that's close to the 84% you get by always answering 'hungry'. "
               "The fair measure is balanced accuracy, which counts each reason equally.")


def _listen() -> None:
    src = st.radio("Audio", ["Example from the dataset", "Record", "Upload"], horizontal=True, label_visibility="collapsed")
    y, truth = None, None
    if src == "Record":
        a = st.audio_input("Record 5–10 seconds of crying")
        y = M.load(a.getvalue()) if a else None
    elif src == "Upload":
        f = st.file_uploader("Audio file", type=["wav", "mp3", "m4a", "ogg", "flac", "webm"])
        y = M.load(f.getvalue()) if f else None
    else:
        cl = M.clips()
        lab = st.selectbox("Pick a labelled clip", M.LABELS, format_func=lambda s: f"a clip tagged “{s}”")
        options = [p for p, l_ in cl if l_ == lab]
        if not options:
            st.info("No example clips here. Choose Record or Upload instead.")
            return
        i = st.slider("Clip", 1, len(options), 1) if len(options) > 1 else 1
        path = options[i - 1]
        y, truth = M.load(path), lab
        st.audio(str(path))
        st.caption("Heads-up: the live model learned from these same clips, so it looks better on them than it would on a new baby. "
                   "The fair, cross-validated numbers are in “How well does it work?”.")
    if y is None or len(y) < M.SR * 0.5:
        st.markdown('<div class="ml-muted">At least a second of audio, recorded close to the baby, with little background noise.</div>', unsafe_allow_html=True)
        return
    with st.spinner("Listening…"):
        out = M.classify(_cnn(), y)
        clf = _ast_clf()
        top_sounds = []
        if clf is not None:
            from projects.cry import pretrained as P

            probs = clf.predict_proba(P.embed(y)[None])[0]
            ast_probs = dict(zip([M.LABELS[c] for c in clf.classes_], probs.tolist()))
            top_sounds = P.audioset_top(y)
    c1, c2 = st.columns([1.1, 1])
    with c1:
        use = ast_probs if clf is not None else out["probs"]
        guess = max(use, key=use.get)
        cry_like = any("cry" in s.lower() or "baby" in s.lower() for s, _ in top_sounds) if top_sounds else True
        if not cry_like:
            T.warn("This doesn't sound like a baby crying to the AudioSet model (it hears: " + ", ".join(s for s, _ in top_sounds) + "). The estimate below may be meaningless.")
        T.cards([T.card("Best guess", guess.title(), f"{use[guess]:.0%} · " + ("transformer model" if clf is not None else "CNN"), "teal"),
                 T.card("Tagged as", truth.title() if truth else "—", "by the parent" if truth else "")])
        T.note(M.ADVICE[guess])
        f = go.Figure()
        order = M.LABELS
        f.add_bar(y=order, x=[use[k] for k in order], orientation="h", marker_color=[COLORS[k] for k in order], name="transformer" if clf is not None else "CNN",
                  text=[f"{use[k]:.0%}" for k in order], textposition="outside")
        if clf is not None:
            f.add_scatter(y=order, x=[out["probs"][k] for k in order], mode="markers", name="spectrogram CNN", marker=dict(symbol="line-ns-open", size=18, color=T.C["ink"]))
        f.update_layout(title="How likely each reason is", xaxis_range=[0, 1.1], xaxis_tickformat=".0%", showlegend=clf is not None)
        T.fig(f, 280)
        if top_sounds:
            st.caption("AudioSet hears: " + " · ".join(f"{s} {p:.0%}" for s, p in top_sounds))
    with c2:
        S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=M.SR, n_mels=64, fmax=8000), ref=np.max)
        f = go.Figure(go.Heatmap(z=S, x=np.arange(S.shape[1]) * 512 / M.SR, colorscale=[[0, "#ffffff"], [.5, "#7fc8c9"], [1, "#0b4f57"]], showscale=False))
        f.update_layout(title="Spectrogram: what the model sees", xaxis_title="seconds", yaxis_title="pitch band (low → high)")
        T.fig(f, 260)
        tl = out["timeline"]
        f = go.Figure()
        for k, lab in enumerate(M.LABELS):
            f.add_scatter(x=out["seconds"], y=tl[:, k], stackgroup="one", name=lab, line=dict(width=0.5, color=COLORS[lab]))
        f.update_layout(title="CNN, second by second", yaxis_tickformat=".0%", xaxis_title="seconds")
        T.fig(f, 240)


def _evaluation(res: dict) -> None:
    if not res:
        st.info("Run  python -m projects.cry.model  to evaluate.")
        return
    rows = []
    for name, m in res["models"].items():
        rows.append({"model": name, "balanced accuracy": f"{m['balanced_accuracy']:.0%}", "macro-F1": f"{m['macro_f1']:.2f}", "plain accuracy": f"{m['accuracy']:.0%}",
                     **{f"{lab} recall": f"{m['recall'][lab]:.0%}" for lab in M.LABELS}})
    st.dataframe(rows, hide_index=True, width="stretch")
    counts = res["counts"]
    T.cards([T.card("Recordings", f"{res['n']}", "Donate-a-Cry corpus"), *[T.card(k.title(), f"{v}", "clips") for k, v in counts.items()]])
    best_name, best = max(res["models"].items(), key=lambda kv: kv[1]["balanced_accuracy"])
    cm = np.array(best["confusion"], float)
    cmn = cm / cm.sum(1, keepdims=True)
    f = go.Figure(go.Heatmap(z=cmn, x=M.LABELS, y=M.LABELS, colorscale=[[0, "#ffffff"], [1, T.C["teal"]]], showscale=False,
                             text=cm.astype(int), texttemplate="%{text}", hovertemplate="tagged %{y}, predicted %{x}: %{text}<extra></extra>"))
    f.update_layout(title=f"Confusion matrix: {best_name} (rows = what the parent tagged)", yaxis_autorange="reversed", xaxis_title="predicted")
    T.fig(f, 360)
    T.note("All numbers are 5-fold cross-validated: every clip is scored by a model that never heard it. Plain accuracy is shown to make the point: "
           "'always hungry' wins on it while knowing nothing.")
