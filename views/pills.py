from __future__ import annotations

import json

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from core import theme as T
from projects.pills import search as S


@st.cache_resource(show_spinner=False)
def _index() -> dict:
    return S.load_index()


def _results() -> dict:
    p = S.DIR / "results.json"
    return json.loads(p.read_text()) if p.exists() else {}


def render() -> None:
    T.header("03 · Medication safety", "Pill Identifier",
             "Snap a photo of a loose pill. A pretrained vision model turns it into a fingerprint and finds the closest of "
             "300 medicines in the US National Library of Medicine's pill image collection.",
             ["PyTorch", "DINOv2 (pretrained)", "cosine similarity search", "NLM C3PI images"])
    T.warn("Never take, give or stop a medicine because of this tool. It shows look-alikes, and many different drugs look the same. "
           "Confirm with a pharmacist, the original pack, or a poison information centre (India: AIIMS 1800-116-117).")
    if not (S.DIR / "library.csv").exists():
        st.error("Pill library not downloaded yet. Run:  python -m projects.pills.fetch --drugs 300  then  python -m projects.pills.search")
        return
    with st.spinner("Loading the pill library…"):
        idx = _index()
    t_id, t_acc, t_lib, t_how = st.tabs(["Identify", "How accurate is it?", "Library", "Method"])
    with t_id:
        _identify(idx)
    with t_acc:
        _accuracy()
    with t_lib:
        _library(idx)
    with t_how:
        st.markdown(S.__doc__)
        T.note("The library covers 300 US medicines (a random sample of the ones NLM photographed both ways), so a pill outside it can only "
               "return look-alikes. Imprint codes (the letters and numbers stamped on a pill) are the strongest real-world clue and are the next thing to add: "
               "read them with OCR and filter by them before comparing pictures.")


def _identify(idx: dict) -> None:
    lib = S.library()
    test = lib[lib["split"] == "test"].reset_index(drop=True)
    src = st.radio("Photo", ["Try a test photo", "Upload", "Camera"], horizontal=True, label_visibility="collapsed")
    truth = None
    im = None
    if src == "Upload":
        f = st.file_uploader("Pill photo", type=["jpg", "jpeg", "png", "webp", "heic"])
        im = Image.open(f) if f else None
    elif src == "Camera":
        f = st.camera_input("Put the pill on a plain, contrasting surface")
        im = Image.open(f) if f else None
    else:
        i = st.number_input("Test photo #", 0, len(test) - 1, st.session_state.get("pill_i", 17), help="Phone-style photos NLM took for its 2016 challenge. Never used for building the index.")
        st.session_state["pill_i"] = int(i)
        row = test.iloc[int(i)]
        im = Image.open(S.DIR / row["file"])
        truth = row["ndc"]
    if im is None:
        st.markdown('<div class="ml-muted">Tip: one pill, flat on a plain surface, filling about a third of the frame, in good light.</div>', unsafe_allow_html=True)
        return
    with st.spinner("Comparing with 300 medicines…"):
        res = S.search(idx, im, k=5)
    c1, c2 = st.columns([1, 2.4])
    with c1:
        st.image(im, caption="Your photo", use_container_width=True)
        st.image(S.crop(im), caption="What the model looks at (auto-cropped)", use_container_width=True)
    with c2:
        top = res.iloc[0]
        strong = top["similarity"] >= 1.0  # calibrated on the test photos: #1 was right 94% of the time above this, ~78% below
        head = T.badge("strong match · #1 right 94% of the time in testing" if strong else "uncertain · #1 right ~78% of the time, check all five",
                       "green" if strong else "amber")
        if truth is not None:
            rank = res.index[res["ndc"] == truth]
            head += " " + (T.badge(f"correct pill is #{rank[0] + 1}", "green") if len(rank) else T.badge("correct pill not in top 5", "red"))
            head += f' <span class="ml-muted">· actually: {T.e(lib.loc[lib["ndc"] == truth, "name"].iloc[0])}</span>'
        st.markdown(head, unsafe_allow_html=True)
        for j, r in res.iterrows():
            a, b = st.columns([1, 3.2])
            a.image(Image.open(S.DIR / r["file"]), use_container_width=True)
            b.markdown(f'<div style="padding-top:6px"><div class="ml-muted ml-mono">#{j + 1} · NDC {r["ndc"]}</div>'
                       f'<div style="font-weight:650;font-size:1.02rem">{T.e(r["name"].title())}</div>'
                       f'<div class="ml-muted">score {r["similarity"]:.2f} · shape {r["shape"]:.2f} · colour {r["color"]:.2f}</div></div>', unsafe_allow_html=True)
            b.progress(float(np.clip((r["similarity"] - 0.5) / 0.7, 0, 1)))


def _accuracy() -> None:
    r = _results()
    if not r:
        st.info("Run  python -m projects.pills.search  to measure accuracy.")
        return
    T.cards([T.card("Right pill ranked #1", f"{r['top1']:.0%}", f"{r['n']} test photos · {r['drugs']} medicines", "teal"),
             T.card("Right pill in top 5", f"{r['top5']:.0%}", "what the app shows"),
             T.card("Right pill in top 10", f"{r['top10']:.0%}"),
             T.card("Random guessing, top 5", f"{5 / r['drugs']:.1%}", "for comparison")])
    ranks = np.minimum(np.array(r["ranks"]), 21)
    f = go.Figure(go.Histogram(x=ranks, xbins=dict(start=.5, end=21.5, size=1), marker_color=T.C["teal"]))
    f.update_layout(title="Where the correct pill landed (21 = below 20th)", xaxis_title="rank of the correct medicine", yaxis_title="test photos", bargap=.15)
    T.fig(f, 300)
    steps = []
    nc = S.DIR / "results_nocrop.json"
    if nc.exists():
        n = json.loads(nc.read_text())
        steps.append(("Shape model on the whole photo", n["top1"], n["top5"]))
    if "shape_only" in r:
        steps.append(("+ crop to the pill first", r["shape_only"]["top1"], r["shape_only"]["top5"]))
    steps.append(("+ colour fingerprint", r["top1"], r["top5"]))
    f2 = go.Figure()
    f2.add_bar(x=[s_[0] for s_ in steps], y=[s_[1] for s_ in steps], name="right pill #1", marker_color=T.C["teal"], text=[f"{s_[1]:.0%}" for s_ in steps], textposition="outside")
    f2.add_bar(x=[s_[0] for s_ in steps], y=[s_[2] for s_ in steps], name="in top 5", marker_color="#9fd3d4", text=[f"{s_[2]:.0%}" for s_ in steps], textposition="outside")
    f2.update_layout(barmode="group", title="What each change added", yaxis_range=[0, 1.12], yaxis_tickformat=".0%")
    T.fig(f2, 300)
    if "chosen_weights" in r:
        T.note(f"The colour weight was picked on half the medicines and scored on the other half (then swapped); both halves chose "
               f"{' and '.join(str(w) for w in r['chosen_weights'])}, so the result isn't tuned to the test photos.")
    T.note("Test photos come from NLM's Pill Image Recognition Challenge: real pills shot on varied backgrounds and lighting, then matched against "
           "clean reference photos. Back-side photos are included, so pills with a blank back are genuinely hard.")


def _library(idx: dict) -> None:
    g = idx["gallery"]
    q = st.text_input("Search by name", placeholder="e.g. metformin, atorvastatin")
    show = g[g["name"].str.contains(q, case=False, na=False)] if q else g.sample(min(24, len(g)), random_state=1)
    st.caption(f"{g['ndc'].nunique()} medicines · showing {min(len(show), 24)}")
    cols = st.columns(6)
    for k, (_, r) in enumerate(show.head(24).iterrows()):
        with cols[k % 6]:
            st.image(Image.open(S.DIR / r["file"]), use_container_width=True)
            st.caption(r["name"].title()[:60])
