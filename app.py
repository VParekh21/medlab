"""MedLab: five health + AI projects in one app.  Run:  streamlit run app.py"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="MedLab", page_icon="🩺", layout="wide", initial_sidebar_state="expanded")

from core import theme as T  # noqa: E402

T.inject()

APPS = [
    ("surgery", "01", "Surgery Phase Recognizer", "Watches operation video and labels which step of the surgery is happening, live.", ":material/monitor_heart:"),
    ("cry", "02", "Baby Cry Translator", "Listens to a cry and estimates whether the baby is hungry, tired, in pain or needs to burp.", ":material/child_care:"),
    ("pills", "03", "Pill Identifier", "Photograph a loose pill and find the closest matches in the US National Library of Medicine's pill images.", ":material/medication:"),
    ("tug", "04", "Fall-Risk Walk Test", "Film someone stand up and walk: it times the CDC's Timed Up and Go test and flags unsteady movement.", ":material/directions_walk:"),
    ("trials", "05", "Clinical Trial Matcher", "Describe a condition and find recruiting clinical trials, with each eligibility rule explained in plain English.", ":material/clinical_notes:"),
]


def home() -> None:
    T.header("MedLab", "Five health + AI projects, tested honestly.",
             "Real public data (US National Library of Medicine, CDC, ClinicalTrials.gov), real models (ResNet + LSTM, an audio transformer, "
             "DINOv2, MediaPipe Pose, Claude), and a clear note on every page about what each one can and can't do.",
             ["Python", "PyTorch", "librosa", "MediaPipe", "OpenCV", "DINOv2", "sentence-transformers", "Claude"])
    T.warn("Educational research projects, not medical devices. Nothing here is a diagnosis or medical advice. "
           "In an emergency in India call 112 (or 108 for an ambulance).")
    cols = st.columns(3)
    for i, (slug, n, title, sub, _) in enumerate(APPS):
        with cols[i % 3]:
            st.markdown(f'<a class="ml-app" href="{slug}" target="_self"><span class="i">{n}</span><span class="t">{T.e(title)}</span>'
                        f'<span class="s">{T.e(sub)}</span></a>', unsafe_allow_html=True)
            st.write("")
    with cols[2]:
        st.markdown('<div class="ml-app" style="border-style:dashed;background:transparent"><span class="i">i</span><span class="t">How to use</span>'
                    '<span class="s">Open a project, then try its built-in example before using your own file. Each project shows its test results, including the ones that didn\'t work. Nothing you upload is shared with other visitors.</span></div>',
                    unsafe_allow_html=True)


def page(slug: str):
    def run():
        import importlib

        importlib.import_module(f"views.{slug}").render()

    run.__name__ = f"view_{slug}"
    return run


nav = st.navigation(
    {"": [st.Page(home, title="Home", icon=":material/home:", url_path="home", default=True)],
     "Projects": [st.Page(page(s), title=t, icon=ic, url_path=s) for s, _, t, _, ic in APPS]},
)
with st.sidebar:
    st.markdown('<div class="ml-eyebrow" style="margin:4px 0 2px">MedLab</div><div class="ml-muted" style="font-size:.8rem">'
                'Research demos. Not a medical device.</div>', unsafe_allow_html=True)
nav.run()
