"""MedLab's look: clean clinical white, one calm teal, lots of air. Shared by every page."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

C = {
    "bg": "#f7fafb", "card": "#ffffff", "line": "#e2eaed", "line2": "#cfdde1", "ink": "#14303a", "muted": "#5d7882", "faint": "#93a9b1",
    "teal": "#0f8b8d", "teal_soft": "#e4f3f3", "blue": "#2f6fde", "blue_soft": "#e8effc", "green": "#23966a", "green_soft": "#e3f4ec",
    "amber": "#c98a12", "amber_soft": "#fbf2df", "red": "#d64550", "red_soft": "#fbe8e9", "violet": "#7357c9",
}
SERIES = [C["teal"], C["blue"], C["amber"], C["violet"], C["red"], C["green"], "#5d7882"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');
html, body, [data-testid="stAppViewContainer"], .stMarkdown, button, input, textarea, select {{ font-family: 'Inter', system-ui, sans-serif; }}
[data-testid="stAppViewContainer"] {{ background: {C['bg']}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: #ffffff; border-right: 1px solid {C['line']}; }}
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
h1, h2, h3 {{ color: {C['ink']}; letter-spacing: -0.01em; }}
.ml-eyebrow {{ font-size: .72rem; font-weight: 600; letter-spacing: .14em; text-transform: uppercase; color: {C['teal']}; }}
.ml-title {{ font-size: 2.1rem; font-weight: 700; color: {C['ink']}; margin: 4px 0 6px; letter-spacing: -0.02em; line-height: 1.15; }}
.ml-sub {{ color: {C['muted']}; font-size: 1.0rem; line-height: 1.55; max-width: 780px; }}
.ml-chips {{ margin: 12px 0 4px; display: flex; flex-wrap: wrap; gap: 6px; }}
.ml-chip {{ font-size: .74rem; color: {C['muted']}; background: #fff; border: 1px solid {C['line']}; border-radius: 999px; padding: 3px 10px; }}
.ml-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 8px 0 14px; }}
.ml-card {{ background: #fff; border: 1px solid {C['line']}; border-radius: 14px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(20,48,58,.04); }}
.ml-card .l {{ font-size: .74rem; color: {C['muted']}; font-weight: 500; }}
.ml-card .v {{ font-size: 1.55rem; font-weight: 650; color: {C['ink']}; margin-top: 4px; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.ml-card .d {{ font-size: .78rem; color: {C['muted']}; margin-top: 2px; }}
.ml-card.teal {{ background: {C['teal_soft']}; border-color: #c4e5e5; }} .ml-card.teal .v {{ color: {C['teal']}; }}
.ml-card.red {{ background: {C['red_soft']}; border-color: #f3c9cc; }} .ml-card.red .v {{ color: {C['red']}; }}
.ml-card.green {{ background: {C['green_soft']}; border-color: #c3e6d6; }} .ml-card.green .v {{ color: {C['green']}; }}
.ml-card.amber {{ background: {C['amber_soft']}; border-color: #f0dcae; }} .ml-card.amber .v {{ color: {C['amber']}; }}
.ml-note {{ border-left: 3px solid {C['teal']}; background: #fff; border-radius: 0 10px 10px 0; padding: 10px 14px; color: {C['ink']}; font-size: .9rem; margin: 8px 0 12px; line-height: 1.5; }}
.ml-warn {{ border: 1px solid #f0dcae; background: {C['amber_soft']}; border-radius: 12px; padding: 10px 14px; color: #6b4b06; font-size: .86rem; margin: 6px 0 14px; line-height: 1.5; }}
.ml-badge {{ display: inline-block; font-size: .72rem; font-weight: 600; border-radius: 999px; padding: 2px 9px; }}
.ml-badge.teal {{ background: {C['teal_soft']}; color: {C['teal']}; }} .ml-badge.red {{ background: {C['red_soft']}; color: {C['red']}; }}
.ml-badge.green {{ background: {C['green_soft']}; color: {C['green']}; }} .ml-badge.amber {{ background: {C['amber_soft']}; color: {C['amber']}; }}
.ml-badge.grey {{ background: #eef2f4; color: {C['muted']}; }}
.ml-panel {{ background: #fff; border: 1px solid {C['line']}; border-radius: 14px; padding: 16px 18px; margin-bottom: 12px; }}
.ml-panel h4 {{ margin: 0 0 6px; font-size: 1.02rem; color: {C['ink']}; }}
.ml-muted {{ color: {C['muted']}; font-size: .86rem; }}
.ml-mono {{ font-family: 'JetBrains Mono', monospace; font-size: .85em; }}
.ml-app {{ display: block; text-decoration: none !important; background: #fff; border: 1px solid {C['line']}; border-radius: 16px; padding: 18px 18px 16px;
           transition: border-color .15s, box-shadow .15s, transform .15s; min-height: 150px; }}
a.ml-app:hover {{ border-color: {C['teal']}; box-shadow: 0 6px 20px rgba(15,139,141,.10); transform: translateY(-1px); }}
.ml-app span {{ display: block; }}
.ml-app .i {{ width: 36px; height: 36px; border-radius: 10px; background: {C['teal_soft']}; color: {C['teal']}; font-weight: 700; font-size: .85rem;
              display: flex !important; align-items: center; justify-content: center; margin-bottom: 12px; }}
.ml-app .t {{ font-size: 1.05rem; font-weight: 650; color: {C['ink']}; }}
.ml-app .s {{ font-size: .86rem; color: {C['muted']}; margin-top: 4px; line-height: 1.45; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {C['line']}; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 550; color: {C['muted']}; }}
.stTabs [aria-selected="true"] {{ color: {C['teal']} !important; }}
[data-testid="stDataFrame"] {{ border: 1px solid {C['line']}; border-radius: 12px; overflow: hidden; }}
[data-testid="stExpander"] {{ background: #fff; border-radius: 12px; }}
[data-testid="stFileUploaderDropzone"] {{ background: #fff; border: 1.5px dashed {C['line2']}; border-radius: 14px; }}
</style>
"""

pio.templates["medlab"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, system-ui, sans-serif", color=C["ink"], size=12),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", colorway=SERIES,
    title=dict(font=dict(size=14, color=C["ink"]), x=0, xanchor="left", y=.97),
    xaxis=dict(gridcolor="#eef3f5", linecolor=C["line2"], zerolinecolor=C["line2"], tickfont=dict(color=C["muted"])),
    yaxis=dict(gridcolor="#eef3f5", linecolor=C["line2"], zerolinecolor=C["line2"], tickfont=dict(color=C["muted"])),
    legend=dict(orientation="h", y=-0.16, yanchor="top", x=0, font=dict(color=C["muted"])),
    margin=dict(l=10, r=10, t=44, b=10), hoverlabel=dict(bgcolor="#ffffff", bordercolor=C["line2"], font=dict(color=C["ink"])),
))


def e(s) -> str:
    return html.escape(str(s))


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(eyebrow: str, title: str, sub: str, stack: list[str] | None = None) -> None:
    chips = "".join(f'<span class="ml-chip">{e(s)}</span>' for s in stack or [])
    st.markdown(f'<div class="ml-eyebrow">{e(eyebrow)}</div><div class="ml-title">{e(title)}</div><div class="ml-sub">{e(sub)}</div>'
                f'<div class="ml-chips">{chips}</div>', unsafe_allow_html=True)


def card(label: str, value: str, delta: str = "", tone: str = "") -> str:
    return f'<div class="ml-card {tone}"><div class="l">{e(label)}</div><div class="v">{e(value)}</div><div class="d">{e(delta)}</div></div>'


def cards(items: list[str]) -> None:
    st.markdown(f'<div class="ml-grid">{"".join(items)}</div>', unsafe_allow_html=True)


def badge(text: str, tone: str = "teal") -> str:
    return f'<span class="ml-badge {tone}">{e(text)}</span>'


def note(text: str) -> None:
    st.markdown(f'<div class="ml-note">{e(text)}</div>', unsafe_allow_html=True)


def warn(text: str) -> None:
    st.markdown(f'<div class="ml-warn">{e(text)}</div>', unsafe_allow_html=True)


def fig(f: go.Figure, height: int = 340, key: str | None = None) -> None:
    f.update_layout(template="medlab", height=height)
    st.plotly_chart(f, use_container_width=True, config={"displayModeBar": False}, key=key)
