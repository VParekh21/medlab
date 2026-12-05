from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from core import llm
from core import theme as T
from projects.trials import api, match

EXAMPLE = {"cond": "type 2 diabetes", "age": 58, "sex": "female", "country": "India",
           "desc": "Diagnosed 6 years ago, on metformin twice a day. Last HbA1c 8.4%. Mild high blood pressure, on amlodipine. "
                   "No kidney disease. Not pregnant. BMI about 31."}
TONE = {"meets": "green", "mentioned": "teal", "unknown": "grey", "fails": "red", "may exclude": "amber"}


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def _search(cond: str, country: str) -> list[dict]:
    return api.search(cond, country, n=80)


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=64)
def _explain(p: dict, trial: dict) -> dict:
    return match.explain(match.Patient(**p), trial)


def render() -> None:
    T.header("05 · Clinical research", "Clinical Trial Matcher",
             "Describe a patient's condition and it finds recruiting trials on ClinicalTrials.gov, ranks them by how well the trial "
             "fits the description, then goes through the eligibility rules one by one in plain English.",
             ["ClinicalTrials.gov API v2", "sentence-transformers", "Claude" if llm.available() else "Claude (add a key) · rule-based now"])
    T.warn("Only the condition and country are sent to ClinicalTrials.gov. The description is sent to Claude only when an API key is set. "
           "Don't enter names, phone numbers or other identifying details. Only the study team can confirm eligibility.")
    if st.button("Fill in an example patient", type="secondary"):
        for k, v in EXAMPLE.items():
            st.session_state[f"tm_{k}"] = v
    with st.form("tm"):
        c1, c2, c3, c4 = st.columns([2.2, .8, 1, 1.2])
        cond = c1.text_input("Condition", key="tm_cond", placeholder="e.g. type 2 diabetes, asthma, breast cancer")
        age = c2.number_input("Age", 0, 110, key="tm_age", placeholder="—", **({} if "tm_age" in st.session_state else {"value": None}))
        sex = c3.selectbox("Sex", ["unknown", "female", "male"], key="tm_sex")
        country = c4.text_input("Country (for nearby sites)", key="tm_country", placeholder="India")
        desc = st.text_area("Details (diagnosis, treatments so far, other conditions, test results)", key="tm_desc", height=110)
        go_ = st.form_submit_button("Find trials", type="primary")
    if go_:
        st.session_state["tm_run"] = {"condition": cond.strip(), "age": float(age) if age is not None else None, "sex": sex,
                                      "country": country.strip(), "description": desc.strip()}
    p = st.session_state.get("tm_run")
    if not p:
        st.markdown('<div class="ml-muted">Fill in a condition and press <b>Find trials</b>.</div>', unsafe_allow_html=True)
        return
    if not p["condition"]:
        st.error("Add a condition first.")
        return
    with st.spinner("Searching ClinicalTrials.gov and ranking…"):
        try:
            trials = _search(p["condition"], p["country"])
        except Exception as ex:
            st.error(f"ClinicalTrials.gov didn't respond ({type(ex).__name__}). Try again in a minute.")
            return
        ranked = match.rank(match.Patient(**p), trials)
    if not ranked:
        st.info("No recruiting trials found. Try a broader condition name or leave the country empty.")
        return
    ok = [r for r in ranked if not r["blocked"]]
    T.cards([T.card("Recruiting trials found", f"{len(ranked)}", f"for “{p['condition']}”" + (f" in {p['country']}" if p["country"] else "")),
             T.card("Pass age and sex limits", f"{len(ok)}", "from each trial's structured fields", "teal"),
             T.card("Best text match", f"{ranked[0]['similarity']:.2f}", "cosine similarity, 0 to 1"),
             T.card("Explanations by", "Claude" if llm.available() else "Rule-based", "add ANTHROPIC_API_KEY for Claude" if not llm.available() else llm.MODEL)])
    t_list, t_chart = st.tabs(["Top matches", "How the ranking works"])
    with t_list:
        for i, r in enumerate(ranked[:12]):
            _trial(p, r, i)
    with t_chart:
        top = ranked[:20][::-1]
        f = go.Figure(go.Bar(x=[r["score"] for r in top], y=[f"{r['nct']} · {r['title'][:48]}" for r in top], orientation="h",
                             marker_color=[T.C["line2"] if r["blocked"] else T.C["teal"] for r in top]))
        f.update_layout(title="Match score (grey = fails age or sex limit, score × 0.3)", xaxis_title="score")
        T.fig(f, 560)
        st.markdown(match.__doc__)
        T.note("Step 1 uses the trial's own structured fields (minimum/maximum age, sex). Step 2 embeds the patient description and each trial "
               f"(title, conditions, summary, inclusion criteria) with {match.EMBED_MODEL.split('/')[-1]} and ranks by cosine similarity. "
               "Step 3 explains one trial at a time: Claude reads every criterion and marks it meets / fails / unknown using only what you wrote; "
               "without a key, a rule-based checker compares each criterion to your sentences and never claims a free-text criterion is met.")


def _trial(p: dict, r: dict, i: int) -> None:
    badges = []
    for c in r["checks"]:
        badges.append(T.badge(("✓ " if c["status"] == "meets" else "✕ " if c["status"] == "fails" else "? ") + c["criterion"], TONE[c["status"]]))
    badges.append(T.badge(r["phase"] if r["phase"] != "n/a" else r["type"].title(), "grey"))
    st.markdown(f'<div class="ml-panel"><div class="ml-muted ml-mono">#{i + 1} · <a href="{r["url"]}" target="_blank">{r["nct"]}</a> · match {r["score"]:.2f}</div>'
                f'<h4>{T.e(r["title"])}</h4><div class="ml-muted" style="margin-bottom:8px">{T.e(", ".join(r["conditions"][:4]))}'
                f'{" · " + T.e("; ".join(r["interventions"][:2])) if r["interventions"] else ""}</div>{" ".join(badges)}</div>', unsafe_allow_html=True)
    with st.expander(f"Explain eligibility for {r['nct']}"):
        st.caption(r["summary"][:600] + ("…" if len(r["summary"]) > 600 else ""))
        if st.button("Check each criterion", key=f"ex_{r['nct']}", type="primary"):
            st.session_state[f"ex_{r['nct']}_on"] = True
        if st.session_state.get(f"ex_{r['nct']}_on"):
            trial = {k: v for k, v in r.items() if k not in ("checks", "blocked", "score", "similarity")}
            with st.spinner("Reading the criteria…"):
                ex = _explain(p, trial)
            if ex.get("engine", "").startswith("Claude"):
                ex["criteria"] = [c for c in r["checks"]] + ex["criteria"]
            verdict_tone = {"likely": "green", "possible": "teal", "unlikely": "red", "check with doctor": "amber"}[ex["verdict"]]
            st.markdown(f'{T.badge(ex["verdict"].upper(), verdict_tone)} <span class="ml-muted">· {T.e(ex["engine"])}</span>', unsafe_allow_html=True)
            T.note(ex["summary"])
            rows = "".join(f'<tr><td style="padding:6px 8px;vertical-align:top">{T.badge(c["status"], TONE.get(c["status"], "grey"))}</td>'
                           f'<td style="padding:6px 8px;vertical-align:top"><span class="ml-muted">{T.e(c.get("type", ""))}</span><br>{T.e(c["criterion"])}</td>'
                           f'<td style="padding:6px 8px;vertical-align:top;color:#5d7882">{T.e(c["why"])}</td></tr>' for c in ex["criteria"])
            st.markdown(f'<table style="width:100%;border-collapse:collapse;font-size:.86rem;background:#fff;border:1px solid #e2eaed;border-radius:12px">{rows}</table>',
                        unsafe_allow_html=True)
            st.markdown("**Questions to ask the doctor or study team**\n" + "\n".join(f"- {q}" for q in ex["questions"]))
            if r["sites"]:
                st.caption("Sites: " + " · ".join(s for s in r["sites"] if not p["country"] or p["country"].lower() in s.lower())[:600])
