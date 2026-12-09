"""Rank trials for a patient: hard checks (age, sex) from structured fields, then embedding similarity on the text,
then a criterion-by-criterion explanation (Claude if a key is set, otherwise a cautious rule-based checker)."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from core import llm
from core.config import CLOUD
from core.heavy import one_at_a_time

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NEG = re.compile(r"\b(no|not|never|denies|without|negative for)\b", re.I)


@dataclass
class Patient:
    condition: str
    age: float | None = None
    sex: str = "unknown"  # female / male / unknown
    country: str = ""
    description: str = ""

    def text(self) -> str:
        bits = [self.condition.strip(" ."), self.description.strip().rstrip(".")]
        if self.age is not None:
            bits.append(f"{self.age:.0f} years old")
        if self.sex != "unknown":
            bits.append(self.sex)
        return ". ".join(b for b in bits if b)


@one_at_a_time
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL, device="cpu" if CLOUD else None)


def embed(texts: list[str]) -> np.ndarray:
    return _model().encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32)


def hard_checks(p: Patient, t: dict) -> list[dict]:
    out = []
    if p.age is not None:
        lo, hi = t["min_age"], t["max_age"]
        ok = (lo is None or p.age >= lo) and (hi is None or p.age <= hi)
        out.append({"type": "basic", "criterion": f"Age {t['min_age_txt']} to {t['max_age_txt']}", "status": "meets" if ok else "fails",
                    "why": f"Patient is {p.age:.0f}."})
    if t["sex"] != "ALL" and p.sex != "unknown":
        ok = t["sex"].lower() == p.sex
        out.append({"type": "basic", "criterion": f"Sex: {t['sex'].lower()} only", "status": "meets" if ok else "fails", "why": f"Patient is {p.sex}."})
    if p.country:
        ok = any(p.country.lower() in c.lower() for c in t["countries"])
        out.append({"type": "basic", "criterion": f"Has a site in {p.country}", "status": "meets" if ok else "unknown",
                    "why": (f"{p.country} is one of {len(t['countries'])} countries with sites." if ok
                            else f"Sites in: {', '.join(t['countries'][:8]) or 'not listed'}.")})
    return out


def rank(p: Patient, trials: list[dict]) -> list[dict]:
    if not trials:
        return []
    docs = [f"{t['title']}. Conditions: {', '.join(t['conditions'])}. {t['summary'][:600]} Inclusion: {' '.join(t['inclusion'][:8])[:800]}" for t in trials]
    v = embed([p.text()] + docs)
    sim = v[1:] @ v[0]
    out = []
    for t, s in zip(trials, sim):
        checks = hard_checks(p, t)
        blocked = any(c["status"] == "fails" for c in checks)
        out.append({**t, "similarity": float(s), "checks": checks, "blocked": blocked, "score": float(s) * (0.3 if blocked else 1.0)})
    return sorted(out, key=lambda r: r["score"], reverse=True)


def offline_explain(p: Patient, t: dict) -> dict:
    """No-AI fallback: compare each criterion with each sentence the user wrote. Deliberately cautious: it never says
    'meets' for a free-text criterion, only 'mentioned' (needs a human to confirm) or 'unknown'."""
    sents = [s.strip() for s in re.split(r"(?<=[.;\n])\s+", p.text()) if len(s.strip()) > 2] or [p.condition]
    crit = [("inclusion", c) for c in t["inclusion"][:15]] + [("exclusion", c) for c in t["exclusion"][:15]]
    rows = list(hard_checks(p, t))
    if crit:
        cv = embed([c for _, c in crit])
        sv = embed(sents)
        sims = cv @ sv.T
        is_condition = np.array([s.strip(" .").lower() == p.condition.strip(" .").lower() for s in sents])
        for (kind, c), row in zip(crit, sims):
            if kind == "exclusion":  # the condition the trial studies is never the reason to exclude someone
                row = np.where(is_condition, -1, row)
            j = int(row.argmax())
            hit = row[j] >= (0.55 if kind == "inclusion" else 0.62)
            negated = bool(NEG.search(sents[j]))
            if not hit:
                status, why = "unknown", "Your description doesn't mention this."
            elif kind == "inclusion":
                status, why = ("fails" if negated else "mentioned"), f'Closest match in your description: "{sents[j][:120]}"'
            else:
                status, why = ("meets" if negated else "may exclude"), f'Closest match in your description: "{sents[j][:120]}"'
            rows.append({"criterion": c, "type": kind, "status": status, "why": why})
    fails = sum(r["status"] in ("fails", "may exclude") for r in rows)
    verdict = "unlikely" if any(r["status"] == "fails" for r in rows[:3]) else "possible" if fails == 0 else "check with doctor"
    return {"verdict": verdict, "summary": f"{t['title']}: {'a ' + t['phase'] + ' ' if t['phase'] != 'n/a' else 'an '}{t['type'].lower()} study. Automatic matching only; a doctor or the study team must confirm.",
            "criteria": rows, "questions": ["Which of the 'unknown' criteria apply to me?", "Is there a study site I can reach?",
                                            "What would taking part involve (visits, tests, placebo)?"], "engine": "rule-based"}


SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["likely", "possible", "unlikely", "check with doctor"]},
        "summary": {"type": "string"},
        "criteria": {"type": "array", "items": {"type": "object", "properties": {
            "criterion": {"type": "string"}, "type": {"type": "string", "enum": ["inclusion", "exclusion", "basic"]},
            "status": {"type": "string", "enum": ["meets", "fails", "unknown", "may exclude", "mentioned"]}, "why": {"type": "string"}},
            "required": ["criterion", "type", "status", "why"], "additionalProperties": False}},
        "questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["verdict", "summary", "criteria", "questions"], "additionalProperties": False,
}
SYSTEM = """You help patients and families understand whether a clinical trial might fit them. You are not a doctor and you do not decide eligibility.
Rules:
- Go through the trial's criteria one by one. Use only facts the patient gave. If the patient didn't say, the status is "unknown" - never guess.
- Plain English a 14-year-old can follow. Explain medical terms in a few words when you use them.
- "summary": 2-3 sentences on what the trial tests and what taking part involves.
- "questions": 3-5 short questions the patient should ask their doctor or the study team.
- Keep each "why" under 30 words."""


def claude_explain(p: Patient, t: dict) -> dict:
    prompt = (f"PATIENT (as described by the user):\nCondition: {p.condition}\nAge: {p.age}\nSex: {p.sex}\nCountry: {p.country or 'not given'}\n"
              f"Details: {p.description or 'none'}\n\nTRIAL {t['nct']}: {t['title']}\nPhase: {t['phase']} · Type: {t['type']}\n"
              f"Interventions: {'; '.join(t['interventions'])}\nSummary: {t['summary'][:1500]}\nAge: {t['min_age_txt']} to {t['max_age_txt']} · Sex: {t['sex']}\n"
              f"Inclusion criteria:\n- " + "\n- ".join(t["inclusion"][:25]) + "\nExclusion criteria:\n- " + "\n- ".join(t["exclusion"][:25]))
    out = llm.json_call(SYSTEM, prompt, SCHEMA, effort="medium", max_tokens=6000)
    out["engine"] = f"Claude ({llm.MODEL})"
    return out


def explain(p: Patient, t: dict) -> dict:
    if llm.available():
        try:
            return claude_explain(p, t)
        except Exception as ex:  # network / refusal / quota: fall back rather than fail
            r = offline_explain(p, t)
            r["engine"] += f" (Claude unavailable: {type(ex).__name__})"
            return r
    return offline_explain(p, t)
