"""ClinicalTrials.gov API v2: search recruiting studies and flatten them into one record each."""
from __future__ import annotations

import re

import requests

from core.cache import cached_json

URL = "https://clinicaltrials.gov/api/v2/studies"
HOUR = 3600.0


def _age_years(s: str | None) -> float | None:
    if not s:
        return None
    m = re.match(r"([\d.]+)\s*(Year|Month|Week|Day|Hour|Minute)", s, re.I)
    if not m:
        return None
    n, unit = float(m.group(1)), m.group(2).lower()
    return n * {"year": 1, "month": 1 / 12, "week": 1 / 52, "day": 1 / 365, "hour": 1 / 8760, "minute": 1 / 525600}[unit]


def split_criteria(text: str) -> tuple[list[str], list[str]]:
    """Free-text eligibility -> (inclusion bullets, exclusion bullets)."""
    text = (text or "").replace("\\<", "<").replace("\\>", ">").replace("\\", "")
    parts = re.split(r"(?im)^\s*(?:key\s+)?(inclusion|exclusion)\s+criteria\s*:?\s*$", text)
    inc, exc, cur = [], [], None
    if len(parts) == 1:
        parts = ["", "inclusion", text]
    for p in parts:
        if p.lower() in ("inclusion", "exclusion"):
            cur = p.lower()
            continue
        if cur is None:
            continue
        for line in re.split(r"\n+", p):
            line = re.sub(r"^\s*(?:[*•\-–]|\d+[.)])\s*", "", line).strip(" ;,")
            if len(line) > 3:
                (inc if cur == "inclusion" else exc).append(line)
    return inc, exc


def _flatten(s: dict) -> dict:
    p = s["protocolSection"]
    idm, st, el = p["identificationModule"], p.get("statusModule", {}), p.get("eligibilityModule", {})
    inc, exc = split_criteria(el.get("eligibilityCriteria", ""))
    locs = p.get("contactsLocationsModule", {}).get("locations", [])
    return {
        "nct": idm["nctId"], "title": idm.get("briefTitle", ""), "official_title": idm.get("officialTitle", ""),
        "status": st.get("overallStatus", ""), "conditions": p.get("conditionsModule", {}).get("conditions", []),
        "keywords": p.get("conditionsModule", {}).get("keywords", []),
        "phase": ", ".join(ph.replace("EARLY_PHASE", "Early phase ").replace("PHASE", "Phase ").replace("NA", "n/a")
                          for ph in p.get("designModule", {}).get("phases") or []) or "n/a",
        "type": p.get("designModule", {}).get("studyType", ""),
        "summary": p.get("descriptionModule", {}).get("briefSummary", ""),
        "interventions": [f"{i.get('type', '').title()}: {i.get('name', '')}" for i in p.get("armsInterventionsModule", {}).get("interventions", [])],
        "min_age": _age_years(el.get("minimumAge")), "max_age": _age_years(el.get("maximumAge")),
        "min_age_txt": el.get("minimumAge", "none"), "max_age_txt": el.get("maximumAge", "none"),
        "sex": el.get("sex", "ALL"), "healthy": bool(el.get("healthyVolunteers")),
        "inclusion": inc, "exclusion": exc,
        "countries": sorted({lc.get("country", "") for lc in locs if lc.get("country")}),
        "sites": [f"{lc.get('facility', '')}, {lc.get('city', '')}, {lc.get('country', '')}" for lc in locs[:50]],
        "url": f"https://clinicaltrials.gov/study/{idm['nctId']}",
    }


def search(condition: str, country: str = "", n: int = 60, recruiting: bool = True) -> list[dict]:
    params = {"query.cond": condition, "pageSize": min(n, 100), "format": "json"}
    if recruiting:
        params["filter.overallStatus"] = "RECRUITING"
    if country:
        params["query.locn"] = country

    def fetch():
        r = requests.get(URL, params=params, timeout=30, headers={"User-Agent": "MedLab student project"})
        r.raise_for_status()
        return r.json().get("studies", [])

    raw = cached_json("ctgov", repr(sorted(params.items())), 12 * HOUR, fetch)
    return [_flatten(s) for s in raw]
