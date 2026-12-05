"""Build the pill library from NLM's C3PI collection (public domain, US National Library of Medicine).

Gallery = MC_API_RXNAV reference photos (clean, studio). Test set = MC_CHALLENGE photos of the same pills
(phone-style, taken for NLM's 2016 Pill Image Recognition Challenge). Images are shrunk to 384 px on download.

    python -m projects.pills.fetch --drugs 300
"""
from __future__ import annotations

import argparse
import io
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

from core.config import DATA

BASE = "https://data.lhncbc.nlm.nih.gov/public/Pills/"
DIR = DATA / "pills"
GALLERY, TEST = "MC_API_RXNAV_V1.3", "MC_CHALLENGE_V1.0"
HEADERS = {"User-Agent": "MedLab student research project"}


def directory() -> pd.DataFrame:
    p = DIR / "directory_of_images.txt"
    if not p.exists():
        DIR.mkdir(parents=True, exist_ok=True)
        p.write_bytes(requests.get(BASE + "directory_of_images.txt", headers=HEADERS, timeout=120).content)
    return pd.read_csv(p, sep="|", header=None, names=["ndc", "part", "path", "kind", "name"], dtype=str)


def _get(row) -> dict | None:
    out = DIR / row.split / f"{row.ndc}_{Path(row.path).stem}.jpg"
    if not out.exists():
        try:
            r = requests.get(BASE + row.path, headers=HEADERS, timeout=60)
            r.raise_for_status()
            im = Image.open(io.BytesIO(r.content)).convert("RGB")
            im.thumbnail((384, 384))
            out.parent.mkdir(parents=True, exist_ok=True)
            im.save(out, quality=90)
        except Exception as e:  # one bad file shouldn't stop the build
            print("skip", row.path, e)
            return None
    return {"ndc": row.ndc, "name": row.name, "split": row.split, "file": str(out.relative_to(DIR))}


def build(n_drugs: int = 300, per_test: int = 2, seed: int = 7, workers: int = 8) -> pd.DataFrame:
    d = directory()
    gal = d[d["kind"] == GALLERY]
    tst = d[d["kind"] == TEST]
    ndcs = sorted(set(gal["ndc"]) & set(tst["ndc"]))
    random.Random(seed).shuffle(ndcs)
    ndcs = set(ndcs[:n_drugs])
    rows = pd.concat([gal[gal["ndc"].isin(ndcs)].assign(split="gallery"),
                      tst[tst["ndc"].isin(ndcs)].groupby("ndc").head(per_test).assign(split="test")])
    with ThreadPoolExecutor(workers) as ex:
        got = [g for g in ex.map(_get, rows.itertuples()) if g]
    meta = pd.DataFrame(got)
    meta.to_csv(DIR / "library.csv", index=False)
    print(f"{meta['ndc'].nunique()} drugs · {int((meta['split'] == 'gallery').sum())} gallery · {int((meta['split'] == 'test').sum())} test images")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drugs", type=int, default=300)
    a = ap.parse_args()
    build(a.drugs)
