"""Pill photo -> closest reference pills.

1. Crop: find the pill against the background (it differs from the border colour), so the model looks at the pill.
2. Embed: a pretrained vision model (DINOv2, self-supervised on 142M images) turns the crop into a 384-number vector.
   We also embed rotated copies of every reference photo, because a loose pill can lie at any angle.
3. Colour: DINOv2 cares more about shape than colour, so we add a colour fingerprint (a hue/saturation/brightness histogram
   of the pill's pixels) and score  shape similarity + w × colour overlap.
4. Search: best score per drug.

Evaluated on NLM's challenge photos (taken like a phone snapshot) against its clean reference photos.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps

from core.config import DATA

DIR = DATA / "pills"
MODEL = "facebook/dinov2-small"
ROTATIONS = (0, 90, 180, 270)
W_COLOR = 0.25  # chosen by 2-fold cross-validation over drugs (see evaluate); the plateau is 0.2-0.3


def crop(im: Image.Image, pad: float = 0.12) -> Image.Image:
    """Crop to the object that differs most from the border colour. Falls back to the full image."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    small = im.copy()
    small.thumbnail((256, 256))
    a = np.asarray(small).astype(float)
    border = np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)])
    diff = np.linalg.norm(a - np.median(border, 0), axis=-1)
    mask = diff > max(30.0, np.percentile(diff, 60))
    mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))) > 0
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return im
    x0, x1, y0, y1 = np.percentile(xs, 1), np.percentile(xs, 99), np.percentile(ys, 1), np.percentile(ys, 99)
    s = im.width / small.width
    w, h = (x1 - x0) * s, (y1 - y0) * s
    side = max(w, h) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2 * s, (y0 + y1) / 2 * s
    box = (int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0)), int(min(cx + side / 2, im.width)), int(min(cy + side / 2, im.height)))
    if box[2] - box[0] < 20 or box[3] - box[1] < 20:
        return im
    return im.crop(box)


def color_hist(im: Image.Image) -> np.ndarray:
    """12 hue x 3 saturation x 3 brightness histogram of the pixels that differ from the background."""
    c = crop(im).convert("RGB")
    c.thumbnail((128, 128))
    rgb = np.asarray(c).reshape(-1, 3).astype(float)
    hsv = np.asarray(c.convert("HSV")).reshape(-1, 3).astype(float)
    bg = np.median(np.concatenate([rgb[:4 * c.width], rgb[-4 * c.width:]]), 0)
    m = np.linalg.norm(rgb - bg, axis=1) > 40
    if m.sum() < 30:
        m[:] = True
    h, _ = np.histogramdd(hsv[m], bins=(12, 3, 3), range=((0, 256), (0, 256), (0, 256)))
    return (h.ravel() / max(h.sum(), 1)).astype(np.float32)


@lru_cache(maxsize=1)
def _model():
    import torch
    from transformers import AutoImageProcessor, AutoModel

    torch.set_grad_enabled(False)
    return AutoImageProcessor.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()


def embed(images: list[Image.Image], batch: int = 32) -> np.ndarray:
    import torch

    proc, model = _model()
    out = []
    for i in range(0, len(images), batch):
        x = proc(images=images[i:i + batch], return_tensors="pt")
        with torch.no_grad():
            h = model(**x)
        v = torch.cat([h.pooler_output, h.last_hidden_state[:, 1:].mean(1)], 1)  # CLS + mean of patches
        out.append(torch.nn.functional.normalize(v, dim=1).numpy())
    return np.concatenate(out)


def library() -> pd.DataFrame:
    return pd.read_csv(DIR / "library.csv", dtype={"ndc": str})


def build_index() -> dict:
    lib = library()
    gal = lib[lib["split"] == "gallery"].reset_index(drop=True)
    imgs, rows = [], []
    for i, r in gal.iterrows():
        c = crop(Image.open(DIR / r["file"]))
        for rot in ROTATIONS:
            imgs.append(c.rotate(rot, expand=True, fillcolor=c.getpixel((0, 0))))
            rows.append(i)
    idx = {"vectors": embed(imgs), "row": np.array(rows), "gallery": gal,
           "color": np.stack([color_hist(Image.open(DIR / f)) for f in gal["file"]])}
    np.save(DIR / "index_vectors.npy", idx["vectors"])
    np.save(DIR / "index_rows.npy", idx["row"])
    np.save(DIR / "index_color.npy", idx["color"])
    return idx


def load_index() -> dict:
    if not (DIR / "index_color.npy").exists():
        return build_index()
    lib = library()
    return {"vectors": np.load(DIR / "index_vectors.npy"), "row": np.load(DIR / "index_rows.npy"), "color": np.load(DIR / "index_color.npy"),
            "gallery": lib[lib["split"] == "gallery"].reset_index(drop=True)}


def _scores(idx: dict, qv: np.ndarray, qc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(shape similarity per gallery photo, colour overlap per gallery photo) for one query."""
    shape = pd.Series(idx["vectors"] @ qv).groupby(idx["row"]).max().reindex(range(len(idx["gallery"]))).to_numpy()
    color = np.minimum(idx["color"], qc[None]).sum(1)
    return shape, color


def search(idx: dict, im: Image.Image, k: int = 5) -> pd.DataFrame:
    shape, color = _scores(idx, embed([crop(im)])[0], color_hist(im))
    g = idx["gallery"].assign(shape=shape, color=color, similarity=shape + W_COLOR * color)
    g = g.sort_values("similarity", ascending=False).drop_duplicates("ndc").head(k)
    return g.reset_index(drop=True)


def _rank_of(gal_ndc: np.ndarray, score: np.ndarray, ndc: str) -> int:
    order = pd.unique(gal_ndc[np.argsort(-score)])
    return int(np.flatnonzero(order == ndc)[0]) + 1 if ndc in order else 999


def evaluate(idx: dict, weights=(0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)) -> dict:
    """Colour weight is tuned on half the drugs and scored on the other half (and swapped), so no test photo tunes its own score."""
    lib = library()
    test = lib[lib["split"] == "test"].reset_index(drop=True)
    q = embed([crop(Image.open(DIR / f)) for f in test["file"]])
    qc = np.stack([color_hist(Image.open(DIR / f)) for f in test["file"]])
    gal_ndc = idx["gallery"]["ndc"].to_numpy()
    sc = [_scores(idx, q[i], qc[i]) for i in range(len(test))]
    R = np.array([[_rank_of(gal_ndc, sh + w * co, n) for w in weights] for (sh, co), n in zip(sc, test["ndc"])])
    drugs = np.array(sorted(test["ndc"].unique()))
    half = set(np.random.default_rng(0).permutation(drugs)[: len(drugs) // 2])
    fold = test["ndc"].isin(half).to_numpy()
    ranks, chosen = np.zeros(len(test), int), []
    for tune in (fold, ~fold):
        w = int(np.argmax((1 / R[tune]).mean(0)))
        chosen.append(weights[w])
        ranks[~tune] = R[~tune, w]
    r = ranks
    return {"n": int(len(r)), "drugs": int(idx["gallery"]["ndc"].nunique()), "top1": float((r <= 1).mean()), "top5": float((r <= 5).mean()),
            "top10": float((r <= 10).mean()), "mrr": float((1 / r).mean()), "ranks": r.tolist(), "chosen_weights": chosen,
            "shape_only": {"top1": float((R[:, 0] <= 1).mean()), "top5": float((R[:, 0] <= 5).mean())}}


if __name__ == "__main__":
    import json
    import time

    t0 = time.time()
    idx = build_index()
    res = evaluate(idx)
    (DIR / "results.json").write_text(json.dumps(res))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "ranks"}, f"{time.time() - t0:.0f}s")
