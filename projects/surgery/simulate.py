"""Simulated laparoscopic-style footage, used ONLY to test the pipeline end to end.

Real surgical video with phase labels (Cholec80: 80 gallbladder removals, 7 phases) is free for research but needs a
signed request to the CAMMA lab (University of Strasbourg). Until then, this renderer draws stand-in footage with the
same 7 phases in the same order, so the code path (frames -> CNN -> LSTM -> live timeline) can be built and tested.
It is not surgery and nothing learned from it applies to real video.

Built in on purpose: instruments leave the view now and then, smoke hides the scene, and phases 2 and 4 use the same
instruments (grasper + hook). A single frame can then be ambiguous; knowing what happened in the last minute is not.
"""
from __future__ import annotations

import cv2
import numpy as np

PHASES = ["Preparation", "Calot triangle dissection", "Clipping and cutting", "Gallbladder dissection",
          "Gallbladder packaging", "Cleaning and coagulation", "Gallbladder retraction"]
MEAN_LEN = [40, 120, 35, 110, 30, 45, 25]  # seconds at 1 frame/s (Cholec80 phases are minutes long; shortened here)
SIZE = 128


def _tool(img, kind, t, rng, side):
    h, w = img.shape[:2]
    base = (int(w * (0.05 if side == 0 else 0.95)), int(h * 0.95))
    tip = (int(w * (0.35 + 0.3 * side) + 10 * np.sin(t / 3 + side)), int(h * (0.45 + 0.08 * np.cos(t / 4 + side))))
    cv2.line(img, base, tip, (150, 150, 155), 7, cv2.LINE_AA)
    cv2.line(img, base, tip, (190, 190, 195), 3, cv2.LINE_AA)
    x, y = tip
    if kind == "grasper":
        cv2.line(img, tip, (x + 8, y - 6), (90, 90, 95), 3)
        cv2.line(img, tip, (x + 8, y + 2), (90, 90, 95), 3)
    elif kind == "hook":
        cv2.ellipse(img, (x + 4, y), (5, 5), 0, 180, 360, (210, 210, 210), 2)
    elif kind == "clipper":
        cv2.rectangle(img, (x - 3, y - 7), (x + 9, y + 7), (60, 160, 200), -1)
    elif kind == "scissors":
        cv2.line(img, tip, (x + 10, y - 9), (70, 70, 70), 2)
        cv2.line(img, tip, (x + 10, y + 9), (70, 70, 70), 2)
    elif kind == "irrigator":
        cv2.circle(img, tip, 4, (230, 230, 240), -1)
    elif kind == "bag":
        cv2.ellipse(img, (x, y + 6), (16, 11), 15, 0, 360, (240, 240, 235), -1)


TOOLS = {0: ["grasper"], 1: ["grasper", "hook"], 2: ["clipper", "scissors"], 3: ["grasper", "hook"], 4: ["bag", "grasper"],
         5: ["irrigator", "grasper"], 6: ["grasper", "bag"]}


def frame(phase: int, t: int, progress: float, gb_left: float, clips: int, rng) -> np.ndarray:
    img = np.zeros((SIZE, SIZE, 3), np.uint8)
    img[:] = (90, 95, 170)  # tissue (BGR)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    tex = (np.sin(xx / 7 + t * .05) * np.cos(yy / 9) * 14).astype(np.int16)
    img = np.clip(img.astype(np.int16) + tex[..., None], 0, 255).astype(np.uint8)
    cv2.circle(img, (SIZE // 2, SIZE // 2), SIZE // 2 + 30, (0, 0, 0), 60)  # scope vignette
    if gb_left > 0.02:  # gallbladder: shrinks as it is dissected free, gone once packed
        ax = int(32 * gb_left) + 4
        cv2.ellipse(img, (int(SIZE * .55), int(SIZE * .38)), (ax, int(ax * .6)), -20, 0, 360, (80, 160, 120), -1)
    for c in range(clips):  # clips stay visible after phase 3
        cv2.rectangle(img, (40 + 6 * c, 70), (43 + 6 * c, 78), (60, 160, 200), -1)
    if phase == 5:
        for _ in range(3):
            cv2.circle(img, (int(rng.integers(30, 100)), int(rng.integers(60, 100))), int(rng.integers(3, 8)), (30, 30, 150), -1)
    for side, kind in enumerate(TOOLS[phase]):
        if rng.random() < 0.85:  # tools leave the view now and then
            _tool(img, kind, t, rng, side)
    if rng.random() < 0.15:  # smoke from cautery
        img = cv2.addWeighted(img, 0.6, np.full_like(img, 200), 0.4, 0)
    shift = rng.normal(0, 2, 2)
    img = cv2.warpAffine(img, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (SIZE, SIZE), borderMode=cv2.BORDER_REFLECT)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)[..., ::-1].copy()  # -> RGB


def video(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lens = [max(8, int(m * rng.uniform(.6, 1.5))) for m in MEAN_LEN]
    frames, labels = [], []
    t = 0
    for ph, n in enumerate(lens):
        for k in range(n):
            prog = k / n
            gb = 1.0 if ph < 3 else (1 - 0.8 * prog if ph == 3 else 0.2 if ph == 4 and prog < .5 else 0.0)
            clips = 0 if ph < 2 else (int(prog * 4) if ph == 2 else 3)
            frames.append(frame(ph, t, prog, gb, clips, rng))
            labels.append(ph)
            t += 1
    return np.stack(frames), np.array(labels)
