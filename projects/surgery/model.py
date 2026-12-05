"""Surgical phase recognition: a CNN reads each frame, an LSTM reads the sequence.

- Frame encoder: ResNet-18 pretrained on ImageNet (frozen here; fine-tune it on real data). 512 numbers per frame.
- Sequence model: a one-directional (causal) LSTM. At each second it only sees the past, so it can run live in theatre.
- Baseline: the same frame features with a per-frame classifier and no memory.

Real data: Cholec80 (request access from CAMMA, University of Strasbourg). Put videos and `videoNN-phase.txt` files in one
folder and run  `python -m projects.surgery.model --cholec80 /path/to/cholec80`. Without it, `--demo` trains on the
simulated footage in simulate.py so the pipeline can be tested.
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from core.config import DATA
from projects.surgery.simulate import PHASES

OUT = DATA / "surgery"
CHOLEC = {"Preparation": 0, "CalotTriangleDissection": 1, "ClippingCutting": 2, "GallbladderDissection": 3,
          "GallbladderPackaging": 4, "CleaningCoagulation": 5, "GallbladderRetraction": 6}


@lru_cache(maxsize=1)
def encoder():
    import torch
    import torchvision

    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity()
    return m.eval()


def features(frames: np.ndarray, batch: int = 64) -> np.ndarray:
    """(T, H, W, 3) uint8 RGB -> (T, 512)."""
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(frames), batch):
            x = torch.tensor(frames[i:i + batch]).permute(0, 3, 1, 2).float() / 255
            x = torch.nn.functional.interpolate(x, size=(160, 160), mode="bilinear", align_corners=False)
            out.append(encoder()((x - mean) / std).numpy())
    return np.concatenate(out)


class PhaseLSTM:
    """Thin wrapper so the app can run it one second at a time (state carried between calls)."""

    def __init__(self, d_in: int = 512, hidden: int = 128, n: int = len(PHASES)):
        import torch.nn as nn

        self.net = nn.ModuleDict({"proj": nn.Sequential(nn.Dropout(0.2), nn.Linear(d_in, hidden), nn.ReLU()),
                                  "lstm": nn.LSTM(hidden, hidden, batch_first=True), "head": nn.Linear(hidden, n)})

    def forward(self, x, state=None):
        h, state = self.net["lstm"](self.net["proj"](x), state)
        return self.net["head"](h), state

    def fit(self, seqs: list[np.ndarray], labels: list[np.ndarray], epochs: int = 40, chunk: int = 64, seed: int = 0):
        import torch
        import torch.nn.functional as F

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(epochs):
            self.net.train()
            for v in rng.permutation(len(seqs)):  # whole videos, truncated backprop through time in chunks
                x = torch.tensor(seqs[v], dtype=torch.float32)[None]
                y = torch.tensor(labels[v])[None]
                state = None
                for s in range(0, x.shape[1], chunk):
                    logits, state = self.forward(x[:, s:s + chunk], state)
                    loss = F.cross_entropy(logits[0], y[0, s:s + chunk])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    state = tuple(h.detach() for h in state)
        self.net.eval()
        return self

    def predict(self, seq: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            logits, _ = self.forward(torch.tensor(seq, dtype=torch.float32)[None])
        return torch.softmax(logits[0], 1).numpy()

    def save(self, path: Path):
        import torch

        torch.save(self.net.state_dict(), path)

    @classmethod
    def load(cls, path: Path):
        import torch

        m = cls()
        m.net.load_state_dict(torch.load(path, map_location="cpu"))
        m.net.eval()
        return m


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import f1_score, jaccard_score

    return {"accuracy": float((y == p).mean()), "macro_f1": float(f1_score(y, p, average="macro")),
            "jaccard": float(jaccard_score(y, p, average="macro")),
            "per_phase_f1": dict(zip(PHASES, f1_score(y, p, average=None, labels=range(len(PHASES))).round(3).tolist()))}


def train_eval(feats: list[np.ndarray], labels: list[np.ndarray], n_train: int, tag: str) -> dict:
    from sklearn.linear_model import LogisticRegression

    tr_x, tr_y, te_x, te_y = feats[:n_train], labels[:n_train], feats[n_train:], labels[n_train:]
    frame_clf = LogisticRegression(max_iter=3000, C=0.5).fit(np.concatenate(tr_x), np.concatenate(tr_y))
    lstm = PhaseLSTM().fit(tr_x, tr_y)
    y = np.concatenate(te_y)
    p_frame = np.concatenate([frame_clf.predict(x) for x in te_x])
    p_lstm = np.concatenate([lstm.predict(x).argmax(1) for x in te_x])
    OUT.mkdir(parents=True, exist_ok=True)
    lstm.save(OUT / f"{tag}_lstm.pt")
    res = {"data": tag, "train_videos": n_train, "test_videos": len(te_x), "test_frames": int(len(y)),
           "Per-frame CNN (no memory)": metrics(y, p_frame), "CNN + LSTM (causal)": metrics(y, p_lstm)}
    (OUT / f"{tag}_results.json").write_text(json.dumps(res, indent=1))
    np.savez(OUT / f"{tag}_example.npz", y=te_y[0], frame=frame_clf.predict(te_x[0]), lstm=lstm.predict(te_x[0]))
    return res


def demo(n_videos: int = 18, n_train: int = 12) -> dict:
    from projects.surgery.simulate import video

    feats, labels = [], []
    for s in range(n_videos):
        f, y = video(1000 + s)
        feats.append(features(f))
        labels.append(y)
    return train_eval(feats, labels, n_train, "demo")


def cholec80(root: str, fps: int = 1, n_train: int = 40) -> dict:
    """Cholec80 layout: videoNN.mp4 + videoNN-phase.txt (25 fps annotations). Standard split: videos 1-40 train, 41-80 test."""
    import cv2

    root = Path(root)
    feats, labels = [], []
    for v in sorted(root.glob("video*.mp4")):
        ann = (root / f"{v.stem}-phase.txt").read_text().split("\n")[1:]
        lab = np.array([CHOLEC[line.split("\t")[1]] for line in ann if "\t" in line])
        cap = cv2.VideoCapture(str(v))
        src = cap.get(cv2.CAP_PROP_FPS) or 25
        frames, ys, i = [], [], 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % int(src / fps) == 0 and i < len(lab):
                frames.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (250, 250)))
                ys.append(lab[i])
            i += 1
        feats.append(features(np.stack(frames)))
        labels.append(np.array(ys))
        print(v.name, len(ys), "frames")
    return train_eval(feats, labels, n_train, "cholec80")


def video_frames(path: str, fps: float = 1.0, max_frames: int = 3600) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(path)
    src = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(src / fps)))
    frames, ts, i = [], [], 0
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (250, 250)))
            ts.append(i / src)
        i += 1
    return np.stack(frames), np.array(ts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cholec80", help="folder with Cholec80 videos + phase annotations")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    r = cholec80(a.cholec80) if a.cholec80 else demo()
    for k in ("Per-frame CNN (no memory)", "CNN + LSTM (causal)"):
        print(f"{k:28s} acc {r[k]['accuracy']:.3f}  macro-F1 {r[k]['macro_f1']:.3f}  Jaccard {r[k]['jaccard']:.3f}")
