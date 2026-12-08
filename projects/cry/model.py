"""Baby cry reasons from audio: log-mel spectrograms + a small CNN.

Data: the Donate-a-Cry corpus (parents tagged each recording with the reason). It is small and very lopsided:
382 hungry clips, 24 tired, 27 discomfort, 16 belly pain, 8 burping. A model that always says "hungry" is 84% "accurate",
so we report balanced accuracy (the average of per-class recall) and macro-F1, and compare against that baseline and
a classic MFCC + logistic-regression model. All scores are 5-fold cross-validated at the recording level.

    python -m projects.cry.model        # trains, evaluates, saves data/cry/model.pt + results.json
"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np

from core.config import DATA

SR = 16000
N_MELS = 64
WIN_S, HOP_S = 2.0, 1.0
LABELS = ["hungry", "tired", "pain", "burping", "discomfort"]
FOLDER = {"hungry": "hungry", "tired": "tired", "belly_pain": "pain", "burping": "burping", "discomfort": "discomfort"}
RAW = DATA / "cry" / "raw" / "donateacry_corpus_cleaned_and_updated_data"
OUT = DATA / "cry"
ADVICE = {
    "hungry": "Try a feed, especially if it's been 2-3 hours. Early signs: rooting, sucking on hands.",
    "tired": "Dim the lights, swaddle or rock gently, and keep things quiet.",
    "pain": "Check for fever, tummy tension or anything pinching. If crying is high-pitched, won't stop, or comes with fever, call a doctor.",
    "burping": "Hold baby upright against your shoulder and pat or rub the back gently.",
    "discomfort": "Check the nappy, clothing, and whether baby is too hot or too cold.",
}


def clips() -> list[tuple[Path, str]]:
    out = []
    # The full corpus if it has been downloaded; otherwise the few example clips that ship with the app.
    root = RAW if RAW.exists() else OUT / "examples"
    for folder, lab in FOLDER.items():
        out += [(p, lab) for p in sorted((root / folder).glob("*.wav"))]
    return out


def load(path_or_bytes, sr: int = SR) -> np.ndarray:
    import io

    import soundfile as sf

    if isinstance(path_or_bytes, (bytes, bytearray)):
        try:
            y, s = sf.read(io.BytesIO(path_or_bytes), dtype="float32", always_2d=False)
            y = y.mean(1) if y.ndim > 1 else y
            y = librosa.resample(y, orig_sr=s, target_sr=sr) if s != sr else y
        except Exception:  # mp3 / m4a etc.: librosa via audioread / ffmpeg
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=".audio") as f:
                f.write(path_or_bytes)
                f.flush()
                y, _ = librosa.load(f.name, sr=sr, mono=True)
    else:
        y, _ = librosa.load(str(path_or_bytes), sr=sr, mono=True)
    y = y - y.mean() if len(y) else y
    peak = np.abs(y).max() if len(y) else 0
    return y / peak if peak > 0 else y


def logmel(y: np.ndarray) -> np.ndarray:
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=256, n_mels=N_MELS, fmin=50, fmax=8000)
    return librosa.power_to_db(m, ref=np.max).astype(np.float32)  # (mels, frames)


def windows(y: np.ndarray) -> np.ndarray:
    """2 s windows, 1 s apart -> (n, 1, mels, frames). Short clips are padded by looping."""
    w, h = int(WIN_S * SR), int(HOP_S * SR)
    if len(y) < w:
        y = np.tile(y, int(np.ceil(w / max(len(y), 1))))[:w]
    starts = range(0, len(y) - w + 1, h)
    return np.stack([logmel(y[s:s + w]) for s in starts])[:, None]


def mfcc_stats(y: np.ndarray) -> np.ndarray:
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)
    return np.concatenate([m.mean(1), m.std(1)])


def _net():
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(block(1, 16), block(16, 32), block(32, 64), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, len(LABELS)))


def _norm(x):
    return (x + 40.0) / 40.0  # dB roughly in [-80, 0] -> [-1, 1]


def train_cnn(X: list[np.ndarray], y: list[int], epochs: int = 25, seed: int = 0):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xs = np.concatenate(X)
    ys = np.concatenate([[lab] * len(x) for x, lab in zip(X, y)])
    counts = np.bincount(y, minlength=len(LABELS)).astype(float)
    w_clip = 1.0 / np.maximum(counts, 1)
    p = np.concatenate([[w_clip[lab] / len(x)] * len(x) for x, lab in zip(X, y)])  # balanced sampling by class, then clip
    p /= p.sum()
    net = _net()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    n = len(xs)
    for _ in range(epochs):
        net.train()
        idx = rng.choice(n, size=n, p=p)
        for b in range(0, n, 64):
            j = idx[b:b + 64]
            xb = torch.tensor(_norm(xs[j]))
            # SpecAugment: mask a random band of frequencies and of time
            f0, t0 = rng.integers(0, N_MELS - 8), rng.integers(0, xb.shape[-1] - 12)
            xb[:, :, f0:f0 + rng.integers(0, 8), :] = 0
            xb[:, :, :, t0:t0 + rng.integers(0, 12)] = 0
            loss = F.cross_entropy(net(xb), torch.tensor(ys[j]), label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def predict_windows(net, w: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        return torch.softmax(net(torch.tensor(_norm(w))), 1).numpy()


def evaluate(folds: int = 5, seed: int = 0) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cl = clips()
    audio = [load(p) for p, _ in cl]
    W = [windows(a) for a in audio]
    M = np.stack([mfcc_stats(a) for a in audio])
    y = np.array([LABELS.index(lab) for _, lab in cl])
    pred = {"Always 'hungry'": np.zeros_like(y), "MFCC + logistic regression": np.zeros_like(y), "Spectrogram CNN": np.zeros_like(y)}
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(M, y):
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5)).fit(M[tr], y[tr])
        pred["MFCC + logistic regression"][te] = lr.predict(M[te])
        net = train_cnn([W[i] for i in tr], list(y[tr]), seed=seed)
        pred["Spectrogram CNN"][te] = [int(predict_windows(net, W[i]).mean(0).argmax()) for i in te]
    res = {"n": int(len(y)), "counts": {lab: int((y == i).sum()) for i, lab in enumerate(LABELS)}, "models": {}}
    for name, p in pred.items():
        res["models"][name] = {"balanced_accuracy": float(balanced_accuracy_score(y, p)), "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
                               "accuracy": float((p == y).mean()), "recall": {lab: float((p[y == i] == i).mean()) for i, lab in enumerate(LABELS)},
                               "confusion": confusion_matrix(y, p, labels=range(len(LABELS))).tolist()}
    return res


def train_and_save() -> dict:
    import torch

    res = evaluate()
    cl = clips()
    W = [windows(load(p)) for p, _ in cl]
    y = [LABELS.index(lab) for _, lab in cl]
    net = train_cnn(W, y)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), OUT / "model.pt")
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    return res


def load_model():
    import torch

    net = _net()
    net.load_state_dict(torch.load(OUT / "model.pt", map_location="cpu"))
    net.eval()
    return net


def classify(net, y: np.ndarray) -> dict:
    w = windows(y)
    p = predict_windows(net, w)
    return {"probs": dict(zip(LABELS, p.mean(0).tolist())), "timeline": p, "seconds": [i * HOP_S for i in range(len(p))]}


if __name__ == "__main__":
    r = train_and_save()
    for k, v in r["models"].items():
        print(f"{k:30s} balanced acc {v['balanced_accuracy']:.2f}  macro-F1 {v['macro_f1']:.2f}  acc {v['accuracy']:.2f}  " +
              " ".join(f"{lab}:{v['recall'][lab]:.2f}" for lab in LABELS))
