"""A stronger try: embeddings from an Audio Spectrogram Transformer pretrained on AudioSet (2M YouTube clips, including
an "infant cry" class), then a balanced logistic regression. Same 5-fold evaluation as model.py.

    python -m projects.cry.pretrained
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from projects.cry.model import LABELS, OUT, SR, clips, load

AST = "MIT/ast-finetuned-audioset-10-10-0.4593"


@lru_cache(maxsize=1)
def _ast():
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    return ASTFeatureExtractor.from_pretrained(AST), ASTForAudioClassification.from_pretrained(AST).eval()


def embed(y: np.ndarray) -> np.ndarray:
    import torch

    fe, m = _ast()
    x = fe(y, sampling_rate=SR, return_tensors="pt")
    with torch.no_grad():
        h = m.audio_spectrogram_transformer(**x).last_hidden_state
    return h[:, :2].mean(1)[0].numpy()  # CLS + distillation tokens


def audioset_top(y: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
    """What AudioSet thinks the sound is: a sanity check that the upload is actually a baby crying."""
    import torch

    fe, m = _ast()
    with torch.no_grad():
        p = torch.sigmoid(m(**fe(y, sampling_rate=SR, return_tensors="pt")).logits[0]).numpy()
    return [(m.config.id2label[i], float(p[i])) for i in p.argsort()[::-1][:k]]


def evaluate(seed: int = 0) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cl = clips()
    X = np.stack([embed(load(p)) for p, _ in cl])
    y = np.array([LABELS.index(lab) for _, lab in cl])
    np.save(OUT / "ast_X.npy", X)
    np.save(OUT / "ast_y.npy", y)
    p = np.zeros_like(y)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced", C=0.05)).fit(X[tr], y[tr])
        p[te] = clf.predict(X[te])
    return {"balanced_accuracy": float(balanced_accuracy_score(y, p)), "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
            "accuracy": float((p == y).mean()), "recall": {lab: float((p[y == i] == i).mean()) for i, lab in enumerate(LABELS)},
            "confusion": confusion_matrix(y, p, labels=range(len(LABELS))).tolist()}


def fit_final():
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = np.load(OUT / "ast_X.npy"), np.load(OUT / "ast_y.npy")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced", C=0.05)).fit(X, y)
    joblib.dump(clf, OUT / "ast_clf.joblib")
    return clf


if __name__ == "__main__":
    r = evaluate()
    fit_final()
    res = json.loads((OUT / "results.json").read_text())
    res["models"]["AudioSet transformer + logistic regression"] = r
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    print(f"AST: balanced acc {r['balanced_accuracy']:.2f}  macro-F1 {r['macro_f1']:.2f}  acc {r['accuracy']:.2f}", r["recall"])
