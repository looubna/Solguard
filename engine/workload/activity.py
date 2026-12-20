"""Activity recognition (fast path): a window classifier on pose + object + motion features, then bouts.

The classifier is gradient-boosted trees (XGBoost) on window statistics: Kikuta & Chun 2024 found it within 1-2
points of an LSTM on construction footage, and it is explainable and data-efficient. A temporal network can join it
in an ensemble once site data grows (selection by leave-one-site-out macro-F1). Window labels are smoothed into
bouts by a sticky Viterbi decoder (an HMM whose state changes cost something), so frequent task changes are
detected without flicker, and each bout has a start, end and duration.
"""
import json
from pathlib import Path

import joblib
import numpy as np

from . import ACTIVITIES

MODEL_DIR = Path(__file__).resolve().parents[1] / 'data' / 'models' / 'workload'


class Classifier:
    def __init__(self, model=None, classes: list[str] | None = None, features: list[str] | None = None, card: dict | None = None):
        self.model, self.classes, self.features, self.card = model, classes or [], features or [], card or {}

    @classmethod
    def train(cls, X, y, classes, features, seed=0, card: dict | None = None, weight=None):
        from xgboost import XGBClassifier
        idx = {c: i for i, c in enumerate(classes)}
        yi = np.array([idx[v] for v in y])
        w = len(yi) / (len(classes) * np.maximum(np.bincount(yi, minlength=len(classes)), 1))  # balanced classes
        m = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, subsample=0.8, colsample_bytree=0.6, tree_method='hist',
                          objective='multi:softprob', num_class=len(classes), random_state=seed, n_jobs=-1, eval_metric='mlogloss')
        sw = w[yi] * (np.asarray(weight, float) if weight is not None else 1.0)  # e.g. balance data sources
        m.fit(X, yi, sample_weight=sw)
        return cls(m, list(classes), list(features), card)

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(np.atleast_2d(X))

    def probs_dict(self, x) -> dict:
        p = self.predict_proba(x)[0]
        return {c: round(float(v), 3) for c, v in zip(self.classes, p)}

    def save(self, name: str):
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({'model': self.model, 'classes': self.classes, 'features': self.features}, MODEL_DIR / f'{name}.joblib')
        (MODEL_DIR / f'{name}.card.json').write_text(json.dumps(self.card, indent=1))

    @classmethod
    def load(cls, name: str):
        p = MODEL_DIR / f'{name}.joblib'
        if not p.exists():
            return None
        d = joblib.load(p)
        card = json.loads((MODEL_DIR / f'{name}.card.json').read_text()) if (MODEL_DIR / f'{name}.card.json').exists() else {}
        return cls(d['model'], d['classes'], d['features'], card)


def viterbi(P: np.ndarray, stay: float = 0.9) -> np.ndarray:
    """Most likely label sequence for window probabilities P (T x K) when labels tend to persist."""
    T, K = P.shape
    if T == 0:
        return np.array([], int)
    A = np.full((K, K), (1 - stay) / max(K - 1, 1))
    np.fill_diagonal(A, stay)
    logA, logP = np.log(A), np.log(np.clip(P, 1e-6, 1))
    d = logP[0].copy()
    back = np.zeros((T, K), int)
    for t in range(1, T):
        s = d[:, None] + logA
        back[t] = s.argmax(0)
        d = s.max(0) + logP[t]
    path = np.zeros(T, int)
    path[-1] = d.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def bouts(P: np.ndarray, classes: list[str], t0: float, step_s: float, stay: float = 0.9, min_s: float = 3.0) -> list[dict]:
    """Bouts (label, start s, end s, mean confidence) from window probabilities; bouts shorter than min_s merge
    into their neighbour."""
    path = viterbi(P, stay)
    out = []
    for i, k in enumerate(path):
        if out and out[-1]['k'] == k:
            out[-1]['n'] += 1
            out[-1]['p'].append(P[i, k])
        else:
            out.append({'k': int(k), 'start': t0 + i * step_s, 'n': 1, 'p': [P[i, k]]})
    merged = []
    for b in out:
        if merged and b['n'] * step_s < min_s:
            merged[-1]['n'] += b['n']
            merged[-1]['p'] += b['p']
        else:
            merged.append(b)
    return [{'label': classes[b['k']], 'start_s': round(b['start'], 1), 'end_s': round(b['start'] + b['n'] * step_s, 1),
             'conf': round(float(np.mean(b['p'])), 2)} for b in merged]


def to_canonical(probs: dict, mapping: dict) -> dict:
    """Probabilities over a dataset's labels -> over Agent 1's workload activities (sums mapped labels)."""
    out = {a: 0.0 for a in ACTIVITIES}
    for k, v in probs.items():
        a = mapping.get(k)
        if a:
            out[a] += v
    s = sum(out.values())
    return {a: round(v / s, 3) for a, v in out.items() if v > 0} if s else {}
