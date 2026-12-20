"""Ullah & Khan (arXiv 2604.19559, 2026) approach adapted to the wristband data we have, compared with our models.

Their method: sequences of physiological readings -> LSTM or attention-LSTM (Adam 1e-3, batch 64, dropout 0.3, early
stopping) -> three/four risk levels; evaluated on a RANDOM 80:20 split of windows. Our data has no HRV, Garmin stress or
respiration, so the inputs are the five wristband signals and their clinical scores, over the last SEQ readings; the
target is the study's task (Mou et al. tier at the worker's next reading within 30 min, corrected data).

Two protocols on the same samples: (1) their random 80:20 split, (2) leave-one-worker-out. Baselines: persistence and
the XGBoost chosen in worker/study.py.
Run:  cd engine && .venv/bin/python -m worker.compare_lstm      (writes docs/worker/lstm_comparison.json)
"""
import json
import time
import warnings

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from xgboost import XGBClassifier

from .study import CORE, FEATURES, NEXT_MAX_MIN, OUT, SEED, label, load

warnings.filterwarnings('ignore')
SEQ = 8                       # last 8 readings (about 50 min at one reading per ~6 min)
STEP = CORE + [c + '_s' for c in CORE]
torch.set_num_threads(4)


class LSTM(nn.Module):
    def __init__(self, n_in, attention: bool, hidden=64):
        super().__init__()
        self.rnn = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.att = nn.Linear(hidden, 1) if attention else None   # score per time step -> softmax -> context (their Eq. 4)
        self.out = nn.Linear(hidden, 4)

    def forward(self, x):
        h, _ = self.rnn(x)
        if self.att is None:
            c = h[:, -1]
        else:
            a = torch.softmax(self.att(h).squeeze(-1), dim=1)
            c = (a.unsqueeze(-1) * h).sum(1)
        return self.out(self.drop(c))


def train_lstm(xtr, ytr, attention, epochs=15, patience=3):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(xtr))
    nv = max(1, len(xtr) // 10)
    va, tr = idx[:nv], idx[nv:]
    m = LSTM(xtr.shape[2], attention)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    X, Y = torch.tensor(xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.long)
    best, wait, state = np.inf, 0, None
    for _ in range(epochs):
        m.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 64)):
            opt.zero_grad()
            lossf(m(X[b]), Y[b]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            v = lossf(m(X[va]), Y[va]).item()
        if v < best - 1e-4:
            best, wait, state = v, 0, {k: t.clone() for k, t in m.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    m.load_state_dict(state)
    m.eval()
    return m


def proba_lstm(m, x):
    with torch.no_grad():
        return torch.softmax(m(torch.tensor(x, dtype=torch.float32)), 1).numpy()


def samples(d):
    """Windows of the last SEQ readings of a worker, the reading's tabular features and the target."""
    xs, tabs, ys, cur, ws = [], [], [], [], []
    for w, g in d.groupby('worker'):
        g = g.reset_index(drop=True)
        steps = g[STEP].values.astype(np.float32)
        for i in range(SEQ - 1, len(g)):
            if np.isnan(g.next_tier[i]) or g.gap_next[i] > NEXT_MAX_MIN:
                continue
            xs.append(steps[i - SEQ + 1:i + 1]), tabs.append(g.loc[i, FEATURES['history']].values.astype(np.float32))
            ys.append(int(g.next_tier[i])), cur.append(int(g.tier[i])), ws.append(w)
    return np.stack(xs), np.stack(tabs), np.array(ys), np.array(cur), np.array(ws)


def metrics(y, p, proba=None):
    out = {'accuracy': accuracy_score(y, p), 'macroF1': f1_score(y, p, average='macro', labels=range(4), zero_division=0),
           'alertRecall': recall_score(y >= 2, p >= 2, zero_division=0), 'alertPrecision': precision_score(y >= 2, p >= 2, zero_division=0)}
    if proba is not None:
        out['alertAUC'] = roc_auc_score(y >= 2, proba[:, 2:].sum(1))
    return {k: round(float(v), 3) for k, v in out.items()}


def run(xs, tabs, ys, cur, tr, te):
    mu, sd = xs[tr].reshape(-1, xs.shape[2]).mean(0), xs[tr].reshape(-1, xs.shape[2]).std(0) + 1e-6
    xn = (xs - mu) / sd
    res = {'Persistence (baseline)': (cur[te], None)}
    for name, att in (('LSTM (their baseline)', False), ('Attention-LSTM (their model)', True)):
        m = train_lstm(xn[tr], ys[tr], att)
        pr = proba_lstm(m, xn[te])
        res[name] = (pr.argmax(1), pr)
    xgb = XGBClassifier(max_depth=7, learning_rate=0.01, n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                        n_jobs=4, random_state=SEED, verbosity=0)
    classes = np.unique(ys[tr])
    xgb.fit(tabs[tr], np.searchsorted(classes, ys[tr]))
    pr = np.zeros((len(te), 4))
    pr[:, classes] = xgb.predict_proba(tabs[te])
    res['XGBoost (our choice)'] = (pr.argmax(1), pr)
    return res


def main():
    d, info = load(True)
    d, _, _ = label(d, info)
    xs, tabs, ys, cur, ws = samples(d)
    print('samples', len(ys), 'workers', len(set(ws)), flush=True)
    report = {'title': 'Ullah & Khan (2026) attention-LSTM adapted to our wristband data', 'samples': int(len(ys)),
              'sequence': f'last {SEQ} readings', 'task': f'tier at the next reading within {NEXT_MAX_MIN} min (corrected data)'}
    # (1) their protocol: random 80:20 split of windows
    t0 = time.time()
    tr, te = train_test_split(np.arange(len(ys)), test_size=0.2, random_state=SEED, stratify=ys)
    r = run(xs, tabs, ys, cur, tr, te)
    report['randomSplit'] = {k: metrics(ys[te], p, pr) for k, (p, pr) in r.items()}
    print('random 80:20', json.dumps(report['randomSplit']), round(time.time() - t0), 's', flush=True)
    # (2) leave-one-worker-out: pooled predictions over held-out workers
    workers = [w for w in dict.fromkeys(ws) if (ws == w).sum() >= 30]
    pooled = {}
    for w in workers:
        te = np.where(ws == w)[0]
        tr = np.where(ws != w)[0]
        for k, (p, pr) in run(xs, tabs, ys, cur, tr, te).items():
            pooled.setdefault(k, ([], [], []))
            pooled[k][0].append(ys[te]), pooled[k][1].append(p), pooled[k][2].append(pr)
    report['lowo'] = {k: metrics(np.concatenate(a), np.concatenate(b), None if c[0] is None else np.vstack(c)) for k, (a, b, c) in pooled.items()}
    report['lowo']['workers'] = len(workers)
    print('LOWO', json.dumps(report['lowo']), round(time.time() - t0), 's', flush=True)
    (OUT / 'lstm_comparison.json').write_text(json.dumps(report, indent=1))
    print('saved', OUT / 'lstm_comparison.json')


if __name__ == '__main__':
    main()
