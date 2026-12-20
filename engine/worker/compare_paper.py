"""Mou et al. (2026) protocols on the released data, side by side with the numbers the paper reports.

Protocol 1 (paper Table 13, "next-step forecasting"): time-ordered blocks, first 60 % train, next 20 % validation (not
used: the paper's tuned settings are taken as given), last 20 % test; target = tier at the worker's next reading, any gap.
Protocol 2 (paper Table 12, LOWO): one worker held out at a time; macro-F1 and Extreme recall per worker, mean +/- std.
Features as in the paper's code: the five raw signals + their clinical scores. Models: XGBoost (Table 8), Random Forest,
Logistic Regression, linear SVM, plus the persistence baseline the paper does not report. Data: as released (A) and with
the swapped blood pressures corrected (B), labelled exactly as in worker/study.py (K-means k = 8, two clusters per tier).

Run:  cd engine && .venv/bin/python -m worker.compare_paper      (writes docs/worker/paper_comparison.json)
"""
import json
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from .study import CORE, OUT, SEED, label, load

warnings.filterwarnings('ignore')
FEATS = CORE + [c + '_s' for c in CORE]
PAPER = {  # reported in Mou et al. (2026)
    'protocol1': {'XGBoost': {'accuracy': 0.6544, 'macroF1': 0.6996, 'extremeRecall': 0.9514},
                  'Random Forest': {'accuracy': 0.6389, 'macroF1': 0.6854, 'extremeRecall': 0.9471},
                  'Logistic Regression': {'accuracy': 0.7120, 'macroF1': 0.7502, 'extremeRecall': 0.9524},
                  'SVM (linear)': {'accuracy': 0.6783, 'macroF1': 0.7223, 'extremeRecall': 0.9524}},
    'protocol2': {'XGBoost': {'macroF1': '0.538 ± 0.117', 'extremeRecall': '0.546 ± 0.258'},
                  'Random Forest': {'macroF1': '0.539 ± 0.117', 'extremeRecall': '0.546 ± 0.258'},
                  'Logistic Regression': {'macroF1': '0.537 ± 0.117', 'extremeRecall': '0.546 ± 0.258'}},
}
MODELS = {
    'XGBoost': lambda: XGBClassifier(max_depth=7, learning_rate=0.01, n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                                     n_jobs=4, random_state=SEED, verbosity=0),
    'Random Forest': lambda: RandomForestClassifier(300, n_jobs=-1, random_state=SEED),
    'Logistic Regression': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    'SVM (linear)': lambda: make_pipeline(StandardScaler(), LinearSVC(dual=False)),
}


def scores(y, p):
    return {'accuracy': round(accuracy_score(y, p), 4), 'macroF1': round(f1_score(y, p, average='macro', labels=range(4), zero_division=0), 4),
            'extremeRecall': round(recall_score(y == 3, p == 3, zero_division=0), 4) if (y == 3).any() else None}


def fit_predict(make, tr, te):
    m = make()
    classes = np.unique(tr.next_tier)
    m.fit(tr[FEATS].values, np.searchsorted(classes, tr.next_tier.values))  # XGBoost wants 0..k-1
    return classes[m.predict(te[FEATS].values)]


def protocol1(d):
    data = d[d.next_tier.notna()].sort_values('t').copy()
    data['next_tier'] = data.next_tier.astype(int)
    n = len(data)
    tr, te = data.iloc[:int(.6 * n)], data.iloc[int(.8 * n):]
    out = {'trainUntil': str(tr.t.max())[:16], 'testFrom': str(te.t.min())[:16], 'nTest': len(te),
           'testTierShare': {k: round(float(v), 3) for k, v in te.next_tier.value_counts(normalize=True).sort_index().items()},
           'models': {'Persistence (baseline)': scores(te.next_tier.values, te.tier.values)}}
    for name, make in MODELS.items():
        out['models'][name] = scores(te.next_tier.values, fit_predict(make, tr, te))
    return out


def protocol2(d):
    data = d[d.next_tier.notna()].copy()
    data['next_tier'] = data.next_tier.astype(int)
    workers = [w for w, k in data.worker.value_counts().items() if k >= 30]
    res = {'workers': len(workers), 'models': {}}
    for name, make in {'Persistence (baseline)': None, **MODELS}.items():
        f1s, ext = [], []
        for w in workers:
            tr, te = data[data.worker != w], data[data.worker == w]
            p = te.tier.values if make is None else fit_predict(make, tr, te)
            s = scores(te.next_tier.values, p)
            f1s.append(s['macroF1'])
            if s['extremeRecall'] is not None:
                ext.append(s['extremeRecall'])
        res['models'][name] = {'macroF1': f'{np.mean(f1s):.3f} ± {np.std(f1s):.3f}',
                               'extremeRecall': f'{np.mean(ext):.3f} ± {np.std(ext):.3f}' if ext else 'no Extreme readings',
                               'workersWithExtreme': len(ext)}
    return res


def main():
    report = {'title': 'Mou et al. (2026) protocols: paper vs. this reproduction', 'paper': PAPER, 'data': {}, 'protocol1': {}, 'protocol2': {}}
    for version, correct in (('A_as_released', False), ('B_corrected', True)):
        d, info = load(correct)
        d, _, _ = label(d, info)
        report['data'][version] = {k: info[k] for k in ('rows', 'workers', 'tierShare') if k in info} | (
            {'swappedFixed': info['swappedFixed']} if correct else {})
        report['protocol1'][version] = protocol1(d)
        print(version, 'P1', json.dumps(report['protocol1'][version]['models']), flush=True)
        report['protocol2'][version] = protocol2(d)
        print(version, 'P2', json.dumps(report['protocol2'][version]['models'], ensure_ascii=False), flush=True)
    (OUT / 'paper_comparison.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print('saved', OUT / 'paper_comparison.json')


if __name__ == '__main__':
    main()
