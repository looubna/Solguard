"""Train Agent 1's activity model on every source and measure what matters for a new site: accuracy on real
construction footage from source videos never seen in training.

  real-site test   SARD, grouped 5-fold by source video (a video's clips are never split)
  M0  SARD only                 (what a single dataset gives)
  M1  SARD + VTT                (the v0.1 model)
  M2  SARD + VTT + HMDB + CMDL  (all sources, each source weighted equally)
  Z   VTT + HMDB + CMDL only, tested on all of SARD: a ready-made model on a site it has never seen
Also: HMDB (real video) grouped 5-fold for idle / walking / climbing, with the all-source model.
The final model (all sources) is saved as data/models/workload/activity-pose with its card.

Run:  cd engine && .venv/bin/python -m workload.train
"""
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from . import datasets as D, features as F
from .activity import Classifier

OUT = Path(__file__).resolve().parents[2] / 'docs' / 'agents' / 'agent1-results.json'


def folds(groups, k=5, seed=0):
    ug = np.unique(groups)
    f = dict(zip(ug, np.random.default_rng(seed).permutation(len(ug)) % k))
    return [np.array([f[g] == i for g in groups]) for i in range(k)]


def weights(src):
    """Each source carries the same total weight."""
    w = np.ones(len(src))
    for s in np.unique(src):
        w[src == s] = len(src) / (len(np.unique(src)) * (src == s).sum())
    return w


def score(y, pred, labels):
    present = sorted(set(y))
    return {'accuracy': round(float(accuracy_score(y, pred)), 3),
            'macro_f1': round(float(f1_score(y, pred, labels=present, average='macro')), 3),
            'per_class_f1': {c: round(float(v), 3) for c, v in zip(present, f1_score(y, pred, labels=present, average=None))},
            'confusion': {'labels': labels, 'matrix': confusion_matrix(y, pred, labels=labels).tolist()}}


def main():
    t0 = time.time()
    data = {n: D.load(n) for n in D.SOURCES}
    for n, (X, y, g) in data.items():
        print(n, X.shape)
    names = F.feature_names()
    Xs, ys, gs = data['sard']
    labels = sorted(set(np.concatenate([d[1] for d in data.values()])))
    res = {'protocol': 'real-site test = SARD grouped 5-fold by source video; sources weighted equally', 'windows':
           {n: int(len(d[1])) for n, d in data.items()}, 'classes': labels}

    def run(extra: list[str], name: str):
        P = np.empty(len(ys), dtype=object)
        for te in folds(gs):
            parts = [(Xs[~te], ys[~te], np.array(['sard'] * (~te).sum()))] + [(data[e][0], data[e][1], np.array([e] * len(data[e][1]))) for e in extra]
            X = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts]); src = np.concatenate([p[2] for p in parts])
            cls = sorted(set(y))
            m = Classifier.train(X, y, cls, names, weight=weights(src))
            P[te] = np.array(cls)[m.predict_proba(Xs[te]).argmax(1)]
        r = score(ys, P.astype(str), labels)
        print(name, r['accuracy'], r['macro_f1'], r['per_class_f1'], round(time.time() - t0))
        return r

    res['M0_sard_only'] = run([], 'M0')
    res['M1_sard_vtt'] = run(['vtt'], 'M1')
    res['M2_all_sources'] = run(['vtt', 'hmdb', 'cmdl'], 'M2')
    # Z: never seen SARD at all
    parts = [data[e] for e in ('vtt', 'hmdb', 'cmdl')]
    X = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    src = np.concatenate([[e] * len(data[e][1]) for e in ('vtt', 'hmdb', 'cmdl')])
    cls = sorted(set(y))
    m = Classifier.train(X, y, cls, names, weight=weights(src))
    res['Z_zero_shot_new_site'] = score(ys, np.array(cls)[m.predict_proba(Xs).argmax(1)], labels)
    print('Z', res['Z_zero_shot_new_site']['accuracy'], res['Z_zero_shot_new_site']['macro_f1'], res['Z_zero_shot_new_site']['per_class_f1'])
    # HMDB (real video): grouped 5-fold with all sources
    Xh, yh, gh = data['hmdb']
    Ph = np.empty(len(yh), dtype=object)
    for te in folds(gh):
        parts = [(Xh[~te], yh[~te], 'hmdb')] + [(data[e][0], data[e][1], e) for e in ('vtt', 'sard', 'cmdl')]
        X = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
        src = np.concatenate([[p[2]] * len(p[1]) for p in parts])
        cls = sorted(set(y))
        mm = Classifier.train(X, y, cls, names, weight=weights(src))
        Ph[te] = np.array(cls)[mm.predict_proba(Xh[te]).argmax(1)]
    res['H_hmdb_real_video'] = score(yh, Ph.astype(str), labels)
    print('H', res['H_hmdb_real_video']['accuracy'], res['H_hmdb_real_video']['macro_f1'], res['H_hmdb_real_video']['per_class_f1'])
    # final model: everything
    X = np.vstack([d[0] for d in data.values()]); y = np.concatenate([d[1] for d in data.values()])
    src = np.concatenate([[n] * len(d[1]) for n, d in data.items()])
    card = {'name': 'activity-pose-all-0.2', 'classes': labels, 'windows': int(len(y)), 'sources': res['windows'],
            'trained_on': 'VTT-ConIoT + SARD (real footage via RTMPose) + HMDB51 skeletons + CMDL projected to 2D (multi-view)',
            'source_weighting': 'equal', 'real_site_macro_f1': res['M2_all_sources']['macro_f1'],
            'real_site_accuracy': res['M2_all_sources']['accuracy'], 'zero_shot_macro_f1': res['Z_zero_shot_new_site']['macro_f1'],
            'mapping': {c: c for c in labels}, 'window_s': D.WIN_S, 'fps': D.FPS}
    Classifier.train(X, y, labels, names, card=card, weight=weights(src)).save('activity-pose')
    r = json.loads(OUT.read_text()) if OUT.exists() else {'results': {}}
    res['seconds'] = round(time.time() - t0)
    r['results']['H_more_data_training'] = res
    OUT.write_text(json.dumps(r, indent=1))
    print('wrote', OUT, res['seconds'], 's')


if __name__ == '__main__':
    main()
