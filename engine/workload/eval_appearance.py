"""Does appearance (X-CLIP) beat pose on real site footage? SARD, grouped 5-fold by source video.

  zero-shot      X-CLIP + text descriptions, no training at all (a ready-made model on a new site)
  appearance     logistic regression on X-CLIP embeddings
  pose           XGBoost on pose windows (the v0.1 features)
  combined       logistic regression on [X-CLIP embedding, zero-shot scores] + pose model probabilities (stacked)
Run after `python -m workload.appearance`:  cd engine && .venv/bin/python -m workload.eval_appearance
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from . import datasets as D, features as F
from .activity import Classifier
from .train import OUT, folds

SARD = D.SARD_MAP


def main():
    z = np.load(D.CACHE / 'xclip_sard.npz', allow_pickle=False)
    classes = [str(c) for c in z['classes']]
    y = np.array([SARD[str(l)] for l in z['label']])
    stems = [str(c).split('__', 1)[1] for c in z['clip']]
    g = np.array([D.sard_group(s) for s in stems])
    emb, zs = z['emb'], z['zs']
    present = sorted(set(y))
    res = {'windows': int(len(y)), 'source_videos': int(len(set(g))), 'classes_present': present}

    def sc(pred):
        return {'accuracy': round(float(accuracy_score(y, pred)), 3),
                'macro_f1': round(float(f1_score(y, pred, labels=present, average='macro')), 3),
                'per_class_f1': {c: round(float(v), 3) for c, v in zip(present, f1_score(y, pred, labels=present, average=None))}}

    # zero-shot among all 11 activities, and among the 4 present (upper bound)
    res['zero_shot_all_activities'] = sc(np.array(classes)[zs.argmax(1)])
    ip = [classes.index(c) for c in present]
    res['zero_shot_present_only'] = sc(np.array(present)[zs[:, ip].argmax(1)])
    # appearance probe and pose model, out of fold
    Pa = np.zeros((len(y), len(present)))
    for te in folds(g):
        m = LogisticRegression(C=2.0, max_iter=2000, class_weight='balanced').fit(np.c_[emb, zs][~te], y[~te])
        Pa[te] = m.predict_proba(np.c_[emb, zs][te])[:, [list(m.classes_).index(c) for c in present]]
    res['appearance_probe'] = sc(np.array(present)[Pa.argmax(1)])
    # pose windows for the same clips: rebuild per clip and align by window index
    from .sard import CACHE as SC
    pose = {}
    for c in sorted(SC.glob('*.npz')):
        d = np.load(c, allow_pickle=False)
        if len(d['kp']):
            f = F.frame_features(F.clean(d['kp']))
            win, step = 16, 8
            pose[c.stem] = [F.window_features(f, slice(s, s + win), 8.0)[0] for s in range(0, len(d['kp']) - win + 1, step)]
    keep = np.array([str(c) in pose and int(w) < len(pose[str(c)]) for c, w in zip(z['clip'], z['win'])])
    Xp = np.stack([pose[str(c)][int(w)] if k else np.zeros(len(F.feature_names()), np.float32)
                   for c, w, k in zip(z['clip'], z['win'], keep)])
    Pp = np.zeros((len(y), len(present)))
    for te in folds(g):
        tr = ~te & keep
        m = Classifier.train(Xp[tr], y[tr], present, F.feature_names())
        Pp[te] = m.predict_proba(Xp[te])
    res['pose_xgboost'] = sc(np.array(present)[Pp.argmax(1)])
    # combined: stack both out-of-fold probability sets (second-level fold split avoids leakage)
    S = np.c_[Pa, Pp]
    Pc = np.zeros_like(Pa)
    for te in folds(g, seed=1):
        m = LogisticRegression(max_iter=2000, class_weight='balanced').fit(S[~te], y[~te])
        Pc[te] = m.predict_proba(S[te])[:, [list(m.classes_).index(c) for c in present]]
    res['combined_stacked'] = sc(np.array(present)[Pc.argmax(1)])
    res['simple_average'] = sc(np.array(present)[(Pa + Pp).argmax(1)])
    for k, v in res.items():
        if isinstance(v, dict):
            print(k, v['accuracy'], v['macro_f1'], v['per_class_f1'])
    r = json.loads(OUT.read_text())
    r['results']['I_appearance_xclip'] = res
    OUT.write_text(json.dumps(r, indent=1))




def fit_final():
    """The appearance classifier Agent 1 ships: logistic regression on [X-CLIP embedding, zero-shot scores] over
    every SARD window (classes it has real examples of); other activities come from zero-shot (appearance.combine)."""
    import joblib
    z = np.load(D.CACHE / 'xclip_sard.npz', allow_pickle=False)
    y = np.array([SARD[str(l)] for l in z['label']])
    m = LogisticRegression(C=2.0, max_iter=3000, class_weight='balanced').fit(np.c_[z['emb'], z['zs']], y)
    r = json.loads(OUT.read_text())['results'].get('I_appearance_xclip', {})
    card = {'name': 'activity-appearance-xclip-0.1', 'backbone': 'microsoft/xclip-base-patch32 (MIT)', 'probe': 'logistic regression',
            'trained_classes': list(m.classes_), 'zero_shot_classes': [str(c) for c in z['classes']],
            'trained_on': f'SARD real footage, {len(y)} windows, {len(set(D.sard_group(str(c).split("__", 1)[1]) for c in z["clip"]))} source videos',
            'real_site_cv': r.get('appearance_probe'), 'zero_shot_cv': r.get('zero_shot_all_activities')}
    from .activity import MODEL_DIR
    joblib.dump({'model': m, 'classes': list(m.classes_), 'zs_classes': [str(c) for c in z['classes']]}, MODEL_DIR / 'activity-appearance.joblib')
    (MODEL_DIR / 'activity-appearance.card.json').write_text(json.dumps(card, indent=1))
    print('saved', card['name'], card['trained_classes'])


if __name__ == '__main__':
    main()
    fit_final()
