"""Agent 1 benchmarks on public construction data; results -> docs/agents/agent1-results.json, models -> data/models/workload.

VTT-ConIoT (13 workers x 16 tasks; COCO-17 video keypoints at 25 fps and hip/back/hand IMUs at 100 Hz of the same
sessions). All scores are leave-one-subject-out (the tested worker is never in training), on 2-s windows every 1 s,
the rate Agent 1 runs at:
  A  camera (pose) classifier: 16 tasks, the published 6 groups, and Agent 1's workload activities
  B  IMU classifier: hand sensor only (a wrist band) and all three sensors
  C  late fusion camera + hand IMU, also with 40 % of camera windows lost (occlusion)
  D  workload class from the predicted activity + measured intensity vs the class of the true activity (consistency
     of the rule table, not a metabolic validation)
  E  identity binding: does a hand-IMU recording match its own wrist track better than the other 12 workers'?
Published reference (Mäkelä et al. 2021, IMU, own protocol): up to 89 % accuracy (6 groups), 78 % (16 tasks).

Run:  cd engine && .venv/bin/python -m workload.study
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from . import features as F, imu, workload
from .activity import Classifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / 'docs' / 'agents' / 'agent1-results.json'
KP = imu.VTT / 'VTT-ConIoT-Video-Keypoints'
FPS, WIN_S, STEP_S = 10.0, 2.0, 1.0
VTT_MIN_CONF = 0.05  # VTT-ConIoT keypoint confidences are on a low scale (median ~0.15-0.3)
TASKS = {1: 'roll_painting', 2: 'spraying_paint', 3: 'levelling_paint', 4: 'vacuum_cleaning', 5: 'picking_objects',
         6: 'climbing_stairs', 7: 'jumping_down', 8: 'laying_back', 9: 'hands_up_high', 10: 'hands_up_low',
         11: 'crouch_floor', 12: 'kneel_floor', 13: 'walk_straight', 14: 'walk_winding', 15: 'pushing_cart', 16: 'stairs_up_down'}
GROUP6 = {1: 'painting', 2: 'painting', 3: 'painting', 4: 'cleaning', 5: 'cleaning', 6: 'climbing', 7: 'climbing',
          8: 'hands_up', 9: 'hands_up', 10: 'hands_up', 11: 'floor_work', 12: 'floor_work', 13: 'walking', 14: 'walking',
          15: 'walking', 16: 'climbing'}
# VTT tasks -> Agent 1 workload activities (painting/levelling with tools at the wall = hand-tool work)
CANON = {1: 'hand_tool', 2: 'hand_tool', 3: 'hand_tool', 4: 'push_pull', 5: 'lift_lower', 6: 'climb', 7: 'climb',
         8: 'overhead_work', 9: 'overhead_work', 10: 'overhead_work', 11: 'floor_work', 12: 'floor_work',
         13: 'walk', 14: 'walk', 15: 'push_pull', 16: 'climb'}


def load_keypoints(user: int, task: int) -> tuple[np.ndarray, np.ndarray] | None:
    p = KP / f'Subject_{user:02d}_Task_{task}.m2ts_keyPoints.csv'
    if not p.exists():
        return None
    d = pd.read_csv(p)
    t = d['timestamp'].to_numpy(float) / 1000
    kp = np.stack([d[[f'x{j}', f'y{j}', f'prob{j}']].to_numpy(float) for j in range(17)], axis=1)
    # resample to the live rate (nearest frame)
    tt = np.arange(0, t[-1], 1 / FPS)
    idx = np.clip(np.searchsorted(t, tt), 0, len(t) - 1)
    return tt, kp[idx]


def pose_windows(user, task):
    r = load_keypoints(user, task)
    if r is None:
        return []
    tt, kp = r
    f = F.frame_features(F.clean(kp, min_conf=VTT_MIN_CONF))
    win, step = int(WIN_S * FPS), int(STEP_S * FPS)
    out = []
    for s in range(0, len(tt) - win + 1, step):
        x, extra = F.window_features(f, slice(s, s + win), FPS)
        out.append((round(tt[s]), x, extra))
    return out


def imu_windows(user, task, sensors):
    df = imu.load_vtt_imu(user, task)
    if df is None:
        return []
    n, step = int(WIN_S * imu.IMU_HZ), int(STEP_S * imu.IMU_HZ)
    return [(round(s / imu.IMU_HZ), imu.window_features(df, s, n, sensors)) for s in range(0, len(df) - n + 1, step)]


def loso(X, y, groups, classes, names, n_splits: int | None = None, weight=None):
    """Out-of-group probabilities for every window: leave-one-group-out, or grouped k-fold when there are many groups
    (a group is never split between training and test)."""
    P = np.zeros((len(y), len(classes)))
    ug = np.unique(groups)
    if n_splits and len(ug) > n_splits:
        rng = np.random.default_rng(0)
        fold = dict(zip(ug, rng.permutation(len(ug)) % n_splits))
        folds = [np.array([fold[g] == k for g in groups]) for k in range(n_splits)]
    else:
        folds = [groups == g for g in ug]
    for te in folds:
        m = Classifier.train(X[~te], y[~te], classes, names, weight=None if weight is None else np.asarray(weight)[~te])
        P[te] = m.predict_proba(X[te])
    return P


def scores(y, pred, classes):
    return {'accuracy': round(float(accuracy_score(y, pred)), 3), 'macro_f1': round(float(f1_score(y, pred, average='macro')), 3),
            'per_class_f1': {c: round(float(v), 3) for c, v in zip(classes, f1_score(y, pred, labels=classes, average=None))},
            'confusion': {'labels': classes, 'matrix': confusion_matrix(y, pred, labels=classes).tolist()}}


def _save(res):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.write_text(json.dumps({**old, **res, 'results': {**old.get('results', {}), **res['results']}}, indent=1))


def main():
    t0 = time.time()
    res = {'dataset': 'VTT-ConIoT (Mäkelä et al. 2021, doi:10.5281/zenodo.4683703, CC BY 4.0)', 'protocol':
           'leave-one-subject-out over 13 workers; 2-s windows every 1 s; pose resampled to 10 fps', 'results': {}}
    # ---- A: camera (pose)
    rows = []
    for u in range(1, 14):
        for k in TASKS:
            for t, x, extra in pose_windows(u, k):
                rows.append({'user': u, 'task': k, 't': t, 'x': x, 'it': extra['intensity'], 'q': extra['quality']})
    X = np.stack([r['x'] for r in rows])
    groups = np.array([r['user'] for r in rows])
    names = F.feature_names()
    A = {'windows': len(rows), 'workers': int(len(np.unique(groups)))}
    probs_pose = {}
    for label, mapping in (('tasks16', TASKS), ('groups6', GROUP6), ('workload_activities', CANON)):
        y = np.array([mapping[r['task']] for r in rows])
        classes = sorted(set(y))
        P = loso(X, y, groups, classes, names)
        pred = np.array(classes)[P.argmax(1)]
        A[label] = scores(y, pred, classes)
        probs_pose[label] = (P, classes)
        print('A', label, A[label]['accuracy'], A[label]['macro_f1'], round(time.time() - t0))
    res['results']['A_camera_pose'] = A
    # final camera model on all workers (what Agent 1 loads), with its model card
    yc = np.array([CANON[r['task']] for r in rows])
    cls_c = sorted(set(yc))
    card = {'name': 'activity-pose-vtt-0.1', 'trained_on': res['dataset'], 'windows': len(rows), 'classes': cls_c,
            'features': 'pose (COCO-17) window statistics, features.window_features', 'fps': FPS, 'window_s': WIN_S,
            'loso_macro_f1': A['workload_activities']['macro_f1'], 'loso_accuracy': A['workload_activities']['accuracy'],
            'mapping': {c: c for c in cls_c}, 'licence': 'trained on CC BY 4.0 data (attribution: VTT Technical Research Centre of Finland)',
            'limits': 'staged tasks indoors, one fixed camera, 13 workers; no carrying, digging, idle or machine classes'}
    Classifier.train(X, yc, cls_c, names, card=card).save('activity-pose')
    _save(res)

    # ---- B: IMU (hand only = wrist band; all sensors)
    B = {}
    imu_P = {}
    for label, sensors in (('hand', ('hand',)), ('all_three', imu.SENSORS)):
        irows = []
        for u in range(1, 14):
            for k in TASKS:
                for t, x in imu_windows(u, k, sensors):
                    irows.append({'user': u, 'task': k, 't': t, 'x': x})
        Xi = np.stack([r['x'] for r in irows])
        gi = np.array([r['user'] for r in irows])
        B[label] = {'windows': len(irows)}
        for lab2, mapping in (('tasks16', TASKS), ('groups6', GROUP6), ('workload_activities', CANON)):
            y = np.array([mapping[r['task']] for r in irows])
            classes = sorted(set(y))
            P = loso(Xi, y, gi, classes, imu.feature_names(sensors))
            B[label][lab2] = scores(y, np.array(classes)[P.argmax(1)], classes)
            print('B', label, lab2, B[label][lab2]['accuracy'], B[label][lab2]['macro_f1'], round(time.time() - t0))
            if lab2 == 'workload_activities':
                imu_P[label] = ({(r['user'], r['task'], r['t']): P[i] for i, r in enumerate(irows)}, classes)
        if label == 'hand':
            yh = np.array([CANON[r['task']] for r in irows])
            Classifier.train(Xi, yh, sorted(set(yh)), imu.feature_names(sensors), card={
                'name': 'activity-imu-hand-vtt-0.1', 'trained_on': res['dataset'], 'classes': sorted(set(yh)), 'sensor': 'hand IMU (wrist band proxy)',
                'loso_macro_f1': B['hand']['workload_activities']['macro_f1']}).save('activity-imu-hand')
    res['results']['B_imu'] = B
    _save(res)

    # ---- C: fusion camera + hand IMU on the same windows (sessions start together; same task and second)
    Pp, cls_p = probs_pose['workload_activities']
    hand, cls_i = imu_P['hand']
    assert cls_p == cls_i
    keys = [(r['user'], r['task'], r['t']) for r in rows]
    both = [i for i, k in enumerate(keys) if k in hand]
    y = np.array([CANON[rows[i]['task']] for i in both])
    Pc = Pp[both]
    Pi = np.stack([hand[keys[i]] for i in both])
    rng = np.random.default_rng(0)
    lost = rng.random(len(both)) < 0.4
    C = {'windows': len(both)}
    for name, P in (('camera', Pc), ('hand_imu', Pi), ('fused', (Pc + Pi) / 2),
                    ('camera_40pct_lost', np.where(lost[:, None], np.nan, Pc)),
                    ('fused_40pct_camera_lost', np.where(lost[:, None], Pi, (Pc + Pi) / 2))):
        ok = np.isfinite(P).all(1)
        pred = np.array(cls_p)[np.nan_to_num(P).argmax(1)]
        C[name] = {'coverage': round(float(ok.mean()), 3), **{k: v for k, v in scores(y[ok], pred[ok], cls_p).items() if k != 'confusion'}}
        print('C', name, C[name]['coverage'], C[name]['accuracy'], C[name]['macro_f1'])
    res['results']['C_fusion'] = C
    _save(res)

    # ---- D: workload class consistency (predicted activity + measured intensity vs true activity's class)
    r_ = workload.rules()
    ref, got = [], []
    order = workload.CLASSES
    for i, r in enumerate(rows):  # same measured intensity on both sides: only recognition errors can differ
        true = CANON[r['task']]
        ref.append(order.index(workload.estimate({true: 1.0}, r['it'], 1.0)['class']))
        p = {c: float(v) for c, v in zip(cls_p, Pp[i])}
        got.append(order.index(workload.estimate(p, r['it'], 1.0)['class']))
    ref, got = np.array(ref), np.array(got)
    res['results']['D_workload_consistency'] = {
        'note': 'reference = workload class the rules give for the TRUE activity with the same measured intensity; prediction = '
                'the class for the PREDICTED activity probabilities. Measures how often recognition errors change the workload '
                'class. NOT a metabolic validation (that needs indirect calorimetry).',
        'exact': round(float((ref == got).mean()), 3), 'within_one_class': round(float((np.abs(ref - got) <= 1).mean()), 3),
        'quadratic_kappa': round(float(cohen_kappa_score(ref, got, weights='quadratic')), 3),
        'reference_classes': {order[k]: int((ref == k).sum()) for k in range(len(order))}}
    print('D', res['results']['D_workload_consistency'])

    # ---- E: identity binding by motion matching (hand IMU vs wrist tracks of all 13 workers, same task)
    E = {'tasks': {}, 'note': 'for each worker and task: is the own wrist track the best match among the 13 workers\' tracks '
                              'of that task (chance = 1/13 = 7.7 %)'}
    hits = []
    for k in (1, 3, 5, 9, 11, 13, 14, 15):
        tracks = {}
        for u in range(1, 14):
            r = load_keypoints(u, k)
            if r is not None:
                kp = F.clean(r[1], min_conf=VTT_MIN_CONF)
                tracks[u] = (kp[:, 9, :2], kp[:, 10, :2])
        th = []
        for u in tracks:
            df = imu.load_vtt_imu(u, k)
            if df is None:
                continue
            a = df['hand_tot_g'].to_numpy(float)
            sc = {v: max(imu.match_score(a, imu.IMU_HZ, tracks[v][0], FPS, 3.0)[0],
                         imu.match_score(a, imu.IMU_HZ, tracks[v][1], FPS, 3.0)[0]) for v in tracks}
            th.append(max(sc, key=sc.get) == u)
        E['tasks'][TASKS[k]] = round(float(np.mean(th)), 3) if th else None
        hits += th
        print('E', TASKS[k], E['tasks'][TASKS[k]])
    E['top1_all'] = round(float(np.mean(hits)), 3)
    res['results']['E_identity_binding'] = E
    res['seconds'] = round(time.time() - t0)
    _save(res)
    print('wrote', OUT, res['seconds'], 's')


if __name__ == '__main__':
    main()
