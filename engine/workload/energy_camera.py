"""Can the camera + pose model estimate metabolic rate M? A test on Slade et al. 2021 (Nature Communications 12:4312,
data: simtk.org/projects/energy-est, MIT use agreement), using only what a site camera would see.

13 people on a treadmill, 5 min per condition, reference = gas analyser (COSMED Quark CPET, steady state, W):
  C02-C07 walking/running at 0.75, 1.25, 1.75, 2.25, 2.75, 3.25 m/s   C08 sideways 1 m/s   C09 backwards 1 m/s
  C10 hopping in place   C11 / C12 walking 1.25 m/s with +10 % / +20 % of body weight (vest)
(order and speeds from the paper's Methods; the data's weight column includes the vest in C11/C12, so body mass is
taken from C02.)

What a camera sees, simulated from the recorded data (the insoles, chest IMU and muscle sensors are NOT used):
  pose     hip and knee flexion (the data's joint angles, radians -> degrees, unsigned as a 2D camera angle; no ankle:
           the camera's 17-point skeleton has no toes), cut to 10 frames/s (Agent 1's rate) with random error added
           (SD 5 deg; 0 and 10 deg also tested): monocular pose differs from lab motion capture by about 5-10 deg in the
           sagittal plane. Features: workload.effort.gait_features, the same code the live system uses
  speed    treadmill speed with 10 % random error per window (the camera's ground track on the site plane)
  body     body mass and height from the worker register

Scenarios (every trained model is tested on people it never saw: leave one person out):
  F   formula from camera speed only (Pandolf 1977 below 2 m/s, ACSM running above; level, no load)
  P   pose only (ML)
  PS  pose + speed (ML)
  REF thigh + shank IMU (the paper's sensors), for reference only: what real leg sensors would give
Load: the error on the vest conditions, and whether pose + speed can tell 0 / 10 / 20 % load apart.

Run: .venv/bin/python -m workload.energy_camera  -> docs/agents/energy_camera_results.json
"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .effort import GAIT, gait_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'energy' / 'slade2021' / 'supp' / 'Supplementary data' / 'Wearable sensor set' / 'test_datasets' / \
    'raw_wearable_timeseries' / 'raw_wearable_ts'
OUT = ROOT.parent / 'docs' / 'agents' / 'energy_camera_results.json'
HZ, CAM_HZ, WIN_S, USE_LAST_S = 100, 10, 30, 180
SPEED = {'C02': 0.75, 'C03': 1.25, 'C04': 1.75, 'C05': 2.25, 'C06': 2.75, 'C07': 3.25, 'C08': 1.0, 'C09': 1.0,
         'C10': 0.0, 'C11': 1.25, 'C12': 1.25}
LOAD_PCT = {'C11': 10, 'C12': 20}
KIND = {'C02': 'walk', 'C03': 'walk', 'C04': 'walk', 'C05': 'run', 'C06': 'run', 'C07': 'run', 'C08': 'sideways',
        'C09': 'backwards', 'C10': 'hop', 'C11': 'loaded', 'C12': 'loaded'}
JOINTS = ['ANG_hip_flex_L', 'ANG_knee_L']  # radians in the data; the camera gives no ankle angle (no toe keypoints)
LEG_IMU = [f'IMU_{s}_{p}_{a}_L' for s in ('acc', 'gyro') for p in ('lowleg', 'upleg') for a in 'xyz']


def features_list() -> list[str]:
    return [c.strip() for c in (DATA / '_dataset_specifics' / 'features.csv').read_text().split('\n')[0].split(',') if c.strip()]


def imu_features(x: np.ndarray) -> dict:
    out = {}
    for k in range(x.shape[1]):
        out[f'imu{k}_sd'] = float(x[:, k].std())
        out[f'imu{k}_rms'] = float(np.sqrt((x[:, k] ** 2).mean()))
    return out


def build(noise_deg: float = 5.0, speed_err: float = 0.10, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = features_list()
    ji = [cols.index(j) for j in JOINTS]
    ii = [cols.index(c) for c in LEG_IMU]
    body = {}
    rows = []
    for d in sorted(glob.glob(str(DATA / 'S*C*'))):
        s, c = re.match(r'.*(S\d+)(C\d+)$', d).groups()
        x = np.loadtxt(f'{d}/x.csv', delimiter=',', ndmin=2)
        y = float(np.loadtxt(f'{d}/y.csv', ndmin=1)[0])
        if c == 'C02':
            body[s] = (x[0, 0], x[0, 1])
        rows.append((s, c, x, y))
    out = []
    for s, c, x, y in rows:
        mass, height = body[s]
        x = x[-USE_LAST_S * HZ:]
        step = HZ // CAM_HZ
        for w0 in range(0, len(x) - WIN_S * HZ + 1, WIN_S * HZ):
            seg = x[w0:w0 + WIN_S * HZ]
            # as a camera measures them: degrees, unsigned (2D angle between segments), random pose error, 10 frames/s
            ang = np.abs(np.degrees(seg[::step, ji]))
            if noise_deg:
                ang = ang + rng.normal(0, noise_deg, ang.shape)
            gf = gait_features(ang[:, 0], ang[:, 1], CAM_HZ)
            if gf is None:
                continue
            out.append({'person': s, 'cond': c, 'kind': KIND[c], 'M_ref': y, 'mass': mass, 'height': height,
                        'load_pct': LOAD_PCT.get(c, 0), 'speed_true': SPEED[c],
                        'speed_cam': SPEED[c] * (1 + rng.normal(0, speed_err)) if SPEED[c] > 0 else 0.0,
                        **gf, **imu_features(seg[:, ii])})
    return pd.DataFrame(out)


def pandolf(W, L, V, G=0.0, eta=1.0):
    return 1.5 * W + 2.0 * (W + L) * (L / W) ** 2 + eta * (W + L) * (1.5 * V ** 2 + 0.35 * V * G)


def formula(df: pd.DataFrame) -> np.ndarray:
    """Camera speed only, no training: Pandolf (no load, level) below 2 m/s; ACSM running above (W = VO2 x mass x 20.1/60)."""
    v = df['speed_cam'].to_numpy()
    m = df['mass'].to_numpy()
    walk = pandolf(m, 0.0, v)
    run = (3.5 + 0.2 * v * 60) * m * 20.1 / 60
    stand = 1.5 * m  # Pandolf standing term
    return np.where(v <= 0.05, stand, np.where(v < 2.0, walk, run))


POSE = GAIT
BODY = ['mass', 'height']


def loso(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    from xgboost import XGBRegressor
    pred = np.full(len(df), np.nan)
    for p in df['person'].unique():
        tr, te = (df['person'] != p).to_numpy(), (df['person'] == p).to_numpy()
        m = XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=3, random_state=0)
        m.fit(df.loc[tr, cols], df.loc[tr, 'M_ref'])
        pred[te] = m.predict(df.loc[te, cols])
    return pred


def scores(df: pd.DataFrame, p: np.ndarray) -> dict:
    # one value per person and condition (the average of its 30 s windows), as the reference is steady state
    g = df.assign(p=p).groupby(['person', 'cond']).agg(y=('M_ref', 'first'), p=('p', 'mean'), kind=('kind', 'first')).reset_index()
    e = g['p'] - g['y']
    out = {'n_person_conditions': int(len(g)), 'mae_w': round(float(e.abs().mean()), 1), 'bias_w': round(float(e.mean()), 1),
           'mape_pct': round(float(100 * (e.abs() / g['y']).mean()), 1), 'r': round(float(np.corrcoef(g['y'], g['p'])[0, 1]), 3)}
    out['mae_by_kind_w'] = {k: round(float(e[g['kind'] == k].abs().mean()), 1) for k in sorted(g['kind'].unique())}
    out['mape_by_kind_pct'] = {k: round(float(100 * (e.abs() / g['y'])[g['kind'] == k].mean()), 1) for k in sorted(g['kind'].unique())}
    out['per_person_mae_w'] = {k: round(float(v), 1) for k, v in e.abs().groupby(g['person']).mean().items()}
    return out


def load_classifier(df: pd.DataFrame, cols: list[str]) -> dict:
    """Walking at 1.25 m/s with 0 / 10 / 20 % body-weight load (C03, C11, C12): can the inputs tell the load? (new people)"""
    from xgboost import XGBClassifier
    d = df[df['cond'].isin(['C03', 'C11', 'C12'])].reset_index(drop=True)
    lab = d['load_pct'].map({0: 0, 10: 1, 20: 2}).to_numpy()
    pred = np.full(len(d), -1)
    for p in d['person'].unique():
        tr, te = (d['person'] != p).to_numpy(), (d['person'] == p).to_numpy()
        m = XGBClassifier(n_estimators=300, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)
        m.fit(d.loc[tr, cols], lab[tr])
        pred[te] = m.predict(d.loc[te, cols])
    two = (lab > 0) == (pred > 0)
    return {'windows': int(len(d)), 'accuracy_3_levels': round(float((pred == lab).mean()), 3),
            'accuracy_loaded_vs_not': round(float(two.mean()), 3), 'chance_3_levels': 0.333}


def leave_condition_out(df: pd.DataFrame, cols: list[str]) -> dict:
    """Harder test: a whole kind of task is left out of training (and the test person too), as a new task on a site."""
    from xgboost import XGBRegressor
    out = {}
    for kind in ('loaded', 'sideways', 'backwards', 'hop', 'run'):
        pred = np.full(len(df), np.nan)
        te_kind = (df['kind'] == kind).to_numpy()
        for p in df['person'].unique():
            te = te_kind & (df['person'] == p).to_numpy()
            tr = ~te_kind & (df['person'] != p).to_numpy()
            m = XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=3, random_state=0)
            m.fit(df.loc[tr, cols], df.loc[tr, 'M_ref'])
            pred[te] = m.predict(df.loc[te, cols])
        d = df[te_kind]
        sc = scores(d.reset_index(drop=True), pred[te_kind])
        out[kind] = {'mae_w': sc['mae_w'], 'mape_pct': sc['mape_pct'], 'bias_w': sc['bias_w']}
    return out


def load_effect(df: pd.DataFrame) -> dict:
    g = df.groupby(['person', 'cond'])['M_ref'].first().unstack()
    r = {}
    for c, pct in LOAD_PCT.items():
        d = g[c] - g['C03']
        r[f'+{pct}%_bodyweight'] = {'extra_w_mean': round(float(d.mean()), 1), 'extra_pct_mean': round(float((100 * d / g['C03']).mean()), 1)}
    return r


def paired(df, a, b):
    from scipy.stats import wilcoxon
    pa, pb = scores(df, a)['per_person_mae_w'], scores(df, b)['per_person_mae_w']
    k = sorted(pa)
    x, y = np.array([pa[i] for i in k]), np.array([pb[i] for i in k])
    return {'mae_a': round(float(x.mean()), 1), 'mae_b': round(float(y.mean()), 1), 'b_better_for': int((y < x).sum()),
            'people': len(k), 'p': round(float(wilcoxon(x, y).pvalue), 4)}


def main():
    res = {'dataset': 'Slade et al. 2021 (Nat Commun 12:4312), wearable sensor set: 13 people x 11 conditions',
           'reference': 'gas analyser, steady state, W', 'test': 'leave one person out; scored per person and condition',
           'camera_simulation': {'frame_rate_hz': CAM_HZ, 'speed_error_sd': 0.10, 'angles': JOINTS}, 'by_noise': {}}
    for noise in (5.0, 0.0, 10.0):
        df = build(noise_deg=noise)
        r = {'windows': int(len(df))}
        pr = {'F_formula_speed': formula(df), 'P_pose': loso(df, POSE + BODY), 'PS_pose_speed': loso(df, POSE + BODY + ['speed_cam'])}
        if noise == 5.0:
            pr['REF_leg_imu'] = loso(df, [c for c in df if c.startswith('imu')] + BODY)
        r['methods'] = {k: scores(df, v) for k, v in pr.items()}
        if noise == 5.0:
            r['load'] = {'pose_speed': load_classifier(df, POSE + BODY + ['speed_cam']),
                         'leg_imu_reference': load_classifier(df, [c for c in df if c.startswith('imu')] + BODY)}
            r['leave_task_out'] = {'pose_speed': leave_condition_out(df, POSE + BODY + ['speed_cam']),
                                   'formula_speed': {k: v for k, v in scores(df, pr['F_formula_speed'])['mape_by_kind_pct'].items()}}
            r['load_effect_measured'] = load_effect(df)
            r['paired'] = {'formula_vs_pose_speed': paired(df, pr['F_formula_speed'], pr['PS_pose_speed']),
                           'pose_vs_pose_speed': paired(df, pr['P_pose'], pr['PS_pose_speed']),
                           'pose_speed_vs_leg_imu': paired(df, pr['PS_pose_speed'], pr['REF_leg_imu'])}
            res['reference_m_w'] = {'mean': round(float(df.groupby(['person', 'cond'])['M_ref'].first().mean())),
                                    'min': round(float(df['M_ref'].min())), 'max': round(float(df['M_ref'].max()))}
        res['by_noise'][f'{noise:g}_deg'] = r
        for k, v in r['methods'].items():
            print(f'noise {noise:>4} {k:18s} MAE {v["mae_w"]:6.1f} W  {v["mape_pct"]:5.1f} %  r {v["r"]}  {v["mape_by_kind_pct"]}')
        if 'load' in r:
            print('load', r['load'])
            print('paired', r['paired'])
            print('leave task out', r['leave_task_out'])
            print('load effect', r['load_effect_measured'])
    OUT.write_text(json.dumps(res, indent=1))
    print('saved', OUT)


if __name__ == '__main__':
    main()
