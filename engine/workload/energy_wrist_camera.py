"""Wristband IMU + camera: does adding what the camera sees to the wrist movement improve M? Test on WEEE (Gashi et al.
2022, CC BY 4.0; see energy_weee.py): 17 people, sit / stand / cycle x2 / treadmill x2, gas analyser reference.

Only the wristband's movement sensor (Empatica E4 accelerometer) and simulated camera outputs are used: no heart
rate, no chest strap.
  camera   the activity it recognises (sit, stand, cycle, treadmill; it cannot tell the two cycling resistances
           apart) + ground speed on the treadmill with 10 % random error + body mass and height from the register
Scenarios (XGBoost, leave one person out):
  W   wrist IMU only
  C   camera only
  WC  wrist IMU + camera

Run: .venv/bin/python -m workload.energy_wrist_camera  -> docs/agents/energy_wrist_camera_results.json
"""
import json

import numpy as np
import pandas as pd

from .energy_weee import OUT as WEEE_OUT, PERSON, WRIST, build, loso

OUT = WEEE_OUT.with_name('energy_wrist_camera_results.json')
CAM_ACT = {'Sit': 'sit', 'Stand': 'stand', 'Cycle1': 'cycle', 'Cycle2': 'cycle', 'Run1': 'treadmill', 'Run2': 'treadmill'}


def add_camera(df: pd.DataFrame, speed_err: float = 0.10, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = df.copy()
    for a in ('sit', 'stand', 'cycle', 'treadmill'):
        df[f'cam_{a}'] = (df['activity'].map(CAM_ACT) == a).astype(float)
    sp = df['speed_kmh'].fillna(0.0) / 3.6
    df['cam_speed'] = sp * (1 + rng.normal(0, speed_err, len(df)))
    return df


CAMERA = ['cam_sit', 'cam_stand', 'cam_cycle', 'cam_treadmill', 'cam_speed', 'weight', 'height']


def scores(df: pd.DataFrame, p: np.ndarray) -> dict:
    e = p - df['M_ref'].to_numpy()
    out = {'windows': int(len(df)), 'mae_w': round(float(np.abs(e).mean()), 1), 'bias_w': round(float(e.mean()), 1),
           'mape_pct': round(float(100 * np.mean(np.abs(e) / df['M_ref'])), 1),
           'r': round(float(np.corrcoef(df['M_ref'], p)[0, 1]), 3)}
    out['mae_by_activity_w'] = {a: round(float(np.abs(e[(df['activity'] == a).to_numpy()]).mean()), 1) for a in sorted(df['activity'].unique())}
    out['per_person_mae_w'] = {k: round(float(v), 1) for k, v in pd.Series(np.abs(e)).groupby(df['person'].to_numpy()).mean().items()}
    return out


def paired(a: dict, b: dict) -> dict:
    from scipy.stats import wilcoxon
    k = sorted(a['per_person_mae_w'])
    x = np.array([a['per_person_mae_w'][i] for i in k])
    y = np.array([b['per_person_mae_w'][i] for i in k])
    return {'mae_a': round(float(x.mean()), 1), 'mae_b': round(float(y.mean()), 1), 'b_better_for': int((y < x).sum()),
            'people': len(k), 'p': round(float(wilcoxon(x, y).pvalue), 4)}


def main():
    df = add_camera(build())
    sets = {'W_wrist_imu': WRIST + PERSON, 'C_camera': CAMERA, 'WC_wrist_imu_and_camera': WRIST + PERSON + CAMERA[:-2]}
    res = {'dataset': 'WEEE (Gashi et al. 2022), 17 people', 'reference': 'gas analyser (VO2 Master), 30 s windows',
           'inputs': 'wristband accelerometer only + simulated camera (activity, treadmill speed +/-10 %)', 'methods': {}}
    for k, cols in sets.items():
        res['methods'][k] = scores(df, loso(df, cols))
        v = res['methods'][k]
        print(f'{k:26s} MAE {v["mae_w"]:6.1f} W  {v["mape_pct"]:5.1f} %  r {v["r"]}  {v["mae_by_activity_w"]}')
    m = res['methods']
    res['paired'] = {'wrist_vs_wrist_camera': paired(m['W_wrist_imu'], m['WC_wrist_imu_and_camera']),
                     'camera_vs_wrist_camera': paired(m['C_camera'], m['WC_wrist_imu_and_camera'])}
    print(res['paired'])
    OUT.write_text(json.dumps(res, indent=1))
    print('saved', OUT)


if __name__ == '__main__':
    main()
