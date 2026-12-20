"""Train the two effort models Agent 1 uses (workload/effort.py) and write their model cards.

  pose_speed  camera hip/knee angles (unsigned degrees, 10 frames/s, 5 deg pose error, smoothed) + camera speed
              (10 % error) + body mass and height -> M (W). Data: Slade et al. 2021, wearable sensor set (13 people,
              11 treadmill tasks, gas analyser), MIT use agreement. Built exactly as in energy_camera.py.
  wrist       wristband accelerometer features (per 30 s) + age, sex, weight, height -> M (W). Data: WEEE (Gashi et al.
              2022, 17 people, gas analyser), CC BY 4.0. Built exactly as in energy_weee.py.
Each card holds the inputs, data, licence and the leave-one-person-out error measured before the final fit on all
people.

Run: .venv/bin/python -m workload.train_effort  -> workload/effort_models/{pose_speed,wrist}.json + .card.json
"""
import datetime as dt
import json

import numpy as np

from . import energy_camera as EC
from . import energy_weee as EW
from .effort import MODELS, POSE_SPEED_INPUTS, WRIST_INPUTS

PARAMS = dict(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
              random_state=0)


def _fit(X, y):
    from xgboost import XGBRegressor
    m = XGBRegressor(**PARAMS)
    m.fit(X, y)
    return m


def pose_speed() -> dict:
    df = EC.build(noise_deg=5.0).rename(columns={'speed_cam': 'speed_mps'})
    pred = EC.loso(df.rename(columns={'speed_mps': 'speed_cam'}), EC.POSE + EC.BODY + ['speed_cam'])
    sc = EC.scores(df, pred)
    m = _fit(df[POSE_SPEED_INPUTS].to_numpy(float), df['M_ref'].to_numpy())
    m.save_model(str(MODELS / 'pose_speed.json'))
    return {'name': 'pose_speed', 'inputs': POSE_SPEED_INPUTS, 'units': {'speed_mps': 'm/s', 'mass': 'kg', 'height': 'm',
            'angles': 'degrees, unsigned, 10 frames/s, smoothed 3 Hz'},
            'data': 'Slade et al. 2021, Nat Commun 12:4312 (simtk.org/projects/energy-est), 13 people, 11 treadmill tasks '
                    '(walking/running 0.75-3.25 m/s, sideways, backwards, hopping, +10/20 % body-weight vest)',
            'licence': 'MIT use agreement', 'reference': 'gas analyser (COSMED Quark CPET), steady state',
            'windows': int(len(df)), 'test': 'leave one person out', 'mae_w': sc['mae_w'], 'mape_pct': sc['mape_pct'],
            'mape_by_task_pct': sc['mape_by_kind_pct'],
            'valid_for': 'walking-type work seen from the side with good keypoints; not trained on lifting, shovelling or tools'}


def wrist() -> dict:
    df = EW.build()
    cols = EW.WRIST + EW.PERSON
    assert cols == WRIST_INPUTS, 'wrist inputs changed: update effort.WRIST_INPUTS'
    d = df.dropna(subset=cols + ['M_ref']).reset_index(drop=True)
    pred = EW.loso(d, cols)
    e = pred - d['M_ref'].to_numpy()
    m = _fit(d[cols].to_numpy(float), d['M_ref'].to_numpy())
    m.save_model(str(MODELS / 'wrist.json'))
    return {'name': 'wrist', 'inputs': cols,
            'units': {'enmo, mag_*, sd_*': 'g (accelerometer magnitude, 30 s window)', 'cadence': 'cycles/min',
                      'age': 'years', 'male': '1/0', 'weight': 'kg', 'height': 'cm'},
            'data': 'WEEE, Gashi et al. 2022, Sci Data 9:537 (doi:10.5281/zenodo.6420886), 17 people: sit, stand, cycle, treadmill',
            'licence': 'CC BY 4.0', 'reference': 'gas analyser (VO2 Master)', 'windows': int(len(d)), 'test': 'leave one person out',
            'mae_w': round(float(np.abs(e).mean()), 1), 'mape_pct': round(float(100 * np.mean(np.abs(e) / d['M_ref'])), 1),
            'valid_for': 'backup when the camera cannot see the worker; about 38 % error'}


def main():
    MODELS.mkdir(exist_ok=True)
    for card in (pose_speed(), wrist()):
        card['trained'] = dt.date.today().isoformat()
        card['params'] = PARAMS
        (MODELS / f"{card['name']}.card.json").write_text(json.dumps(card, indent=1))
        print(card['name'], card['mae_w'], 'W', card['mape_pct'], '%')


if __name__ == '__main__':
    main()
