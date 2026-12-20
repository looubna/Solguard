"""Can foot force (what smart insoles measure) give the load carried and the metabolic rate M? A test on the
inclined loaded walking data of Slade et al. 2019 (J NeuroEng Rehabil 16:67; github.com/pslade2/EnergyExpenditureEstimation;
data first collected by Silder, Delp & Besier 2013, J Biomech 46:2522, and Silder et al. 2012).

13 people walked on an instrumented treadmill at their own preferred speed (men 1.28 +/- 0.07, women 1.30 +/- 0.10
m/s; Silder 2013), with a weighted vest of 0/10/20/30 % of body weight, at 0/5/10 % slope, 5 min each (12 conditions
per person). Reference: oxygen uptake measured by a COSMED Quark b2 gas analyser (W, steady state, Brockway).
Foot force: vertical ground reaction force under each foot (N), averaged into 30 points per step cycle. An insole
measures this vertical force; it does not measure the sideways forces, so those are not used.

Methods compared (one value per person and condition; every trained model is tested on people it never saw):
  A  Pandolf 1977 with the TRUE load and slope (speed 1.29 m/s for all: individual speeds are not in the data)
  A2 Pandolf with the load MEASURED from foot force (mean vertical force / g - body mass) and the true slope
  B  foot force only (+ body mass): a trained model
  C  foot force + slope (the slope is known on site from the site model)
  D  Pandolf (measured load) + a learned correction (linear, per slope)

Run: .venv/bin/python -m workload.energy_slade  -> docs/agents/energy_slade_results.json
"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'energy' / 'slade2019' / 'EnergyExpenditureEstimation-master' / 'incline-load_conditions_30bins'
OUT = ROOT.parent / 'docs' / 'agents' / 'energy_slade_results.json'
G = 9.81
SPEED = 1.29  # m/s, mean preferred speed (Silder et al. 2013)
BINS = 30
FZ_R, FZ_L = 2, 5  # signal order: Fx_R, Fy_R, Fz_R, Fx_L, Fy_L, Fz_L, then EMG


def load() -> pd.DataFrame:
    rows = []
    for d in sorted(glob.glob(str(DATA / 'S*'))):
        s, l, i = map(int, re.match(r'.*S(\d+)L(\d+)I(\d+)$', d).groups())
        x = np.loadtxt(f'{d}/x.csv', delimiter=',', ndmin=2)
        y = np.loadtxt(f'{d}/y.csv', delimiter=',', ndmin=2)[0]
        mass = y[1] / y[2]  # net W / net W per kg = body mass (constant per person)
        fr = -x[:, FZ_R * BINS:(FZ_R + 1) * BINS].mean(0)  # mean step profile, N (sign: up = positive)
        fl = -x[:, FZ_L * BINS:(FZ_L + 1) * BINS].mean(0)
        tot = fr + fl
        rows.append({'person': s, 'load_pct': l, 'grade_pct': i, 'M_ref': y[0], 'mass': mass, 'load_kg': mass * l / 100,
                     'cycles': len(x), 'f_mean': tot.mean(), 'f_peak': max(fr.max(), fl.max()), 'f_min': tot.min(),
                     'f_sd': tot.std(), 'f_peak_r_first': fr[:BINS // 2].max(), 'f_peak_r_second': fr[BINS // 2:].max(),
                     **{f'fz_{k}': v for k, v in enumerate(tot)}})
    df = pd.DataFrame(rows)
    df['load_meas_kg'] = df['f_mean'] / G - df['mass']  # what an insole system would report as the carried load
    return df


def pandolf(W, L, V, G_pct, eta=1.0):
    """Pandolf, Givoni & Goldman 1977 (W): W body mass, L load (kg), V speed (m/s), G slope (%), eta terrain."""
    L = np.maximum(L, 0)
    return 1.5 * W + 2.0 * (W + L) * (L / W) ** 2 + eta * (W + L) * (1.5 * V ** 2 + 0.35 * V * G_pct)


FORCE = ['f_mean', 'f_peak', 'f_min', 'f_sd', 'f_peak_r_first', 'f_peak_r_second'] + [f'fz_{k}' for k in range(BINS)]


def loso(df, cols, model='ridge'):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pred = np.full(len(df), np.nan)
    for p in df['person'].unique():
        tr, te = df['person'] != p, df['person'] == p
        if model == 'ridge':
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
        else:
            from xgboost import XGBRegressor
            m = XGBRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, subsample=0.8, min_child_weight=3, random_state=0)
        m.fit(df.loc[tr, cols], df.loc[tr, 'M_ref'])
        pred[te.to_numpy()] = m.predict(df.loc[te, cols])
    return pred


def scores(df, p):
    y = df['M_ref'].to_numpy()
    e = p - y
    out = {'n': int(len(y)), 'mae_w': round(float(np.abs(e).mean()), 1), 'bias_w': round(float(e.mean()), 1),
           'mape_pct': round(float(100 * np.mean(np.abs(e) / y)), 1), 'r': round(float(np.corrcoef(y, p)[0, 1]), 3)}
    out['mae_by_load_pct'] = {int(k): round(float(np.abs(e[(df['load_pct'] == k).to_numpy()]).mean()), 1) for k in sorted(df['load_pct'].unique())}
    out['mae_by_grade_pct'] = {int(k): round(float(np.abs(e[(df['grade_pct'] == k).to_numpy()]).mean()), 1) for k in sorted(df['grade_pct'].unique())}
    out['per_person_mae_w'] = {int(k): round(float(np.abs(e[(df['person'] == k).to_numpy()]).mean()), 1) for k in sorted(df['person'].unique())}
    return out


def main():
    df = load()
    res = {'dataset': 'Slade et al. 2019 inclined loaded walking (data: Silder et al. 2012, 2013)', 'people': int(df['person'].nunique()),
           'conditions': len(df), 'speed_assumed_mps': SPEED, 'reference': 'oxygen uptake (COSMED Quark b2), gross W',
           'test': 'leave one person out for trained models', 'methods': {}}
    # load measured from foot force
    le = df['load_meas_kg'] - df['load_kg']
    res['load_from_force'] = {'mae_kg': round(float(le.abs().mean()), 2), 'bias_kg': round(float(le.mean()), 2),
                              'mae_kg_by_load_pct': {int(k): round(float(le[df['load_pct'] == k].abs().mean()), 2) for k in sorted(df['load_pct'].unique())},
                              'true_load_range_kg': [round(float(df['load_kg'].min()), 1), round(float(df['load_kg'].max()), 1)]}
    print('load from foot force:', res['load_from_force'])
    df['pandolf_true'] = pandolf(df['mass'], df['load_kg'], SPEED, df['grade_pct'])
    df['pandolf_meas'] = pandolf(df['mass'], df['load_meas_kg'], SPEED, df['grade_pct'])
    res['methods']['A_pandolf_true_load'] = scores(df, df['pandolf_true'].to_numpy())
    res['methods']['A2_pandolf_load_from_force'] = scores(df, df['pandolf_meas'].to_numpy())
    res['methods']['B_force_only'] = scores(df, loso(df, FORCE + ['mass']))
    res['methods']['C_force_and_slope'] = scores(df, loso(df, FORCE + ['mass', 'grade_pct']))
    df['grade_x_total'] = df['grade_pct'] * (df['mass'] + df['load_meas_kg'])
    res['methods']['D_pandolf_corrected'] = scores(df, loso(df, ['pandolf_meas', 'grade_pct', 'grade_x_total', 'mass', 'load_meas_kg']))
    res['methods']['C2_force_and_slope_xgboost'] = scores(df, loso(df, FORCE + ['mass', 'grade_pct'], model='xgb'))
    for k, v in res['methods'].items():
        print(k.ljust(30), {a: b for a, b in v.items() if a not in ('per_person_mae_w',)})
    res['reference_m_w'] = {'mean': round(float(df['M_ref'].mean())), 'min': round(float(df['M_ref'].min())), 'max': round(float(df['M_ref'].max()))}
    OUT.write_text(json.dumps(res, indent=1))
    print('saved', OUT)
    return df, res


if __name__ == '__main__':
    main()
