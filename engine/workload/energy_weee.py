"""Can a wristband estimate metabolic rate M? A test on the public WEEE dataset (Gashi et al. 2022, Scientific Data
9:537, CC BY 4.0, doi:10.5281/zenodo.6420886): 17 adults, 30 min each (sit, stand, cycle x2, run x2), with oxygen
uptake measured by a VO2 Master analyser (the reference), an Empatica E4 on the wrist (movement 32 Hz, heart rate)
and a Zephyr chest strap (movement, heart rate).

Three trained models (XGBoost, gradient-boosted trees) are compared, each tested on people it never saw (leave one
person out, 17 rounds):
  1. movement only      wrist (and chest) movement + age, sex, height, weight
  2. heart rate only    wrist heart rate + resting heart rate + age, sex, height, weight
  3. movement + HR      both
and two formulas without training:
  ISO 8996 heart-rate method (Malchaire et al. 2017) with the person's sitting heart rate as HR0
  Compendium MET of the known activity (what a camera that recognises the activity perfectly would give)

Reference M (W) = oxygen uptake (mL/min) x 20.1 J/mL / 60 (the energy of 1 mL O2 at a mixed diet; same constant as
rules.yaml). Windows of 30 s, from 60 s after each activity starts (oxygen uptake lags a change of effort).

Run: .venv/bin/python -m workload.energy_weee  -> docs/agents/energy_weee_results.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'energy' / 'weee_raw' / 'extracted' / 'dataset'
OUT = ROOT.parent / 'docs' / 'agents' / 'energy_weee_results.json'
J_PER_ML_O2 = 20.1
WIN_S, SKIP_S, ACT_S = 30, 60, 300
ACTS = ['Sit', 'Stand', 'Cycle1', 'Cycle2', 'Run1', 'Run2']


def _e4(path: Path) -> pd.DataFrame:
    """Empatica E4 csv: row 1 start (unix UTC), row 2 rate (Hz), then samples. Local time = UTC (London, winter)."""
    raw = pd.read_csv(path, header=None)
    t0, hz = float(raw.iloc[0, 0]), float(raw.iloc[1, 0])
    v = raw.iloc[2:].reset_index(drop=True).astype(float)
    v.index = pd.to_datetime(t0 + np.arange(len(v)) / hz, unit='s')
    return v


def load_person(p: str, info: pd.Series) -> dict:
    d = DATA / p
    vo2 = pd.read_csv(d / 'VO2' / 'DataAverage.csv')
    vo2['time'] = pd.to_datetime(vo2['Time'])
    vo2 = vo2.set_index('time')['VO2[mL/min]'].astype(float)
    vo2 = vo2.where(vo2 > 150)  # zeros and mask leaks are not measurements
    acc = _e4(d / 'E4' / 'ACC.csv') / 64.0  # g
    acc.columns = ['x', 'y', 'z']
    hr = _e4(d / 'E4' / 'HR.csv').iloc[:, 0]
    z = None
    zs = sorted((d / 'ZEPHYR').glob('*_Summary.csv'))
    if zs:
        z = pd.read_csv(zs[0])
        z['time'] = pd.to_datetime(z['Time'], format='%d/%m/%Y %H:%M:%S.%f')
        z = z.set_index('time')[['HR', 'Activity', 'PeakAccel']].astype(float)
        z = z.where(z['HR'] > 30)
    starts = {a: pd.Timestamp(info[f'Start_{a}']) for a in ACTS}
    speed = {'Run1': float(info['Run_Speed1']), 'Run2': float(info['Run_Speed2'])}
    return {'vo2': vo2, 'acc': acc, 'hr': hr, 'z': z, 'starts': starts, 'speed': speed,
            'met': {a: float(info[f'MET_{a}']) for a in ACTS}}


def _cadence(mag: np.ndarray, hz: float = 32.0) -> tuple[float, float]:
    """Dominant movement frequency (0.5-4 Hz, steps or pedal strokes) and its share of the signal power."""
    x = mag - mag.mean()
    if len(x) < 64 or not np.any(x):
        return np.nan, np.nan
    f = np.fft.rfftfreq(len(x), 1 / hz)
    pw = np.abs(np.fft.rfft(x)) ** 2
    band = (f >= 0.5) & (f <= 4)
    k = np.argmax(pw[band])
    return float(f[band][k] * 60), float(pw[band][k] / pw[1:].sum())


def windows(p: str, P: dict, demo: pd.Series) -> list[dict]:
    rows = []
    sit = P['starts']['Sit']
    hr_rest = float(P['hr'][sit + pd.Timedelta(seconds=SKIP_S): sit + pd.Timedelta(seconds=ACT_S)].median())
    zr = P['z']
    hr_rest_chest = float(zr['HR'][sit + pd.Timedelta(seconds=SKIP_S): sit + pd.Timedelta(seconds=ACT_S)].median()) if zr is not None else np.nan
    order = sorted(ACTS, key=lambda a: P['starts'][a])
    for i, a in enumerate(order):
        s = P['starts'][a]
        e = min(s + pd.Timedelta(seconds=ACT_S), P['starts'][order[i + 1]] if i + 1 < len(order) else s + pd.Timedelta(seconds=ACT_S))
        t = s + pd.Timedelta(seconds=SKIP_S)
        while t + pd.Timedelta(seconds=WIN_S) <= e:
            u = t + pd.Timedelta(seconds=WIN_S)
            v = P['vo2'][t:u]
            acc = P['acc'][t:u]
            if v.notna().sum() >= 0.8 * WIN_S and len(acc) >= 0.8 * WIN_S * 32:
                mag = np.sqrt((acc ** 2).sum(axis=1)).to_numpy()
                cad, cad_p = _cadence(mag)
                r = {'person': p, 'activity': a, 't': t, 'M_ref': float(v.mean()) * J_PER_ML_O2 / 60,
                     'enmo': float(np.clip(mag - 1, 0, None).mean()), 'mag_sd': float(mag.std()),
                     'mag_p10': float(np.percentile(mag, 10)), 'mag_p90': float(np.percentile(mag, 90)),
                     'sd_x': float(acc['x'].std()), 'sd_y': float(acc['y'].std()), 'sd_z': float(acc['z'].std()),
                     'cadence': cad, 'cadence_power': cad_p,
                     'hr': float(P['hr'][t:u].mean()), 'hr_rest': hr_rest,
                     'age': float(demo['Age']), 'male': float(demo['Gender'] == 'M'), 'weight': float(demo['Weight']),
                     'height': float(demo['Height']), 'met_known': P['met'][a], 'speed_kmh': P['speed'].get(a, np.nan)}
                if zr is not None:
                    zz = zr[t:u]
                    r.update(chest_act=float(zz['Activity'].mean()), chest_peak=float(zz['PeakAccel'].mean()),
                             hr_chest=float(zz['HR'].mean()), hr_rest_chest=hr_rest_chest)
                rows.append(r)
            t = u
    return rows


def build() -> pd.DataFrame:
    info = pd.read_csv(DATA / 'Study_Information.csv').set_index('Participant')
    demo = pd.read_csv(DATA / 'Demographics.csv').set_index('Participant')
    rows = []
    for p in info.index:
        rows += windows(p, load_person(p, info.loc[p]), demo.loc[p])
    df = pd.DataFrame(rows)
    df['hr_minus_rest'] = df['hr'] - df['hr_rest']
    hrmax = 208 - 0.7 * df['age']
    df['hrr'] = df['hr_minus_rest'] / (hrmax - df['hr_rest'])
    df['hr_c_minus_rest'] = df['hr_chest'] - df['hr_rest_chest']
    df['hrr_c'] = df['hr_c_minus_rest'] / (hrmax - df['hr_rest_chest'])
    return df


PERSON = ['age', 'male', 'weight', 'height']
WRIST = ['enmo', 'mag_sd', 'mag_p10', 'mag_p90', 'sd_x', 'sd_y', 'sd_z', 'cadence', 'cadence_power']
CHEST = ['chest_act', 'chest_peak']
HR = ['hr', 'hr_rest', 'hr_minus_rest', 'hrr']               # wrist light sensor (E4 PPG)
HRC = ['hr_chest', 'hr_rest_chest', 'hr_c_minus_rest', 'hrr_c']  # chest strap (Zephyr ECG)
SETS = {'1_movement_wrist': WRIST + PERSON, '1b_movement_wrist_chest': WRIST + CHEST + PERSON,
        '2_heart_rate_wrist': HR + PERSON, '2b_heart_rate_chest': HRC + PERSON,
        '3_movement_and_heart_rate_wrist': WRIST + HR + PERSON, '3b_movement_and_heart_rate_chest': WRIST + CHEST + HRC + PERSON}


def loso(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Leave one person out: each person's windows are predicted by a model trained on the other 16."""
    from xgboost import XGBRegressor
    pred = np.full(len(df), np.nan)
    for p in df['person'].unique():
        tr, te = df['person'] != p, df['person'] == p
        m = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=5, random_state=0)
        m.fit(df.loc[tr, cols], df.loc[tr, 'M_ref'])
        pred[te.to_numpy()] = m.predict(df.loc[te, cols])
    return pred


def iso8996(df: pd.DataFrame) -> np.ndarray:
    """Malchaire et al. 2017 heart-rate method, HR0 = the person's sitting heart rate (no thermal part in this lab)."""
    bsa = 0.007184 * df['weight'] ** 0.425 * df['height'] ** 0.725
    m0 = np.where(df['male'] == 1, 60, 53) * bsa
    mwc = np.where(df['male'] == 1, 19.45 - 0.133 * df['age'], 17.51 - 0.150 * df['age']) * df['weight']
    hrmax = 208 - 0.7 * df['age']
    m = m0 + (df['hr'] - df['hr_rest']) * (mwc - m0) / (hrmax - df['hr_rest'])
    return np.clip(m, m0, mwc).to_numpy()


WALK_RUN_KMH = 7.2  # about 2 m/s: below it people walk, above it they run (treadmill gait was not recorded)


def speed_formulas(df: pd.DataFrame) -> pd.DataFrame:
    """Published formulas from treadmill speed and body mass (level ground, no load), for the treadmill windows.
    ACSM (VO2 in mL/kg/min, v in m/min): walking 3.5 + 0.1 v; running 3.5 + 0.2 v; picked by speed.
    Pandolf, Givoni & Goldman 1977 (W, body mass W kg, load L kg, speed V m/s, grade G %, terrain eta):
    M = 1.5 W + 2.0 (W + L)(L / W)^2 + eta (W + L)(1.5 V^2 + 0.35 V G); with L = 0, G = 0, eta = 1 (treadmill),
    for walking only."""
    d = df[df['speed_kmh'].notna()].copy()
    v = d['speed_kmh'] * 1000 / 60
    walk = d['speed_kmh'] < WALK_RUN_KMH
    vo2 = np.where(walk, 3.5 + 0.1 * v, 3.5 + 0.2 * v)
    d['acsm'] = vo2 * d['weight'] * J_PER_ML_O2 / 60
    V = d['speed_kmh'] / 3.6
    d['pandolf'] = np.where(walk, 1.5 * d['weight'] + d['weight'] * 1.5 * V ** 2, np.nan)
    d['gait'] = np.where(walk, 'walk', 'run')
    return d


def scores(y: np.ndarray, p: np.ndarray, groups: pd.Series) -> dict:
    ok = np.isfinite(p) & np.isfinite(y)
    y, p, g = y[ok], p[ok], groups[ok]
    err = p - y
    out = {'n_windows': int(ok.sum()), 'mae_w': round(float(np.abs(err).mean()), 1),
           'rmse_w': round(float(np.sqrt((err ** 2).mean())), 1), 'bias_w': round(float(err.mean()), 1),
           'mape_pct': round(float(100 * np.mean(np.abs(err) / y)), 1),
           'r': round(float(np.corrcoef(y, p)[0, 1]), 3)}
    out['mae_by_activity_w'] = {a: round(float(np.abs(err[g.to_numpy() == a]).mean()), 1) for a in ACTS if (g.to_numpy() == a).any()}
    return out


def main():
    df = build()
    print(df.groupby('activity')['M_ref'].describe()[['count', 'mean', 'min', 'max']].round(0))
    y = df['M_ref'].to_numpy()
    res = {'dataset': 'WEEE (Gashi et al. 2022, Scientific Data 9:537, CC BY 4.0)', 'people': int(df['person'].nunique()),
           'windows': len(df), 'window_s': WIN_S, 'reference': 'VO2 Master oxygen uptake x 20.1 J/mL',
           'test': 'leave one person out (17 rounds)', 'models': {}, 'formulas': {}}
    preds = {}
    for name, cols in SETS.items():
        d = df.dropna(subset=[c for c in cols if c in CHEST + HR + HRC])
        p = loso(d, cols)
        preds[name] = pd.Series(p, index=d.index)
        res['models'][name] = {'features': cols, **scores(d['M_ref'].to_numpy(), p, d['activity'])}
        if name[0] in '13':
            sub = d['activity'] .isin(['Sit', 'Stand', 'Run1', 'Run2']).to_numpy()
            res['models'][name]['without_cycling'] = scores(d['M_ref'].to_numpy()[sub], p[sub], d['activity'][sub])
        print(name, {k: v for k, v in res['models'][name].items() if k not in ('features', 'mae_by_activity_w', 'without_cycling')})
    res['formulas']['iso8996_heart_rate_wrist'] = scores(y, iso8996(df), df['activity'])
    dc = df.dropna(subset=['hr_chest']).assign(hr=lambda x: x['hr_chest'], hr_rest=lambda x: x['hr_rest_chest'])
    res['formulas']['iso8996_heart_rate_chest'] = scores(dc['M_ref'].to_numpy(), iso8996(dc), dc['activity'])
    res['formulas']['compendium_known_activity'] = scores(y, (df['met_known'] * 1.163 * df['weight']).to_numpy(), df['activity'])
    for k, v in res['formulas'].items():
        print(k, {a: b for a, b in v.items() if a != 'mae_by_activity_w'})
    res['reference_m_by_activity_w'] = df.groupby('activity')['M_ref'].mean().round(0).to_dict()
    # published speed formulas vs the gas analyser, on the treadmill windows only (same windows for the ML models)
    sp = speed_formulas(df)
    sf = {'note': 'treadmill windows only; gait inferred from speed (< 7.2 km/h walking); level, no load',
          'windows': int(len(sp)), 'walk_windows': int((sp['gait'] == 'walk').sum()), 'run_windows': int((sp['gait'] == 'run').sum())}
    for g in ('all', 'walk', 'run'):
        q = sp if g == 'all' else sp[sp['gait'] == g]
        y_ = q['M_ref'].to_numpy()
        sf[g] = {'acsm': scores(y_, q['acsm'].to_numpy(), q['activity'])}
        if g == 'walk':
            sf[g]['pandolf'] = scores(y_, q['pandolf'].to_numpy(), q['activity'])
        for name in ('1_movement_wrist', '1b_movement_wrist_chest', '3b_movement_and_heart_rate_chest'):
            pr = preds[name].reindex(q.index).to_numpy()
            sf[g][name] = scores(y_, pr, q['activity'])
        print('speed formulas', g, {k: (v['mae_w'], v['bias_w'], v['n_windows']) for k, v in sf[g].items()})
    res['speed_formulas'] = sf
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print('saved', OUT)
    return df, res


if __name__ == '__main__':
    main()
