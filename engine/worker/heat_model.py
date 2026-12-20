"""Heat-risk model for workers: predict core temperature 15 min ahead from wristband + site data, trained on PROSPIE.

Data: PROSPIE (Loughborough University, CC BY-NC 4.0, doi:10.17028/rd.lboro.26076577): 40 participants, 155 trials of
treadmill work and rest in 25-40 C (WBGT 21-32 C), permeable or impermeable clothing, with or without solar load; one
row per minute with rectal core temperature (ground truth), heart rate, 11 skin temperatures, and the measured climate.

Inputs limited to what a site has: heart rate (wristband), wrist skin temperature (PROSPIE "lower arm"), and from the
dashboard the WBGT where the worker is, sun or not, clothing type. No trial clock: a shift is longer than any trial.
WBGT per minute: the dashboard's formula (Kim & Ham: Stull wet bulb + ISO 7726 globe) on that minute's measured air
temperature, humidity, wind and radiation, calibrated per condition to the WBGT the study states for its work periods
(rest was often outside the chamber at ~23 C, so a constant per trial would be wrong).
Target: core temperature in 15 min; alert = core >= 38.5 C in 15 min (ACGIH/ISO 9886 limit for acclimatised workers).
Baselines: ECTemp (heart rate only, Buller et al. 2013) and its 15-min trend.
Validation: 10 outer folds grouped by participant; model settings AND the alert threshold are chosen inside each
training fold (3 inner folds grouped by participant), so held-out people never influence a choice. Heart rate and wrist
skin read every 6 min, as on site.

Run:  cd engine && .venv/bin/python -m worker.heat_model   (docs/worker/heat_model.json, data/models/heat_risk/model.joblib)
"""
import itertools
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from heatsim import wbgt as wbgt_formula
from .monitor import ectemp

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'engine' / 'data' / 'prospie' / 'prospie.xlsx'
OUT = ROOT / 'docs' / 'worker'
MODEL_DIR = ROOT / 'engine' / 'data' / 'models' / 'heat_risk'
AHEAD = 15            # minutes
LIMIT = 38.5          # core temperature alert threshold, C
WATCH = 38.0          # earlier, softer level
EVERY = 6             # minutes between wristband readings on site
SEED = 42
WBGT_STATED = {1: 31.85, 2: 30.12, 3: 31.85, 6: 20.95, 7: 29.45, 8: 29.45, 9: 28.75, 10: 29.13, 11: 31.85}  # 'Conditions'
WRIST = ['hr_now', 'hr_mean10', 'hr_slope10', 'hr_max30', 'ect_now', 'ect_slope15', 'skin_wrist', 'skin_slope10']
SITE = ['wbgt', 'solar', 'impermeable']
FEATURE_SETS = {'wristband': WRIST, 'wristband+site': WRIST + SITE}
GRID = [dict(max_depth=d, n_estimators=n, min_child_weight=w) for d, n, w in itertools.product((3, 5, 7), (200, 500), (1, 10))]
SIGMA = 5.67e-8


def wbgt_minute(ta, rh, wind, rad):
    """Dashboard WBGT formula for a person indoors: radiant temperature = air temperature + the measured radiant load
    on the back (absorptivity 0.7, ~0.3 of the body facing it)."""
    tmrt = ((ta + 273.15) ** 4 + 0.7 * 0.3 * np.nan_to_num(rad) / (0.97 * SIGMA)) ** 0.25 - 273.15
    return wbgt_formula.wbgt_paper(tmrt, ta, rh, np.maximum(np.nan_to_num(wind, nan=0.3), 0.1))[0]


def load() -> pd.DataFrame:
    d = pd.read_excel(SRC, sheet_name='Data', header=None, skiprows=2)
    cols = {0: 'cond', 1: 'time', 3: 'pid', 12: 'clothing', 13: 'rh', 14: 'ta', 15: 'wind', 20: 'work', 27: 'rad',
            29: 'core', 37: 'skin_wrist', 45: 'hr'}
    d = d[list(cols)].rename(columns=cols).replace(9999, np.nan)
    d['minutes'] = pd.to_timedelta(d.time.astype(str), errors='coerce').dt.total_seconds() / 60
    d = d.dropna(subset=['pid', 'cond', 'minutes'])
    d['cond'] = d.cond.astype(int)
    d['trial'] = d.pid.astype(int).astype(str) + '_' + d.cond.astype(str)
    d['impermeable'] = (d.clothing == 2).astype(int)
    d['solar'] = (np.nan_to_num(d.rad) > 100).astype(int)
    # per-minute WBGT, calibrated per condition on its work minutes to the stated chamber WBGT
    raw = wbgt_minute(d.ta.fillna(d.groupby('cond').ta.transform('median')).values,
                      d.rh.fillna(d.groupby('cond').rh.transform('median')).values, d.wind.values, d.rad.values)
    d['wbgt_raw'] = raw
    offset = {c: WBGT_STATED[c] - g[g.work == 1].wbgt_raw.median() for c, g in d.groupby('cond')}
    d['wbgt'] = d.wbgt_raw + d.cond.map(offset)
    return d.sort_values(['trial', 'minutes']).reset_index(drop=True)


def features(g: pd.DataFrame, every: int = 1) -> pd.DataFrame:
    """Past-only features for one trial or one worker on a 1-min grid. every=6: heart rate and wrist skin known only
    every 6 min (held in between), as wristbands on site."""
    g = g.copy()
    hr = g.hr.interpolate(limit=5, limit_area='inside')
    skin = g.skin_wrist.interpolate(limit=5, limit_area='inside')
    if every > 1:
        keep = (np.arange(len(g)) % every) == 0
        hr, skin = hr.where(keep).ffill(), skin.where(keep).ffill()
    g['hr_now'] = hr.rolling(3, min_periods=1).median()
    g['hr_mean10'] = hr.rolling(10, min_periods=1).mean()
    g['hr_slope10'] = (hr - hr.shift(10)) / 10
    g['hr_max30'] = hr.rolling(30, min_periods=1).max()
    ok = hr.notna().values
    ect = np.full(len(g), np.nan)
    if ok.sum() > 1:
        ect[ok] = ectemp(hr.values[ok], g.minutes.values[ok])
    g['ect_now'] = pd.Series(ect, index=g.index).ffill()
    g['ect_slope15'] = (g.ect_now - g.ect_now.shift(15)) / 15
    g['skin_slope10'] = (skin - skin.shift(10)) / 10
    g['skin_wrist'] = skin
    g['core_ahead'] = g.core.shift(-AHEAD)
    return g


def build(d: pd.DataFrame, every: int = EVERY) -> pd.DataFrame:
    x = pd.concat([features(g, every) for _, g in d.groupby('trial')])
    good = x.groupby('trial').hr.apply(lambda s: s.notna().mean() >= 0.5)  # trials with heart rate most of the time
    x = x[x.trial.isin(good[good].index)]
    return x.dropna(subset=['core', 'core_ahead', 'hr_now', 'ect_now']).reset_index(drop=True)


def xgb(**p):
    return XGBRegressor(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=4, random_state=SEED, verbosity=0, **p)


def best_threshold(pred, y_alert):
    """Alert threshold on the predicted core temperature that maximises F1 for 'core >= LIMIT in 15 min'."""
    cand = np.arange(37.8, 38.81, 0.05)
    f1 = [f1_score(y_alert, pred >= t, zero_division=0) for t in cand]
    return float(cand[int(np.argmax(f1))])


def tune(X, y, groups):
    """Settings and alert threshold from inner folds grouped by participant (training people only)."""
    inner = GroupKFold(3)
    best = None
    for p in GRID:
        pred = np.zeros(len(y))
        for tr, te in inner.split(X, y, groups):
            pred[te] = xgb(**p).fit(X[tr], y[tr]).predict(X[te])
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        if best is None or rmse < best[0]:
            best = (rmse, p, pred)
    return best[1], best_threshold(best[2], y >= LIMIT)


def lead_time(x: pd.DataFrame, alert: np.ndarray) -> dict:
    """For trials whose core reaches LIMIT: minutes between the first alert and the first measured crossing."""
    x = x.assign(alert=alert)
    leads = []
    for _, g in x.groupby('trial'):
        cross = g.minutes[g.core >= LIMIT]
        if cross.empty:
            continue
        first = g.minutes[g.alert.astype(bool)]
        leads.append(cross.iloc[0] - first.iloc[0] if len(first) else np.nan)
    leads = np.array(leads, float)
    ok = np.isfinite(leads) & (leads >= 0)
    return {'trialsReachingLimit': int(len(leads)), 'warnedInTime': int(ok.sum()),
            'medianLeadMin': float(np.median(leads[ok])) if ok.any() else None,
            'warnedOnlyAfter': int((np.isfinite(leads) & (leads < 0)).sum()), 'missed': int((~np.isfinite(leads)).sum())}


def false_alarm_trials(x: pd.DataFrame, alert: np.ndarray) -> dict:
    """Trials whose core never reaches LIMIT, and how many of them still got an alert."""
    x = x.assign(alert=alert)
    never = [g for _, g in x.groupby('trial') if (g.core < LIMIT).all()]
    return {'trialsNeverReaching': len(never), 'alertedAnyway': int(sum(g.alert.any() for g in never))}


def report_for(x, pred, threshold, name):
    y15 = x.core_ahead.values
    ya = y15 >= LIMIT
    e = pred - y15
    per = pd.DataFrame({'pid': x.pid, 'e': e}).groupby('pid').e.apply(lambda s: float(np.sqrt(np.mean(s ** 2))))
    bins = np.arange(36.5, 39.51, 0.25)
    cal = pd.DataFrame({'p': pred, 'y': y15}).assign(b=lambda t: pd.cut(t.p, bins)).groupby('b', observed=True).agg(
        predicted=('p', 'mean'), measured=('y', 'mean'), n=('y', 'size'))
    slope = float(np.polyfit(pred, y15, 1)[0])
    alert, watch = pred >= threshold, pred >= WATCH
    return {
        'name': name, 'alertThresholdC': round(threshold, 2),
        'rmse': round(float(np.sqrt(np.mean(e ** 2))), 3), 'bias': round(float(e.mean()), 3), 'loa95': round(float(1.96 * e.std()), 3),
        'alertAUC': round(float(roc_auc_score(ya, pred)), 3),
        'alert': {'recall': round(recall_score(ya, alert), 3), 'precision': round(precision_score(ya, alert, zero_division=0), 3),
                  **lead_time(x, alert), **false_alarm_trials(x, alert)},
        'watchAt38': {'recall': round(recall_score(ya, watch), 3), 'precision': round(precision_score(ya, watch, zero_division=0), 3),
                      **lead_time(x, watch), **false_alarm_trials(x, watch)},
        'perPersonRmse': {'median': round(float(per.median()), 3), 'worst': round(float(per.max()), 3), 'people': int(len(per))},
        'calibration': {'slope': round(slope, 3), 'bins': [{'predicted': round(float(r.predicted), 2), 'measured': round(float(r.measured), 2), 'n': int(r.n)}
                                                           for r in cal.itertuples() if r.n >= 30]},
    }


def evaluate(x: pd.DataFrame) -> dict:
    y15, groups = x.core_ahead.values, x.pid.values
    res = {}
    ect = x.ect_now.values
    res['ECTemp (heart rate only)'] = report_for(x, ect, LIMIT, 'ECTemp')
    trend = ect + np.nan_to_num(x.ect_slope15.values) * AHEAD
    res['ECTemp + 15-min trend'] = report_for(x, trend, LIMIT, 'ECTemp + trend')
    outer = GroupKFold(10)
    chosen = {}
    for fs, feats in FEATURE_SETS.items():
        X = x[feats].values.astype(float)
        # Ridge reference (fixed settings, threshold tuned inside the folds like XGBoost)
        pred, thr = np.zeros(len(x)), np.zeros(len(x))
        for tr, te in outer.split(X, y15, groups):
            inner_pred = np.zeros(len(tr))
            for itr, ite in GroupKFold(3).split(X[tr], y15[tr], groups[tr]):
                inner_pred[ite] = make_pipeline(StandardScaler(), Ridge(1.0)).fit(np.nan_to_num(X[tr][itr]), y15[tr][itr]).predict(np.nan_to_num(X[tr][ite]))
            thr[te] = best_threshold(inner_pred, y15[tr] >= LIMIT)
            pred[te] = make_pipeline(StandardScaler(), Ridge(1.0)).fit(np.nan_to_num(X[tr]), y15[tr]).predict(np.nan_to_num(X[te]))
        res[f'Ridge ({fs})'] = report_for(x, pred, float(np.median(thr)), f'Ridge ({fs})')
        res[f'Ridge ({fs})']['alert'] = {**res[f'Ridge ({fs})']['alert'], **_fold_alert(x, pred, thr)}
        # XGBoost: settings + threshold tuned inside each training fold
        pred, thr, params = np.zeros(len(x)), np.zeros(len(x)), []
        for tr, te in outer.split(X, y15, groups):
            p, t = tune(X[tr], y15[tr], groups[tr])
            pred[te] = xgb(**p).fit(X[tr], y15[tr]).predict(X[te])
            thr[te], _ = t, params.append(p)
        key = f'XGBoost tuned ({fs})'
        res[key] = report_for(x, pred, float(np.median(thr)), key)
        res[key]['alert'] = {**res[key]['alert'], **_fold_alert(x, pred, thr)}
        res[key]['settingsPerFold'] = params
        chosen[fs] = res[key]
        print(f'  {key}: RMSE {res[key]["rmse"]}, AUC {res[key]["alertAUC"]}, alert {res[key]["alert"]}', flush=True)
    return {'minutes': int(len(x)), 'participants': int(x.pid.nunique()), 'trials': int(x.trial.nunique()),
            'alertShare': round(float((y15 >= LIMIT).mean()), 3), 'models': res}


def _fold_alert(x, pred, thr):
    """Alert scores with each outer fold's own threshold (the honest version)."""
    ya, alert = x.core_ahead.values >= LIMIT, pred >= thr
    return {'recall': round(recall_score(ya, alert), 3), 'precision': round(precision_score(ya, alert, zero_division=0), 3),
            **lead_time(x, alert), **false_alarm_trials(x, alert), 'thresholdPerFold': sorted({round(float(t), 2) for t in thr})}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    x = build(d)
    print(f'{len(x)} minutes, {x.pid.nunique()} participants, {x.trial.nunique()} trials', flush=True)
    report = {'title': 'Heat-risk model: core temperature 15 min ahead (PROSPIE)', 'ahead': AHEAD, 'limitC': LIMIT,
              'watchC': WATCH, 'readingsEveryMin': EVERY, 'featureSets': FEATURE_SETS,
              'wbgtCalibration': 'dashboard formula on measured climate per minute, offset per condition to the stated WBGT',
              'validation': '10 outer folds grouped by participant; settings and alert threshold tuned on 3 inner folds of '
                            'the training participants only', 'run': evaluate(x)}
    # final models on all data: settings and threshold by the same inner procedure on everyone
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    saved = {}
    for key, fs in (('site', 'wristband+site'), ('wristband', 'wristband')):
        X, y = x[FEATURE_SETS[fs]].values.astype(float), x.core_ahead.values
        p, thr = tune(X, y, x.pid.values)
        saved[key] = {'model': xgb(**p).fit(X, y), 'features': FEATURE_SETS[fs], 'name': f'XGBoost ({fs})', 'settings': p,
                      'actAtC': thr, 'validation': {k: report['run']['models'][f'XGBoost tuned ({fs})'][k] for k in ('rmse', 'loa95', 'alertAUC')}}
    joblib.dump({'models': saved, 'ahead': AHEAD, 'limitC': LIMIT, 'watchC': WATCH, 'urgentC': 39.0,
                 'source': 'PROSPIE (Loughborough University), CC BY-NC 4.0'}, MODEL_DIR / 'model.joblib')
    report['final'] = {k: {'settings': v['settings'], 'actAtC': v['actAtC']} for k, v in saved.items()}
    (OUT / 'heat_model.json').write_text(json.dumps(report, indent=1))
    print('final', report['final'], 'saved', MODEL_DIR / 'model.joblib')


if __name__ == '__main__':
    main()
