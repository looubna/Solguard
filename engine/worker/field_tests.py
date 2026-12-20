"""Field-readiness tests for the heat forecast (competition criterion 4), with the data available.

1. Real field readings, no heat: the forecast on the Mou et al. construction-site wristband data (23 workers, 21k readings,
   one reading about every 6 min, real gaps and noise, mostly November). Heat alerts there are false alarms.
2. Field conditions on PROSPIE (measured core temperature): the forecast with wrist heart-rate error, lost readings, a
   30-min network outage, and no skin sensor; scored per participant fold as in heat_model.py (settings and alert
   threshold of the final model), and with how much of the time a forecast exists (the rest falls back to site rules).

Run:  cd engine && .venv/bin/python -m worker.field_tests      (writes docs/worker/field_tests.json)
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from . import heat_model as H
from .monitor import HEAT_MODEL, HOLD_MIN

warnings.filterwarnings('ignore')
RNG = np.random.default_rng(H.SEED)


def mou_field_check() -> dict:
    """Forecast on the real wristband readings (wristband-only version: no site WBGT for those days)."""
    from .study import load
    d, info = load(True)
    m = joblib.load(HEAT_MODEL)['models']['wristband']
    preds, cores = [], []
    for _, x in d.groupby('worker'):
        grid = pd.date_range(x.t.min().floor('min'), x.t.max().ceil('min'), freq='1min')
        held = x.set_index(x.t.dt.floor('min')).groupby(level=0).last().reindex(grid).ffill(limit=HOLD_MIN)
        g = pd.DataFrame({'minutes': np.arange(len(grid), dtype=float), 'hr': held.hr.values, 'core': np.nan,
                          'skin_wrist': held['temp'].values})
        f = H.features(g)
        p = pd.Series(m['model'].predict(f[m['features']].values.astype(float)), index=grid)
        p[f.hr_now.isna().values] = np.nan
        preds.append(p.reindex(x.t.dt.floor('min')).values)
        cores.append(f.set_index(grid).ect_now.reindex(x.t.dt.floor('min')).values)
    p = np.concatenate(preds)
    ok = np.isfinite(p)
    act = m['actAtC']
    return {'readings': int(len(p)), 'withForecast': int(ok.sum()), 'workers': int(d.worker.nunique()),
            'forecastCore': {'median': round(float(np.nanmedian(p)), 2), 'p99': round(float(np.nanpercentile(p, 99)), 2), 'max': round(float(np.nanmax(p)), 2)},
            'watchShare': round(float((p[ok] >= H.WATCH).mean()), 4), 'actShare': round(float((p[ok] >= act).mean()), 4),
            'urgentShare': round(float((p[ok] >= 39.0).mean()), 4), 'actAtC': act,
            'workersWithAnyAct': int(sum((pp[np.isfinite(pp)] >= act).any() for pp in preds))}


def degrade(d: pd.DataFrame, case: str) -> pd.DataFrame:
    d = d.copy()
    if case == 'wrist HR error ±5 bpm':
        d['hr'] = d.hr + RNG.normal(0, 5, len(d))
    elif case == '20 % of readings lost':
        lost = RNG.random(len(d)) < 0.20
        d.loc[lost, ['hr', 'skin_wrist']] = np.nan
    elif case == '30-min network outage':
        out = (d.minutes >= 40) & (d.minutes < 70)
        d.loc[out, ['hr', 'skin_wrist']] = np.nan
    elif case == 'no skin sensor':
        d['skin_wrist'] = np.nan
    return d


def features_field(g: pd.DataFrame) -> pd.DataFrame:
    """As heat_model.features with readings every 6 min, but a reading is held at most HOLD_MIN (as in the dashboard)."""
    g = g.copy()
    keep = (np.arange(len(g)) % H.EVERY) == 0
    hr, skin = g.hr.where(keep), g.skin_wrist.where(keep)
    g['hr'], g['skin_wrist'] = hr.ffill(limit=HOLD_MIN), skin.ffill(limit=HOLD_MIN)
    f = H.features(g, every=1)
    f.loc[g.hr.isna().values, 'hr_now'] = np.nan
    return f


def field_conditions() -> dict:
    d = H.load()
    final = joblib.load(HEAT_MODEL)['models']['site']
    params, act = final['settings'], final['actAtC']
    feats = final['features']
    res = {}
    clean = H.build(d)
    trials = set(clean.trial)
    for case in ('as trained', 'wrist HR error ±5 bpm', '20 % of readings lost', '30-min network outage', 'no skin sensor'):
        dd = d if case == 'as trained' else degrade(d, case)
        x = pd.concat([features_field(g) for t, g in dd.groupby('trial') if t in trials])
        x = x.dropna(subset=['core', 'core_ahead']).reset_index(drop=True)
        has = x.hr_now.notna().values
        pred = np.full(len(x), np.nan)
        for tr, te in GroupKFold(10).split(x, groups=x.pid):
            trn = x.iloc[tr][has[tr]]
            # train on clean features of the training people (deployment model), test on degraded inputs
            ctr = clean[clean.pid.isin(trn.pid.unique())]
            m = H.xgb(**params).fit(ctr[feats].values.astype(float), ctr.core_ahead.values)
            te_ok = te[has[te]]
            pred[te_ok] = m.predict(x.iloc[te_ok][feats].values.astype(float))
        ok = np.isfinite(pred)
        y = x.core_ahead.values
        alert = np.where(ok, pred >= act, False)
        res[case] = {'coverage': round(float(ok.mean()), 3),
                     'rmse': round(float(np.sqrt(np.mean((pred[ok] - y[ok]) ** 2))), 3),
                     'alertAUC': round(float(roc_auc_score(y[ok] >= H.LIMIT, pred[ok])), 3),
                     **H.lead_time(x, alert), **H.false_alarm_trials(x, alert)}
        print(case, res[case], flush=True)
    return {'model': final['name'], 'actAtC': act, 'cases': res,
            'note': 'missing forecasts (coverage < 1) fall back to the site heat rules in the dashboard ("No signal")'}


def main():
    out = {'title': 'Field-readiness tests of the heat forecast'}
    out['realFieldNoHeat'] = mou_field_check()
    print('real field', out['realFieldNoHeat'], flush=True)
    out['fieldConditions'] = field_conditions()
    (H.OUT / 'field_tests.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print('saved', H.OUT / 'field_tests.json')


if __name__ == '__main__':
    main()
