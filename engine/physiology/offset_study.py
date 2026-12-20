"""Would a one-shift calibration per worker (a per-person offset) make the core estimates good enough for individual
decisions? Tested on PROSPIE, as onboarding would work on site.

On site: one shift with a swallowed temperature pill measures how far the wristband estimate is off for that worker
(their offset); every later estimate is corrected by it. Here: each person's first trial (lowest condition number) is
the calibration shift; their other trials are later days. Only those later trials are scored, before and after the
correction. Every model is out-of-fold by person (nobody is scored by a model trained on them).

Offsets (mean of measured - estimated over the calibration trial, from minute 20):
  ECTemp (held 1-min grid, as live)          -> ECTemp and the stop-work back-up
  core-now model (physiology/core_now.py)    -> the end-of-break check (cut 38.0 C)
  15-min forecast (measured core 15 min later - forecast) -> the two-step stop-work (margin 0.3 C)

Also: how much of each estimate's error is a fixed per-person offset (the share of the squared error explained by each
person's mean error, measured on all their trials: the most a perfect calibration could remove).

Run: .venv/bin/python -m physiology.offset_study   (about 8 min; MLflow 'agent3-physiology', run 'per-person offset study')
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from physiology import core_now as C, eval_agent3 as E
from worker import heat_model as H, psi_vs_forecast as P

OUT = H.OUT.parent / 'agents' / 'agent3_offset_study.json'
SETTLE_MIN = 20  # the filter starts at 37.1 C: the first 20 min of a trial are not used for offsets or errors


def _err(est: pd.Series, truth: pd.Series) -> dict:
    e = (est - truth).dropna()
    return {'n': int(len(e)), 'rmse': round(float(np.sqrt((e ** 2).mean())), 3), 'bias': round(float(e.mean()), 3),
            'loa95': [round(float(e.mean() - 1.96 * e.std()), 2), round(float(e.mean() + 1.96 * e.std()), 2)],
            'within03pct': round(100 * float((e.abs() <= 0.3).mean()), 1)}


def _person_share(est: pd.Series, truth: pd.Series, pid: pd.Series) -> float:
    """Share of the squared error that is each person's fixed mean error."""
    e = (est - truth)
    ok = e.notna()
    e, pid = e[ok], pid[ok]
    person_mean = e.groupby(pid).transform('mean')
    return round(float((person_mean ** 2).mean() / (e ** 2).mean()), 3)


def main():
    from workload.mlops import log_run
    d = H.load()
    x = H.build(d)
    print(f'{x.pid.nunique()} people, {x.trial.nunique()} trials; out-of-fold forecast and core-now model...', flush=True)
    x['fc'], x['thr'] = P.oof_forecast(x, H.FEATURE_SETS['wristband+site'])
    X, y, g = x[C.FEATURES].values.astype(float), x.core.values, x.pid.values
    est = np.zeros(len(x))
    for tr, te in GroupKFold(10).split(X, y, g):
        est[te] = H.xgb(**C.tune_rmse(X[tr], y[tr], g[tr])).fit(X[tr], y[tr]).predict(X[te])
    x['now'] = est
    x['t_in'] = x.minutes - x.groupby('trial').minutes.transform('min')
    cond = x.groupby('trial').cond.first()
    first = {p: min(ts, key=lambda t: cond[t]) for p, ts in x.groupby('pid').trial.unique().items() if len(ts) >= 2}
    x = x[x.pid.isin(first)].copy()
    x['calib'] = x.trial.isin(set(first.values()))
    settled = x.t_in >= SETTLE_MIN
    cal = x[x.calib & settled]
    off = {'ect': (cal.core - cal.ect_now).groupby(cal.pid).mean(), 'now': (cal.core - cal.now).groupby(cal.pid).mean(),
           'fc': (cal.core_ahead - cal.fc).groupby(cal.pid).mean()}
    later = x[~x.calib].copy()
    for k in off:
        later[f'{k}_cal'] = later[{'ect': 'ect_now', 'now': 'now', 'fc': 'fc'}[k]] + later.pid.map(off[k])
    ls = later[later.t_in >= SETTLE_MIN]
    errors = {
        'ECTemp': {'before': _err(ls.ect_now, ls.core), 'after': _err(ls.ect_cal, ls.core),
                   'personShareOfError': _person_share(x[settled].ect_now, x[settled].core, x[settled].pid)},
        'core-now model': {'before': _err(ls.now, ls.core), 'after': _err(ls.now_cal, ls.core),
                           'personShareOfError': _person_share(x[settled].now, x[settled].core, x[settled].pid)},
        '15-min forecast': {'before': _err(ls.fc, ls.core_ahead), 'after': _err(ls.fc_cal, ls.core_ahead),
                            'personShareOfError': _person_share(x[settled].fc, x[settled].core_ahead, x[settled].pid)},
    }
    offsets = {k: {'median': round(float(v.median()), 2), 'min': round(float(v.min()), 2), 'max': round(float(v.max()), 2),
                   'spread': round(float(v.std()), 2)} for k, v in off.items()}
    # how stable is a person's offset from one trial to the next? (the calibration only helps if it carries over)
    per_trial = (x[settled].core - x[settled].ect_now).groupby([x[settled].pid, x[settled].trial]).mean()
    stab = per_trial.groupby(level=0).std().dropna()
    # decisions on the later trials: end-of-break check at the live cut, two-step stop-work at the live margin
    ends = {}
    for name, col in (('before', 'now'), ('after', 'now_cal')):
        r = C.rest_ends(later.assign(est=later[col]))
        ends[name] = C.score(r, 38.0)
    arrs = E._trial_arrays(later)
    stop = {'before': E._score([(a, 0.3) for a in arrs])}
    for a in arrs:
        a['fc'] = a['fc'] + off['fc'][a['pid']]
        a['ect'] = a['ect'] + off['ect'][a['pid']]
    stop['after'] = E._score([(a, 0.3) for a in arrs])
    res = {'setup': {'people': len(first), 'calibrationTrials': len(first), 'laterTrials': int(later.trial.nunique()),
                     'calibration': "each person's first trial (lowest condition number)"},
           'errorsOnLaterTrials': errors, 'offsets': offsets,
           'offsetStabilityBetweenTrialsC': {'median': round(float(stab.median()), 2), 'max': round(float(stab.max()), 2)},
           'endOfBreakCheck38': ends, 'stopWorkTwoStep': stop}
    OUT.write_text(json.dumps(res, indent=1, default=float))
    m = {}
    for k, v in errors.items():
        key = k.replace(' ', '_').replace('-', '_')
        m |= {f'offset.{key}.rmse_before': v['before']['rmse'], f'offset.{key}.rmse_after': v['after']['rmse'],
              f'offset.{key}.person_share': v['personShareOfError']}
    m |= {'offset.recovery_wrong_core38_before': ends['before']['wrongRecoveredCore38'],
          'offset.recovery_wrong_core38_after': ends['after']['wrongRecoveredCore38'],
          'offset.recovery_needless_before': ends['before']['lengthenedNeedlessly'],
          'offset.recovery_needless_after': ends['after']['lengthenedNeedlessly'],
          'offset.stop_false_per_h_before': stop['before']['falsePerHour'], 'offset.stop_false_per_h_after': stop['after']['falsePerHour'],
          'offset.warned_caught_before': stop['before']['warnedCaught'], 'offset.warned_caught_after': stop['after']['warnedCaught']}
    log_run('agent3-physiology', 'per-person offset study', {'calibration': res['setup']['calibration'], 'settle_min': SETTLE_MIN},
            m, tags={'stage': '2-3 evaluate', 'component': 'agent3'}, text={'offset_study.json': res})
    print(json.dumps(res, indent=1, default=float))
    return res


if __name__ == '__main__':
    main()
