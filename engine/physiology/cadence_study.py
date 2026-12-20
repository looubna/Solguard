"""Readings every 1 min vs every 6 min: does the faster interval make Agent 3 better? (PROSPIE, people left out)

The same procedure at each interval, nothing tuned on the people scored:
  15-min forecast   features from readings every `every` min (held), XGBoost tuned on inner folds, threshold per fold
  stop-work         two steps (eval_agent3.two_step): margin chosen on training people, confirmation = next reading
  core-now model    features at that interval, tuned on inner folds; end-of-break cut chosen on training people's rests
  recovery check    heart rate (Brouha) on readings at that interval + core-now < cut

DECISION (fixed before the run): readings every 1 min become the main setting if, on left-out people, they are no worse
on any safety measure (hot trials warned, stop-work caught, stop-work "for nothing" per hour, wrong "recovered" with core
>= 38) and better on at least one of: median stop-work lead, stop-work false alarms per hour, wrong "recovered".

Run: .venv/bin/python -m physiology.cadence_study [intervals, e.g. 3]   (about 8 min per interval; MLflow 'agent3-physiology', run 'cadence 1 vs 6 min')
"""
import json
from contextlib import contextmanager

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from physiology import core_now as C, eval_agent3 as E
from worker import heat_model as H, psi_vs_forecast as P

OUT = H.OUT.parent / 'agents' / 'agent3_cadence_study.json'
DECISION = __doc__.split('DECISION (fixed before the run): ')[1].split('\n\nRun:')[0].replace('\n', ' ')


@contextmanager
def interval(every: int):
    """The evaluation modules read the reading interval from their module constants: set them for this run."""
    old = (H.EVERY, P.EVERY, E.EVERY)
    H.EVERY = P.EVERY = E.EVERY = every
    try:
        yield
    finally:
        H.EVERY, P.EVERY, E.EVERY = old


def run(d: pd.DataFrame, every: int) -> dict:
    with interval(every):
        x = H.build(d, every=every)
        feats = H.FEATURE_SETS['wristband+site']
        x['fc'], x['thr'] = P.oof_forecast(x, feats)
        fc_rmse = float(np.sqrt(np.mean((x.fc - x.core_ahead) ** 2)))
        stop = E.two_step(x)
        X, y, g = x[C.FEATURES].values.astype(float), x.core.values, x.pid.values
        est = np.zeros(len(x))
        folds = list(GroupKFold(10).split(X, y, g))
        for tr, te in folds:
            est[te] = H.xgb(**C.tune_rmse(X[tr], y[tr], g[tr])).fit(X[tr], y[tr]).predict(X[te])
        x['est'] = est
        ends = C.rest_ends(x)
        held = []
        for tr, te in folds:
            c = C.choose_cut(ends[ends.pid.isin(set(x.pid.values[tr]))])
            held.append(ends[ends.pid.isin(set(x.pid.values[te]))].assign(cut=c))
        ho = pd.concat(held)
        j = ho[ho.judged]
        said = j.hr_ok & (j.est < j.cut)
        rec = {'rests': int(len(ho)), 'judged': int(len(j)), 'wrongRecoveredCore38': int((said & (j.core >= 38.0)).sum()),
               'lengthenedNeedlessly': int((~said & ~j.not_recovered).sum()), 'cutsPerFold': sorted({float(c) for c in ho.cut})}
    ts = stop['twoStep']
    return {'every': every, 'forecastRmse': round(fc_rmse, 3), 'thresholds': sorted({round(float(t), 2) for t in x.thr}),
            'coreNowRmse': round(float(np.sqrt(np.mean((est - y) ** 2))), 3),
            'coreNowRmseRestEnd': round(float(np.sqrt(((ends.est - ends.core) ** 2).mean())), 3),
            'stopWork': {**ts, 'marginsPerFold': stop['marginsPerFold'], 'adopted': stop['adopt']}, 'recovery': rec}


def decide(one: dict, six: dict) -> dict:
    a, b = one['stopWork'], six['stopWork']
    ra, rb = one['recovery'], six['recovery']
    no_worse = {'warned': a['warnedCaught'] >= b['warnedCaught'], 'stopCaught': a['caught'] >= b['caught'],
                'forNothing': a['forNothingPerHour'] <= b['forNothingPerHour'],
                'wrongRecovered': ra['wrongRecoveredCore38'] <= rb['wrongRecoveredCore38']}
    better = {'stopLead': (a['medianLeadMin'] or 0) > (b['medianLeadMin'] or 0), 'falseAlarms': a['falsePerHour'] < b['falsePerHour'],
              'wrongRecovered': ra['wrongRecoveredCore38'] < rb['wrongRecoveredCore38']}
    return {'noWorse': no_worse, 'better': better, 'switchTo1min': all(no_worse.values()) and any(better.values())}


def main(intervals=(6, 1)):
    from workload.mlops import log_run
    d = H.load()
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for every in intervals:
        print(f'readings every {every} min...', flush=True)
        res[f'{every}min'] = run(d, every)
        print(json.dumps(res[f'{every}min'], indent=1, default=float), flush=True)
    res['decisionRule'] = DECISION
    res['decision'] = decide(res['1min'], res['6min'])
    if '3min' in res:
        res['decision3min'] = decide(res['3min'], res['6min'])
    OUT.write_text(json.dumps(res, indent=1, default=float))
    m = {}
    for k in [k for k in ('1min', '3min', '6min') if k in res]:
        r = res[k]
        s = r['stopWork']
        m |= {f'{k}.forecast_rmse': r['forecastRmse'], f'{k}.core_now_rmse': r['coreNowRmse'], f'{k}.warned_caught': s['warnedCaught'],
              f'{k}.stop_caught': s['caught'], f'{k}.stop_median_lead': s['medianLeadMin'], f'{k}.false_per_h': s['falsePerHour'],
              f'{k}.for_nothing_per_h': s['forNothingPerHour'], f'{k}.recovery_wrong_core38': r['recovery']['wrongRecoveredCore38'],
              f'{k}.recovery_needless': r['recovery']['lengthenedNeedlessly']}
    m['switch_to_1min'] = float(res['decision']['switchTo1min'])
    if 'decision3min' in res:
        m['switch_to_3min'] = float(res['decision3min']['switchTo1min'])
    log_run('agent3-physiology', 'cadence 1 vs 6 min', {'decision': DECISION}, m,
            tags={'stage': '2-3 evaluate', 'component': 'agent3'}, text={'cadence_study.json': res})
    print(json.dumps(res['decision'], indent=1))
    return res


if __name__ == '__main__':
    import sys
    main(tuple(int(a) for a in sys.argv[1:]) or (6, 1))   # e.g. "3" adds readings every 3 min to the saved 6 and 1
