"""Do "PSI level" and "PSI rising fast" add to the 15-min core forecast, without adding false alarms?

Data: PROSPIE (40 people, 155 trials, measured rectal core every minute; see worker/heat_model.py).
Replayed as a site sees it: heart rate and wrist skin every 6 min, held in between; ECTemp, PSI and its rate computed on
the readings exactly as worker/monitor.py does; the forecast from out-of-fold models (10 folds grouped by participant,
settings and alert threshold tuned inside each training fold), so nobody is scored by a model that saw them.

Truth: the first minute measured core reaches 38.5 C (Act) / 38.0 C (Watch). Rules compared:
  Act    A forecast >= fold threshold | B A or PSI rising > 0.09/min (12 min) | C A or ECTemp now >= 38.5 | D A or B or C
  Watch  W1 forecast >= 38.0 | W2 W1 or PSI >= 5
Scored by alert episode (a run of alert minutes): true if the event happens during it or within 30 min after it ends;
late if it starts after the event; otherwise false. A trial is caught when an alert is on in the 30 min before its
event. False alarms are counted per hour of exposure before the event (or the whole trial when there is none).
95 % intervals by resampling people (2000 times). Decision rule fixed before the run (DECISION).

Run: .venv/bin/python -m worker.psi_vs_forecast  (docs/worker/psi_vs_forecast.json, MLflow 'worker-alert-rules')
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from worker import heat_model as H
from worker.monitor import PSI_RATE_ACT, RATE_WINDOW_MIN, ectemp_readings, psi

EVERY = H.EVERY             # minutes between wristband readings
WINDOW = 30                 # an alert is useful if the event comes within this many minutes
PSI_WATCH = 5.0
DECISION = ('Keep PSI rising fast at Act only if it catches earlier (>= 5 min) or catches missed events in >= 10 % of '
            'event trials AND adds <= 0.1 false alarms per hour of work; catches but too many false alarms -> Watch; '
            'no extra catches -> remove. Same logic for PSI >= 5 at Watch.')
OUT = H.OUT / 'psi_vs_forecast.json'


def oof_forecast(x: pd.DataFrame, feats: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold forecast and each fold's alert threshold (heat_model's own procedure)."""
    X, y, g = x[feats].values.astype(float), x.core_ahead.values, x.pid.values
    pred, thr = np.zeros(len(x)), np.zeros(len(x))
    for tr, te in GroupKFold(10).split(X, y, g):
        p, t = H.tune(X[tr], y[tr], g[tr])
        pred[te] = H.xgb(**p).fit(X[tr], y[tr]).predict(X[te])
        thr[te] = t
    return pred, thr


def site_signals(t: pd.DataFrame) -> pd.DataFrame:
    """One trial: the readings a wristband would send (every EVERY min), ECTemp / PSI / PSI rate as monitor.analyse
    computes them, held until the next reading."""
    r = t[(t.minutes - t.minutes.iloc[0]).round().astype(int) % EVERY == 0].dropna(subset=['hr']).copy()
    if len(r) < 3:
        return pd.DataFrame(index=t.index, columns=['ect', 'psi', 'psi_rate', 'fc', 'thr'], dtype=float)
    r['ect'] = ectemp_readings(r.hr.values.astype(float), r.minutes.values)  # as worker/monitor.py (held 1-min grid)
    hr_rest = 70.0  # as the live code with no register value and no earlier shifts (physiology.agent.resting_hr)
    r['psi'] = psi(r.ect.values, r.hr.rolling(3, min_periods=1).median().values, hr_rest)
    ref = pd.merge_asof(r[['minutes']].assign(q=r.minutes - RATE_WINDOW_MIN),
                        r[['minutes', 'psi']].rename(columns={'minutes': 'm0', 'psi': 'p0'}), left_on='q', right_on='m0',
                        direction='backward')
    r['psi_rate'] = (r.psi.values - ref.p0.values) / (r.minutes.values - ref.m0.values)
    held = r[['ect', 'psi', 'psi_rate', 'fc', 'thr']].reindex(t.index).ffill(limit=max(EVERY - 1, 1))
    return held


def episodes(on: np.ndarray) -> list[tuple[int, int]]:
    out, s = [], None
    for i, v in enumerate(list(on) + [False]):
        if v and s is None:
            s = i
        elif not v and s is not None:
            out.append((s, i - 1))
            s = None
    return out


def score_trial(t: pd.DataFrame, on: np.ndarray, limit: float) -> dict:
    m = t.minutes.values
    hit = np.where(t.core.values >= limit)[0]
    ev = m[hit[0]] if len(hit) else None
    if ev is not None and hit[0] == 0:
        return {'skip': True}
    eps = episodes(on)
    true_, false_, late = [], [], []
    for a, b in eps:
        if ev is not None and m[a] > ev:
            late.append(a)
        elif ev is not None and m[a] <= ev <= m[b] + WINDOW:
            true_.append(a)
        else:
            false_.append(a)
    caught, lead = False, None
    if ev is not None:
        w = (m >= ev - WINDOW) & (m <= ev) & on
        if w.any():
            caught = True
            first = np.where(w)[0][0]
            a = next(a for a, b in eps if a <= first <= b)
            lead = float(ev - m[a])
    exp_min = (ev - m[0]) if ev is not None else (m[-1] - m[0] + 1)
    return {'skip': False, 'event': ev is not None, 'caught': caught, 'lead': lead, 'false': len(false_),
            'false_starts': [m[a] for a in false_], 'late': len(late), 'exposure_h': exp_min / 60}


def rules_for(s: pd.DataFrame) -> dict:
    fc_on = (s.fc >= s.thr).fillna(False).values
    rate_on = (s.psi_rate >= PSI_RATE_ACT).fillna(False).values
    core_on = (s.ect >= H.LIMIT).fillna(False).values
    return {'act': {'A forecast': fc_on, 'B forecast + PSI rising fast': fc_on | rate_on,
                    'C forecast + ECTemp now': fc_on | core_on, 'D all (live system)': fc_on | rate_on | core_on,
                    'PSI rising fast alone': rate_on},
            'watch': {'W1 forecast >= 38.0': (s.fc >= H.WATCH).fillna(False).values,
                      'W2 forecast >= 38.0 + PSI >= 5': ((s.fc >= H.WATCH) | (s.psi >= PSI_WATCH)).fillna(False).values,
                      'PSI >= 5 alone': (s.psi >= PSI_WATCH).fillna(False).values}}


def summarise(rows: pd.DataFrame) -> dict:
    ev = rows[rows.event]
    leads = ev.lead.dropna()
    return {'eventTrials': int(len(ev)), 'caught': int(ev.caught.sum()),
            'caughtPct': round(100 * float(ev.caught.mean()), 1) if len(ev) else None,
            'medianLeadMin': round(float(leads.median()), 1) if len(leads) else None,
            'p10LeadMin': round(float(leads.quantile(0.1)), 1) if len(leads) else None,
            'falseAlarms': int(rows['false'].sum()), 'exposureH': round(float(rows.exposure_h.sum()), 1),
            'falsePerHour': round(float(rows['false'].sum() / rows.exposure_h.sum()), 3),
            'trialsWithFalseAlarm': int((rows['false'] > 0).sum()), 'lateOnly': int(((rows.late > 0) & ~rows.caught & rows.event).sum())}


def boot(per: pd.DataFrame, a: str, b: str, n: int = 2000, seed: int = 42) -> dict:
    """95 % intervals (people resampled) for b - a: caught % and false alarms per hour."""
    rng = np.random.default_rng(seed)
    people = per.pid.unique()
    d_c, d_f = [], []
    for _ in range(n):
        pick = rng.choice(people, len(people))
        s = pd.concat([per[per.pid == p] for p in pick])
        ra, rb = s[s.rule == a], s[s.rule == b]
        ea, eb = ra[ra.event], rb[rb.event]
        if len(ea) == 0:
            continue
        d_c.append(100 * (eb.caught.mean() - ea.caught.mean()))
        d_f.append(rb['false'].sum() / rb.exposure_h.sum() - ra['false'].sum() / ra.exposure_h.sum())
    q = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]  # noqa: E731
    return {'caughtPctDiff95': q(d_c), 'falsePerHourDiff95': q(d_f)}


def added_value(per: pd.DataFrame, base: str, plus: str) -> dict:
    """Event trials caught only by `plus`, or caught >= 5 min earlier; false alarms started only by `plus`."""
    a = per[per.rule == base].set_index('trial')
    b = per[per.rule == plus].set_index('trial')
    ev = a.index[a.event]
    only = [t for t in ev if b.loc[t, 'caught'] and not a.loc[t, 'caught']]
    earlier = [t for t in ev if b.loc[t, 'caught'] and a.loc[t, 'caught'] and b.loc[t, 'lead'] - a.loc[t, 'lead'] >= 5]
    extra_false = int(sum(len(set(b.loc[t, 'false_starts']) - set(a.loc[t, 'false_starts'])) for t in b.index))
    exp_h = float(a.exposure_h.sum())
    return {'onlyCaughtBy': len(only), 'caughtEarlier5min': len(earlier), 'eventTrials': int(len(ev)),
            'addedCatchPct': round(100 * (len(only) + len(earlier)) / max(len(ev), 1), 1),
            'minutesGainedMedian': round(float(np.median([b.loc[t, 'lead'] - a.loc[t, 'lead'] for t in earlier])), 1) if earlier else None,
            'extraFalseAlarms': extra_false, 'extraFalsePerHour': round(extra_false / exp_h, 3)}


def decide(av: dict) -> str:
    if av['addedCatchPct'] < 10:
        return 'remove (no extra catches)' if av['addedCatchPct'] == 0 else 'remove (extra catches below 10 % of event trials)'
    return 'keep at this level' if av['extraFalsePerHour'] <= 0.1 else 'move to Watch (catches, but too many false alarms)'


def main():
    from workload.mlops import log_run
    d = H.load()
    x = H.build(d)
    feats = H.FEATURE_SETS['wristband+site']
    print(f'{len(x)} minutes, {x.pid.nunique()} people, {x.trial.nunique()} trials; out-of-fold forecasts...', flush=True)
    x['fc'], x['thr'] = oof_forecast(x, feats)
    rows = []
    for trial, t in x.groupby('trial', sort=False):
        t = t.sort_values('minutes')
        sig = site_signals(t)
        # the forecast too is only known at reading minutes (held), as on site
        rd = (t.minutes - t.minutes.iloc[0]).round().astype(int) % EVERY == 0
        sig['fc'] = t.fc.where(rd).ffill(limit=max(EVERY - 1, 1))
        sig['thr'] = t.thr.where(rd).ffill(limit=max(EVERY - 1, 1))
        for level, limit in (('act', H.LIMIT), ('watch', H.WATCH)):
            for name, on in rules_for(sig)[level].items():
                r = score_trial(t, on, limit)
                if not r.pop('skip'):
                    rows.append({'trial': trial, 'pid': t.pid.iloc[0], 'level': level, 'rule': name, **r})
    per = pd.DataFrame(rows)
    res = {'data': {'minutes': int(len(x)), 'people': int(x.pid.nunique()), 'trials': int(x.trial.nunique()),
                    'readingsEveryMin': EVERY, 'windowMin': WINDOW, 'psiRateAct': PSI_RATE_ACT, 'psiWatch': PSI_WATCH,
                    'forecastThresholdsPerFold': sorted({round(float(v), 2) for v in x.thr})},
           'decisionRule': DECISION, 'act': {}, 'watch': {}}
    for level in ('act', 'watch'):
        p = per[per.level == level]
        for rule in p.rule.unique():
            res[level][rule] = summarise(p[p.rule == rule])
    act, watch = per[per.level == 'act'], per[per.level == 'watch']
    res['added'] = {
        'PSI rising fast (B vs A)': {**added_value(act, 'A forecast', 'B forecast + PSI rising fast'),
                                     **boot(act, 'A forecast', 'B forecast + PSI rising fast')},
        'ECTemp now (C vs A)': {**added_value(act, 'A forecast', 'C forecast + ECTemp now'), **boot(act, 'A forecast', 'C forecast + ECTemp now')},
        'PSI >= 5 at Watch (W2 vs W1)': {**added_value(watch, 'W1 forecast >= 38.0', 'W2 forecast >= 38.0 + PSI >= 5'),
                                          **boot(watch, 'W1 forecast >= 38.0', 'W2 forecast >= 38.0 + PSI >= 5')},
    }
    for k, v in res['added'].items():
        v['decision'] = decide(v)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    import re
    flat = {re.sub(r'[^A-Za-z0-9_.-]', '', f'{lvl}.{r}.{m}'.replace(' ', '_').replace('>=', 'ge').replace('+', 'plus')): v
            for lvl in ('act', 'watch') for r, s in res[lvl].items() for m, v in s.items() if m in ('caughtPct', 'falsePerHour', 'medianLeadMin') and v is not None}
    log_run('worker-alert-rules', 'PSI vs 15-min forecast (PROSPIE, out-of-fold)', {'people': res['data']['people'], 'window_min': WINDOW},
            flat, tags={'stage': '2-3 evaluate', 'component': 'agent3'}, text={'psi_vs_forecast.json': res})
    print(json.dumps({k: res[k] for k in ('act', 'watch', 'added')}, indent=1, default=float))
    return res


if __name__ == '__main__':
    main()
