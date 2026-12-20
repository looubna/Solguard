"""Agent 3 evaluation on PROSPIE (measured rectal core every minute, 1-min heart rate, labelled work and rest).

Three questions, each with its rule written before the run:
  1 ECTemp     how far is the core temperature estimated from heart rate from the measured one? (1-min and 6-min
               readings; by core band, work/rest, hot/cool, clothing)
  2 alert rule fewer false stop-work alerts without losing catches? The live rule (forecast >= fold threshold or
               ECTemp now >= 38.5, one reading) against: confirmation (two readings in a row; 39 C never waits),
               hysteresis (the alert ends only when the forecast is 0.2 C under its threshold and ECTemp < 38.3), both.
               DECISION below.
  3 recovery   the body-recovery check (Brouha: heart rate <= max(90, resting + 10) after >= 3 min still, not rising)
               at the end of each rest against the measured core: "recovered" while the core is still >= 38.0 C or
               still rising is a false "recovered".

Run: .venv/bin/python -m physiology.eval_agent3 prospie   (about 3 min; MLflow 'agent3-physiology')
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from physiology import agent as A3
from worker import heat_model as H
from worker import psi_vs_forecast as P
from worker.monitor import ectemp, ectemp_readings, trend_cap

TREND_CAP = True  # False: the forecast as the model gives it (before 10 Nov 2026)

OUT = H.OUT.parent / 'agents' / 'agent3_eval.json'
EVERY = H.EVERY
OFF_MARGIN = 0.2        # hysteresis: forecast this far under its threshold to end the alert
CORE_OFF = 38.3         # ... and ECTemp under this
URGENT = 39.0
CORE_CONFIRM = False  # True: the core estimate's 38.5 C stop waits for the next reading. Tried 13 Nov 2026 and not adopted:
#                      23 vs 24 of 31 hot trials stopped in time, 0.274 vs 0.243 false stops per hour
DECISION = ('Adopt the candidate with the fewest false alarms per hour among those that keep caught % within 3 points of '
            'the live rule, a median warning >= 10 min and a worst-10 % warning >= 5 min, and only if it cuts false alarms '
            'per hour by at least 25 %; otherwise keep the live rule.')


# ---------------------------------------------------------------- 1 ECTemp against measured core
def ectemp_check(d: pd.DataFrame) -> dict:
    rows = []
    for trial, t in d.groupby('trial', sort=False):
        t = t.sort_values('minutes')
        if t.hr.notna().mean() < 0.5:
            continue
        for every, how in ((1, 'raw'), (EVERY, 'raw'), (EVERY, 'held')):
            r = t[((t.minutes - t.minutes.iloc[0]).round().astype(int) % every == 0)].dropna(subset=['hr', 'core'])
            if len(r) < 3:
                continue
            f = ectemp if how == 'raw' else ectemp_readings  # raw readings (before 9 Nov) / held on a 1-min grid (live)
            e = f(r.hr.values.astype(float), r.minutes.values)
            rows.append(pd.DataFrame({'every': f'{every}min {how}', 'trial': trial, 'pid': r.pid.values, 'cond': r.cond.values,
                                      'work': r.work.values, 'imp': r.impermeable.values, 'core': r.core.values, 'ect': e,
                                      'min': r.minutes.values - r.minutes.iloc[0]}))
    x = pd.concat(rows)
    x = x[x['min'] >= 20]  # the filter starts at 37.1 C: the first 20 min are its start-up, scored separately below

    def stats(g):
        e = g.ect - g.core
        return {'n': int(len(g)), 'rmse': round(float(np.sqrt((e ** 2).mean())), 3), 'bias': round(float(e.mean()), 3),
                'within03pct': round(100 * float((e.abs() <= 0.3).mean()), 1), 'within063pct': round(100 * float((e.abs() <= 0.63).mean()), 1)}
    out = {}
    for every, g in x.groupby('every'):
        hot = g.cond.map(H.WBGT_STATED).fillna(30) >= 25
        out[every] = {
            'all': stats(g), 'core>=38.0': stats(g[g.core >= 38.0]), 'core<38.0': stats(g[g.core < 38.0]),
            'work': stats(g[g.work == 1]), 'rest': stats(g[g.work != 1]), 'hot (WBGT>=25)': stats(g[hot]),
            'cool (WBGT<25)': stats(g[~hot]), 'impermeable clothing': stats(g[g.imp == 1]),
            'people': int(g.pid.nunique()), 'trials': int(g.trial.nunique()),
            # does ECTemp miss a hot core? share of minutes with measured core >= 38.5 where ECTemp says < 38.0
            'missedHotPct': round(100 * float(((g.core >= 38.5) & (g.ect < 38.0)).sum() / max((g.core >= 38.5).sum(), 1)), 1)}
    return out


# ---------------------------------------------------------------- 2 alert-rule candidates
def _readings(s: pd.Series, rd: np.ndarray) -> np.ndarray:
    return s.where(rd).values


def candidates(t: pd.DataFrame, sig: pd.DataFrame, every: int) -> dict:
    """On/off per minute for each rule, decided at reading minutes and held until the next reading (as on site)."""
    rd = ((t.minutes - t.minutes.iloc[0]).round().astype(int) % every == 0).values
    fc, thr, ect = sig.fc.values, sig.thr.values, sig.ect.values
    idx = np.where(rd)[0]
    raw = np.array([(fc[i] >= thr[i]) or (ect[i] >= H.LIMIT) if np.isfinite(fc[i]) or np.isfinite(ect[i]) else False for i in idx])
    urgent = np.array([(fc[i] >= URGENT) or (ect[i] >= URGENT) for i in idx])
    off = np.array([(not np.isfinite(fc[i]) or fc[i] < thr[i] - OFF_MARGIN) and (not np.isfinite(ect[i]) or ect[i] < CORE_OFF) for i in idx])
    conf = raw & (np.r_[False, raw[:-1]] | urgent)
    hyst, hc = np.zeros(len(idx), bool), np.zeros(len(idx), bool)
    on1 = on2 = False
    for k in range(len(idx)):
        on1 = raw[k] or (on1 and not off[k])
        on2 = conf[k] or (on2 and not off[k])
        hyst[k], hc[k] = on1, on2
    out = {}
    for name, v in (('live (one reading)', raw), ('confirm 2 readings', conf), ('hysteresis', hyst), ('confirm + hysteresis', hc)):
        a = np.full(len(t), np.nan)
        a[idx] = v
        out[name] = pd.Series(a).ffill(limit=every - 1).fillna(0).astype(bool).values
    return out


def alert_rules(x: pd.DataFrame) -> dict:
    rows = []
    for trial, t in x.groupby('trial', sort=False):
        t = t.sort_values('minutes').reset_index(drop=True)
        sig = P.site_signals(t).reset_index(drop=True)
        rd = (t.minutes - t.minutes.iloc[0]).round().astype(int) % EVERY == 0
        sig['fc'] = t.fc.where(rd).ffill(limit=max(EVERY - 1, 1)).values
        sig['thr'] = t.thr.where(rd).ffill(limit=max(EVERY - 1, 1)).values
        sig['ect'] = sig.ect.astype(float)
        for name, on in candidates(t, sig, EVERY).items():
            r = P.score_trial(t, on, H.LIMIT)
            if r.pop('skip'):
                continue
            starts = set(r['false_starts'])  # minutes stopped for nothing: the length of each false alarm
            r['false_min'] = int(sum(b - a + 1 for a, b in P.episodes(on) if t.minutes[a] in starts))
            rows.append({'trial': trial, 'pid': t.pid.iloc[0], 'rule': name, **r})
    per = pd.DataFrame(rows)
    res = {}
    for rule, g in per.groupby('rule', sort=False):
        s = P.summarise(g)
        s['falseMinutesPerHour'] = round(float(g.false_min.sum() / g.exposure_h.sum()), 2)
        res[rule] = s
    live = res['live (one reading)']
    ok = {k: v for k, v in res.items() if k != 'live (one reading)' and v['caughtPct'] >= live['caughtPct'] - 3
          and (v['medianLeadMin'] or 0) >= 10 and (v['p10LeadMin'] or 0) >= 5 and v['falsePerHour'] <= 0.75 * live['falsePerHour']}
    pick = min(ok, key=lambda k: ok[k]['falsePerHour']) if ok else 'live (one reading)'
    boots = {k: P.boot(per.rename(columns={}), 'live (one reading)', k) for k in res if k != 'live (one reading)'}
    return {'rules': res, 'vsLive95': boots, 'decisionRule': DECISION, 'chosen': pick}


# ---------------------------------------------------------------- 2b two-step stop (yellow first, orange if confirmed)
MARGINS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
TWO_STEP_RULE = ('Margin m (chosen on training people only, scored on left-out people): a forecast at least m over the '
                 'stop line, or ECTemp >= 38.5, stops work at once; a forecast less than m over it gives "slow down" first '
                 'and stops work if the next reading is still over. Among margins keeping (a) every hot trial warned that '
                 'the one-reading rule warned (yellow or orange counts) and (b) stop-work caught within 1 trial of the '
                 'one-reading rule, choose the one with the fewest stop-work false alarms per hour; none -> m = 0 '
                 '(the one-reading rule). Adopt if, on left-out people, (a) and (b) hold, the median warning is not shorter, '
                 'stop-work false alarms per hour fall by >= 25 % and those "for nothing" (core stayed < 38.0) do not rise.')


def _trial_arrays(x: pd.DataFrame) -> list[dict]:
    out = []
    for trial, t in x.groupby('trial', sort=False):
        t = t.sort_values('minutes').reset_index(drop=True)
        sig = P.site_signals(t).reset_index(drop=True)
        rd = ((t.minutes - t.minutes.iloc[0]).round().astype(int) % EVERY == 0).values
        idx = np.where(rd)[0]
        ect = sig.ect.astype(float).values[idx]
        fc = t.fc.values[idx]
        if TREND_CAP:  # as the live code (worker/monitor.trend_cap): the rise limited by the core estimate's own trend
            fc = trend_cap(ect, t.minutes.values[idx], fc)
        out.append({'trial': trial, 'pid': t.pid.iloc[0], 't': t, 'idx': idx, 'fc': fc, 'thr': t.thr.values[idx], 'ect': ect})
    return out


def _hold(n: int, idx: np.ndarray, v: np.ndarray) -> np.ndarray:
    a = np.full(n, np.nan)
    a[idx] = v
    return pd.Series(a).ffill(limit=max(EVERY - 1, 1)).fillna(0).astype(bool).values


def _levels(a: dict, m: float, w: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Stop (orange) and warning (yellow or orange) per minute for margin m (m = 0: the one-reading rule). A forecast
    less than m over the stop line stops work when it has stayed over for the last w readings as well."""
    fc, thr, ect = np.nan_to_num(a['fc'], nan=-9), a['thr'], np.nan_to_num(a['ect'], nan=-9)
    over = fc >= thr
    hot = ect >= H.LIMIT
    if CORE_CONFIRM:  # the core estimate stops work at 38.5 C only when the previous reading (6 min before) was over
        # too; 39 C at once; a first reading over 38.5 C is a warning
        hot_held = hot & np.concatenate([[False], hot[:-1]])
        strong = (fc >= thr + m) | (ect >= URGENT) | hot_held
    else:
        strong = (fc >= thr + m) | hot
    held = pd.Series(over.astype(float)).rolling(w + 1, min_periods=w + 1).min().fillna(0).astype(bool).values
    stop = strong | (over & held) if m > 0 else over | strong
    warn = stop | over | (fc >= H.WATCH) | hot
    n = len(a['t'])
    return _hold(n, a['idx'], stop), _hold(n, a['idx'], warn)


def _score(pairs: list[tuple]) -> dict:
    """Trials, each with its margin (and confirmation window in readings), scored as one set: stop-work as in the PSI test, the warning (yellow or orange)
    caught and its lead, and false stop-work alarms split into near misses and "for nothing" (core stayed < 38.0 C
    during the alarm and the 30 min after)."""
    rows = []
    for a, m, *w in pairs:
        t = a['t']
        stop, warn = _levels(a, m, *w)
        r = P.score_trial(t, stop, H.LIMIT)
        if r.pop('skip'):
            continue
        w = P.score_trial(t, warn, H.LIMIT)
        core, mins, starts = t.core.values, t.minutes.values, set(r['false_starts'])
        nothing = sum(int(np.nanmax(core[a0:np.searchsorted(mins, mins[b0] + P.WINDOW, side='right')]) < 38.0)
                      for a0, b0 in P.episodes(stop) if mins[a0] in starts)
        rows.append({'pid': a['pid'], **r, 'nothing': nothing, 'w_caught': w['caught'], 'w_lead': w['lead']})
    df = pd.DataFrame(rows)
    ev = df[df.event]
    s = P.summarise(df)
    return {**{k: s[k] for k in ('eventTrials', 'caught', 'caughtPct', 'medianLeadMin', 'p10LeadMin', 'falsePerHour')},
            'forNothingPerHour': round(float(df.nothing.sum() / df.exposure_h.sum()), 3), 'forNothing': int(df.nothing.sum()),
            'nearMiss': int(df['false'].sum() - df.nothing.sum()),
            'warnedCaught': int(ev.w_caught.sum()), 'warnedMedianLeadMin': round(float(ev.w_lead.dropna().median()), 1) if len(ev) else None}


def _ok(c: dict, live: dict) -> bool:
    return c['warnedCaught'] >= live['caught'] and c['caught'] >= live['caught'] - 1


def _pick(arrs: list[dict]) -> float:
    live = _score([(a, 0.0) for a in arrs])
    cand = [(sc['falsePerHour'], m) for m in MARGINS[1:] for sc in [_score([(a, m) for a in arrs])] if _ok(sc, live)]
    return min(cand)[1] if cand else 0.0


def two_step(x: pd.DataFrame) -> dict:
    arrs = _trial_arrays(x)
    pids = np.array([a['pid'] for a in arrs])
    held, margins = [], []
    for tr, te in GroupKFold(10).split(arrs, groups=pids):
        m = _pick([arrs[i] for i in tr])
        margins.append(m)
        held += [(arrs[i], m) for i in te]
    live = _score([(a, 0.0) for a, _ in held])
    new = _score(held)
    adopt = (_ok(new, live) and (new['warnedMedianLeadMin'] or 0) >= (live['medianLeadMin'] or 0)
             and new['falsePerHour'] <= 0.75 * live['falsePerHour'] and new['forNothingPerHour'] <= live['forNothingPerHour'])
    return {'rule': TWO_STEP_RULE, 'marginsPerFold': margins, 'oneReading': live, 'twoStep': new, 'adopt': bool(adopt),
            'finalMarginC': _pick(arrs), 'allMargins': {str(m): _score([(a, m) for a in arrs]) for m in MARGINS}}


# ---------------------------------------------------------------- 3 body recovery at the end of each rest
def recovery_check(d: pd.DataFrame, with_core: bool = True) -> dict:
    rows = []
    for trial, t in d.groupby('trial', sort=False):
        t = t.sort_values('minutes').reset_index(drop=True)
        if t.hr.notna().mean() < 0.5:
            continue
        base = float(A3.HR_REST_ASSUMED)  # no register value, no earlier shifts: as live
        rest = (t.work != 1).values
        starts = [i for i in range(1, len(t)) if rest[i] and not rest[i - 1] and i >= 5 and (~rest[i - 5:i]).all()]
        for s in starts:
            e = s
            while e + 1 < len(t) and rest[e + 1]:
                e += 1
            if e - s + 1 < 5:
                continue
            core_end = float(t.core.iloc[e])
            rising = float(t.core.iloc[e] - t.core.iloc[max(e - 3, s)]) > 0.02
            truth_not = core_end >= 38.0 or rising
            for every in (1, EVERY):
                g = t.iloc[:e + 1]
                keep = ((g.minutes - g.minutes.iloc[0]).round().astype(int) % every == 0) & g.hr.notna()
                g = g[keep]
                x = pd.DataFrame({'time': pd.Timestamp('2026-07-01') + pd.to_timedelta(g.minutes, unit='min'), 'hr': g.hr.values})
                x['move'] = np.where(g.work.values == 1, 'active', 'still')
                if with_core:
                    x['core'] = ectemp_readings(g.hr.values.astype(float), g.minutes.values)
                b = A3.body_recovery(x, base, pd.Timestamp('2026-07-01') + pd.Timedelta(minutes=float(t.minutes.iloc[e])))
                rows.append({'every': every, 'trial': trial, 'pid': t.pid.iloc[0], 'rest_min': e - s + 1, 'state': b['state'],
                             'confidence': b.get('confidence'), 'core_end': core_end, 'truth_not_recovered': truth_not})
    r = pd.DataFrame(rows)
    out = {}
    for every, g in r.groupby('every'):
        j = g[g.state.isin(['recovered', 'not_yet'])]
        fr = j[(j.state == 'recovered') & j.truth_not_recovered]
        out[f'every{every}min'] = {
            'rests': int(len(g)), 'judged': int(len(j)), 'judgedPct': round(100 * len(j) / max(len(g), 1), 1),
            'agreementPct': round(100 * float(((j.state == 'not_yet') == j.truth_not_recovered).mean()), 1) if len(j) else None,
            'falseRecovered': int(len(fr)), 'falseRecoveredCore38': int((fr.core_end >= 38.0).sum()),
            'extendedNeedlessly': int(((j.state == 'not_yet') & ~j.truth_not_recovered).sum()),
            'truthNotRecovered': int(g.truth_not_recovered.sum())}
    return out


def prospie() -> dict:
    from workload.mlops import log_run
    d = H.load()
    res = {'ectemp': ectemp_check(d), 'recovery': recovery_check(d), 'recoveryHeartRateOnly': recovery_check(d, with_core=False)}
    print(json.dumps(res, indent=1), flush=True)
    x = H.build(d)
    print('out-of-fold forecasts...', flush=True)
    x['fc'], x['thr'] = P.oof_forecast(x, H.FEATURE_SETS['wristband+site'])
    res['alerts'] = alert_rules(x)
    res['twoStep'] = two_step(x)
    print(json.dumps({k: v for k, v in res['twoStep'].items() if k != 'allMargins'}, indent=1), flush=True)
    res['data'] = {'people': int(d.pid.nunique()), 'trials': int(d.trial.nunique()), 'readingsEveryMin': EVERY}
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.write_text(json.dumps({**prev, 'prospie': res}, indent=1, default=float))
    e6, e0, r6, rl = res['ectemp'][f'{EVERY}min held'], res['ectemp'][f'{EVERY}min raw'], res['recovery'], res['alerts']['rules']
    m = {'ectemp_rmse_6min': e6['all']['rmse'], 'ectemp_bias_6min': e6['all']['bias'], 'ectemp_rmse_hot_core': e6['core>=38.0']['rmse'],
         'ectemp_missed_hot_pct': e6['missedHotPct'], 'ectemp_raw_readings_missed_hot_pct': e0['missedHotPct'],
         'recovery_hr_only_false_recovered_core38_1min': res['recoveryHeartRateOnly']['every1min']['falseRecoveredCore38'], 'recovery_false_recovered_1min': r6['every1min']['falseRecovered'],
         'recovery_false_recovered_core38_1min': r6['every1min']['falseRecoveredCore38'],
         'recovery_judged_pct_6min': r6[f'every{EVERY}min']['judgedPct'], 'recovery_judged_pct_1min': r6['every1min']['judgedPct']}
    ts, lv = res['twoStep']['twoStep'], res['twoStep']['oneReading']
    n = max(ts['eventTrials'], 1)
    m |= {'two_step.stop_caught_pct': round(100 * ts['caught'] / n, 1), 'two_step.warned_caught_pct': round(100 * ts['warnedCaught'] / n, 1),
          'two_step.false_per_h': ts['falsePerHour'], 'two_step.for_nothing_per_h': ts['forNothingPerHour'],
          'two_step.median_lead': ts['medianLeadMin'], 'two_step.warned_median_lead': ts['warnedMedianLeadMin'],
          'one_reading.for_nothing_per_h': lv['forNothingPerHour'], 'two_step.adopted': float(res['twoStep']['adopt']),
          'two_step.margin_c': res['twoStep']['finalMarginC']}
    for k, v in rl.items():
        key = k.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'plus')
        m |= {f'{key}.caught_pct': v['caughtPct'], f'{key}.false_per_h': v['falsePerHour'], f'{key}.median_lead': v['medianLeadMin'],
              f'{key}.false_min_per_h': v['falseMinutesPerHour']}
    log_run('agent3-physiology', 'evaluation (PROSPIE)', {'people': res['data']['people'], 'every_min': EVERY, 'decision': DECISION,
                                                         'chosen': res['alerts']['chosen']},
            m, tags={'stage': '2-3 evaluate', 'component': 'agent3'}, text={'prospie.json': res})
    print(json.dumps(res['alerts'], indent=1, default=float))
    return res


def generated(seeds=(7, 8, 9, 10, 11), n: int = 60) -> dict:
    """Generated shifts with planted faults through the whole chain (physiology/shifts.py) + the named cases."""
    from physiology import shifts as S
    from workload.mlops import log_run
    per = []
    for seed in seeds:
        cs = S.test_set(n, seed)
        per.append(S.score(cs, [S.run_chain(c) for c in cs]))
    total = {k: sum(p[k] for p in per) for k in per[0] if k != 'strain_caught_pct'}
    total['strain_caught_pct'] = round(min(p['strain_caught_pct'] for p in per), 1)
    named = []
    for c in S.named_cases():
        ok, why = S.check(c['expect'], S.run_chain(c['case'], c.get('profile')))
        named.append({'case': c['name'], 'pass': ok, 'got': why})
    res = {'seeds': list(seeds), 'perSeed': per, 'total': total, 'named': named,
           'namedPassed': sum(x['pass'] for x in named), 'namedTotal': len(named)}
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.write_text(json.dumps({**prev, 'generated': res}, indent=1, default=float))
    log_run('agent3-physiology', 'evaluation (generated shifts)', {'seeds': list(seeds), 'shifts_per_seed': n},
            {'artefact_only_stop': total['artefact_only_stop'], 'poor_signal_shown_normal': total['poor_signal_shown_normal'],
             'strain_caught_pct': total['strain_caught_pct'], 'calm_false_stop': total['calm_false_stop'],
             'named_cases_failed': len(named) - res['namedPassed']},
            tags={'stage': '2-3 evaluate', 'component': 'agent3'}, text={'generated.json': res})
    print(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    {'prospie': prospie, 'generated': generated}[sys.argv[1] if len(sys.argv) > 1 else 'prospie']()
