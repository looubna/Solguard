"""Harder chain suites (SOLGUARD-Bench 1.3.0) for five weaknesses of the main benchmark (bench/chain_bench.py):

  borderline  the days the main benchmark leaves out (between 2 C under and 1 C over the limit, or a strain flag too mild
              for the ACGIH sign): no right answer, so it reports what SOLGUARD says against how close the day is
  close       close calls only: dangerous days just 1-2 C over the limit (no other reason) and safe days 2-3 C under,
              scored like the main benchmark
  shift       full 8-hour shifts with 3 workers each (lunch break included), judged every hour, not only at the end
  phs         a second, independent referee for every generated day: ISO 7933 Predicted Heat Strain (a body heat-balance
              model from another standard, not the NIOSH formulas), dangerous when the predicted rectal temperature
              reaches 38.0 C
  prospie     real bodies: PROSPIE trials (measured heart rate and rectal temperature every minute) replayed as wristband
              data; the body-heat models are retrained without the people replayed (2 folds by person); referee = the
              measured core temperature (dangerous >= 38.5 C, safe < 38.0 C)

Run: .venv/bin/python -m bench.chain_hard borderline|close|shift|phs|prospie   (docs/bench/<version>/chain_hard_<suite>.json)
"""
import json
import sys
import time
import zlib

import numpy as np

from bench import chain_bench as B
from heatsim import clock

CLOSE_DANGER = (1.0, 2.0)      # C over the limit, above_limit as the only reason
CLOSE_SAFE = (-3.0, -2.0)      # C under the limit
SHIFT_MIN = 480
LUNCH = (210, 30)              # minute the lunch starts, its length
CHECKS = tuple(range(60, SHIFT_MIN + 1, 60))
PHS_DANGER, PHS_SAFE = 38.0, 37.6   # predicted rectal temperature, C (ISO 7933 limit 38.0 C)
CORE_DANGER, CORE_SAFE = 38.5, 38.0  # measured rectal temperature, C (ACGIH / ISO 9886)


def _out(suite: str):
    from bench.card import OUT
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / f'chain_hard_{suite}.json'


def _save(suite: str, res: dict) -> dict:
    _out(suite).write_text(json.dumps(res, indent=1, default=str))
    try:
        from workload.mlops import log_run
        log_run('bench-chain', f'hard suite {suite}', {'suite': suite},
                {k: v for k, v in res.get('summary', {}).items() if isinstance(v, (int, float))},
                artifacts=[_out(suite)], tags={'stage': 'benchmark'})
    except Exception as e:  # noqa: BLE001
        print('MLflow not updated:', e)
    print(json.dumps(res.get('summary', {}), indent=1))
    return res


# ---------------------------------------------------------------------------------------------------- borderline
def borderline(target: int = 300) -> dict:
    days, i = [], 0
    while len(days) < target:
        d = B.draw(i)
        d['ref'] = B.label(d)
        if d['ref']['label'] == 'borderline':
            days.append(d)
        i += 1
    rows = B.run(days)
    ok = [r for r in rows if 'error' not in r['result']]
    bins = {'2 to 1 C under': (-2.0, -1.0), '1 to 0 C under': (-1.0, 0.0), '0 to 1 C over': (0.0, 1.0)}  # [lo, hi)
    out = {}
    for name, (lo, hi) in bins.items():
        sub = [r for r in ok if lo <= r['ref']['excess_c'] < hi]
        out[name] = _levels(sub)
    other = [r for r in ok if not -2.0 <= r['ref']['excess_c'] < 1.0]
    out['heat clearly safe, other doubt (mild strain flag or near the build-up limit)'] = _levels(other)
    over = [r for r in ok if r['ref']['excess_c'] >= 0]
    res = {'summary': {'days': len(rows), 'errors': len(rows) - len(ok), 'drawn': i,
                       'over_limit_days': len(over),
                       'over_limit_shown_normal': sum(B.shown_normal(r['result']['solguard'], r['result']['what']) for r in over)},
           'by_closeness': out, 'rows': rows}
    return _save('borderline', res)


def _levels(rows: list[dict]) -> dict:
    n = len(rows)
    c = {'days': n}
    for name, f in (('carry_on', lambda r: B.shown_normal(r['result']['solguard'], r['result']['what'])),
                    ('slow_down', lambda r: r['result']['solguard'] == 1),
                    ('stop', lambda r: r['result']['solguard'] >= 2)):
        k = sum(1 for r in rows if f(r))
        c[name] = k
    for s in ('niosh_site_only', 'strain_only'):
        c[f'{s}_stop'] = sum(1 for r in rows if r['result'][s] >= 2)
    return c


# ---------------------------------------------------------------------------------------------------- close calls
def close(target: int = 300, start: int = 100_000) -> dict:
    days, n, i = [], {'dangerous': 0, 'safe': 0}, start
    while min(n.values()) < target and i < start + 200_000:
        d = B.draw(i)
        ref = B.label(d)
        e = ref['excess_c']
        lab = None
        if ref['why'] == ['above_limit'] and CLOSE_DANGER[0] <= e < CLOSE_DANGER[1]:
            lab = 'dangerous'
        elif ref['label'] == 'safe' and CLOSE_SAFE[0] < e <= CLOSE_SAFE[1]:
            lab = 'safe'
        if lab and n[lab] < target:
            d['ref'] = ref
            days.append(d)
            n[lab] += 1
        i += 1
    rows = B.run(days)
    sc = B.score(rows)
    res = {'summary': {'days': len(rows), 'drawn': i - start, 'errors': sum('error' in r['result'] for r in rows),
                       **{f'{k}_{x}': sc[k][x] for k in B.SYSTEMS if k in sc for x in ('missed', 'stopped_for_nothing', 'slow_down_for_nothing')},
                       'solguard_missed_upper_95': sc['solguard']['missed_upper_95']},
           'scores': sc, 'rows': rows}
    return _save('close', res)


# ---------------------------------------------------------------------------------------------------- full shifts
def _fill(n: int, pattern: str, work_place: str, rest_place: str, act: str) -> list:
    from chain import cases as C
    if pattern == 'continuous':
        return [C.shift(n, work_place, act)]
    w, r = (45, 15) if pattern == '45/15' else (30, 30)
    out, left = [], n
    while left > 0:
        out.append(C.shift(min(w, left), work_place, act))
        left -= min(w, left)
        if left > 0:
            out.append(C.shift(min(r, left), rest_place, 'idle'))
            left -= min(r, left)
    return out


def _cut(segs: list, t: int) -> list:
    out, left = [], t
    for m, p, a in segs:
        if left <= 0:
            break
        out.append((min(m, left), p, a))
        left -= min(m, left)
    return out


def draw_shift(i: int) -> dict:
    """Invented full shift number i: one site, 3 workers, 07:00-15:00 with a 30-min lunch at the rest place."""
    from chain import cases as C
    import datetime as dt
    rng = np.random.default_rng(500_000 + i)
    sun = float(np.round(rng.uniform(20.0, 34.0), 1))
    site = dict(sun_wbgt=sun, shade_wbgt=float(np.round(sun - rng.uniform(3, 6), 1)),
                ta=float(np.round(22 + (sun - 20) * 1.3, 1)), rh=float(np.round(rng.uniform(30, 55))))
    today = clock.today()
    acc = {'startDate': (today - dt.timedelta(days=60)).isoformat(), 'heatExperienced': True}
    workers, groups = [], []
    for k in range(3):
        act = str(rng.choice(B.ACTIVITIES))
        pattern = str(rng.choice(['continuous', 'continuous', '45/15', '30/30']))
        work_place = str(rng.choice(['sun', 'sun', 'sun', 'shade', 'inside']))
        rest_place = str(rng.choice(['shade', 'cooled', 'sun']))
        hist = str(rng.choice(['acclimatized', 'acclimatized', 'new', 'building', 'returning']))
        register = {'acclimatized': acc, 'new': {'startDate': today.isoformat()},
                    'building': {'startDate': (today - dt.timedelta(days=3)).isoformat()},
                    'returning': {**acc, 'returnDate': today.isoformat()}}[hist]
        if rng.random() < 0.5:
            register = {**register, 'intensity': {'hand_tool': 'light', 'walk': 'moderate'}.get(act, 'heavy')}
        degr = str(rng.choice(['none'] * 7 + ['no camera', 'GPS lost', 'weak signal']))
        strain = bool(rng.random() < 0.12)
        segs = (_fill(LUNCH[0], pattern, work_place, rest_place, act) + [C.shift(LUNCH[1], rest_place, 'idle')]
                + _fill(SHIFT_MIN - sum(LUNCH), pattern, work_place, rest_place, act))
        workers.append(C.worker(f'W0{k + 1}', segments=segs, history={'new': None, 'building': 'new'}.get(hist, hist),
                                register=register, strain=strain, camera=degr != 'no camera',
                                hrq=0.3 if degr == 'weak signal' else C.NORMAL, gps_lost=[work_place] if degr == 'GPS lost' else []))
        groups.append({'acclimatization': hist, 'missing_input': degr, 'pattern': pattern, 'activity': act,
                       'work_place': work_place, 'rest_place': rest_place})
    sid = f's{i:04d}'
    return {'id': sid, 'site': site, 'workers': workers, 'groups': groups,
            'split': 'test' if zlib.crc32(sid.encode()) % 1000 < B.SPLIT_TEST * 1000 else 'dev'}


def shift(days: int = 100, start: int = 0, part: int | None = None) -> dict:
    """part: run shifts start .. start+days-1 only and keep their rows (several parts run side by side, then
    shift_merge(); a shift may not cross midnight, so a long run can be split to finish in time)."""
    from chain import cases as C
    from chain import eval_chain as E
    rows, t0 = [], time.time()
    with E.Env() as env:
        for i in range(start, start + days):
            d = draw_shift(i)
            for t in CHECKS:
                ws = [{**w, 'segments': _cut(w['segments'], t)} for w in d['workers']]
                c = C.case(f"{d['id']}-{t}", ws, site=d['site'])
                try:
                    r = E.run_case(env, c, f"hard-{d['id']}-{t}", seed=i * 100 + t)
                except Exception as e:  # noqa: BLE001 - recorded as an error, never as a pass
                    rows.append({'id': d['id'], 'hour': t // 60, 'error': f'{type(e).__name__}: {e}'})
                    continue
                for w, g in zip(ws, d['groups']):
                    row = r['medical'][w['id']]
                    s = E.summary(row)
                    rows.append({'id': d['id'], 'worker': w['id'], 'hour': t // 60, 'groups': g, 'site': d['site'],
                                 'split': d['split'], 'minutes': t,
                                 'ref': B.label_worker(d['site'], w, g['acclimatization'], False),
                                 'result': {'solguard': s['level'], 'what': s['what'], 'factors': s['factors'],
                                            'rest_required': s['rest_required'], 'rest_done': s['rest_done'],
                                            **B.baselines({'site': d['site']}, row, w, g['acclimatization']), 'privacy': E.privacy(r['supervisor'][w['id']])}})
            print(f'{i + 1 - start}/{days} shifts, {time.time() - t0:.0f} s', flush=True)
    if part is not None:
        _out(f'shift_part{part}').write_text(json.dumps({'start': start, 'days': days, 'rows': rows}, default=str))
        return {'rows': len(rows)}
    return _shift_result(rows, days)


def shift_merge(parts: int) -> dict:
    rows, days = [], 0
    for k in range(parts):
        d = json.loads(_out(f'shift_part{k}').read_text())
        rows += d['rows']
        days += d['days']
    for k in range(parts):
        _out(f'shift_part{k}').unlink()
    return _shift_result(rows, days)


def _shift_result(rows: list[dict], days: int) -> dict:
    ok = [r for r in rows if 'error' not in r]
    sc = B.score([{**r, 'minutes': 60} for r in ok])  # each check covers one hour of work
    first = {}
    for r in ok:  # the first hour each worker is in danger: SOLGUARD must already act then
        if r['ref']['label'] == 'dangerous':
            k = (r['id'], r['worker'])
            if k not in first or r['hour'] < first[k]['hour']:
                first[k] = r
    fm = [r for r in first.values() if B.shown_normal(r['result']['solguard'], r['result']['what'])]
    by_hour = {h: B.score([r for r in ok if r['hour'] == h])['solguard'] for h in range(1, len(CHECKS) + 1)}
    res = {'summary': {'shifts': days, 'workers': 3 * days, 'checks': len(ok), 'errors': len(rows) - len(ok),
                       **{f'{k}_{x}': sc[k][x] for k in B.SYSTEMS if k in sc for x in ('dangerous_days', 'missed', 'safe_days', 'stopped_for_nothing', 'slow_down_for_nothing')},
                       'solguard_missed_upper_95': sc['solguard']['missed_upper_95'],
                       'workers_in_danger': len(first), 'first_danger_hour_missed': len(fm),
                       'privacy_leaks': sum(len(r['result']['privacy']) for r in ok)},
           'scores': sc, 'by_hour': {h: {x: v[x] for x in ('dangerous_days', 'missed', 'safe_days', 'stopped_for_nothing', 'slow_down_for_nothing')}
                                     for h, v in by_hour.items()},
           'first_danger_hour_missed': [{k: r[k] for k in ('id', 'worker', 'hour')} for r in fm], 'rows': rows}
    return _save('shift', res)


# ---------------------------------------------------------------------------------------------------- ISO 7933 referee
BSA = 1.9  # m2, the generated register's 175 cm / 75 kg worker
CLO = 0.6  # work clothes


def _globe(wbgt: float, ta: float, rh: float) -> float:
    """Globe temperature behind an outdoor WBGT (0.7 natural wet bulb + 0.2 globe + 0.1 air), never colder than the air."""
    return max((wbgt - 0.7 * B.stull_tw(ta, rh) - 0.1 * ta) / 0.2, ta)


def _tr(place: str, s: dict) -> tuple[float, float, float]:
    """(air temperature, mean radiant temperature, air speed) of a place, from the site's WBGT by the outdoor WBGT
    formula (0.7 natural wet bulb + 0.2 globe + 0.1 air; natural wet bulb taken as Stull's wet bulb) and the ISO 7726
    globe equation (150 mm globe, forced convection)."""
    ta = s['ta']
    if place == 'cooled':
        return 24.0, 24.0, 0.2
    if place == 'inside':
        return ta, ta + 0.5, 0.3
    v = 1.0
    tg = _globe(s['sun_wbgt'] if place == 'sun' else s['shade_wbgt'], ta, s['rh'])
    tr = ((tg + 273.15) ** 4 + 1.1e8 * v ** 0.6 / (0.95 * 0.15 ** 0.4) * (tg - ta)) ** 0.25 - 273.15
    return ta, max(float(tr), ta + 0.5), v


def phs_core(site: dict, w: dict, hist: str) -> float:
    """Highest predicted rectal temperature over the worker's day (ISO 7933:2023 via pythermalcomfort), each segment
    starting from the body state the previous one ended with."""
    from pythermalcomfort.models import phs
    state, top = {}, 36.8
    for m, place, act in w['segments']:
        ta, tr, v = _tr(place, site)
        rh = 50.0 if place == 'cooled' else site['rh']
        met = B.REF_W[act] / (58.15 * BSA)
        r = phs(tdb=ta, tr=tr, v=v, rh=rh, met=met, clo=CLO, posture='standing', round_output=False, duration=m,
                limit_inputs=False, acclimatized=100 if hist == 'acclimatized' else 0, **state)
        state = {k: getattr(r, k) for k in ('t_sk', 't_cr', 't_re', 't_cr_eq', 't_sk_t_cr_wg', 'sweat_rate_watt', 'evap_load_wm2_min')}
        top = max(top, float(r.t_re))
    return round(top, 2)


def phs_label(t_re: float) -> str:
    return 'dangerous' if t_re >= PHS_DANGER else 'safe' if t_re < PHS_SAFE else 'borderline'


def phs() -> dict:
    """Re-label every day already run (main benchmark, borderline, close calls) by ISO 7933 and score SOLGUARD against it."""
    from bench.card import OUT
    rows = []
    for src, f in (('main', OUT / 'chain_bench.json'), ('borderline', _out('borderline')), ('close', _out('close'))):
        if not f.exists():
            continue
        for r in json.loads(f.read_text())['rows']:
            if 'error' in r['result']:
                continue
            d = B.draw(int(r['id'][1:]))
            core = phs_core(d['site'], d['case']['workers'][0], d['groups']['acclimatization'])
            rows.append({**r, 'source': src, 'phs_core_c': core, 'phs_label': phs_label(core), 'niosh_label': r['ref']['label']})
    niosh = ['dangerous', 'safe', 'borderline']
    agree = {a: {b: sum(1 for r in rows if r['ref']['label'] == a and r['phs_label'] == b) for b in niosh} for a in niosh}
    phs_rows = [{**r, 'ref': {**r['ref'], 'label': r['phs_label']}} for r in rows]
    sc = B.score(phs_rows)
    dang = [r for r in phs_rows if r['ref']['label'] == 'dangerous']
    missed = [r for r in dang if B.shown_normal(r['result']['solguard'], r['result']['what'])]
    res = {'summary': {'days': len(rows), 'phs_dangerous': len(dang), 'phs_safe': sc['solguard']['safe_days'],
                       **{f'{k}_{x}': sc[k][x] for k in B.SYSTEMS if k in sc for x in ('missed', 'stopped_for_nothing', 'slow_down_for_nothing')},
                       'solguard_missed_upper_95': sc['solguard']['missed_upper_95'],
                       'niosh_dangerous_phs_safe': agree['dangerous']['safe'], 'niosh_safe_phs_dangerous': agree['safe']['dangerous']},
           'niosh_label_vs_phs_label': agree, 'scores': sc,
           'solguard_missed': [{k: r[k] for k in ('id', 'source', 'phs_core_c', 'groups', 'niosh_label')} for r in missed],
           'rows': [{k: r[k] for k in ('id', 'source', 'phs_core_c', 'phs_label', 'niosh_label')} for r in rows]}
    return _save('phs', res)


# ---------------------------------------------------------------------------------------------------- real bodies
def _train_body_models(x, folder) -> None:
    """The two body-heat models of worker/monitor.py (core in 15 min; core now with its "cooled enough" cut), trained
    by their own procedures (worker/heat_model.py, physiology/core_now.py) on the given people only."""
    import joblib
    from sklearn.model_selection import GroupKFold
    from physiology import core_now as CN
    from worker import heat_model as H
    folder.mkdir(parents=True, exist_ok=True)
    saved = {}
    for key, fs in (('site', 'wristband+site'), ('wristband', 'wristband')):
        X, y = x[H.FEATURE_SETS[fs]].values.astype(float), x.core_ahead.values
        p, thr = H.tune(X, y, x.pid.values)
        saved[key] = {'model': H.xgb(**p).fit(X, y), 'features': H.FEATURE_SETS[fs], 'name': f'XGBoost ({fs})', 'actAtC': thr}
    joblib.dump({'models': saved, 'ahead': H.AHEAD, 'limitC': H.LIMIT, 'watchC': H.WATCH, 'urgentC': 39.0}, folder / 'heat_risk.joblib')
    X, y, g = x[CN.FEATURES].values.astype(float), x.core.values, x.pid.values
    est = np.zeros(len(x))
    for tr, te in GroupKFold(5).split(X, y, g):  # out-of-fold estimates for the cut, as the real procedure
        est[te] = H.xgb(**CN.tune_rmse(X[tr], y[tr], g[tr])).fit(X[tr], y[tr]).predict(X[te])
    x = x.assign(est=est)
    cut = CN.choose_cut(CN.rest_ends(x))
    joblib.dump({'model': H.xgb(**CN.tune_rmse(X, y, g)).fit(X, y), 'features': CN.FEATURES, 'cutC': cut}, folder / 'core_now.joblib')


def _trial_worker(g, register: dict, climate: tuple[float, float], wid: str = 'W01') -> tuple[dict, dict]:
    """One PROSPIE trial as a site worker: treadmill work = walking at the trial's place (in the sun for the solar
    conditions, inside the building otherwise), rest outside the chamber (~22 C) = the cooled room; measured heart rate."""
    from chain import cases as C
    from worker import heat_model as H
    cond = int(g.cond.iloc[0])
    solar = bool(g.solar.max())
    hot_place = 'sun' if solar else 'inside'
    site = dict(sun_wbgt=H.WBGT_STATED[cond], shade_wbgt=round(H.WBGT_STATED[cond] - 3, 1), ta=climate[0], rh=climate[1])
    segs = []
    for _, r in g.iterrows():
        seg = (hot_place, 'walk') if r.work == 1 else ((hot_place, 'idle') if r.wbgt >= 25 else ('cooled', 'idle'))
        if segs and segs[-1][1:] == seg:
            segs[-1] = (segs[-1][0] + 1, *seg)
        else:
            segs.append((1, *seg))
    w = C.worker(wid, segments=segs, history='returning', register=register, camera=solar)
    w['hr_real'] = g.hr.values.astype(float)
    return w, site


def prospie(folds: int = 2) -> dict:
    """PROSPIE trials through the whole chain, the body-heat models retrained without the people replayed."""
    import tempfile
    import zlib as _z
    from pathlib import Path
    import datetime as dt
    import pandas as pd
    from chain import cases as C
    from chain import eval_chain as E
    from worker import heat_model as H
    from worker import monitor as M
    d = H.load()
    raw = pd.read_excel(H.SRC, sheet_name='Data', header=None, skiprows=2)[[3, 4, 5, 6, 7]].dropna(subset=[3])
    people = {int(r[3]): r for _, r in raw.drop_duplicates(3).iterrows()}
    x = H.build(d)
    keep = set(x.trial)
    fold = {p: _z.crc32(str(p).encode()) % folds for p in d.pid.dropna().astype(int).unique()}
    today = clock.today()
    acc = {'startDate': (today - dt.timedelta(days=60)).isoformat(), 'heatExperienced': True, 'returnDate': today.isoformat()}
    saved = (M.HEAT_MODEL, M.CORE_NOW_MODEL)
    rows, tmp = [], Path(tempfile.mkdtemp(prefix='solguard-prospie-'))
    try:
        with E.Env() as env:
            for k in range(folds):
                train = x[x.pid.astype(int).map(fold) != k]
                _train_body_models(train, tmp / str(k))
                M.HEAT_MODEL, M.CORE_NOW_MODEL = tmp / str(k) / 'heat_risk.joblib', tmp / str(k) / 'core_now.joblib'
                print(f'fold {k}: models trained on {train.pid.nunique()} people', flush=True)
                for trial, g in d[d.trial.isin(keep) & (d.pid.astype(int).map(fold) == k)].groupby('trial'):
                    g = g.sort_values('minutes').reset_index(drop=True)
                    pr = people.get(int(g.pid.iloc[0]))
                    reg = {**acc, 'sex': 'M' if pr is None or pr[4] == 1 else 'F'}
                    if pr is not None and pd.notna(pr[5]):
                        reg |= {'birthYear': today.year - int(pr[5]), 'weightKg': float(pr[6]), 'heightCm': float(pr[7])}
                    wk, cw = g[g.work == 1], d[(d.cond == g.cond.iloc[0]) & (d.work == 1)]  # the trial's work climate
                    climate = (round(float(np.nan_to_num(wk.ta.median(), nan=cw.ta.median())), 1),
                               float(round(np.nan_to_num(wk.rh.median(), nan=cw.rh.median()))))
                    core = g.core.values.astype(float)
                    top = np.nanmax(core)
                    if top >= CORE_DANGER:
                        lab, ends = 'dangerous', [int(np.nanargmax(core >= CORE_DANGER)) + 1]
                    elif top < CORE_SAFE:
                        lab, ends = 'safe', sorted({*range(30, len(g), 30), len(g)})
                    else:
                        lab, ends = 'borderline', [int(np.nanargmax(core)) + 1]
                    for t in ends:
                        w, site = _trial_worker(g.iloc[:t], reg, climate)
                        try:
                            r = E.run_case(env, C.case(trial, [w], site=site), f"prospie-{trial.replace('_', 'c')}-{t}", seed=t)
                            row = r['medical']['W01']
                            s = E.summary(row)
                            res = {'solguard': s['level'], 'what': s['what'], 'factors': s['factors'],
                                   **B.baselines({'site': site}, row, w, 'acclimatized')}
                        except Exception as e:  # noqa: BLE001
                            res = {'error': f'{type(e).__name__}: {e}'}
                        rows.append({'id': f'{trial}@{t}', 'trial': trial, 'person': int(g.pid.iloc[0]), 'cond': int(g.cond.iloc[0]),
                                     'fold': k, 'minute': t, 'minutes': 30, 'split': 'field', 'site': site,
                                     'core_now_c': round(float(core[t - 1]), 2) if np.isfinite(core[t - 1]) else None,
                                     'core_max_c': round(float(top), 2), 'ref': {'label': lab, 'why': ['measured_core'] if lab == 'dangerous' else [],
                                                                                 'cool_rest_last_hour': 999}, 'result': res})
                print(f'fold {k}: {len(rows)} checks', flush=True)
    finally:
        M.HEAT_MODEL, M.CORE_NOW_MODEL = saved
    ok = [r for r in rows if 'error' not in r['result']]
    sc = B.score(ok)
    trials = {lab: len({r['trial'] for r in ok if r['ref']['label'] == lab}) for lab in ('dangerous', 'safe', 'borderline')}
    res = {'summary': {'trials': len({r['trial'] for r in rows}), 'people': len({r['person'] for r in rows}), 'checks': len(ok),
                       'errors': len(rows) - len(ok), **{f'{k}_trials': v for k, v in trials.items()},
                       **{f'{k}_{x}': sc[k][x] for k in B.SYSTEMS if k in sc for x in ('missed', 'stopped_for_nothing', 'slow_down_for_nothing')},
                       'safe_checks': sc['solguard']['safe_days'], 'solguard_missed_upper_95': sc['solguard']['missed_upper_95']},
           'scores': sc, 'rows': rows}
    return _save('prospie', res)


# ---------------------------------------------------------------------------------------------------- spreadsheets
LEVEL = {0: 'normal', 1: 'slow down', 2: 'stop', 3: 'emergency'}


def export() -> list:
    """One CSV per set (docs/bench/<version>/days/): every day or check, its reference and what each system said."""
    import csv
    from bench.card import OUT
    folder = OUT / 'days'
    folder.mkdir(parents=True, exist_ok=True)
    phs_by = {(r['source'], r['id']): r for r in (json.loads(_out('phs').read_text())['rows'] if _out('phs').exists() else [])}
    written = []

    def res(r):
        x = r['result']
        if 'error' in x:
            return {'solguard': 'error: ' + x['error'][:80]}
        return {'solguard': LEVEL.get(x['solguard'], x['solguard']), 'solguard_instruction': x.get('what'),
                'solguard_reasons': ' '.join(x.get('factors') or []), 'niosh_table_only': LEVEL.get(x['niosh_site_only']),
                'body_model_only': LEVEL.get(x['strain_only']),
                **{k: LEVEL.get(x.get(k)) for k in B.PUBLISHED}}

    def gen(r, src):
        g, s, ref = r['groups'], r['site'], r['ref']
        p = phs_by.get((src, r['id']))
        return {'day': r['id'], 'label': ref['label'], 'why_dangerous': ' + '.join(ref['why']), 'split': r['split'],
                'sun_wbgt_C': s['sun_wbgt'], 'shade_wbgt_C': s['shade_wbgt'], 'air_temp_C': s['ta'], 'humidity_pct': s['rh'],
                'minutes': r['minutes'], 'activity': g['activity'], 'work_place': g['work_place'], 'pattern': g['pattern'],
                'rest_place': g['rest_place'], 'worker_history': g['acclimatization'], 'missing_input': g['missing_input'],
                'wbgt_last_hour_C': ref['wbgt_hour'], 'effort_last_hour_W': ref['m_hour'], 'limit_kind': ref['limit_kind'],
                'over_limit_by_C': ref['excess_c'], 'iso7933_core_C': p and p['phs_core_c'], 'iso7933_label': p and p['phs_label'],
                **res(r)}

    sets = {'main_600_days': (OUT / 'chain_bench.json', 'main', gen), 'borderline_300_days': (_out('borderline'), 'borderline', gen),
            'close_calls_600_days': (_out('close'), 'close', gen)}
    for name, (f, src, fn) in sets.items():
        if f.exists():
            written.append(_csv(folder / f'{name}.csv', [fn(r, src) for r in json.loads(f.read_text())['rows']]))
    if _out('shift').exists():
        rows = [r for r in json.loads(_out('shift').read_text())['rows'] if 'error' not in r]
        written.append(_csv(folder / 'full_shifts_hourly_checks.csv', [
            {'shift': r['id'], 'worker': r['worker'], 'hour': r['hour'], **{k: v for k, v in gen({**r, 'id': r['id']}, 'shift').items() if k != 'day'}}
            for r in rows]))
    if _out('prospie').exists():
        written.append(_csv(folder / 'real_bodies_prospie_checks.csv', [
            {'check': r['id'], 'trial': r['trial'], 'person': r['person'], 'condition': r['cond'], 'minute': r['minute'],
             'label_from_measured_core': r['ref']['label'], 'core_now_C': r['core_now_c'], 'core_max_C': r['core_max_c'],
             'wbgt_C': r['site']['sun_wbgt'], **res(r)} for r in json.loads(_out('prospie').read_text())['rows']]))
    print('\n'.join(map(str, written)))
    return written


def _csv(path, rows: list[dict]):
    import csv
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


if __name__ == '__main__':
    {'borderline': borderline, 'close': close, 'shift': shift, 'phs': phs, 'prospie': prospie, 'export': export,
     'shift_merge': shift_merge}[sys.argv[1]](*map(int, sys.argv[2:]))
