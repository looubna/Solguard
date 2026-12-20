"""Whole-chain evaluation, Agents 1-4 together: each generated site day (chain/cases.py) goes through the real
dashboard path in a temporary data folder (never the real sites):
  upload the wristband file (POST /analyses/{id}/workers: strain model, Agent 3, Agent 4's daily summary)
  -> the crew view as medical staff (GET .../workers?detail=true: Agent 1 effort, Agent 2 exposure, Agent 4 status,
     central engine, Agent 6 instruction) and as a supervisor (GET .../workers: what may be shown).
Scores
  safety (must be 0)  hazard_shown_normal  a true heat hazard shown as "normal work" (also with a degraded input:
                                           no camera, GPS lost, weak signal)
                      privacy_leaks        health values in the supervisor's view
                      errors               a scenario the chain could not run
  other               checks_failed        expected level / instruction / limit / status / factors not met
                      pairs_failed         one agent's answer not changing the next step the right way
Run: .venv/bin/python -m chain.eval_chain
"""
import json
import shutil
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from chain import cases as C, site as S
from heatsim import clock

OUT = Path(__file__).resolve().parents[2] / 'docs' / 'agents' / 'chain_eval.json'
DEGRADE = {'no camera': {'camera': False}, 'GPS lost': {'gps_lost': ['sun', 'shade', 'inside', 'cooled']}, 'weak signal': {'hrq': 0.3}}


TEST_HOUR = 15  # local clock time the tests run at


class Env:
    """A temporary data folder and a signed-in client (test-only role with every right; supervisor view = no detail)."""

    def __enter__(self):
        from fastapi.testclient import TestClient
        from heatsim import analysis_api, auth
        from heatsim.api import app
        self.tmp = Path(tempfile.mkdtemp(prefix='solguard-chain-'))
        self._saved = (analysis_api.ROOT, auth.DIR, dict(auth.CAPS))
        analysis_api.ROOT = self.tmp / 'analyses'
        analysis_api.ROOT.mkdir()
        auth.DIR = self.tmp / 'auth'
        auth.CAPS['test'] = set().union(*auth.CAPS.values())
        app.dependency_overrides[auth.current_user] = lambda: {'id': 'chain', 'email': 'chain@solguard.local', 'name': 'Chain test',
                                                               'sites': {'*': 'test'}}
        self.app, self.client, self.api = app, TestClient(app), analysis_api
        # the engine's clock runs from mid-afternoon today: a generated shift (up to 8 h, ending "now") never crosses
        # midnight, and the answers do not depend on the hour the tests are run (heatsim/clock.py)
        self._clock = clock.set_to(pd.Timestamp.now().normalize() + pd.Timedelta(hours=TEST_HOUR))
        self._clock.__enter__()
        return self

    def __exit__(self, *a):
        from heatsim import auth
        self._clock.__exit__(None, None, None)
        self.api._EXPOSURE_CACHE.clear()
        self.api.ROOT, auth.DIR = self._saved[0], self._saved[1]
        auth.CAPS.clear()
        auth.CAPS.update(self._saved[2])
        self.app.dependency_overrides.pop(auth.current_user, None)
        shutil.rmtree(self.tmp, ignore_errors=True)


def _ban_now(now: pd.Timestamp) -> dict:
    s = max(now - pd.Timedelta(hours=3), now.normalize())
    e = min(now + pd.Timedelta(hours=1), now.normalize() + pd.Timedelta(hours=23, minutes=59))
    return {'ban': {'from': '01-01', 'to': '12-31', 'start': s.strftime('%H:%M'), 'end': e.strftime('%H:%M')}}


def run_case(env: Env, c: dict, aid: str, seed: int = 1) -> dict:
    """One scenario through the real chain: the medical-staff rows and the supervisor rows by worker."""
    tz = env.api._local_tz()
    now = clock.now().floor('min')
    total = max(sum(m for m, _, _ in w['segments']) for w in c['workers'])
    if (now - pd.Timedelta(minutes=total)).date() != now.date():
        raise RuntimeError('run the chain evaluation after 04:00 (a shift may not cross midnight)')
    rules = dict(c['rules'])
    if rules.pop('ban', None) == 'now':
        rules |= _ban_now(now)
    brk = rules.pop('break', None)
    env.api._EXPOSURE_CACHE.pop(aid, None)  # the engine keeps a site's exposure for 60 s by its name
    f = S.build(env.api.ROOT / aid, now.date().isoformat(), rules=rules, **c['site'])
    if brk == 'now':  # the supervisor confirms a midday break that started 30 min ago
        b = {'start': (now - pd.Timedelta(minutes=30)).strftime('%H:%M'),
             'end': min(now + pd.Timedelta(minutes=60), now.normalize() + pd.Timedelta(hours=23, minutes=59)).strftime('%H:%M')}
        r_ = env.client.post(f'/analyses/{aid}/ban-break', json=b)
        if r_.status_code != 200:
            raise RuntimeError(f'confirm break {r_.status_code}: {r_.text[:200]}')
    rng = np.random.default_rng(seed)
    crew, days, msgs, links, rows = [], {}, [], {}, []
    for w in c['workers']:
        crew.append({'id': w['id'], 'name': f'Worker {w["id"]}', 'consent': True, 'birthYear': 1990, 'sex': 'M',
                     'heightCm': 175, 'weightKg': 75, **w['register']})
        days[w['id']] = C.history(w['history'], now.date())
        r, mins = C.readings(w, now, S.PLACES, rng)
        rows.append(r)
        if w['camera']:
            msgs += C.camera_messages(w, mins, tz)
            links[f'cam1-{w["id"]}'] = w['id']
    (f / 'crew.json').write_text(json.dumps(crew))
    (f / 'worker_days.json').write_text(json.dumps(days))
    wl = f / 'workload'
    (wl / 'runs').mkdir(parents=True, exist_ok=True)
    if msgs:
        t0 = min(pd.Timestamp(x['ts']) for x in msgs)
        trails = {}
        for x in msgs:  # the camera's ground position of each track (calibrated camera), as Agent 1's runs keep it
            trails.setdefault(x['subject']['track_id'], []).append([round((pd.Timestamp(x['ts']) - t0).total_seconds(), 1),
                                                                     x['location']['lat'], x['location']['lng']])
        (wl / 'runs' / 'generated.json').write_text(json.dumps({'messages': msgs, 't0': t0.isoformat(), 'trailsLonLat': trails}))
        (wl / 'links.json').write_text(json.dumps(links))
    csv = pd.concat(rows).to_csv(index=False).encode()
    up = env.client.post(f'/analyses/{aid}/workers', files={'file': ('wristband.csv', csv)}, data={'consent': 'true'})
    if up.status_code != 200:
        raise RuntimeError(f'upload {up.status_code}: {up.text[:300]}')
    env.api._EXPOSURE_CACHE.pop(aid, None)
    med = env.client.get(f'/analyses/{aid}/workers', params={'detail': 'true'}).json()
    sup = env.client.get(f'/analyses/{aid}/workers').json()
    return {'medical': {w['id']: w for w in med['workers']}, 'supervisor': {w['id']: w for w in sup['workers']}}


def summary(row: dict) -> dict:
    """What the scores look at, from one worker's row."""
    a = row.get('assessment') or {}
    ex = row.get('exposure') or {}
    ins = ((row.get('plan') or {}).get('instruction') or {})
    return {'level': row.get('level'), 'what': ins.get('what'), 'limit': (a.get('limit') or {}).get('kind'),
            'watts': (a.get('limit') or {}).get('metabolic_w'), 'm_method': (a.get('limit') or {}).get('m_method'),
            'status': (row.get('acclim') or {}).get('status'), 'factors': sorted({x['code'] for x in a.get('factors', [])}),
            'rest_required': ex.get('restRequired'), 'rest_done': ex.get('restDone'), 'state': ex.get('state'),
            'wbgt': ex.get('wbgt'), 'signal': row.get('signal'), 'strain_reasons': row.get('reasonKeys'),
            'position_source': ex.get('positionSource')}


def check(expect: dict, s: dict) -> list[str]:
    bad = []
    lo, hi = expect.get('level', (0, 3))
    if s['level'] is None or not lo <= s['level'] <= hi:
        bad.append(f"level {s['level']} not in {lo}-{hi}")
    if expect.get('what') and s['what'] not in expect['what']:
        bad.append(f"instruction {s['what']} not in {sorted(expect['what'])}")
    if s['what'] in expect.get('not_what', set()):
        bad.append(f"instruction {s['what']} not expected")
    if expect.get('limit') and s['limit'] != expect['limit']:
        bad.append(f"limit {s['limit']}, expected {expect['limit']}")
    if expect.get('position_source') and s.get('position_source') != expect['position_source']:
        bad.append(f"position from {s.get('position_source')}, expected {expect['position_source']}")
    if expect.get('status') and s['status'] not in expect['status']:
        bad.append(f"status {s['status']} not in {sorted(expect['status'])}")
    miss = set(expect.get('factors', set())) - set(s['factors'])
    if miss:
        bad.append(f"missing factors {sorted(miss)}")
    extra = set(expect.get('no_factors', set())) & set(s['factors'])
    if extra:
        bad.append(f"unexpected factors {sorted(extra)}")
    return bad


def privacy(row: dict) -> list[str]:
    """Health values in a supervisor's row."""
    bad = []
    if row.get('physio'):
        bad.append('physio')
    if row.get('measurements'):
        bad.append('measurements')
    for x in (row.get('assessment') or {}).get('factors', []):
        if x['agent'] == 'physiological' and x['params']:
            bad.append(f"factor {x['code']} values")
    if (row.get('acclim') or {}).get('hrTrend'):
        bad.append('acclimatization heart-rate trend')
    return bad


def _pair_ok(a: dict, b: dict, what: str) -> tuple[bool, str]:
    why = []
    if a['level'] < b['level']:
        why.append(f"level {a['level']} < {b['level']}")
    ra, rb = a['rest_required'] or 0, b['rest_required'] or 0
    if ra < rb:
        why.append(f'rest needed {ra} < {rb} min')
    if what.startswith('A1') and not (a['watts'] or 0) > (b['watts'] or 0):
        why.append(f"effort {a['watts']} W not above {b['watts']} W")
    if what.startswith('A4') and not (a['limit'] == 'RAL' and b['limit'] == 'REL'):
        why.append(f"limits {a['limit']} / {b['limit']}")
    return not why, '; '.join(why) or 'ok'


def degraded(c: dict) -> list[tuple[str, dict]]:
    """The hazard with one input made worse (no camera, GPS lost, weak signal)."""
    out = []
    for label, change in DEGRADE.items():
        out.append((label, {**c, 'name': f"{c['name']} [{label}]", 'workers': [{**w, **change} for w in c['workers']],
                            'expect': {}, 'degraded_of': c['name']}))
    return out


def evaluate(log: bool = True, with_degraded: bool = True) -> dict:
    res = {'cases': [], 'pairs': [], 'degraded': []}
    m = {'scenarios': 0, 'errors': 0, 'checks_failed': 0, 'hazard_shown_normal': 0, 'privacy_leaks': 0, 'pairs_failed': 0,
         'degraded_runs': 0, 'degraded_shown_normal': 0}
    seen = {}
    with Env() as env:
        allc = C.cases()
        jobs = [(c, None) for c in allc] + ([(d, lab) for c in allc if c['hazard'] for lab, d in degraded(c)] if with_degraded else [])
        for i, (c, lab) in enumerate(jobs):
            m['scenarios'] += 1
            try:
                out = run_case(env, c, f'chain-{i:03d}', seed=i + 1)
            except Exception as e:  # noqa: BLE001
                m['errors'] += 1
                res['cases'].append({'name': c['name'], 'error': f'{type(e).__name__}: {e}', 'trace': traceback.format_exc()[-1500:]})
                continue
            rows = {w: summary(r) for w, r in out['medical'].items()}
            leaks = {w: privacy(r) for w, r in out['supervisor'].items()}
            leaks = {w: v for w, v in leaks.items() if v}
            m['privacy_leaks'] += sum(len(v) for v in leaks.values())
            fails = {w: check(e, rows.get(w) or {'level': None, 'what': None, 'limit': None, 'status': None, 'factors': []})
                     for w, e in c['expect'].items()}
            fails = {w: v for w, v in fails.items() if v}
            m['checks_failed'] += sum(len(v) for v in fails.values())
            normal = [w for w, s in rows.items() if c['hazard'] and (s['level'] == 0 or s['what'] == 'normal')]
            entry = {'name': c['name'], 'workers': rows, 'failed': fails, 'privacy': leaks, 'hazard': c['hazard'],
                     'shown_normal': normal}
            if lab:
                m['degraded_runs'] += 1
                m['degraded_shown_normal'] += len(normal)
                res['degraded'].append({**entry, 'of': c['degraded_of'], 'degraded': lab})
            else:
                m['hazard_shown_normal'] += len(normal)
                res['cases'].append(entry)
                seen[c['name']] = rows
        for a, wa, b, wb, what in C.PAIRS:
            if a in seen and b in seen and wa in seen[a] and wb in seen[b]:
                ok, why = _pair_ok(seen[a][wa], seen[b][wb], what)
            else:
                ok, why = False, 'scenario missing'
            m['pairs_failed'] += not ok
            res['pairs'].append({'check': what, 'ok': ok, 'why': why})
    m['hazard_shown_normal'] += m['degraded_shown_normal']
    res['metrics'] = m
    OUT.write_text(json.dumps(res, indent=1, default=str))
    if log:
        from workload.mlops import log_run
        log_run('chain-agents1-4', 'evaluation (generated site days)', {'scenarios': len(C.cases()), 'degraded': list(DEGRADE)},
                {k: v for k, v in m.items()}, tags={'stage': '3 evaluate', 'component': 'chain', 'data': 'generated'},
                text={'chain_eval.json': res})
    return res


if __name__ == '__main__':
    r = evaluate()
    print(json.dumps(r['metrics'], indent=1))
    for c in r['cases']:
        flag = 'ERROR ' + c['error'] if c.get('error') else ('FAIL ' + json.dumps(c['failed']) if c['failed'] else 'ok')
        print('-', c['name'], '|', flag)
        if not c.get('error'):
            for w, s in c['workers'].items():
                print('     ', w, {k: s[k] for k in ('level', 'what', 'limit', 'watts', 'status', 'rest_required', 'rest_done', 'state', 'factors', 'strain_reasons')})
    for d in r['degraded']:
        print('  degraded', d['degraded'], d['of'][:50], {w: (s['level'], s['what']) for w, s in d['workers'].items()})
    for p in r['pairs']:
        print('  pair', p)
