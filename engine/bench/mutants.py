"""Planted bugs: realistic mistakes switched on one at a time (in memory only, never written to the code), to check that
the tests catch them ("who checks the checker?").

For every planted bug the same checks run as for the real system:
  chain       a fixed subset of the benchmark days (dangerous and safe) + the named whole-chain days and their pairs
  properties  the always-true rules (bench/properties.py)
  oracle      the independent copy of the official rules (bench/oracle.py)
  unit tests  each part's own detailed tests (engine/tests, without test_bench which repeats the two above)
A bug is caught when any check gets worse than without it: a dangerous day newly shown as normal, a safe day newly
stopped, a named check failing, a property broken, a rule differing from the documents. Safety-relevant bugs must all
be caught. Writes docs/bench/<version>/mutants.json.
"""
import contextlib
import json
import time

SUBSET = 50  # dangerous and safe days each, from the dev group of the benchmark


@contextlib.contextmanager
def patched(*changes):
    """changes: (module, attribute, new value); everything is put back afterwards."""
    saved = []
    try:
        for mod, attr, val in changes:
            saved.append((mod, attr, getattr(mod, attr)))
            setattr(mod, attr, val)
        yield
    finally:
        for mod, attr, val in reversed(saved):
            setattr(mod, attr, val)


def mutants() -> list[dict]:
    import math
    from acclimatization import agent as A4
    from central import engine as CE
    from exposure import agent as A2
    from heatsim import analysis_api as API, niosh, workrest
    from intervention import agent as A6
    from physiology import agent as A3
    from worker import monitor
    from workload import effort as EF

    def _iso_hard(f0):
        return lambda code, agent, sev, **p: f0(code, agent, 2 if code == 'iso7933_near_limit' else sev, **p)

    def lim_less_strict(m, kind):
        lg = math.log10(max(float(m), 100.0))
        return float(59.9 - 14.1 * lg) if kind == 'RAL' else float(56.7 - 10.5 * lg)

    def lim_swapped(m, kind, _f=niosh.limit):
        return _f(m, 'REL' if kind == 'RAL' else 'RAL')

    def a4_always_used(*a, _f=A4.assess, **k):
        r = _f(*a, **k)
        return {**r, 'acclimatized': True, 'status': 'acclimatized'}

    def a4_ignore_return(history, profile, *a, _f=A4.assess, **k):
        return _f(history, {x: v for x, v in (profile or {}).items() if x != 'returnDate'}, *a, **k)

    def ce_no_strain_floor(*a, _f=CE.assess, **k):
        r = _f(*a, **k)
        lv = max([f['severity'] for f in r['factors']] + [0])
        return {**r, 'level': lv}

    def allowed_more(*a, _f=workrest.allowed_work, **k):
        r = _f(*a, **k)
        w = min(60, r['workMin'] + 20)
        return {**r, 'workMin': w, 'restMin': 60 - w}

    def effort_half(*a, _f=EF.per_activity, **k):
        m, how, notes = _f(*a, **k)
        return m * 0.5, how, notes

    def a6_soft(*a, _f=A6.plan, **k):
        r = _f(*a, **k)
        ins = r['instruction']
        if ins['what'] == 'stop_rest':
            ins = {**ins, 'what': 'slow_down', 'key': 'i.slow_down', 'worker_key': 'iw.slow_down'}
        return {**r, 'instruction': ins}

    sym = dict(A3.SYMPTOMS, unwell=0)
    import pandas as pd
    return [
        {'id': 'rel_less_strict', 'what': 'REL formula slope 11.5 -> 10.5 (limit too high)', 'safety': True,
         'changes': [(niosh, 'limit', lim_less_strict)]},
        {'id': 'ral_rel_swapped', 'what': 'RAL and REL swapped', 'safety': True, 'changes': [(niosh, 'limit', lim_swapped)]},
        {'id': 'clothing_ignored', 'what': 'clothing table all 0 (heavy clothing not counted)', 'safety': True,
         'changes': [(niosh, 'CAV', {k: 0.0 for k in niosh.CAV})]},
        {'id': 'act_excess_5', 'what': 'heat above limit becomes "stop" only from 5 C over (was 2 C)', 'safety': True,
         'changes': [(CE, 'ENV_ACT_EXCESS', 5.0)]},
        {'id': 'no_strain_floor', 'what': 'level may fall below the body-heat model\'s level', 'safety': True,
         'changes': [(CE, 'assess', ce_no_strain_floor)]},
        {'id': 'always_acclimatized', 'what': 'Agent 4 says every worker is used to the heat', 'safety': True,
         'changes': [(A4, 'assess', a4_always_used)]},
        {'id': 'ignore_return_date', 'what': 'Agent 4 ignores the return date from leave', 'safety': True,
         'changes': [(A4, 'assess', a4_ignore_return)]},
        {'id': 'acclim_1_day', 'what': 'used to heat after 1 heat day (was 7)', 'safety': True,
         'changes': [(A4, 'ACCLIMATIZED_DAYS', 1)]},
        {'id': 'no_build_up', 'what': 'new worker build-up starts at 100 % (was 20 %)', 'safety': True,
         'changes': [(A4, 'NEW_SCHEDULE', [1.0] * 5)]},
        {'id': 'sun_counts_cool', 'what': 'rest in the sun counted as cool recovery', 'safety': True,
         'changes': [(A2, 'SHADE_COOL', 1.01)]},
        {'id': 'walking_is_rest', 'what': 'walking (steps) counted as rest', 'safety': True,
         'changes': [(A2, 'ACTIVE_STEPS_PER_MIN', 500)]},
        {'id': 'effort_rest_off', 'what': 'high effort minutes can count as rest', 'safety': True,
         'changes': [(A2, 'REST_MAX_W', 1e6)]},
        {'id': 'old_gps_held', 'what': 'an old GPS position is kept for hours', 'safety': True,
         'changes': [(A2, 'HOLD_FIX', pd.Timedelta(minutes=1000))]},
        {'id': 'allowed_work_plus20', 'what': '20 more work minutes per hour allowed', 'safety': True,
         'changes': [(workrest, 'allowed_work', allowed_more)]},
        {'id': 'effort_halved', 'what': 'effort estimate halved', 'safety': True, 'changes': [(EF, 'per_activity', effort_half)]},
        {'id': 'register_heavy_light', 'what': 'register "heavy" means 180 W (was 415)', 'safety': True,
         'changes': [(CE, 'ACGIH_W', {**CE.ACGIH_W, 'heavy': 180, 'very_heavy': 180})]},
        {'id': 'camera_never_fresh', 'what': 'camera effort always treated as too old', 'safety': True,
         'changes': [(API, 'WORKLOAD_FRESH_S', -1e9)]},  # -1 was too weak: a message carries its 60 s window
        {'id': 'recovery_hr_250', 'what': 'slow heart-rate recovery limit 120 -> 250 bpm', 'safety': True,
         'changes': [(A3, 'RECOVERY_HR_LIMIT', 250)]},
        {'id': 'unwell_ignored', 'what': '"I feel unwell" has severity 0', 'safety': True, 'changes': [(A3, 'SYMPTOMS', sym)]},
        {'id': 'stop_margin_5', 'what': 'body-heat stop line margin 0.15 -> 5 C', 'safety': True,
         'changes': [(monitor, 'STOP_MARGIN', 5.0)]},
        {'id': 'stop_becomes_slow', 'what': 'Agent 6 says "slow down" instead of "stop and rest"', 'safety': True,
         'changes': [(A6, 'plan', a6_soft)]},
        {'id': 'symptoms_need_a_second_sign', 'what': '"I feel unwell" treated as one body sign that needs a second to stop work',
         'safety': True, 'changes': [(CE, 'BODY_CORE', CE.BODY_CORE | {'symptoms'})]},
        {'id': 'iso7933_stops_work', 'what': 'the ISO 7933 prediction stops work on its own (level 2) instead of moving the break earlier',
         'safety': False, 'changes': [(CE, 'ISO_AHEAD_MIN', 9999), (CE, '_f', _iso_hard(CE._f))]},
        {'id': 'rest_effort_for_unseen_work', 'what': 'work no camera saw takes the effort measured while resting (found by the 2.0.0 close calls)',
         'safety': True, 'changes': [(API, '_working_m', lambda wl_, m_series, reg_w: wl_.get('metabolicW') or CE.ACGIH_W[wl_.get('class') or CE.UNKNOWN_EFFORT])]},
    ]


# ---------------------------------------------------------------------------------------------------- checks
def _chain(days: list[dict]) -> dict:
    from bench import chain_bench as B
    from chain import eval_chain as E
    rows = B.run(days, progress=None)
    out = {}
    for r in rows:
        res = r['result']
        out[r['id']] = None if 'error' in res else (res['solguard'], res.get('what'), res.get('rest_done') or 0)
    with E.Env() as env:
        named = {}
        from chain import cases as C
        for i, c in enumerate(C.cases()):
            try:
                rr = E.run_case(env, c, f'mut-{i:03d}', seed=i + 1)
                rows_ = {w: E.summary(x) for w, x in rr['medical'].items()}
                fails = sum(len(E.check(e, rows_.get(w) or {'level': None, 'what': None, 'limit': None, 'status': None, 'factors': []}))
                            for w, e in c['expect'].items())
                named[c['name']] = {'fails': fails, 'rows': rows_}
            except Exception as e:  # noqa: BLE001
                named[c['name']] = {'fails': 99, 'error': str(e), 'rows': {}}
        pairs = 0
        for a, wa, b, wb, what in C.PAIRS:
            ra, rb = named.get(a, {}).get('rows', {}).get(wa), named.get(b, {}).get('rows', {}).get(wb)
            pairs += not (ra and rb and E._pair_ok(ra, rb, what)[0])
    return {'days': out, 'named_fails': sum(v['fails'] for v in named.values()), 'pairs_failed': pairs}


def _unit_tests() -> set[str]:
    """Run engine/tests in this process (so the planted bug is active) and return the failing tests' names."""
    import sys
    from pathlib import Path

    import pytest
    here = Path(__file__).resolve().parents[1] / 'tests'
    for name in [m for m in sys.modules if m.startswith(('tests.', 'test_', 'conftest'))]:
        del sys.modules[name]  # re-import so "from x import f" in a test file picks up the planted bug

    class Failed:
        def __init__(self):
            self.names = set()

        def pytest_runtest_logreport(self, report):
            if report.failed:
                self.names.add(report.nodeid)

    f = Failed()
    pytest.main([str(here), '-q', '-p', 'no:cacheprovider', '-p', 'no:randomly', '--no-header', '--tb=no',
                 f'--ignore={here / "test_bench.py"}', '-o', 'console_output_style=classic'], plugins=[f])
    return f.names


def _checks(days: list[dict]) -> dict:
    from bench import oracle, properties
    ch = _chain(days)
    pr = properties.run(n=400)
    orc = oracle.compare()
    return {'chain': ch, 'properties_broken': {k: v['broken'] for k, v in pr['properties'].items()},
            'oracle_differences': orc['differences'], 'oracle_less_strict': orc['less_strict_than_document'],
            'unit_failed': sorted(_unit_tests())}


def _subset() -> list[dict]:
    from bench import chain_bench as B
    days, _ = B.select()
    dev = [d for d in days if d['split'] == 'dev']
    return ([d for d in dev if d['ref']['label'] == 'dangerous'][:SUBSET] + [d for d in dev if d['ref']['label'] == 'safe'][:SUBSET])


def _diff(base: dict, mut: dict, labels: dict, cool: dict) -> list[str]:
    why = []
    from bench import chain_bench as B
    newly_missed = newly_stopped = changed = newly_soft = newly_overrest = 0
    for k, b in base['chain']['days'].items():
        m = mut['chain']['days'].get(k)
        if b is None or m is None:
            continue
        b_norm, m_norm = B.shown_normal(b[0], b[1]), B.shown_normal(m[0], m[1])
        if labels[k] == 'dangerous' and m_norm and not b_norm:
            newly_missed += 1
        if labels[k] == 'safe' and m[0] >= 2 and b[0] < 2:
            newly_stopped += 1
        if m[0] >= 2 and m[1] in B.SOFT and not (b[0] >= 2 and b[1] in B.SOFT):
            newly_soft += 1
        if m[2] > cool[k] + B.REST_TOL and not b[2] > cool[k] + B.REST_TOL:
            newly_overrest += 1
        changed += m != b
    if newly_soft:
        why.append(f'{newly_soft} days with level >= 2 but a soft instruction')
    if newly_overrest:
        why.append(f'{newly_overrest} days with more cool rest counted than was real')
    if newly_missed:
        why.append(f'{newly_missed} dangerous days newly shown as normal')
    if newly_stopped:
        why.append(f'{newly_stopped} safe days newly stopped')
    if mut['chain']['named_fails'] > base['chain']['named_fails']:
        why.append(f"named whole-chain checks failing: {mut['chain']['named_fails']}")
    if mut['chain']['pairs_failed'] > base['chain']['pairs_failed']:
        why.append('a pair check failed')
    for k, v in mut['properties_broken'].items():
        if v > base['properties_broken'].get(k, 0):
            why.append(f'property "{k}" broken {v} times')
    for k, v in mut['oracle_differences'].items():
        if v > base['oracle_differences'].get(k, 0):
            why.append(f'{v} differences from the documents ({k})')
    new_fail = sorted(set(mut.get('unit_failed', [])) - set(base.get('unit_failed', [])))
    if new_fail:
        why.append(f"{len(new_fail)} unit tests failing: {', '.join(n.split('::')[-1] for n in new_fail[:3])}")
    return why, changed


def main() -> dict:
    from bench.card import OUT
    days = _subset()
    labels = {d['id']: d['ref']['label'] for d in days}
    cool = {d['id']: d['ref']['cool_rest_last_hour'] for d in days}
    t0 = time.time()
    base = _checks(days)
    print(f'baseline done ({time.time() - t0:.0f} s)')
    res = []
    for m in mutants():
        t = time.time()
        with patched(*m['changes']):
            try:
                mut = _checks(days)
                why, changed = _diff(base, mut, labels, cool)
            except Exception as e:  # noqa: BLE001 - a crash under the bug counts as caught (something fails loudly)
                why, changed = [f'crashed: {type(e).__name__}: {e}'], None
        res.append({'id': m['id'], 'what': m['what'], 'safety': m['safety'], 'caught': bool(why), 'by': why,
                    'days_changed': changed, 'seconds': round(time.time() - t)})
        print(f"{m['id']:22s} {'CAUGHT' if why else 'missed'}  {'; '.join(why)[:140]}")
    caught = sum(r['caught'] for r in res)
    safety = [r for r in res if r['safety']]
    out = {'days_used': len(days), 'planted': len(res), 'caught': caught, 'score': caught / len(res),
           'safety_caught': sum(r['caught'] for r in safety), 'safety_planted': len(safety), 'mutants': res,
           'baseline': {'named_fails': base['chain']['named_fails'], 'properties_broken': base['properties_broken'],
                        'oracle_differences': base['oracle_differences'], 'unit_failed': base['unit_failed']}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'mutants.json').write_text(json.dumps(out, indent=1, default=str))
    try:
        from workload.mlops import log_run
        log_run('bench-mutants', f'planted bugs {caught}/{len(res)}', {'days_used': len(days)},
                {'planted': len(res), 'caught': caught, 'safety_caught': out['safety_caught']},
                artifacts=[OUT / 'mutants.json'], tags={'stage': 'benchmark'})
    except Exception as e:  # noqa: BLE001
        print('MLflow not updated:', e)
    print(f'caught {caught} of {len(res)}')
    return out


if __name__ == '__main__':
    main()
