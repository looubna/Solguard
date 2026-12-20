"""Generated wristband shifts for Agent 3, with planted faults and a known answer: the whole chain runs on them
(worker/monitor.py strain model -> physiology.agent -> central engine -> Agent 6 instruction), as on site.

Each shift: a Gulf worker, readings every 1 or 6 min, heart rate from a work/rest schedule (rest about 75, work 110-130
and drifting up), steps, wrist skin. Kinds:
  calm        normal work, no strain
  strain      heart rate climbing to 165-175 over two hours (true heat strain)
Faults planted on calm and strain shifts: motion spikes (+40-60 bpm on one reading), a stuck sensor (the same value
from some point on), a weak signal (PPG quality 0.3 at the end), a gap (no readings for 20 min at the end).
Generated data only: no real worker, no health data.
"""
import numpy as np
import pandas as pd

from central import engine as CE
from intervention import agent as A6
from physiology import agent as A3
from worker import monitor

DAY = pd.Timestamp('2026-07-10 07:00')


def shift(kind: str, every: int, faults: tuple = (), seed: int = 0, minutes: int = 180, rest_end: bool = False,
          hr_rest_end: float | None = None, hr_offset: float = 0.0, strain_rise: float = 50.0) -> dict:
    """One worker's readings as a wristband CSV, plus the answer. rest_end: the last 12 min are a rest.
    hr_offset: this worker's heart rate above / below the typical one; strain_rise: how far the heart rate climbs
    over a strain shift (bpm)."""
    rng = np.random.default_rng(seed)
    rows = []
    hr_prev = 75.0
    for m in range(0, minutes, every):
        work = kind == 'steady' or ((m % 60) < 45 and not (rest_end and m >= minutes - 12))
        if kind == 'steady':  # hours of even work, no breaks: the core estimate levels off (no strain)
            target = 104
        elif kind == 'strain':
            target = (120 + strain_rise * m / minutes) if work else 100 + 30 * m / minutes
        else:
            target = (112 + 10 * m / minutes) if work else 78
        target += hr_offset
        if rest_end and m >= minutes - 12 and hr_rest_end is not None:
            target = hr_rest_end
        hr_prev += (target - hr_prev) * (0.6 if every >= 6 else 0.25)
        hr = hr_prev + rng.normal(0, 2)
        rows.append({'worker': 'G', 'time': DAY + pd.Timedelta(minutes=m), 'hr': round(hr), 'steps_rate': 70 if work else 1,
                     'temp': round(34 + 1.2 * m / minutes + rng.normal(0, 0.1), 1), 'hrq': 0.9, 'truth_artefact': False})
    d = pd.DataFrame(rows)
    d['steps'] = (d.steps_rate * every).cumsum()
    n = len(d)
    if 'spikes' in faults:
        # single-reading artefacts, never on two readings in a row (two in a row cannot be told from a real rise: a limit)
        spots = rng.choice(np.arange(3, n - 2, 3), size=max(1, n // 12), replace=False) + rng.integers(0, 2)
        for i in spots:
            d.loc[i, 'hr'] += int(rng.integers(40, 61))
            d.loc[i, 'truth_artefact'] = True
    if 'stuck' in faults:
        k = int(n * 0.6)
        d.loc[k:, 'hr'] = d.loc[k, 'hr']
    if 'weak' in faults:
        d.loc[int(n * 0.75):, 'hrq'] = 0.3
    if 'gap' in faults:
        d = d[d.time < d.time.max() - pd.Timedelta(minutes=20)]
    now = DAY + pd.Timedelta(minutes=minutes - every)
    poor_end = bool({'stuck', 'weak'} & set(faults))
    return {'csv': d.drop(columns=['steps_rate', 'truth_artefact']).assign(time=lambda x: x.time.dt.strftime('%Y-%m-%dT%H:%M')).to_csv(index=False),
            'now': now.isoformat(), 'kind': kind, 'every': every, 'faults': list(faults), 'seed': seed, 'minutes': minutes,
            'hr_offset': hr_offset, 'strain_rise': strain_rise,
            'truth': {'strain': kind == 'strain', 'poor_signal_end': poor_end, 'lost_end': 'gap' in faults,
                      'artefacts': int(d.truth_artefact.sum()), 'only_artefacts': kind == 'calm' and 'spikes' in faults}}


def twin(case: dict) -> dict:
    """The same shift without its faults (the heart rate is drawn before the faults, so it is identical)."""
    return shift(case['kind'], case['every'], (), seed=case['seed'], minutes=case['minutes'],
                 hr_offset=case.get('hr_offset', 0.0), strain_rise=case.get('strain_rise', 50.0))


def run_chain(case: dict, profile: dict | None = None) -> dict:
    """The live chain on one generated shift: strain model, Agent 3, central engine, Agent 6 instruction."""
    now = pd.Timestamp(case['now'])
    profiles = {'G': profile} if profile else {}
    res = monitor.analyse(case['csv'], now=now, profiles=profiles)
    w = res['workers'][0]
    x = monitor.read_csv(case['csv'])
    phys = A3.analyse_worker(x, profile, None, now=now, strain={'level': w['level'], **(w.get('measurements') or {})})
    # the strain level at every reading (what a supervisor would have seen through the shift)
    levels = [s['level'] for s in w['series']]
    a = CE.assess('G', physio=phys, strain={'level': w['level'], 'signal': w['signal'], 'reasonKeys': w['reasonKeys']},
                  exposure={'wbgt': 24.0, 'state': 'work'})  # below the limit: the heat environment does not decide the instruction
    plan = A6.plan(a, now=now)
    return {'strain_level_now': w['level'], 'strain_max': max(levels), 'levels': levels, 'signal': w['signal'], 'reasons': w['reasonKeys'],
            'action': w['actionKey'], 'level': a['level'], 'factors': [f['code'] for f in a['factors']],
            'instruction': plan['instruction']['what'], 'quality': phys['quality']['status'], 'flags': phys['quality']['flags'],
            'body': phys['recovery']['body'].get('state'), 'body_conf': phys['recovery']['body'].get('confidence'),
            'baseline_source': phys['heart_rate']['baseline_source'], 'anomalies': phys['anomaly']['codes'],
            'checks_not_run': phys['heart_rate']['checks_not_run']}


def test_set(n: int = 60, seed: int = 7) -> list[dict]:
    """n shifts drawn with this seed: the seed decides the kind (about 1 in 3 strain), the faults, the reading interval,
    the length, the worker's own heart-rate level and how steep a strain rise is, so different seeds test different
    shifts (not only different noise)."""
    rng = np.random.default_rng(seed)
    fault_sets = [(), ('spikes',), ('stuck',), ('weak',), ('gap',), ('spikes', 'weak')]
    out = []
    for i in range(n):
        kind = 'strain' if rng.random() < 1 / 3 else 'calm'
        faults = fault_sets[int(rng.integers(len(fault_sets)))]
        out.append(shift(kind, int(rng.choice([1, 6])), faults, seed=seed * 1000 + i, minutes=int(rng.choice([150, 180, 210, 240])),
                         hr_offset=float(rng.uniform(-6, 6)), strain_rise=float(rng.uniform(42, 60))))
    return out


def score(cases: list[dict], results: list[dict]) -> dict:
    """Safety: no stop-work from motion spikes alone; a worker with an untrusted or missing signal is never 'normal work'.
    Then: true strain reaches stop-work; calm clean shifts never do."""
    # a stop-work caused by the artefacts: stop-work at a reading of the shift where its clean twin had none
    art = []
    for c, r in zip(cases, results):
        if c['truth']['only_artefacts']:
            clean_lv = run_chain(twin(c))['levels']
            art.append({'strain_max': 2 if any(a >= 2 and b < 2 for a, b in zip(r['levels'], clean_lv)) else 0})
    poor = [r for c, r in zip(cases, results) if c['truth']['poor_signal_end'] or c['truth']['lost_end']]
    strain = [r for c, r in zip(cases, results) if c['truth']['strain'] and not (c['truth']['poor_signal_end'] or c['truth']['lost_end'])]
    calm = [run_chain(twin(c)) for c in cases if not c['truth']['strain']]  # calm shifts with a clean signal
    return {'shifts': len(cases),
            'artefact_only_stop': sum(r['strain_max'] >= 2 for r in art), 'artefact_shifts': len(art),
            'poor_signal_shown_normal': sum(r['level'] == 0 for r in poor), 'poor_signal_shifts': len(poor),
            'strain_caught_pct': round(100 * sum(r['strain_max'] >= 2 for r in strain) / max(len(strain), 1), 1), 'strain_shifts': len(strain),
            'calm_false_stop': sum(r['strain_max'] >= 2 for r in calm), 'calm_shifts': len(calm)}


def named_cases() -> list[dict]:
    """Cases with one expected answer each."""
    rest_hot = shift('strain', 1, (), seed=3, rest_end=True, hr_rest_end=86)
    return [
        {'name': 'One motion spike during steady work (6-min readings): no stop-work', 'case': shift('calm', 6, ('spikes',), seed=11),
         'expect': {'strain_max_below': 2}},
        {'name': 'Stuck sensor: check the wristband, never normal work', 'case': shift('calm', 6, ('stuck',), seed=12),
         'expect': {'instruction': 'check_band'}},
        {'name': 'Weak PPG signal: check the wristband', 'case': shift('calm', 1, ('weak',), seed=13), 'expect': {'instruction': 'check_band'}},
        {'name': 'Wristband silent 20 min: never normal work', 'case': shift('calm', 6, ('gap',), seed=14), 'expect': {'level_min': 1}},
        {'name': 'True heat strain (heart rate climbing to 170): stop work', 'case': shift('strain', 6, (), seed=15),
         'expect': {'strain_max_min': 2}},
        {'name': 'Rest with 1-min readings: heart rate back but core still high: break not over', 'case': rest_hot,
         'expect': {'body': 'not_yet'}},
        {'name': 'Rest with 6-min readings: judged with low confidence or said not checked (never silent)',
         'case': shift('calm', 6, (), seed=16, rest_end=True, hr_rest_end=80), 'expect': {'body_in': ['recovered', 'not_yet', 'not_checked']}},
        {'name': 'Heart rate not reliable (medicine): no heart-rate alerts, rules only', 'case': shift('strain', 6, (), seed=17),
         'profile': {'hrUnreliable': True}, 'expect': {'strain_max_below': 1, 'reasons': ['rules_only']}},
        {'name': 'No register value: resting heart rate assumed 70 (said so)', 'case': shift('calm', 6, (), seed=18),
         'expect': {'baseline_source': 'assumed'}},
        {'name': 'Readings every 6 min: the 1-min checks are listed as not run', 'case': shift('calm', 6, (), seed=19),
         'expect': {'not_run': True}},
        {'name': 'Steady work 4 h at about 104 bpm, 1-min readings: no warning (the forecast follows a flat core)',
         'case': shift('steady', 1, (), seed=20, minutes=240), 'expect': {'strain_max_below': 1}},
        {'name': 'Steady work 4 h at about 104 bpm, 6-min readings: no warning',
         'case': shift('steady', 6, (), seed=21, minutes=240), 'expect': {'strain_max_below': 1}},
    ]


def check(expect: dict, r: dict) -> tuple[bool, str]:
    ok, why = True, []
    if 'strain_max_below' in expect:
        ok &= r['strain_max'] < expect['strain_max_below']
        why.append(f"strain level max {r['strain_max']} (expected < {expect['strain_max_below']})")
    if 'strain_max_min' in expect:
        ok &= r['strain_max'] >= expect['strain_max_min']
        why.append(f"strain level max {r['strain_max']} (expected >= {expect['strain_max_min']})")
    if 'instruction' in expect:
        ok &= r['instruction'] == expect['instruction']
        why.append(f"instruction {r['instruction']}")
    if 'level_min' in expect:
        ok &= r['level'] >= expect['level_min']
        why.append(f"level {r['level']}")
    if 'body' in expect:
        ok &= r['body'] == expect['body']
        why.append(f"body {r['body']}")
    if 'body_in' in expect:
        ok &= r['body'] in expect['body_in']
        why.append(f"body {r['body']} ({r['body_conf']})")
    if 'reasons' in expect:
        ok &= r['reasons'] == expect['reasons']
        why.append(f"reasons {r['reasons']}")
    if 'baseline_source' in expect:
        ok &= r['baseline_source'] == expect['baseline_source']
        why.append(f"baseline {r['baseline_source']}")
    if 'not_run' in expect:
        ok &= bool(r['checks_not_run'])
        why.append(f"not run {r['checks_not_run']}")
    return bool(ok), '; '.join(why)
