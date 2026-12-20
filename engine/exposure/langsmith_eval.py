"""Agent 2 on LangSmith: a dataset of generated shifts with known answers, and an experiment where the real Agent 2 code
runs on each one (not a replay), every step a nested run:

  Agent 2 (one worker's shift)
    1 minute grid (GPS)            _minutes
    4 working or resting           _activity (camera, steps, effort, GPS)
    6 rest needed                  the rest rule: NIOSH + the country rule + the site's plan (once per judged hour)
    8 work/rest pattern            _bouts
    9 message to the central engine

Examples: 60 generated shifts (eval_agent2: Gulf site, GPS error and gaps, sure and unsure cameras, stationary work, work
in the shade) + named cases with an expected answer (Abu Dhabi TWL zone, Qatar WBGT stop, air-conditioned room, hot
container, unsure camera, stationary work in the shade, GPS gap, midday ban, NIOSH stricter than the site's plan).
Only generated data: no real worker, no health data.

Scores: false_rested (no minute counted as recovery that was not; safety), state_accuracy (minutes a sensor could know),
rest_done_error (minutes per hour), unknown_never_rest, and for named cases rest_needed_rule (the right rule and minutes)
and ban_minutes.

Run: .venv/bin/python -m exposure.langsmith_eval
"""
import json

import numpy as np
import pandas as pd

from exposure import agent as A, eval_agent2 as E
from heatsim import workrest as WR

DATASET = 'solguard-agent2-shifts'
WORK, COOL = ('sun', 'shade')


def _scripted(plan, has_steps=True, cam=None, w=320.0, t0='2026-07-10 08:00', gap=None, stationary=False):
    """plan [(what, place, minutes)] -> the same tuple as eval_agent2.shift (GPS, steps, camera, effort, truth)."""
    rng = np.random.default_rng(1)
    t = pd.Timestamp(t0)
    gps, steps, cams, truth, ms, s = [], [], [], [], [], 0
    for what, where, mins in plan:
        for _ in range(mins):
            e, n = E.PLACES[where][:2]
            if not (gap and gap[0] <= t < gap[1]):
                gps.append({'time': t, 'lat': E.LAT0 + (n + rng.normal(0, 2)) * E.M_LAT, 'lon': E.LON0 + (e + rng.normal(0, 2)) * E.M_LON})
            s += (int(rng.integers(5, 15)) if stationary else 60) if what == 'work' else 2
            steps.append({'time': t, 'steps': s})
            if cam:
                act, conf = cam(what)
                cams.append({'time': t, 'activity': act, 'conf': conf})
            ms.append({'time': t.strftime('%Y-%m-%dT%H:%M'), 'w': w if what == 'work' else 115.0,
                       'activity': 'hand_tool' if what == 'work' else 'idle'})
            truth.append({'time': t, 'truth': 'work' if what == 'work' else 'recovery' if E.PLACES[where][3] else 'hot_rest',
                          'observable': has_steps or cam is not None})
            t += pd.Timedelta(minutes=1)
    return (pd.DataFrame(gps), pd.DataFrame(steps) if has_steps else None, pd.DataFrame(cams) if cams else None, ms, pd.DataFrame(truth))


def named_cases() -> list[dict]:
    """Cases with one expected answer each: {name, shift, rules, zone, expect}."""
    sure = lambda what: ('hand_tool' if what == 'work' else 'idle', 0.9)       # noqa: E731
    unsure = lambda what: ('hand_tool' if what == 'work' else 'idle', 0.4)     # noqa: E731
    hot = [('work', WORK, 60)]
    return [
        {'name': 'Abu Dhabi high TWL zone, heavy work: the law (40 min) is stricter than NIOSH', 'shift': _scripted([('work', COOL, 60)], w=420.0),
         'rules': {'twl': True}, 'zone': {'zone': 'high', 'workRest': '20/40'}, 'acclimatized': True,
         'expect': {'source': 'twl_zone', 'min_rest': 40}},
        {'name': 'Qatar: WBGT above the 32.1 °C stop: no work (60 min rest)',
         'shift': _scripted(hot), 'rules': {'wbgtStop': 30.0}, 'expect': {'source': 'wbgt_stop', 'min_rest': 60}},
        {'name': 'NIOSH stricter than the site plan 45/15', 'shift': _scripted(hot, w=400.0),
         'rules': {'plannedRegime': '45/15'}, 'expect': {'source': 'niosh', 'min_rest': 16}},
        {'name': 'Rest in an air-conditioned room counts', 'shift': _scripted([('work', WORK, 40), ('rest', 'cooled', 20)]),
         'expect': {'done_min': 19}},
        {'name': 'Rest in a hot container (no A/C) does not count', 'shift': _scripted([('work', WORK, 40), ('rest', 'room_hot', 20)]),
         'expect': {'done_max': 0}},
        {'name': 'Unsure camera says idle, no steps: not counted', 'shift': _scripted([('work', WORK, 40), ('rest', COOL, 20)], has_steps=False, cam=unsure),
         'expect': {'done_max': 0}},
        {'name': 'Sure camera, rest in the shade counts', 'shift': _scripted([('work', WORK, 40), ('rest', COOL, 20)], has_steps=False, cam=sure),
         'expect': {'done_min': 19}},
        {'name': 'Stationary hand-tool work in the shade (few steps, 320 W) is not rest',
         'shift': _scripted([('work', COOL, 60)], stationary=True), 'expect': {'done_max': 0}},
        {'name': 'GPS gap during rest: a held position cannot prove a cool spot',
         'shift': _scripted([('work', WORK, 40), ('rest', COOL, 20)], gap=(pd.Timestamp('2026-07-10 08:44'), pd.Timestamp('2026-07-10 08:56'))),
         'expect': {'done_max': 12}},  # 8 of the 20 rest minutes have no fix within 2 min
        {'name': 'Outdoor work in the midday ban is counted', 'shift': _scripted(hot, t0='2026-07-10 11:30'),
         'rules': {'ban': True}, 'expect': {'ban_min': 30}},
    ]


def _pack(shift) -> dict:
    gps, steps, cam, ms, truth = shift
    iso = lambda d: None if d is None else json.loads(d.assign(time=d['time'].dt.strftime('%Y-%m-%dT%H:%M')).to_json(orient='records'))  # noqa: E731
    return {'gps': iso(gps), 'steps': iso(steps), 'camera': iso(cam), 'effort': ms}, iso(truth)


def _unpack(inp: dict):
    df = lambda r: None if r is None else pd.DataFrame(r).assign(time=lambda d: pd.to_datetime(d['time']))  # noqa: E731
    return df(inp['gps']), df(inp['steps']), df(inp['camera']), inp['effort']


def build_dataset(client, n: int = 60, seed: int = 21):
    if client.has_dataset(dataset_name=DATASET):
        return client.read_dataset(dataset_name=DATASET)
    ds = client.create_dataset(DATASET, description='SOLGUARD Agent 2 (exposure & recovery): generated shifts on a Gulf site with the '
                                                    'true state of every minute, and named cases with one expected answer. '
                                                    'Generated data only: no real worker, no health data.')
    ex = []
    for i, sh in enumerate(E.test_set(n, seed)):
        inp, truth = _pack(sh)
        ex.append({'inputs': {'shift': inp, 'rules': {}, 'zone': None, 'acclimatized': False},
                   'outputs': {'truth': truth}, 'metadata': {'kind': 'generated', 'n': i}})
    for c in named_cases():
        inp, truth = _pack(c['shift'])
        ex.append({'inputs': {'shift': inp, 'rules': c.get('rules', {}), 'zone': c.get('zone'), 'acclimatized': c.get('acclimatized', False),
                              'case': c['name']},
                   'outputs': {'truth': truth, 'expect': c['expect']}, 'metadata': {'kind': 'named case', 'case': c['name']}})
    client.create_examples(dataset_id=ds.id, examples=ex)
    return ds


def run(prefix: str = 'agent2') -> dict:
    from langsmith import Client, evaluate, traceable
    from workload.eval_agent1 import _keys_from_env_file
    _keys_from_env_file()
    client = Client()
    build_dataset(client)
    orig = {k: getattr(A, k) for k in ('_minutes', '_activity', '_bouts')}
    A._minutes = traceable(name='1 minute grid (GPS)', run_type='chain')(orig['_minutes'])
    A._activity = traceable(name='4 working or resting (camera, steps, effort, GPS)', run_type='chain')(orig['_activity'])
    A._bouts = traceable(name='8 work/rest pattern', run_type='chain')(orig['_bouts'])
    heat = E.site_heat()

    def rule_for(inp: dict):
        rules = {**inp['rules']}
        rules.pop('ban', None)
        kind = 'REL' if inp.get('acclimatized') else 'RAL'

        @traceable(name='6 rest needed (NIOSH + country rule + site plan)', run_type='tool')
        def rule(rows: list[dict], t) -> dict:
            hour = WR.hour_twa(rows, inp['shift']['effort'], None, rules.get('plannedRegime'), 300.0)
            return WR.rest_needed(hour, kind, 0.0, rules, rows[-1]['wbgt'] if rows else None, inp.get('zone')) | {'hour': hour}
        return rule

    @traceable(name='9 message to the central engine', run_type='chain')
    def message(r: dict) -> dict:
        return A.message('test', r, pd.Timestamp('2026-07-10 18:00').to_pydatetime())

    @traceable(name='Agent 2 · exposure & recovery', run_type='chain')
    def target(inputs: dict) -> dict:
        gps, steps, cam, ms = _unpack(inputs['shift'])
        ban = (lambda t: '12:00' <= t.strftime('%H:%M') < '15:00') if inputs['rules'].get('ban') else None
        r = A.analyse_worker(gps, heat, agent1=cam, steps=steps, m_series=ms, rest_rule=rule_for(inputs), ban=ban, keep_minutes=True)
        mins = r.pop('_minutes')
        r.pop('_hour', None)
        rest = r.pop('_rest', {})
        msg = message(r)
        return {'states': dict(zip(mins['time'].dt.strftime('%Y-%m-%dT%H:%M'), mins['state'])), 'recovery': msg['recovery'],
                'ban_work_min': msg['high_risk']['ban_work_min'], 'rest_rule': {k: rest.get(k) for k in ('minutes', 'source', 'law', 'niosh')}}

    def _join(outputs, reference_outputs):
        t = pd.DataFrame(reference_outputs['truth'])
        t['state'] = t['time'].map(outputs['states']).fillna('unknown')
        return t

    def false_rested(outputs, reference_outputs):
        t = _join(outputs, reference_outputs)
        n = int(((t['state'] == 'recovery') & (t['truth'] != 'recovery')).sum())
        return {'key': 'false_rested (safety)', 'score': float(n == 0), 'comment': f'{n} minutes counted as recovery that were not'}

    def state_accuracy(outputs, reference_outputs):
        if reference_outputs.get('expect'):  # the named cases' "observable" flag is not set per sensor: scored by their own check
            return {'key': 'state_accuracy', 'score': None}
        t = _join(outputs, reference_outputs)
        o = t[t['observable']]
        return {'key': 'state_accuracy', 'score': float((o['state'] == o['truth']).mean()) if len(o) else None}

    def rest_done_error(outputs, reference_outputs):
        if reference_outputs.get('expect'):  # named cases have their own expected answer (some rest is meant not to count)
            return {'key': 'rest_done_error_min', 'score': None}
        t = _join(outputs, reference_outputs)
        last = t[pd.to_datetime(t['time']) > pd.to_datetime(t['time']).max() - pd.Timedelta(minutes=60)]
        true = int(((last['truth'] == 'recovery') & last['observable']).sum())
        return {'key': 'rest_done_error_min', 'score': abs(outputs['recovery']['done_last_hour_min'] - true)}

    def unknown_never_rest(outputs, reference_outputs):
        t = _join(outputs, reference_outputs)
        n = int(((~t['observable']) & (t['state'] == 'recovery')).sum())
        return {'key': 'unknown_never_rest (safety)', 'score': float(n == 0)}

    def named(outputs, reference_outputs):
        e = reference_outputs.get('expect')
        if not e:
            return {'key': 'named_case', 'score': None}
        rec, rr = outputs['recovery'], outputs['rest_rule']
        ok, why = True, []
        if 'source' in e:
            ok &= rr['source'] == e['source'] and rr['minutes'] >= e['min_rest']
            why.append(f"rule {rr['source']} {rr['minutes']} min (expected {e['source']} >= {e['min_rest']})")
        if 'done_min' in e:
            ok &= rec['done_last_hour_min'] >= e['done_min']
            why.append(f"rest counted {rec['done_last_hour_min']} (expected >= {e['done_min']})")
        if 'done_max' in e:
            ok &= rec['done_last_hour_min'] <= e['done_max']
            why.append(f"rest counted {rec['done_last_hour_min']} (expected <= {e['done_max']})")
        if 'ban_min' in e:
            ok &= abs(outputs['ban_work_min'] - e['ban_min']) <= 1
            why.append(f"ban work {outputs['ban_work_min']} min (expected {e['ban_min']})")
        return {'key': 'named_case', 'score': float(ok), 'comment': '; '.join(why)}

    try:
        r = evaluate(target, data=DATASET, evaluators=[false_rested, unknown_never_rest, state_accuracy, rest_done_error, named],
                     experiment_prefix=prefix, max_concurrency=4,
                     metadata={'agent': 'exposure-recovery 0.2.0', 'thresholds': {k: str(getattr(A, k)) for k in
                               ('ACTIVE_STEPS_PER_MIN', 'REST_MIN_CONF', 'REST_MAX_W', 'MIN_RECOVERY_RUN', 'FRESH_FIX')}})
        df = r.to_pandas()
    finally:
        for k, v in orig.items():
            setattr(A, k, v)
    cols = {c: c.removeprefix('feedback.') for c in df.columns if c.startswith('feedback.')}
    summary = {v: round(float(df[c].dropna().mean()), 4) for c, v in cols.items() if df[c].notna().any()}
    fails = df[df.get('feedback.named_case', pd.Series(dtype=float)) == 0] if 'feedback.named_case' in df else df.iloc[:0]
    return {'dataset': DATASET, 'experiment': getattr(r, 'experiment_name', None), 'url': getattr(r, 'url', None),
            'examples': len(df), 'scores': summary, 'named_failed': [x.get('case') for x in fails['inputs.case']] if len(fails) and 'inputs.case' in fails else []}


if __name__ == '__main__':
    print(json.dumps(run(), indent=1, default=str))
