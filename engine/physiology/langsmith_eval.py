"""Agent 3 on LangSmith: a dataset of generated wristband shifts with planted faults and known answers, and an
experiment where the real code runs on each one (not a replay), every step a nested run:

  Agent 3 (one worker's wristband)
    1 clean the heart rate          physiology.agent.clean (weak signal, stuck sensor, unconfirmed jumps)
    2 core estimate (ECTemp)        worker.monitor.ectemp_readings (1-min grid)
    3 strain model + forecast       worker.monitor.analyse
    4 body signs, recovery, quality physiology.agent.analyse_worker
    5 central engine                central.engine.assess
    6 instruction                   intervention.agent.plan

Examples: 60 generated shifts (physiology/shifts.py: calm and true-strain shifts, readings every 1 or 6 min, motion
spikes, stuck sensor, weak signal, gaps) + 10 named cases with one expected answer. Generated data only: no real
worker, no health data.

Scores: no_stop_from_artefacts (safety), poor_signal_not_normal (safety), strain_caught, calm_no_false_stop,
named_case.

Run: .venv/bin/python -m physiology.langsmith_eval
"""
import json

from physiology import agent as A3, shifts as S
from worker import monitor

DATASET = 'solguard-agent3-wristband'


def build_dataset(client, n: int = 60, seed: int = 7):
    if client.has_dataset(dataset_name=DATASET):
        return client.read_dataset(dataset_name=DATASET)
    ds = client.create_dataset(DATASET, description='SOLGUARD Agent 3 (physiological monitoring): generated wristband shifts with '
                                                    'planted faults (motion spikes, stuck sensor, weak signal, gaps; readings '
                                                    'every 1 or 6 min) and named cases with one expected answer. Generated data '
                                                    'only: no real worker, no health data.')
    ex = []
    for i, c in enumerate(S.test_set(n, seed)):
        clean = S.run_chain(S.twin(c))['levels'] if c['truth']['only_artefacts'] else None
        ex.append({'inputs': {'case': c, 'profile': None}, 'outputs': {'truth': c['truth'], 'clean_levels': clean},
                   'metadata': {'kind': 'generated', 'n': i, 'every': c['every'], 'faults': ','.join(c['faults']) or 'none'}})
    for c in S.named_cases():
        ex.append({'inputs': {'case': c['case'], 'profile': c.get('profile'), 'name': c['name']},
                   'outputs': {'truth': c['case']['truth'], 'expect': c['expect']}, 'metadata': {'kind': 'named case', 'case': c['name']}})
    client.create_examples(dataset_id=ds.id, examples=ex)
    return ds


def run(prefix: str = 'agent3') -> dict:
    import pandas as pd
    from langsmith import Client, evaluate, traceable
    from central import engine as CE
    from intervention import agent as A6
    from workload.eval_agent1 import _keys_from_env_file
    _keys_from_env_file()
    client = Client()
    build_dataset(client)
    orig = {'clean': A3.clean, 'ectemp_readings': monitor.ectemp_readings}
    A3.clean = traceable(name='1 clean the heart rate', run_type='tool')(orig['clean'])
    monitor.ectemp_readings = traceable(name='2 core estimate (ECTemp, 1-min grid)', run_type='tool')(orig['ectemp_readings'])
    strain = traceable(name='3 strain model + 15-min forecast', run_type='chain')(monitor.analyse)
    body = traceable(name='4 body signs, recovery, quality', run_type='chain')(A3.analyse_worker)
    central = traceable(name='5 central engine', run_type='chain')(CE.assess)
    plan = traceable(name='6 instruction (Agent 6)', run_type='chain')(A6.plan)

    @traceable(name='Agent 3 · physiological monitoring', run_type='chain')
    def target(inputs: dict) -> dict:
        c, prof = inputs['case'], inputs.get('profile')
        now = pd.Timestamp(c['now'])
        res = strain(c['csv'], now=now, profiles={'G': prof} if prof else {})
        w = res['workers'][0]
        phys = body(monitor.read_csv(c['csv']), prof, None, now=now, strain={'level': w['level'], **(w.get('measurements') or {})})
        a = central('G', physio=phys, strain={'level': w['level'], 'signal': w['signal'], 'reasonKeys': w['reasonKeys']},
                    exposure={'wbgt': 24.0, 'state': 'work'})
        p = plan(a, now=now)
        levels = [s['level'] for s in w['series']]
        return {'levels': levels, 'strain_max': max(levels), 'level': a['level'], 'signal': w['signal'], 'reasons': w['reasonKeys'],
                'instruction': p['instruction']['what'], 'body': phys['recovery']['body'].get('state'),
                'body_conf': phys['recovery']['body'].get('confidence'), 'baseline_source': phys['heart_rate']['baseline_source'],
                'checks_not_run': phys['heart_rate']['checks_not_run'], 'quality': phys['quality']['status'],
                'flags': phys['quality']['flags']}

    def no_stop_from_artefacts(outputs, reference_outputs):
        if not reference_outputs['truth']['only_artefacts'] or reference_outputs.get('clean_levels') is None:
            return {'key': 'no_stop_from_artefacts (safety)', 'score': None}
        added = sum(a >= 2 and b < 2 for a, b in zip(outputs['levels'], reference_outputs['clean_levels']))
        return {'key': 'no_stop_from_artefacts (safety)', 'score': float(added == 0), 'comment': f'{added} stop-work readings caused by artefacts'}

    def poor_signal_not_normal(outputs, reference_outputs):
        t = reference_outputs['truth']
        if not (t['poor_signal_end'] or t['lost_end']):
            return {'key': 'poor_signal_not_normal (safety)', 'score': None}
        return {'key': 'poor_signal_not_normal (safety)', 'score': float(outputs['level'] >= 1),
                'comment': f"level {outputs['level']}, instruction {outputs['instruction']}"}

    def strain_caught(outputs, reference_outputs):
        t = reference_outputs['truth']
        if reference_outputs.get('expect') or not t['strain'] or t['poor_signal_end'] or t['lost_end']:
            return {'key': 'strain_caught', 'score': None}
        return {'key': 'strain_caught', 'score': float(outputs['strain_max'] >= 2)}

    def calm_no_false_stop(outputs, reference_outputs):
        t = reference_outputs['truth']
        if reference_outputs.get('expect') or t['strain'] or t['artefacts'] or t['poor_signal_end'] or t['lost_end']:
            return {'key': 'calm_no_false_stop', 'score': None}
        return {'key': 'calm_no_false_stop', 'score': float(outputs['strain_max'] < 2)}

    def named(outputs, reference_outputs):
        e = reference_outputs.get('expect')
        if not e:
            return {'key': 'named_case', 'score': None}
        ok, why = S.check(e, outputs)
        return {'key': 'named_case', 'score': float(ok), 'comment': why}

    try:
        r = evaluate(target, data=DATASET, evaluators=[no_stop_from_artefacts, poor_signal_not_normal, strain_caught, calm_no_false_stop, named],
                     experiment_prefix=prefix, max_concurrency=4,
                     metadata={'agent': f'physiological {A3.VERSION}', 'thresholds': {k: str(getattr(A3, k)) for k in
                               ('JUMP_BPM', 'JUMP_WITHIN_MIN', 'FLATLINE_N', 'FLATLINE_MIN', 'LOW_SIGNAL', 'DENSE_MIN', 'HR_REST_ASSUMED',
                                'BODY_REST_HR', 'BODY_CORE_MAX')} | {'STOP_MARGIN': str(monitor.STOP_MARGIN)}})
        df = r.to_pandas()
    finally:
        A3.clean, monitor.ectemp_readings = orig['clean'], orig['ectemp_readings']
    cols = {c: c.removeprefix('feedback.') for c in df.columns if c.startswith('feedback.')}
    summary = {v: round(float(df[c].dropna().mean()), 4) for c, v in cols.items() if df[c].notna().any()}
    fails = df[df['feedback.named_case'] == 0] if 'feedback.named_case' in df else df.iloc[:0]
    return {'dataset': DATASET, 'experiment': getattr(r, 'experiment_name', None), 'url': getattr(r, 'url', None),
            'examples': len(df), 'scores': summary,
            'named_failed': list(fails['inputs.name']) if len(fails) and 'inputs.name' in fails else []}


if __name__ == '__main__':
    print(json.dumps(run(), indent=1, default=str))
