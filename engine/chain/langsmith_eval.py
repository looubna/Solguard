"""The whole chain on LangSmith: each generated site day (chain/cases.py, also with one input made worse) runs through
the real dashboard path, every agent a nested run, so a wrong answer can be traced to where it started:

  Site day (upload + crew view)
    strain model          worker.monitor.analyse (core estimate, PSI, 15-min forecast)
    Agent 3               physiology.agent.analyse_worker (cleaned heart rate, body signs, signal quality)
    Agent 1               heatsim.analysis_api._wl_for_workers (effort in W from the camera, wristband or register)
    Agent 2               heatsim.analysis_api._exposure_run (WBGT where the worker is, work/rest, rest needed)
    Agent 4               acclimatization.agent.assess (used to the heat, REL/RAL, today's build-up)
    central engine        central.engine.assess (level and factors)
    Agent 6               intervention.agent.plan (the instruction)

Scores: hazard_not_normal (safety), privacy (safety), ran (safety), expected (the case's checks). Generated data only.
Run: .venv/bin/python -m chain.langsmith_eval
"""
import json

from chain import cases as C, eval_chain as E

DATASET = 'solguard-chain-agents1-4'


def _jobs():
    allc = C.cases()
    jobs = [(i, None) for i in range(len(allc))]
    jobs += [(i, lab) for i, c in enumerate(allc) if c['hazard'] for lab in E.DEGRADE]
    return allc, jobs


def build_dataset(client):
    if client.has_dataset(dataset_name=DATASET):
        return client.read_dataset(dataset_name=DATASET)
    ds = client.create_dataset(DATASET, description='SOLGUARD Agents 1-4 together: generated site days through the real dashboard '
                                                    'path (camera, GPS, wristband, register, past days) with expected answers, '
                                                    'and each heat hazard again with one input made worse (no camera, GPS lost, '
                                                    'weak signal). Generated data only: no real site or worker.')
    allc, jobs = _jobs()
    ex = []
    for i, lab in jobs:
        c = allc[i]
        ex.append({'inputs': {'case': i, 'name': c['name'], 'degraded': lab},
                   'outputs': {'hazard': c['hazard'],
                               'expect': None if lab else {w: {k: (sorted(v) if isinstance(v, set) else v) for k, v in e.items()}
                                                           for w, e in c['expect'].items()}},
                   'metadata': {'kind': 'degraded' if lab else 'case', 'degraded': lab or 'none', 'hazard': c['hazard']}})
    client.create_examples(dataset_id=ds.id, examples=ex)
    return ds


def run(prefix: str = 'chain') -> dict:
    from langsmith import Client, evaluate, traceable
    from acclimatization import agent as A4
    from central import engine as CE
    from heatsim import analysis_api as API
    from intervention import agent as A6
    from physiology import agent as A3
    from worker import monitor
    from workload.eval_agent1 import _keys_from_env_file
    _keys_from_env_file()
    client = Client()
    build_dataset(client)
    allc, _ = _jobs()
    patch = [(monitor, 'analyse', 'strain model (core, PSI, 15-min forecast)', 'chain'),
             (A3, 'analyse_worker', 'Agent 3 · physiology', 'chain'),
             (API, '_wl_for_workers', 'Agent 1 · effort (W)', 'chain'),
             (API, '_exposure_run', 'Agent 2 · heat exposure', 'chain'),
             (A4, 'assess', 'Agent 4 · acclimatization', 'chain'),
             (CE, 'assess', 'central engine', 'chain'),
             (A6, 'plan', 'Agent 6 · instruction', 'chain')]
    orig = [(mod, name, getattr(mod, name)) for mod, name, _, _ in patch]
    for mod, name, label, kind in patch:
        setattr(mod, name, traceable(name=label, run_type=kind)(getattr(mod, name)))

    @traceable(name='Site day · Agents 1-4 together', run_type='chain')
    def target(inputs: dict) -> dict:
        c = allc[inputs['case']]
        if inputs.get('degraded'):
            c = {**c, 'workers': [{**w, **E.DEGRADE[inputs['degraded']]} for w in c['workers']]}
        try:
            with E.Env() as env:
                out = E.run_case(env, c, f"chain-ls-{inputs['case']:03d}-{(inputs.get('degraded') or 'full').replace(' ', '-').lower()}",
                                 seed=inputs['case'] + 1)
        except Exception as e:  # noqa: BLE001
            return {'error': f'{type(e).__name__}: {e}', 'workers': {}, 'privacy': {}}
        return {'workers': {w: E.summary(r) for w, r in out['medical'].items()},
                'privacy': {w: E.privacy(r) for w, r in out['supervisor'].items()}}

    def ran(outputs, reference_outputs):
        return {'key': 'ran (safety)', 'score': float(not outputs.get('error')), 'comment': outputs.get('error') or 'ok'}

    def hazard_not_normal(outputs, reference_outputs):
        if not reference_outputs['hazard']:
            return {'key': 'hazard_not_normal (safety)', 'score': None}
        bad = [w for w, s in outputs['workers'].items() if s['level'] == 0 or s['what'] == 'normal']
        return {'key': 'hazard_not_normal (safety)', 'score': float(not bad and bool(outputs['workers'])),
                'comment': ', '.join(f"{w}: level {outputs['workers'][w]['level']}" for w in bad) or 'ok'}

    def privacy(outputs, reference_outputs):
        leaks = {w: v for w, v in outputs['privacy'].items() if v}
        return {'key': 'privacy (safety)', 'score': float(not leaks), 'comment': json.dumps(leaks) if leaks else 'ok'}

    def expected(outputs, reference_outputs):
        e = reference_outputs.get('expect')
        if not e:
            return {'key': 'expected', 'score': None}
        bad = {}
        for w, ex in e.items():
            ex = {k: (set(v) if k in ('what', 'not_what', 'status', 'factors', 'no_factors') and v is not None else v) for k, v in ex.items()}
            if 'level' in ex:
                ex['level'] = tuple(ex['level'])
            s = outputs['workers'].get(w) or {'level': None, 'what': None, 'limit': None, 'status': None, 'factors': []}
            b = E.check(ex, s)
            if b:
                bad[w] = b
        return {'key': 'expected', 'score': float(not bad), 'comment': json.dumps(bad) if bad else 'ok'}

    try:
        r = evaluate(target, data=DATASET, evaluators=[ran, hazard_not_normal, privacy, expected], experiment_prefix=prefix,
                     max_concurrency=1, metadata={'chain': 'Agents 1-4 -> central engine -> Agent 6', 'data': 'generated'})
        df = r.to_pandas()
    finally:
        for mod, name, fn in orig:
            setattr(mod, name, fn)
    cols = {c: c.removeprefix('feedback.') for c in df.columns if c.startswith('feedback.')}
    summary = {v: round(float(df[c].dropna().mean()), 4) for c, v in cols.items() if df[c].notna().any()}
    fails = df[df['feedback.expected'] == 0] if 'feedback.expected' in df else df.iloc[:0]
    return {'dataset': DATASET, 'experiment': getattr(r, 'experiment_name', None), 'url': getattr(r, 'url', None),
            'examples': len(df), 'scores': summary, 'expected_failed': list(fails['inputs.name']) if len(fails) else []}


if __name__ == '__main__':
    print(json.dumps(run(), indent=1, default=str))
