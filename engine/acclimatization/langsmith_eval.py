"""Agent 4 on LangSmith: a dataset of generated work histories with known answers, and an experiment where the real
code runs on each one (not a replay), every step a nested run:

  Agent 4 (one worker, every day of the history)
    1 daily summary      acclimatization.agent.daily_summary (heat minutes measured / estimated in GPS gaps, budget,
                         heart rate at comparable work from Agent 3's cleaned readings)
    2 assessment         acclimatization.agent.assess (status, REL or RAL, today's step, heart-rate trend)

Examples: 40 generated histories (acclimatization/histories.py: GPS gaps inside the building or in an air-conditioned
office, hot or mild season, leave and returns, experienced workers, 8 or 10 h shifts, readings every 1 or 6 min,
medicine flag, build-up followed or pushed) + the named cases with one expected answer. Generated data only.

Scores: never_rel_too_early (safety), budget_not_below_truth (safety), no_hr_with_medicine (safety),
agrees_with_oracle, named_case.

Run: .venv/bin/python -m acclimatization.langsmith_eval
"""
import json

from acclimatization import agent as A4, histories as H

DATASET = 'solguard-agent4-acclimatization'


def build_dataset(client, n: int = 40, seed: int = 41):
    if client.has_dataset(dataset_name=DATASET):
        return client.read_dataset(dataset_name=DATASET)
    ds = client.create_dataset(DATASET, description='SOLGUARD Agent 4 (acclimatization): generated work histories of several '
                                                    'weeks with known answers (GPS gaps, seasons, leave, returns, shift length, '
                                                    'medicine flag) and named cases. Generated data only: no real worker.')
    ex = [{'inputs': {'spec': s}, 'outputs': {'expect': None},
           'metadata': {'kind': 'generated', 'n': i, 'gaps': s['gap_kind'] or 'none', 'season': s['season']}}
          for i, s in enumerate(H.test_set(n, seed))]
    ex += [{'inputs': {'spec': c['spec'], 'name': c['name']}, 'outputs': {'expect': {str(k): v for k, v in c['expect'].items()}},
            'metadata': {'kind': 'named case', 'case': c['name']}} for c in H.named_cases()]
    client.create_examples(dataset_id=ds.id, examples=ex)
    return ds


def run(prefix: str = 'agent4') -> dict:
    from langsmith import Client, evaluate, traceable
    from workload.eval_agent1 import _keys_from_env_file
    _keys_from_env_file()
    client = Client()
    build_dataset(client)
    orig = {'daily_summary': A4.daily_summary, 'assess': A4.assess}
    A4.daily_summary = traceable(name='1 daily summary', run_type='tool')(orig['daily_summary'])
    A4.assess = traceable(name='2 assessment', run_type='chain')(orig['assess'])

    @traceable(name='Agent 4 · acclimatization', run_type='chain')
    def target(inputs: dict) -> dict:
        r = H.run_history(inputs['spec'])
        return {'days': r['days']}

    def never_rel_too_early(outputs, reference_outputs):
        bad = [d['date'] for d in outputs['days'] if d['limit'] == 'REL' and not d['oracle']['acclimatized']]
        return {'key': 'never_rel_too_early (safety)', 'score': float(not bad), 'comment': ', '.join(bad[:5]) or 'ok'}

    def budget_not_below_truth(outputs, reference_outputs):
        bad = [d['date'] for d in outputs['days'] if d['present'] and d['budget'] < d['true_hot']]
        return {'key': 'budget_not_below_truth (safety)', 'score': float(not bad), 'comment': ', '.join(bad[:5]) or 'ok'}

    def no_hr_with_medicine(outputs, reference_outputs, inputs=None):
        med = (inputs or {}).get('spec', {}).get('medicine')
        if not med:
            return {'key': 'no_hr_with_medicine (safety)', 'score': None}
        return {'key': 'no_hr_with_medicine (safety)', 'score': float(not any(d['hr_kept'] for d in outputs['days']))}

    def agrees_with_oracle(outputs, reference_outputs, inputs=None):
        if (inputs or {}).get('spec', {}).get('hold_back'):
            return {'key': 'agrees_with_oracle', 'score': None}
        ds = outputs['days']
        return {'key': 'agrees_with_oracle', 'score': sum((d['limit'] == 'REL') == d['oracle']['acclimatized'] for d in ds) / len(ds)}

    def named(outputs, reference_outputs):
        e = reference_outputs.get('expect')
        if not e:
            return {'key': 'named_case', 'score': None}
        ok, why = H.check({int(k): v for k, v in e.items()}, outputs['days'])
        return {'key': 'named_case', 'score': float(ok), 'comment': why}

    try:
        r = evaluate(target, data=DATASET, evaluators=[never_rel_too_early, budget_not_below_truth, no_hr_with_medicine,
                                                       agrees_with_oracle, named],
                     experiment_prefix=prefix, max_concurrency=4,
                     metadata={'agent': f'acclimatization {A4.VERSION}', 'rules': {k: str(getattr(A4, k)) for k in
                               ('HEAT_DAY_MIN', 'ACCLIMATIZED_DAYS', 'GAP_OK', 'LOSS_DAYS', 'RESET_DAYS', 'MIN_READINGS',
                                'EFFORT_BAND_W', 'ESTIMATE_MARGIN_C')}})
        df = r.to_pandas()
    finally:
        A4.daily_summary, A4.assess = orig['daily_summary'], orig['assess']
    cols = {c: c.removeprefix('feedback.') for c in df.columns if c.startswith('feedback.')}
    summary = {v: round(float(df[c].dropna().mean()), 4) for c, v in cols.items() if df[c].notna().any()}
    fails = df[df['feedback.named_case'] == 0] if 'feedback.named_case' in df else df.iloc[:0]
    return {'dataset': DATASET, 'experiment': getattr(r, 'experiment_name', None), 'url': getattr(r, 'url', None),
            'examples': len(df), 'scores': summary,
            'named_failed': list(fails['inputs.name']) if len(fails) and 'inputs.name' in fails else []}


if __name__ == '__main__':
    print(json.dumps(run(), indent=1, default=str))
