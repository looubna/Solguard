"""Agent 3 lifecycle: evaluate, approve (gates). Safety gates can never be waived.

  evaluate()  PROSPIE (ECTemp against measured core, the stop-work rule, body recovery) and generated shifts with
              planted faults through the whole chain (physiology/eval_agent3.py) -> MLflow 'agent3-physiology'
  gate()      the latest runs against GATES -> MLflow 'agent3-approval', docs/monitoring/agent3_gate_latest.json

Run: .venv/bin/python -m physiology.lifecycle evaluate | gate
"""
import json
import sys
from pathlib import Path

from workload.mlops import ROOT, log_run, mlflow
from heatsim.fileio import save_json

GATES = {  # metric: limit, which evaluation run
    'artefact_only_stop': {'max': 0, 'safety': True, 'run': 'evaluation (generated shifts)'},        # stop-work from motion spikes alone
    'poor_signal_shown_normal': {'max': 0, 'safety': True, 'run': 'evaluation (generated shifts)'},  # untrusted signal shown as fine
    'named_cases_failed': {'max': 0, 'run': 'evaluation (generated shifts)'},
    'strain_caught_pct': {'min': 100.0, 'run': 'evaluation (generated shifts)'},
    # stop-work in two steps (tested on left-out people, PROSPIE)
    'two_step.warned_caught_pct': {'min': 96.0, 'run': 'evaluation (PROSPIE)'},     # hot trials warned (yellow or orange): 30 of 31
    'two_step.stop_caught_pct': {'min': 74.0, 'run': 'evaluation (PROSPIE)'},       # reaching stop-work in time: within 1 trial of before
    'two_step.false_per_h': {'max': 0.30, 'run': 'evaluation (PROSPIE)'},           # stop-work false alarms (before: 0.37)
    'two_step.for_nothing_per_h': {'max': 0.068, 'run': 'evaluation (PROSPIE)'},    # ... core stayed < 38.0 (before: 0.068)
    'ectemp_missed_hot_pct': {'max': 20.0, 'run': 'evaluation (PROSPIE)'},          # core >= 38.5 read below 38.0
    # body recovery: "recovered" while the measured core is still >= 38 C, on left-out people; no worse than heart rate
    # alone (6). Not a safety gate: the check only ever makes a break longer
    'recovery_wrong_core38_new': {'max': 6, 'run': 'core-now model'},
}
OUT = ROOT.parent / 'docs' / 'monitoring'


def evaluate() -> dict:
    from physiology import eval_agent3 as E
    return {'prospie': E.prospie(), 'generated': E.generated()}


def gate(out: Path | None = OUT / 'agent3_gate_latest.json') -> dict:
    df = mlflow().search_runs(experiment_names=['agent3-physiology'], order_by=['attributes.start_time DESC'])
    rows = []
    for name, g in GATES.items():
        sub = df[df['tags.mlflow.runName'] == g['run']] if len(df) else df
        col = f'metrics.{name}'
        if not len(sub) or col not in sub or sub.iloc[0][col] != sub.iloc[0][col]:
            rows.append({'gate': name, 'status': 'missing', 'value': None, **g})
            continue
        v = float(sub.iloc[0][col])
        ok = v >= g['min'] if 'min' in g else v <= g['max']
        rows.append({'gate': name, 'status': 'pass' if ok else 'FAIL', 'value': round(v, 4), 'run_id': sub.iloc[0]['run_id'], **g})
    res = {'approved': all(r['status'] == 'pass' for r in rows),
           'safety_ok': all(r['status'] == 'pass' for r in rows if r.get('safety')), 'gates': rows}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        save_json(Path(out), res, indent=1)
    log_run('agent3-approval', 'gate ' + ('APPROVED' if res['approved'] else 'NOT approved'), {'gates': list(GATES)},
            {'approved': float(res['approved']), 'safety_ok': float(res['safety_ok'])}, tags={'stage': '4 approve', 'component': 'agent3'},
            text={'gate.json': res})
    return res


if __name__ == '__main__':
    if (sys.argv[1] if len(sys.argv) > 1 else 'gate') == 'evaluate':
        evaluate()
    print(json.dumps(gate(), indent=1))
