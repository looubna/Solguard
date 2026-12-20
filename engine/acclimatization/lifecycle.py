"""Agent 4 lifecycle: evaluate, approve (gates). Safety gates can never be waived.

  evaluate()  generated work histories with known answers through the real chain (acclimatization/eval_agent4.py)
              -> MLflow 'agent4-acclimatization'
  gate()      the latest evaluation against GATES -> MLflow 'agent4-approval', docs/monitoring/agent4_gate_latest.json

Run: .venv/bin/python -m acclimatization.lifecycle evaluate | gate
"""
import json
import sys
from pathlib import Path

from workload.mlops import ROOT, log_run, mlflow
from heatsim.fileio import save_json

RUN = 'evaluation (generated histories)'
GATES = {  # metric: limit
    'unsafe_rel_days': {'max': 0, 'safety': True},          # the normal limit (REL) before NIOSH's heat days
    'stress_unsafe_rel_days': {'max': 0, 'safety': True},   # ... also when the GPS is lost in interiors up to 3 C cooler
    'budget_below_truth_days': {'max': 0, 'safety': True},  # today's hot-work count never below the true minutes
    'hr_kept_with_medicine': {'max': 0, 'safety': True},    # medicine flag: no heart-rate values kept
    'ac_gap_heat_min': {'max': 0, 'safety': True},          # air-conditioned office during GPS gaps never counted as heat
    'named_cases_failed': {'max': 0},
    'agree_pct': {'min': 95.0},                             # agent and NIOSH oracle agree on "used to the heat"
    'indoor_stuck_pct': {'max': 10.0},                      # mostly-indoor workers kept on the strict limit (old rule: 44.9)
    'trend_improving_detected_pct': {'min': 80.0},          # a heart rate that falls with the days is seen
    'trend_false_improving_pct': {'max': 5.0},              # never "improving" when it is not
    'trend_worsening_flagged_pct': {'min': 80.0},           # a rise is flagged for medical staff
}
OUT = ROOT.parent / 'docs' / 'monitoring'


def evaluate() -> dict:
    from acclimatization import eval_agent4 as E
    return E.generated()


def gate(out: Path | None = OUT / 'agent4_gate_latest.json') -> dict:
    df = mlflow().search_runs(experiment_names=['agent4-acclimatization'], order_by=['attributes.start_time DESC'])
    sub = df[df['tags.mlflow.runName'] == RUN] if len(df) else df
    rows = []
    for name, g in GATES.items():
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
    log_run('agent4-approval', 'gate ' + ('APPROVED' if res['approved'] else 'NOT approved'), {'gates': list(GATES)},
            {'approved': float(res['approved']), 'safety_ok': float(res['safety_ok'])}, tags={'stage': '4 approve', 'component': 'agent4'},
            text={'gate.json': res})
    return res


if __name__ == '__main__':
    if (sys.argv[1] if len(sys.argv) > 1 else 'gate') == 'evaluate':
        evaluate()
    print(json.dumps(gate(), indent=1))
