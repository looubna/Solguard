"""Agent 2 lifecycle: evaluate, approve (gates), monitor every day, re-tune the site's thresholds.

  evaluate()     generated shifts with known answers (eval_agent2) + threshold sensitivity and before/after
                 (sensitivity) -> MLflow 'agent2-exposure'
  gate()         the latest evaluation against GATES -> approved / not approved -> MLflow 'agent2-approval';
                 a safety gate can never be waived
  daily(site)    the site's last day: unknown minutes, positions missing, weather measured or forecast, the forecast's
                 WBGT error, the thresholds in use -> MLflow 'agent2-monitoring'; alerts when one leaves its band;
                 re-tunes the site's thresholds (exposure/calibrate.py) when enough sure camera minutes exist

Run: .venv/bin/python -m exposure.lifecycle evaluate | gate | daily site-8f0a
"""
import json
import sys
from pathlib import Path

from workload.mlops import ROOT, log_run, mlflow
from heatsim.fileio import save_json

EVAL_RUN = 'evaluation (generated shifts)'
GATES = {
    'false_rested_minutes': {'max': 0, 'safety': True},       # rest counted that was not recovery
    'unobservable_rest_counted': {'max': 0, 'safety': True},  # rest counted that no sensor could confirm
    'minute_state_accuracy': {'min': 0.90},
    'rest_done_mae': {'max': 2.0},                             # minutes per hour
}
MONITOR = {  # daily band per site: outside it -> alert
    'unknown_share': {'max': 0.30},
    'position_known_pct': {'min': 80.0},
    'forecast_wbgt_rmse': {'max': 1.5},
}
OUT = ROOT.parent / 'docs' / 'monitoring'


def evaluate() -> dict:
    from exposure import eval_agent2, sensitivity
    return {'evaluation': eval_agent2.main(), 'sensitivity': sensitivity.main()['priority']}


def gate(out: Path | None = OUT / 'agent2_gate_latest.json') -> dict:
    df = mlflow().search_runs(experiment_names=['agent2-exposure'], order_by=['attributes.start_time DESC'])
    df = df[df['tags.mlflow.runName'] == EVAL_RUN] if len(df) else df
    rows = []
    for name, g in GATES.items():
        col = f'metrics.{name}'
        if not len(df) or col not in df:
            rows.append({'gate': name, 'status': 'missing', 'value': None, **g})
            continue
        v = float(df.iloc[0][col])
        ok = v >= g['min'] if 'min' in g else v <= g['max']
        rows.append({'gate': name, 'status': 'pass' if ok else 'FAIL', 'value': round(v, 4), 'run_id': df.iloc[0]['run_id'], **g})
    res = {'approved': all(r['status'] == 'pass' for r in rows),
           'safety_ok': all(r['status'] == 'pass' for r in rows if r.get('safety')), 'gates': rows}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        save_json(Path(out), res, indent=1)
    log_run('agent2-approval', 'gate ' + ('APPROVED' if res['approved'] else 'NOT approved'), {'gates': list(GATES)},
            {'approved': float(res['approved']), 'safety_ok': float(res['safety_ok'])}, tags={'stage': '4 approve'},
            text={'gate.json': res})
    return res


def daily(site: str) -> dict:
    import numpy as np
    from heatsim import analysis_api as A
    f = A.ROOT / site
    cal = A.calibrate_exposure(f)
    runs = A._exposure_run(f)
    q = [r['quality'] for r in runs.values()]
    fe = (q[0].get('forecast_err') or {}) if q else {}
    m = {'workers': len(runs),
         'unknown_share': round(1 - float(np.mean([x['activity_known_pct'] for x in q])) / 100, 3) if q else None,
         'position_known_pct': round(float(np.mean([x['position_known_pct'] for x in q])), 1) if q else None,
         'weather_measured_pct': round(float(np.mean([x.get('weather_measured_pct', 0) for x in q])), 1) if q else None,
         'forecast_wbgt_rmse': fe.get('rmse'), 'forecast_checked_hours': fe.get('hours', 0),
         'thresholds_tuned': len([k for k, v in cal['thresholds'].items() if 'cut' in v])}
    alerts = [k for k, b in MONITOR.items() if m.get(k) is not None and (m[k] > b['max'] if 'max' in b else m[k] < b['min'])]
    res = {'site': site, 'metrics': m, 'alerts': alerts, 'calibration': cal}
    log_run('agent2-monitoring', site, {'site': site}, {k: float(v) for k, v in m.items() if v is not None} | {'alerts': len(alerts)},
            tags={'stage': '5 monitor', 'component': 'agent2'}, text={'daily.json': res})
    (OUT / site).mkdir(parents=True, exist_ok=True)
    save_json((OUT / site / 'agent2_daily_latest.json'), res, indent=1, default=str)
    return res


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'gate'
    if cmd == 'evaluate':
        evaluate()
        print(json.dumps(gate(), indent=1))
    elif cmd == 'daily':
        print(json.dumps(daily(sys.argv[2]), indent=1, default=str))
    else:
        print(json.dumps(gate(), indent=1))
