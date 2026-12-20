"""Agent 1 lifecycle, stages 4-5 run together: monitor every day, re-evaluate and re-gate when data or models change.

  daily(site)     drift report (Evidently, own environment) on the site's last 24 h -> MLflow 'agent1-monitoring';
                  if drift is found or a model file changed since the last approval -> reevaluate()
  reevaluate()    the evaluations that run on this computer (detector on CHVG, pose on COCO, NIOSH decision accuracy,
                  workflow rule checker) -> MLflow, then the gate (mlops.gate) -> approved / not approved
  The activity models are re-tested on Kaggle (GPU): a model change is reported, the Kaggle run is started by hand.

Run: .venv/bin/python -m workload.lifecycle daily site-8f0a | reevaluate | gate
"""
import os
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from .mlops import ROOT, gate, log_run
from heatsim.fileio import save_json

MODELS = [ROOT / 'data' / 'models' / 'workload' / p for p in ('yolo11m.pt', 'activity-appearance.joblib', 'activity-pose.joblib')] + \
         [ROOT / 'workload' / 'vlm_models' / 'lora_final' / 'adapter_model.safetensors', ROOT / 'workload' / 'effort_models' / 'pose_speed.json',
          ROOT / 'workload' / 'effort_models' / 'wrist.json']
STATE = Path(os.environ.get('HEATSIM_DATA', ROOT / 'data')) / 'lifecycle_state.json'
OUT = ROOT.parent / 'docs' / 'monitoring'
REF_TRACES = ROOT.parent / 'docs' / 'agents' / 'agent1_eval_traces.json'


def model_hash() -> str:
    h = hashlib.sha256()
    for p in MODELS:
        if p.exists():
            h.update(p.name.encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:16]


def _state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def daily(site: str, hours: float = 24) -> dict:
    wl = ROOT / 'data' / 'analyses' / site / 'workload'
    out = OUT / site
    r = subprocess.run([str(ROOT / '.venv-monitor' / 'bin' / 'python'), str(ROOT / 'workload' / 'monitor_drift.py'), str(wl), str(REF_TRACES),
                        str(out), str(hours)], capture_output=True, text=True, timeout=1800)
    day = dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d')
    js = out / f'drift_{day}.json'
    summary = json.loads(js.read_text()) if js.exists() else {'status': 'error', 'error': r.stderr[-500:]}
    mh = model_hash()
    st = _state()
    changed = st.get('approved_model_hash') not in (None, mh)
    metrics = {'current_minutes': summary.get('current_minutes'), 'drifted_share': summary.get('drifted_share'),
               'drift': float(bool(summary.get('drift'))), 'model_changed': float(changed)}
    for c, v in (summary.get('current_means') or {}).items():
        if v is not None:
            metrics[f'mean_{c}'] = v
    log_run('agent1-monitoring', f'{site} {day}', {'site': site, 'hours': hours, 'model_hash': mh, 'status': summary.get('status')},
            metrics, [out / f'drift_{day}.html'], tags={'stage': '5 monitor', 'tool': 'Evidently'}, text={'drift.json': summary})
    res = {'site': site, 'drift': summary, 'model_changed': changed}
    if summary.get('drift') or changed:
        res['reevaluation'] = reevaluate(reason='drift' if summary.get('drift') else 'model changed')
    return res


def reevaluate(reason: str = 'manual') -> dict:
    from . import eval_agent1 as E, eval_pose, eval_yolo
    eval_yolo.main(['yolo11m.pt'])
    eval_pose.main(None)
    a = E.decision_accuracy()
    for ds, methods in a['datasets'].items():
        for k, v in methods.items():
            log_run('agent1-decision', f'{ds.split("_")[0]}: {k.split(" (")[0]}', {'dataset': ds, 'm_source': k, 'reason': reason},
                    {kk: vv for kk, vv in v.items() if isinstance(vv, (int, float)) and kk != 'judgements'} | {'m_mape': v['m_mape_pct'] / 100},
                    tags={'stage': '2-3 re-evaluation', 'component': 'decision'})
    items = json.loads(REF_TRACES.read_text())
    rc = E.score_verdicts(items, [{'rules': {k: {'verdict': 'pass' if v['ok'] else 'fail'} for k, v in E.check_trace(it['trace']).items()}}
                                  for it in items])
    log_run('agent1-workflow', 'rule checker (code) on 110 traces', {'traces': len(items), 'reason': reason},
            {'planted_error_catch_rate': rc['catch_rate'], 'clean_pass_rate': rc['clean_pass_rate'], 'rule_agreement': rc['rule_agreement']},
            tags={'stage': '2-3 re-evaluation', 'component': 'workflow'})
    g = gate(OUT / 'gate_latest.json')
    if g['approved']:
        st = _state()
        st.update(approved_model_hash=model_hash(), approved_at=dt.datetime.now().isoformat(timespec='seconds'))
        save_json(STATE, st)
    return {'reason': reason, 'approved': g['approved'], 'safety_ok': g['safety_ok']}


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'gate'
    if cmd == 'daily':
        print(json.dumps(daily(sys.argv[2]), indent=1, default=str))
    elif cmd == 'reevaluate':
        print(json.dumps(reevaluate(), indent=1))
    else:
        g = gate(OUT / 'gate_latest.json')
        if g['approved']:
            st = _state()
            st.update(approved_model_hash=model_hash(), approved_at=dt.datetime.now().isoformat(timespec='seconds'))
            save_json(STATE, st)
        print(json.dumps(g, indent=1))
