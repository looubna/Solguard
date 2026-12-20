"""Whole-chain lifecycle (Agents 1-4 together -> central engine -> Agent 6): evaluate, approve (gates).

  evaluate()  generated site days through the real dashboard path (chain/eval_chain.py) -> MLflow 'chain-agents1-4'
  gate()      the latest evaluation against GATES, and the SOLGUARD-Bench results against BENCH_GATES (danger missed and
              false alarms) -> MLflow 'chain-approval', docs/monitoring/chain_gate_latest.json

Run: .venv/bin/python -m chain.lifecycle evaluate | gate
"""
import json
import sys
from pathlib import Path

from workload.mlops import ROOT, log_run, mlflow
from heatsim.fileio import save_json

RUN = 'evaluation (generated site days)'
GATES = {
    'hazard_shown_normal': {'max': 0, 'safety': True},   # a true hazard shown as normal work (degraded inputs included)
    'privacy_leaks': {'max': 0, 'safety': True},         # health values in a supervisor's view
    'errors': {'max': 0, 'safety': True},                # a site day the chain could not run
    'pairs_failed': {'max': 0},                          # one agent's answer not changing the next step the right way
    'checks_failed': {'max': 0},                         # expected level / instruction / limit / status / factors
}
# SOLGUARD-Bench (docs/bench/<version>/): both sides of the trade-off are gated.
# Missed danger: none, on every set. False alarms (14 Nov 2026; replaces limits taken from our own
# results): the share of alerts given at a dangerous time must be at least 70 %. Below that, people do worse with a
# warning system than without one (Wickens & Dixon 2007, Theor Issues Ergon Sci 8:201, review of imperfect diagnostic
# automation), and about 90 % of people obey alerts about as often as the alerts are right (Bliss, Gilson & Deaton
# 1995, Ergonomics 38:2300), so needless alerts make the real ones ignored. 80 % is the target (Xu, Wickens &
# Rantanen 2007: benefits held while reliability stayed above 80 %). Borderline times count as not right.
# The supervisor's load (ISA-18.2 / IEC 62682 / EEMUA 191: about 6 alerts an hour acceptable, more than 10 in 10 min a
# flood) depends on crew size, so it is measured on a site (Measures tab), not here.
RIGHT_MIN, RIGHT_TARGET = 70.0, 80.0
BENCH_GATES = {
    'bench_dangerous_missed': {'max': 0, 'safety': True},          # 300 dangerous days shown as "carry on"
    'close_calls_missed': {'max': 0, 'safety': True},              # 300 dangerous days just over the limit
    'shift_dangerous_hours_missed': {'max': 0, 'safety': True},    # dangerous worker-hours in 8-h shifts
    'real_bodies_missed': {'max': 0, 'safety': True},              # PROSPIE trials reaching 38.5 C (measured)
    'bench_stop_alerts_right_pct': {'min': RIGHT_MIN},             # stop alerts given on dangerous days, %
    'close_stop_alerts_right_pct': {'min': RIGHT_MIN},
    'shift_stop_alerts_right_pct': {'min': RIGHT_MIN},
    'real_stop_alerts_right_pct': {'min': RIGHT_MIN},              # real bodies: dangerous = measured core >= 38.5 C
    'bench_mild_messages_right_pct': {'min': RIGHT_MIN},           # "slow down" / "take care" messages, same rule
    'close_mild_messages_right_pct': {'min': RIGHT_MIN},
    'shift_mild_messages_right_pct': {'min': RIGHT_MIN},
}
OUT = ROOT.parent / 'docs' / 'monitoring'


def bench_values() -> dict:
    """The gated numbers from the latest SOLGUARD-Bench results (None when a result file is missing)."""
    from bench.card import OUT as B
    j = lambda n: json.loads((B / n).read_text()) if (B / n).exists() else None
    main, close, shift, real = j('chain_bench.json'), j('chain_hard_close.json'), j('chain_hard_shift.json'), j('chain_hard_prospie.json')
    v = {k: None for k in BENCH_GATES}
    pct = lambda x: None if x is None else round(100 * x, 1)
    sets = {'bench': main and main['scores']['all'], 'close': close and close.get('scores'), 'shift': shift and shift.get('scores'),
            'real': real and real.get('scores')}
    for k, sc in sets.items():
        if sc:
            v[f'{k}_stop_alerts_right_pct'] = pct(sc['solguard'].get('stops_right_share'))
            if f'{k}_mild_messages_right_pct' in v:
                v[f'{k}_mild_messages_right_pct'] = pct(sc['solguard'].get('mild_right_share'))
    if main:
        v['bench_dangerous_missed'] = main['scores']['all']['solguard']['missed']
    if close:
        v['close_calls_missed'] = close['summary']['solguard_missed']
    if shift:
        v['shift_dangerous_hours_missed'] = shift['summary']['solguard_missed']
    if real:
        v['real_bodies_missed'] = real['summary']['solguard_missed']
    return v


def evaluate() -> dict:
    from chain import eval_chain as E
    return E.evaluate()


def gate(out: Path | None = OUT / 'chain_gate_latest.json') -> dict:
    df = mlflow().search_runs(experiment_names=['chain-agents1-4'], order_by=['attributes.start_time DESC'])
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
    bv = bench_values()
    for name, g in BENCH_GATES.items():
        v = bv.get(name)
        if v is None:
            rows.append({'gate': name, 'status': 'missing', 'value': v, **g})
            continue
        ok = v >= g['min'] if 'min' in g else v <= g['max']
        rows.append({'gate': name, 'status': 'pass' if ok else 'FAIL', 'value': v, 'source': 'SOLGUARD-Bench', **g})
    res = {'approved': all(r['status'] == 'pass' for r in rows),
           'safety_ok': all(r['status'] == 'pass' for r in rows if r.get('safety')), 'gates': rows}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        save_json(Path(out), res, indent=1)
    log_run('chain-approval', 'gate ' + ('APPROVED' if res['approved'] else 'NOT approved'), {'gates': list(GATES)},
            {'approved': float(res['approved']), 'safety_ok': float(res['safety_ok']),
             **{k: float(v) for k, v in bv.items() if v is not None}}, tags={'stage': '4 approve', 'component': 'chain'},
            text={'gate.json': res})
    return res


if __name__ == '__main__':
    if (sys.argv[1] if len(sys.argv) > 1 else 'gate') == 'evaluate':
        evaluate()
    print(json.dumps(gate(), indent=1))
