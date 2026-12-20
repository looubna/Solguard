"""Agent 2's hand-set thresholds: where each comes from, and how much the answers move when it is 50 % lower or higher.

Each threshold is changed alone (x0.5 and x1.5) and Agent 2 is scored again on the generated shifts of eval_agent2
(same shifts for every run). A threshold matters when the safety measure (rest counted that was not recovery) or the
rest counted moves; those get calibrated first (exposure/calibrate.py, on the site's own sure camera minutes).

Run: .venv/bin/python -m exposure.sensitivity  (logs to MLflow 'agent2-exposure', writes docs/agents/agent2_sensitivity.json)
"""
import json

import pandas as pd

from exposure import agent as A, eval_agent2 as E

# name: (where it comes from, how it is set in agent.py)
THRESHOLDS = {
    'ACTIVE_STEPS_PER_MIN': ('Tudor-Locke et al. 2018 (Br J Sports Med 52:776) cadence bands: 0 no movement, 1-19 incidental, '
                             '20-39 sporadic movement: 20 steps/min = the start of real movement', 'number'),
    'ACTIVE_SPEED_MPS': ('no published source: set above the drift of a still wrist GPS and below slow walking (about 0.8 m/s)',
                         'number'),
    'REST_MIN_CONF': ('no published source: the same 0.6 the live cameras use for "the fast model is unsure" (workload/live.py)',
                      'number'),
    'SHADE_COOL': ('no published source: half of the place in shadow (SOLWEIG shadow fraction)', 'number'),
    'HOLD_FIX': ('no published source: a wrist GPS fix is trusted for 10 min (longer gaps: position unknown)', 'minutes'),
    'ADEQUATE_MIN_FLOOR': ('Bröde & Kampmann 2019 (Ind Health 57:615): rest pauses of at least 5 min', 'number'),
    'REST_MAX_W': ('ACGIH TLV metabolic classes: rest about 115 W, light about 180 W (70 kg); above 200 W a minute is work. '
                   'Wrist effort has about 38 % error, so the line sits above "light"', 'number'),
    'MIN_RECOVERY_RUN': ('Bröde & Kampmann 2019: rest pauses of at least 5 min; 3 min is the shortest stretch counted', 'number'),
    'FRESH_FIX': ('no published source: a cool spot is proven by a GPS fix at most 2 min old', 'minutes'),
    'TOLERANCE': ('no published source: 90 % of the rest needed counts as done (minute steps at work/rest changes)', 'number'),
}
OTHER = {
    'NIOSH category 1 (25.6 °C WBGT)': 'NIOSH 2016 Criteria document, Table 8-1 / ACGIH TLV: below it no work/rest is needed',
    'EXPOSURE_RADIUS_M = 4 m (analysis_api)': 'GPS.gov: a phone GPS is usually within 4.9 m under open sky; a wrist GPS is '
                                              'no better. Not varied here (the generated heat has no edges finer than 40 m)',
    'COOLED_RADIUS_M = 8 m (analysis_api)': 'no published source: one marked point covers about a room or a container',
}
MEASURES = ['minute_state_accuracy', 'false_rested_minutes', 'rest_done_mae', 'unknown_share']


def run(n: int = 120, seed: int = 11) -> dict:
    shifts = E.test_set(n, seed)
    base = E.score(shifts)
    rows = []
    for name, (src, kind) in THRESHOLDS.items():
        old = getattr(A, name)
        for f in (0.5, 1.5):
            new = (pd.Timedelta(minutes=round(old.total_seconds() / 60 * f)) if kind == 'minutes'
                   else type(old)(round(old * f)) if isinstance(old, int) else round(old * f, 3))
            setattr(A, name, new)
            try:
                r = E.score(shifts)
            finally:
                setattr(A, name, old)
            rows.append({'threshold': name, 'factor': f, 'value': str(new), **{k: r[k] for k in MEASURES},
                         **{f'd_{k}': round(r[k] - base[k], 4) for k in MEASURES}})
    by = {}
    for name in THRESHOLDS:
        rr = [r for r in rows if r['threshold'] == name]
        by[name] = {'source': THRESHOLDS[name][0], 'value': str(getattr(A, name)),
                    'max_change_rest_min': max(abs(r['d_rest_done_mae']) for r in rr),
                    'max_change_accuracy': max(abs(r['d_minute_state_accuracy']) for r in rr),
                    'false_rested_minutes_max': max(r['false_rested_minutes'] for r in rr),
                    'max_change_unknown_share': max(abs(r['d_unknown_share']) for r in rr)}
    order = sorted(by, key=lambda k: (-by[k]['false_rested_minutes_max'], -by[k]['max_change_rest_min'], -by[k]['max_change_accuracy']))
    return {'baseline': base, 'runs': rows, 'by_threshold': by, 'priority': order, 'other_thresholds': OTHER}


def before_after(n: int = 200, seed: int = 7) -> dict:
    """The same generated shifts scored with the rules before the 9 Nov 2026 fix (any camera idle is rest, any roofed place
    is cool, no effort check, single cool minutes count, a held GPS position counts, the minute before work counts)."""
    shifts = E.test_set(n, seed)
    after = E.score(shifts)
    old = {'REST_MIN_CONF': 0.0, 'REST_MAX_W': float('inf'), 'MIN_RECOVERY_RUN': 1, 'FRESH_FIX': pd.Timedelta(hours=1),
           'TRIM_BEFORE_WORK': False}
    keep = {k: getattr(A, k) for k in old}
    h = E.site_heat()
    h.cooled = [E.BOXES[k] for k in ('cooled', 'room_hot', 'room_mild')]  # before: under a roof = sheltered = cool
    try:
        for k, v in old.items():
            setattr(A, k, v)
        before = E.score(shifts, h)
    finally:
        for k, v in keep.items():
            setattr(A, k, v)
    return {'before': before, 'after': after}


def main():
    from workload.mlops import ROOT, log_run
    res = run()
    res['before_after'] = before_after()
    out = ROOT.parent / 'docs' / 'agents' / 'agent2_sensitivity.json'
    out.write_text(json.dumps(res, indent=1, default=str))
    log_run('agent2-exposure', 'threshold sensitivity (x0.5, x1.5)', {'shifts': res['baseline']['shifts']},
            {f'{k}_false_rested_max': v['false_rested_minutes_max'] for k, v in res['by_threshold'].items()}
            | {f'{k}_rest_change_max': v['max_change_rest_min'] for k, v in res['by_threshold'].items()},
            tags={'stage': '2-3 evaluate', 'component': 'agent2'}, text={'sensitivity.json': res})
    for k in res['priority']:
        v = res['by_threshold'][k]
        print(f"{k:22s} false rested max {v['false_rested_minutes_max']:4d}  rest change {v['max_change_rest_min']:5.2f} min  "
              f"accuracy change {v['max_change_accuracy']:.4f}  unknown change {v['max_change_unknown_share']:.4f}")
    return res


if __name__ == '__main__':
    main()
