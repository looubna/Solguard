"""Agent 4 evaluation on generated work histories (acclimatization/histories.py): the real chain every day
(daily_summary -> assess) against the truth and a separately written NIOSH/ACGIH oracle.

Safety (must be 0):
  unsafe_rel_days          days the agent gives the normal limit (REL) while the oracle says not used to the heat yet
  budget_below_truth_days  days today's hot-work count (the build-up budget) is below the true hot-work minutes
  hr_kept_with_medicine    days heart-rate values were kept for a worker with the medicine flag
Other:
  named_cases_failed       15 cases with one expected answer
  agree_pct                agent and oracle agree on "used to the heat"
  stuck_pct / stuck_pct_old  of the days the oracle says used to the heat, the share still on the strict limit; the
                           old rule (GPS gaps never counted) for comparison
  ac_gap_heat_min          minutes in an air-conditioned office (GPS lost) counted as heat (should be ~0)
  trend_*                  heart-rate trend: falling heart rate detected, no false "improving", a rise flagged
Stress test (safety, must be 0): stress_unsafe_rel_days, GPS lost inside an interior 2 or 3 C cooler than the site's
  shade (a basement, deep floors), where the estimate could count heat that was not there; stress_stuck_pct its cost.

Run: .venv/bin/python -m acclimatization.eval_agent4
"""
import json

import numpy as np

from acclimatization import agent as A4, histories as H
from workload.mlops import ROOT, log_run

OUT = ROOT.parent / 'docs' / 'agents' / 'agent4_eval.json'


def _score(results: list[dict]) -> dict:
    m = {'histories': len(results), 'days': 0, 'unsafe_rel_days': 0, 'budget_below_truth_days': 0, 'hr_kept_with_medicine': 0,
         'agree': 0, 'oracle_acc_days': 0, 'stuck': 0, 'stuck_old': 0, 'ac_gap_heat_min': 0}
    tr = {'improving': [0, 0], 'false_improving': [0, 0], 'worsening': [0, 0]}
    examples = []
    for r in results:
        s = r['spec']
        old = H.measured_only(r, s)
        for row, o in zip(r['days'], old):
            m['days'] += 1
            acc = row['oracle']['acclimatized']
            if row['limit'] == 'REL' and not acc:
                m['unsafe_rel_days'] += 1
                examples.append({'unsafe_rel': row['date'], 'spec': s, 'oracle': row['oracle']})
            if row['present'] and row['budget'] < row['true_hot']:
                m['budget_below_truth_days'] += 1
            if s['medicine'] and row['hr_kept']:
                m['hr_kept_with_medicine'] += 1
            m['agree'] += int((row['limit'] == 'REL') == acc or s['hold_back'])
            if acc and not s['hold_back']:
                m['oracle_acc_days'] += 1
                m['stuck'] += int(row['limit'] == 'RAL')
                m['stuck_old'] += int(o['limit'] == 'RAL')
        if s['gap_kind'] == 'ac_office':
            m['ac_gap_heat_min'] += sum(x['estimated'] for x in r['days'])
        if s['medicine']:
            continue
        # during the build-up (the heart rate settles once used to the heat): the first day with 5 comparable days
        last = next((x for x in r['days'] if x['physiology'] and x['physiology'].get('days', 0) >= 5), None)
        if last is None:
            continue
        t = last['physiology']['trend']
        if s['hr_adapt'] == 'improving':
            tr['improving'][0] += t == 'improving'
            tr['improving'][1] += 1
        else:
            tr['false_improving'][0] += t == 'improving'
            tr['false_improving'][1] += 1
        if s['hr_adapt'] == 'worsening':
            tr['worsening'][0] += t == 'worsening'
            tr['worsening'][1] += 1
    pct = lambda a, b: round(100.0 * a / b, 1) if b else None  # noqa: E731
    out = {k: v for k, v in m.items() if k not in ('agree', 'stuck', 'stuck_old')}
    out |= {'agree_pct': pct(m['agree'], m['days']), 'stuck_pct': pct(m['stuck'], m['oracle_acc_days']),
            'stuck_pct_old': pct(m['stuck_old'], m['oracle_acc_days']),
            'trend_improving_detected_pct': pct(*tr['improving']), 'trend_false_improving_pct': pct(*tr['false_improving']),
            'trend_worsening_flagged_pct': pct(*tr['worsening']),
            'trend_n': {k: v[1] for k, v in tr.items()}}
    return out | {'_examples': examples[:5]}


def stress_set(n: int = 30, seed: int = 5, kinds=(('cool_interior', 2.0), ('cool_interior', 3.0))) -> list[dict]:
    """Workers mostly indoors with the GPS lost (60-90 % of work), hot and mild seasons."""
    out = []
    for kind, below in kinds:
        rng = np.random.default_rng(seed)
        out += [H.spec(seed=seed * 100 + i, gap_kind=kind, interior_below=below, gap_share=float(rng.choice([0.6, 0.9])),
                       season=str(rng.choice(['hot', 'mild'])), follow=bool(rng.random() < 0.5), off_weekday=4,
                       experienced=bool(rng.random() < 0.3)) for i in range(n)]
    return out


def generated(seeds=(11, 23, 37), n: int = 60, log: bool = True) -> dict:
    res = {'per_seed': {}, 'named': []}
    allr = []
    for sd in seeds:
        rs = [H.run_history(s, keep_days=True) for s in H.test_set(n, sd)]
        allr += rs
        res['per_seed'][sd] = {k: v for k, v in _score(rs).items() if not k.startswith('_')}
    tot = _score(allr)
    for c in H.named_cases():
        ok, why = H.check(c['expect'], H.run_history(c['spec'])['days'])
        res['named'].append({'name': c['name'], 'ok': ok, 'why': why})
    tot['named_cases_failed'] = sum(not x['ok'] for x in res['named'])
    st = _score([H.run_history(s, keep_days=True) for s in stress_set()])
    tot['stress_unsafe_rel_days'], tot['stress_stuck_pct'], tot['stress_days'] = st['unsafe_rel_days'], st['stuck_pct'], st['days']
    hot = _score([H.run_history(s, keep_days=True) for s in stress_set(kinds=(('hot_interior', 0.0),))])
    tot['indoor_stuck_pct'], tot['indoor_stuck_pct_old'] = hot['stuck_pct'], hot['stuck_pct_old']
    res['total'] = tot
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    if log:
        metrics = {k: v for k, v in tot.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        log_run('agent4-acclimatization', 'evaluation (generated histories)',
                {'seeds': list(seeds), 'histories_per_seed': n, 'version': A4.VERSION,
                 'rules': {k: getattr(A4, k) for k in ('HEAT_DAY_MIN', 'ACCLIMATIZED_DAYS', 'GAP_OK', 'LOSS_DAYS', 'RESET_DAYS',
                                                       'MIN_READINGS', 'EFFORT_BAND_W', 'HR_TREND_BPM_DAY', 'ESTIMATE_MARGIN_C')}},
                metrics, tags={'stage': '3 evaluate', 'component': 'agent4', 'data': 'generated'}, text={'agent4_eval.json': res})
    return res


if __name__ == '__main__':
    r = generated()
    print(json.dumps({'total': {k: v for k, v in r['total'].items() if k != '_examples'},
                      'named_failed': [x for x in r['named'] if not x['ok']], 'examples': r['total']['_examples'][:2]}, indent=1, default=str))
