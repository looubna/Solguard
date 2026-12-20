"""Mixed design: readings every 1 min, stop-work confirmed over a longer window. Better than the live 6-min setup?
(PROSPIE, people left out)

Readings every 1 min (the wristband records each minute and sends in batches). A 15-min forecast at least m over the
stop line, or ECTemp >= 38.5 C, stops work at once; a forecast less than m over it gives "slow down" and stops work only
when it has stayed over for W minutes. m and W are chosen together on the training people of each fold (the
lowest stop-work false alarms per hour among the pairs that keep every hot trial warned that the one-reading rule warned
and stop-work caught within 1 trial of it), and scored on the left-out people. The end-of-break check uses the 1-min
readings (cadence_study.py).

DECISION (fixed before the run): adopt it if, against the live 6-min setup on left-out people, it is no worse on any
safety measure (hot trials warned, stop-work caught, stop-work "for nothing" per hour, wrong "recovered" with core
>= 38) and better on at least one of: median stop-work lead, stop-work false alarms per hour, wrong "recovered".

Run: .venv/bin/python -m physiology.mixed_study   (about 6 min; needs docs/agents/agent3_cadence_study.json;
MLflow 'agent3-physiology', run 'mixed 1-min readings, longer confirmation')
"""
import json

import numpy as np
from sklearn.model_selection import GroupKFold

from physiology import cadence_study as CS, eval_agent3 as E
from worker import heat_model as H, psi_vs_forecast as P

OUT = H.OUT.parent / 'agents' / 'agent3_mixed_study.json'
WINDOWS = [2, 3, 4, 5, 6]   # minutes the forecast must stay over the line (readings every minute)
DECISION = __doc__.split('DECISION (fixed before the run): ')[1].split('\n\nRun:')[0].replace('\n', ' ')


def pick(arrs: list[dict]) -> tuple[float, int]:
    live = E._score([(a, 0.0) for a in arrs])
    cand = [(sc['falsePerHour'], m, w) for m in E.MARGINS[1:] for w in WINDOWS
            for sc in [E._score([(a, m, w) for a in arrs])] if E._ok(sc, live)]
    return (min(cand)[1], min(cand)[2]) if cand else (0.0, 1)


def main():
    from workload.mlops import log_run
    prev = json.loads(CS.OUT.read_text())
    six, one = prev['6min'], prev['1min']
    d = H.load()
    with CS.interval(1):
        x = H.build(d, every=1)
        x['fc'], x['thr'] = P.oof_forecast(x, H.FEATURE_SETS['wristband+site'])
        arrs = E._trial_arrays(x)
        pids = np.array([a['pid'] for a in arrs])
        held, chosen = [], []
        for tr, te in GroupKFold(10).split(arrs, groups=pids):
            m, w = pick([arrs[i] for i in tr])
            chosen.append({'margin': m, 'windowMin': w})
            held += [(arrs[i], m, w) for i in te]
        mixed = E._score(held)
        final_m, final_w = pick(arrs)
    a, b = mixed, six['stopWork']
    ra, rb = one['recovery'], six['recovery']
    no_worse = {'warned': a['warnedCaught'] >= b['warnedCaught'], 'stopCaught': a['caught'] >= b['caught'],
                'forNothing': a['forNothingPerHour'] <= b['forNothingPerHour'],
                'wrongRecovered': ra['wrongRecoveredCore38'] <= rb['wrongRecoveredCore38']}
    better = {'stopLead': (a['medianLeadMin'] or 0) > (b['medianLeadMin'] or 0), 'falseAlarms': a['falsePerHour'] < b['falsePerHour'],
              'wrongRecovered': ra['wrongRecoveredCore38'] < rb['wrongRecoveredCore38']}
    res = {'decisionRule': DECISION, 'chosenPerFold': chosen, 'final': {'margin': final_m, 'windowMin': final_w},
           'mixed1min': {'stopWork': mixed, 'recovery': ra}, 'live6min': {'stopWork': b, 'recovery': rb},
           'oneMinNextReading': {'stopWork': one['stopWork']},
           'decision': {'noWorse': no_worse, 'better': better, 'adopt': all(no_worse.values()) and any(better.values())}}
    OUT.write_text(json.dumps(res, indent=1, default=float))
    log_run('agent3-physiology', 'mixed 1-min readings, longer confirmation', {'decision': DECISION, 'windows': WINDOWS},
            {'mixed.warned_caught': a['warnedCaught'], 'mixed.stop_caught': a['caught'], 'mixed.stop_median_lead': a['medianLeadMin'],
             'mixed.false_per_h': a['falsePerHour'], 'mixed.for_nothing_per_h': a['forNothingPerHour'],
             'mixed.final_margin': final_m, 'mixed.final_window_min': final_w, 'mixed.adopt': float(res['decision']['adopt'])},
            tags={'stage': '2-3 evaluate', 'component': 'agent3'}, text={'mixed_study.json': res})
    print(json.dumps(res, indent=1, default=float))
    return res


if __name__ == '__main__':
    main()
