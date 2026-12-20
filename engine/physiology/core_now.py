"""Core temperature now, learned from measured core (PROSPIE), for the body-recovery check at the end of a break.

Why: ECTemp is made from heart rate alone, so at rest it falls as soon as heart rate falls, while the real core cools
slowly (0.02 C/min). A model trained on measured rectal core also sees the wrist skin temperature and the heart-rate
history: at the end of a break its typical error is 0.32 C against ECTemp's 0.39 C (docs/agents/agent3-lifecycle.md).

Model: XGBoost on the wristband features of the 15-min forecast (heat_model.WRIST: heart rate now / 10-min mean /
10-min slope / 30-min max, ECTemp and its 15-min slope, wrist skin and its slope; readings every 6 min, held), target
the measured core now. Wristband inputs only, so Agent 3 can run it without the site's weather.

Cut ("the core has cooled enough"): chosen on training people only by a rule fixed before the run (CUT_RULE). Judged
at the end of every rest that follows >= 5 min of work: the break is over when heart rate is back (Brouha) AND the
estimate is below the cut.

Validation: 10 folds grouped by person; settings tuned on 3 inner folds, cut chosen on the training people's rests.
Final model and cut: the same procedure on everyone. Saved to data/models/core_now/model.joblib.

Run: .venv/bin/python -m physiology.core_now   (about 4 min; MLflow 'agent3-physiology', run 'core-now model')
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from worker import heat_model as H

MODEL = Path(__file__).resolve().parents[1] / 'data' / 'models' / 'core_now' / 'model.joblib'
FEATURES = H.WRIST
CUTS = np.round(np.arange(37.50, 38.01, 0.05), 2)
SAFETY_WEIGHT = 3   # a wrong "recovered" (core still >= 38.0) costs as much as 3 breaks made longer for nothing
CUT_RULE = ('On the training people\'s rests, choose the cut that minimises 3 x (breaks called recovered while the '
            'measured core is >= 38.0 C) + (breaks made longer while the body had recovered); ties: the lower cut.')


def tune_rmse(X, y, groups) -> dict:
    best = None
    for p in H.GRID:
        pred = np.zeros(len(y))
        for tr, te in GroupKFold(3).split(X, y, groups):
            pred[te] = H.xgb(**p).fit(X[tr], y[tr]).predict(X[te])
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        if best is None or rmse < best[0]:
            best = (rmse, p)
    return best[1]


def rest_ends(x: pd.DataFrame) -> pd.DataFrame:
    """The last minute of every rest that follows >= 5 min of work, with the truth and the heart-rate check.
    x: heat_model.build rows (one per minute, readings every 6 min held) with 'est' (the core estimate)."""
    from physiology import agent as A3
    rows = []
    for trial, t in x.groupby('trial', sort=False):
        t = t.sort_values('minutes').reset_index(drop=True)
        rest = (t.work != 1).values
        for s in [i for i in range(5, len(t)) if rest[i] and not rest[i - 1] and (~rest[i - 5:i]).all()]:
            e = s
            while e + 1 < len(t) and rest[e + 1]:
                e += 1
            if e - s + 1 < 5:
                continue
            # the heart-rate check exactly as live, on the 6-min readings up to the end of the rest
            g = t.iloc[:e + 1]
            g = g[((g.minutes - g.minutes.iloc[0]).round().astype(int) % H.EVERY == 0) & g.hr.notna()]
            r = pd.DataFrame({'time': pd.Timestamp('2026-07-01') + pd.to_timedelta(g.minutes, unit='min'), 'hr': g.hr.values,
                              'move': np.where(g.work.values == 1, 'active', 'still')})
            b = A3.body_recovery(r, float(A3.HR_REST_ASSUMED), pd.Timestamp('2026-07-01') + pd.Timedelta(minutes=float(t.minutes[e])))
            rows.append({'trial': trial, 'pid': t.pid[0], 'core': float(t.core[e]), 'est': float(t.est[e]),
                         'rising': float(t.core[e] - t.core[max(e - 3, s)]) > 0.02, 'hr_ok': b['state'] == 'recovered',
                         'judged': b['state'] in ('recovered', 'not_yet')})
    r = pd.DataFrame(rows)
    r['not_recovered'] = (r.core >= 38.0) | r.rising
    return r


def score(r: pd.DataFrame, cut: float | None) -> dict:
    j = r[r.judged]
    said = j.hr_ok & (j.est < cut) if cut is not None else j.hr_ok
    return {'rests': int(len(r)), 'judged': int(len(j)), 'wrongRecoveredCore38': int((said & (j.core >= 38.0)).sum()),
            'wrongRecovered': int((said & j.not_recovered).sum()), 'lengthenedNeedlessly': int((~said & ~j.not_recovered).sum()),
            'hotRests': int((j.core >= 38.0).sum()), 'notRecovered': int(j.not_recovered.sum())}


def choose_cut(r: pd.DataFrame) -> float:
    cost = [(SAFETY_WEIGHT * s['wrongRecoveredCore38'] + s['lengthenedNeedlessly'], c) for c in CUTS for s in [score(r, c)]]
    return float(min(cost)[1])


def main():
    import joblib
    from workload.mlops import log_run
    d = H.load()
    x = H.build(d)
    X, y, g = x[FEATURES].values.astype(float), x.core.values, x.pid.values
    est, settings = np.zeros(len(x)), []
    folds = list(GroupKFold(10).split(X, y, g))
    for tr, te in folds:
        p = tune_rmse(X[tr], y[tr], g[tr])
        est[te] = H.xgb(**p).fit(X[tr], y[tr]).predict(X[te])
        settings.append(p)
    x['est'] = est
    ends = rest_ends(x)
    # the cut: chosen on the training people's rests of each fold, scored on the left-out people
    held_out, cuts = [], []
    for tr, te in folds:
        tr_p, te_p = set(x.pid.values[tr]), set(x.pid.values[te])
        c = choose_cut(ends[ends.pid.isin(tr_p)])
        cuts.append(c)
        part = ends[ends.pid.isin(te_p)].copy()
        part['cut'] = c
        held_out.append(part)
    ho = pd.concat(held_out)
    j = ho[ho.judged]
    said = j.hr_ok & (j.est < j.cut)
    model_score = {'rests': int(len(ho)), 'judged': int(len(j)), 'wrongRecoveredCore38': int((said & (j.core >= 38.0)).sum()),
                   'wrongRecovered': int((said & j.not_recovered).sum()), 'lengthenedNeedlessly': int((~said & ~j.not_recovered).sum()),
                   'hotRests': int((j.core >= 38.0).sum()), 'notRecovered': int(j.not_recovered.sum())}
    x['est'] = x.ect_now  # the same rests with ECTemp in place of the model (the live check before)
    ect = score(rest_ends(x), 38.0)
    hr_only = score(ends, None)
    rmse_end = float(np.sqrt(((ends.est - ends.core) ** 2).mean()))
    oof = ends.copy()  # every cut on the out-of-fold estimates: what a stricter or looser cut would cost
    tradeoff = {str(c): {k: v for k, v in score(oof, c).items() if k in ('wrongRecoveredCore38', 'wrongRecovered', 'lengthenedNeedlessly')}
                for c in CUTS}
    ends.to_csv(H.OUT.parent / 'agents' / 'agent3_rest_ends.csv', index=False)
    res = {'tradeoffOutOfFold': tradeoff, 'cutRule': CUT_RULE, 'cutsPerFold': cuts, 'settingsPerFold': settings,
           'estimateRmseAll': round(float(np.sqrt(np.mean((est - y) ** 2))), 3), 'estimateRmseRestEnd': round(rmse_end, 3),
           'heldOut': {'heart rate only (Brouha)': hr_only, 'heart rate + ECTemp < 38.0 (before)': ect,
                       'heart rate + core model < cut (new)': model_score}}
    # final model and cut on everyone, by the same procedure
    p = tune_rmse(X, y, g)
    final = H.xgb(**p).fit(X, y)
    x['est'] = est  # out-of-fold estimates for choosing the final cut (in-sample estimates would be too good)
    cut = choose_cut(rest_ends(x))
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'model': final, 'features': FEATURES, 'cutC': cut, 'settings': p, 'name': 'XGBoost core now (wristband)',
                 'validation': {'rmse': res['estimateRmseAll'], 'rmseRestEnd': res['estimateRmseRestEnd']},
                 'source': 'PROSPIE (Loughborough University), CC BY-NC 4.0'}, MODEL)
    res['final'] = {'settings': p, 'cutC': cut}
    out = H.OUT.parent / 'agents' / 'agent3_eval.json'
    prev = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**prev, 'coreNow': res}, indent=1, default=float))
    m = res['heldOut']['heart rate + core model < cut (new)']
    log_run('agent3-physiology', 'core-now model', {'features': FEATURES, 'cut_rule': CUT_RULE, 'final_cut': cut},
            {'core_now_rmse': res['estimateRmseAll'], 'core_now_rmse_rest_end': res['estimateRmseRestEnd'],
             'recovery_wrong_core38_new': m['wrongRecoveredCore38'], 'recovery_needless_new': m['lengthenedNeedlessly'],
             'recovery_wrong_core38_hr_only': hr_only['wrongRecoveredCore38'], 'recovery_needless_hr_only': hr_only['lengthenedNeedlessly']},
            tags={'stage': '2-3 evaluate', 'component': 'agent3'}, text={'core_now.json': res})
    print(json.dumps(res, indent=1, default=float))
    return res


if __name__ == '__main__':
    main()
