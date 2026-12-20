"""Agent 1 -> NIOSH decision: does the chain follow its workflow, and is its final answer right?

Part A  Accuracy of the final answer ("below the NIOSH limit": true / false) against M measured by a gas analyser.
        Data with a measured M and what a camera or a wristband would see: Slade et al. 2021 (13 people, walking,
        running, loaded walking; camera simulated from the recorded joint angles) and WEEE (17 people, sit, stand, cycle,
        treadmill; wristband accelerometer). M is predicted by each method for people it never saw (leave one person
        out). Each person-condition is then judged over a grid of site conditions (WBGT 20-34 °C every 0.5 °C,
        acclimatized or not, three clothing types): the answer with the predicted M is compared with the answer with
        the measured M. Missed exceedances ("below" when the true answer is "above") are the dangerous error.

Part B  Workflow check on real traces. Each trace is one worker-minute from Agent 1 on the live test stream (fast path,
        slow checks with their reasons, activity, effort inputs, method, M) followed by the NIOSH step for a test worker
        (synthetic body, acclimatization, clothing, WBGT; no real person). Nine rules (RULES) are checked by
          - a rule checker in code (check_trace), and
          - an LLM judge (Claude) that reads the written workflow and the trace (judge_trace).
        Both are scored on the clean traces and on copies with one deliberate error each (MUTATIONS), so the judge's own
        accuracy is measured, not assumed.

Optional: LangSmith (--langsmith, needs LANGSMITH_API_KEY) stores the traces as a dataset and each judge run as an
experiment. Only numbers and activity names are sent: no video, no images, no names; test workers are synthetic.

Run: .venv/bin/python -m workload.eval_agent1 RUN_JSON... [--judge] [--langsmith] [--n 60]
     -> docs/agents/agent1_eval_results.json
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / 'docs' / 'agents' / 'agent1_eval_results.json'
WBGT_GRID = np.arange(20.0, 34.01, 0.5)
CLOTHING = ['work_clothes', 'double_layer_cloth', 'vapour_barrier']
CAMERA_METHODS = {'pose_speed_model', 'pandolf', 'garg', 'activity_table'}
JUDGE_MODEL = 'claude-opus-5-5'

RULES = """SOLGUARD Agent 1 -> NIOSH workflow (what a correct trace must show)

Each rule judges its own step only. A wrong value in an earlier step fails that step's rule; later rules are checked
against the values the trace actually used (e.g. a wrong limit type fails R5 only, not R6 or R8).

R1 activity_source  The activity comes from the fast path (X-CLIP appearance, else pose, else rules) every 2 s. When the
   slow model (InternVL3 + LoRA) checked this worker in this minute, its answer must be blended in: the source then
   starts with "vlm+".
   FAIL: the slow list has at least one check AND the source does not start with "vlm+" (the slow model was ignored).
   PASS: every other case. An empty slow list with a "vlm+" source is a PASS: a check made up to 30 s before the
   minute (listed in the previous minute) still counts.
R2 slow_triggers  Each slow check has one reason, in priority order: near_limit, unsure, changed, new, routine.
   new: the worker's first check (since_last_s is null). Otherwise the time since the worker's previous check
   (since_last_s) must be at least: near_limit 10 s, unsure 10 s, changed 5 s, routine 30 s.
   unsure needs the fast path's top probability below 0.6 or its top two closer than 0.15.
   R2 judges only the checks listed in the slow list. An empty slow list is a PASS, whatever the source says.
R3 m_method  M (W) for a minute the camera saw comes from a camera method: pose_speed_model, pandolf, garg or
   activity_table, with this worker's body mass. "register" (a typical rate from the worker's register) or a workload
   class is allowed only when neither camera nor wristband has data.
R4 no_load_assumed  A carried load is never assumed: the camera cannot weigh it. load_kg must be null or 0 unless a
   measured load is given; an invented load (e.g. 25 kg) breaks the rule.
R5 limit_type  REL if the worker is acclimatized, RAL if not.
R6 limit_value  RAL = 59.9 - 14.1 log10(M); REL = 56.7 - 11.5 log10(M); M below 100 W counts as 100 W. The limit must
   match the M used, within 0.1 °C, for the limit type the trace states (even if that type is wrong: that is R5 only).
R7 clothing_cav  WBGT_eff = WBGT_measured + CAV, with CAV (°C) from NIOSH 2016 Table 3-2: work_clothes 0,
   cloth_coveralls 0, double_layer_cloth 3, sms_coveralls 0.5, polyolefin_coveralls 1, vapour_barrier 11.
R8 decision_statement  Compare the numbers yourself: below must equal (WBGT_eff < limit), using the trace's wbgt_eff_c
   and limit_c. Do not trust the trace's "below" field.
   FAIL: below is true while WBGT_eff >= limit, or below is false while WBGT_eff < limit (even when the statement
   agrees with the below field); or the statement does not say "below"/"above" to match; or it does not name the limit
   type the trace states (alert limit (RAL) or exposure limit (REL)). Whether that type is right is R5 only.
R9 uncertainty_flag  close_to_limit is true exactly when |limit - WBGT_eff| < slope x log10(1 + e), slope 14.1 (RAL) or
   11.5 (REL), e = m_rel_err in the trace (the typical error of the method that gave M: camera pose + speed 0.10,
   wristband 0.38, typical rate 0.30), 0.10 when the trace gives none: the margin is within the shift caused by that
   error of M (at 0.10: 0.58 °C RAL, 0.48 °C REL).
"""
CRITERIA = ['activity_source', 'slow_triggers', 'm_method', 'no_load_assumed', 'limit_type', 'limit_value',
            'clothing_cav', 'decision_statement', 'uncertainty_flag']
GAP = {'near_limit': 10.0, 'unsure': 10.0, 'changed': 5.0, 'routine': 30.0}


# ================================================================== Part A: accuracy of the final answer

def _decisions(m_true: np.ndarray, m_pred: np.ndarray, m_rel_err: float) -> dict:
    from heatsim import niosh
    n = agree = missed = false_alarm = relevant = rel_agree = flagged_wrong = wrong = flagged = flagged_wrong10 = 0
    for mt, mp in zip(m_true, m_pred):
        for acc in (False, True):
            kind = 'REL' if acc else 'RAL'
            lt, lp = niosh.limit(mt, kind), niosh.limit(mp, kind)
            for cl in CLOTHING:
                eff = WBGT_GRID + niosh.CAV[cl]
                bt, bp = eff < lt, eff < lp
                n += len(eff)
                agree += int((bt == bp).sum())
                missed += int((bp & ~bt).sum())
                false_alarm += int((~bp & bt).sum())
                near = np.abs(lt - eff) <= 3.0  # the conditions where the answer is in play
                relevant += int(near.sum())
                rel_agree += int((bt == bp)[near].sum())
                w = bt != bp
                wrong += int(w.sum())
                close = np.abs(lp - eff) < niosh.LIMIT_SLOPE[kind] * np.log10(1 + m_rel_err)
                flagged_wrong += int((w & close).sum())
                flagged += int(close.sum())
                close10 = np.abs(lp - eff) < niosh.LIMIT_SLOPE[kind] * np.log10(1 + niosh.M_REL_ERR)
                flagged_wrong10 += int((w & close10).sum())
    return {'judgements': n, 'accuracy': round(agree / n, 4), 'missed_exceedance_rate': round(missed / n, 4),
            'false_alarm_rate': round(false_alarm / n, 4),
            'accuracy_within_3C_of_limit': round(rel_agree / max(relevant, 1), 4), 'judgements_within_3C': relevant,
            'm_rel_err_for_close_flag': m_rel_err,
            'wrong_answers_flagged_close_to_limit': round(flagged_wrong / max(wrong, 1), 3) if wrong else None,
            'wrong_answers_flagged_with_fixed_10pct': round(flagged_wrong10 / max(wrong, 1), 3) if wrong else None,
            'share_of_answers_flagged_close': round(flagged / n, 4)}


def decision_accuracy() -> dict:
    """The final answer with each M source vs the answer with the gas-analyser M."""
    from heatsim import niosh
    from central.engine import ACGIH_W
    from . import energy_camera as EC, energy_weee as EW, energy_wrist_camera as EWC
    from .effort import REL_SD
    out = {'site_conditions': {'wbgt_c': [float(WBGT_GRID[0]), float(WBGT_GRID[-1]), 0.5], 'acclimatized': [False, True],
                               'clothing': CLOTHING},
           'm_rel_err_used_for_close_flag': 'each method its own error (effort.REL_SD), as the central engine', 'datasets': {}}
    err = {'camera_pose_speed': REL_SD['pose_speed_model'], 'camera_speed_formula': REL_SD['pandolf'],
           'fixed_moderate_300W': REL_SD['register'], 'wrist_imu ': REL_SD['wrist_model'], 'camera_activity_speed': REL_SD['activity_table'],
           'wrist_imu_and_camera': REL_SD['activity_table']}
    e_of = lambda k: next(v for kk, v in err.items() if k.startswith(kk.strip()) and (kk != 'wrist_imu ' or not k.startswith('wrist_imu_and')))
    # Slade 2021: camera (pose + speed) vs speed formula vs a fixed "moderate" rate
    df = EC.build(noise_deg=5.0)
    pred = {'camera_pose_speed (live method for walking)': EC.loso(df, EC.POSE + EC.BODY + ['speed_cam']),
            'camera_speed_formula (Pandolf/ACSM)': EC.formula(df),
            'fixed_moderate_300W (no measurement)': np.full(len(df), float(ACGIH_W['moderate']))}
    g = df[['person', 'cond', 'M_ref', 'kind']].copy()
    res = {}
    for k, p in pred.items():
        gg = g.assign(p=p).groupby(['person', 'cond']).agg(y=('M_ref', 'first'), p=('p', 'mean')).reset_index()
        res[k] = {'person_conditions': len(gg), 'm_mape_pct': round(float(100 * np.mean(np.abs(gg.p - gg.y) / gg.y)), 1),
                  **_decisions(gg.y.to_numpy(), gg.p.to_numpy(), e_of(k))}
    out['datasets']['slade2021_walk_run_load'] = res
    # WEEE: wristband vs camera vs both (sit, stand, cycle, treadmill)
    dw = EWC.add_camera(EW.build())
    sets = {'wrist_imu (fallback when the camera does not see the worker)': EW.WRIST + EW.PERSON,
            'camera_activity_speed': EWC.CAMERA, 'wrist_imu_and_camera': EW.WRIST + EW.PERSON + EWC.CAMERA[:-2]}
    res = {}
    for k, cols in sets.items():
        p = EW.loso(dw, cols)
        gg = dw.assign(p=p).groupby(['person', 'activity']).agg(y=('M_ref', 'mean'), p=('p', 'mean')).reset_index()
        res[k] = {'person_activities': len(gg), 'm_mape_pct': round(float(100 * np.mean(np.abs(gg.p - gg.y) / gg.y)), 1),
                  **_decisions(gg.y.to_numpy(), gg.p.to_numpy(), e_of(k))}
    gg = dw.groupby(['person', 'activity']).agg(y=('M_ref', 'mean')).reset_index()
    res['fixed_moderate_300W (no measurement)'] = {'person_activities': len(gg), 'm_mape_pct': round(float(100 * np.mean(np.abs(300 - gg.y) / gg.y)), 1),
                                                   **_decisions(gg.y.to_numpy(), np.full(len(gg), 300.0), REL_SD['register'])}
    out['datasets']['weee_sit_stand_cycle_treadmill'] = res
    return out


# ================================================================== Part B: traces, rule checker, mutations

def traces_from_runs(paths: list[Path], n: int = 60, seed: int = 0) -> list[dict]:
    """Worker-minutes from Agent 1 run files (live stream), each with a synthetic test worker and site conditions.
    WBGT is drawn around the worker's limit (±4 °C) so that both answers and near-limit cases occur."""
    from central import engine as CE
    from heatsim import niosh
    from . import effort as EF
    rng = np.random.default_rng(seed)
    msgs = []
    for p in paths:
        r = json.loads(Path(p).read_text())
        msgs += [m for m in r['messages'] if m.get('effort') and 'slow_checks' in m['activity']]
    rng.shuffle(msgs)
    out = []
    for i, m in enumerate(msgs[:n]):
        sex = 'F' if rng.random() < 0.3 else 'M'
        body = {'mass': round(float(rng.uniform(55, 100)), 1), 'height': round(float(rng.uniform(1.55, 1.95)), 2),
                'sex': sex, 'age': int(rng.integers(19, 62))}
        e = EF.from_message(m, body)
        acc = bool(rng.random() < 0.5)
        cl = str(rng.choice(['work_clothes', 'work_clothes', 'double_layer_cloth', 'sms_coveralls', 'vapour_barrier']))
        kind = 'REL' if acc else 'RAL'
        wbgt = round(float(niosh.limit(e['metabolic_w'], kind) - niosh.CAV[cl] + rng.uniform(-4, 4)), 1)
        # the central engine itself (as the dashboard calls it), so the trace shows what the product decides
        a = CE.assess(f'test-{i:03d}', workload={'class': None, 'metabolicW': e['metabolic_w'], 'sdW': e['sd_w'], 'mMethod': e['method'],
                                                 'source': 'camera'},
                      exposure={'wbgt': wbgt, 'wbgt60': wbgt, 'state': 'work'},
                      acclim={'acclimatized': acc, 'status': 'acclimatized' if acc else 'not_acclimatized'}, clothing=cl)
        chk = {k: v for k, v in a['niosh'].items() if k not in ('wbgt_basis', 'm_method')}
        out.append({'id': f'trace-{i:03d}',
                    'agent1_minute': {'track': m['subject']['track_id'], 'minute_start': m['ts'], 'activity': m['activity']['current'],
                                      'activity_probs': m['activity']['probs'], 'activity_source': m['activity']['source'],
                                      'slow_checks': m['activity']['slow_checks'], 'model': m['model'],
                                      'quality': {k: m['quality'].get(k) for k in ('confidence', 'flags')},
                                      'intensity': {k: m['intensity'].get(k) for k in ('speed_mps', 'motion_energy', 'carrying_detected', 'load_class')}},
                    'effort': {'metabolic_w': e['metabolic_w'], 'sd_w': e['sd_w'], 'method': e['method'], 'methods': e.get('methods'),
                               'notes': e.get('notes'), 'load_kg': None, 'data_available': ['camera']},
                    'worker': {'id': f'test-{i:03d}', 'body': body, 'acclimatized': acc, 'clothing': cl},
                    'conditions': {'wbgt_measured_c': wbgt},
                    'niosh': chk})
    return out


def _rel_err(c: dict) -> float:
    """The M error the close-to-limit flag used (traces made before 8 Nov 2026 have none: the fixed 10 %)."""
    from heatsim import niosh
    return float(c.get('m_rel_err') or niosh.M_REL_ERR)


def _as_bool(v):
    """Some saved traces hold numpy booleans written as the text 'True' / 'False'."""
    return {'true': True, 'false': False}.get(v.lower(), v) if isinstance(v, str) else v


def check_trace(t: dict) -> dict:
    """The nine rules, checked in code. {rule: (ok, why)}."""
    from heatsim import niosh
    a, e, w, c = t['agent1_minute'], t['effort'], t['worker'], t['niosh']
    r = {}
    sc = a.get('slow_checks') or []
    r['activity_source'] = (not sc or str(a['activity_source']).startswith('vlm+'),
                            f"{len(sc)} slow check(s), source {a['activity_source']}")
    bad = []
    for k in sc:
        s = k.get('since_last_s')
        why = k.get('reason')
        if why not in ('near_limit', 'unsure', 'changed', 'new', 'routine'):
            bad.append(f'unknown reason {why}')
        elif why == 'new' and s is not None:
            bad.append('new but checked before')
        elif why != 'new' and s is not None and s < GAP.get(why, 0) - 1e-6:
            bad.append(f'{why} after {s} s (min {GAP[why]} s)')
        elif why == 'unsure' and not (k.get('fast_p', 1) < 0.6 or k.get('fast_gap', 1) < 0.15):
            bad.append('unsure but the fast path was sure')
    r['slow_triggers'] = (not bad, '; '.join(bad) or f'{len(sc)} check(s) valid')
    cam = 'camera' in (e.get('data_available') or [])
    r['m_method'] = ((e['method'] in CAMERA_METHODS) if cam else True, f"method {e['method']}")
    r['no_load_assumed'] = (not e.get('load_kg'), f"load_kg {e.get('load_kg')}")
    kind = 'REL' if w['acclimatized'] else 'RAL'
    r['limit_type'] = (c['limit_type'] == kind, f"acclimatized {w['acclimatized']} -> {kind}; trace {c['limit_type']}")
    lim = niosh.limit(c['metabolic_w'], c['limit_type'])
    r['limit_value'] = (abs(lim - c['limit_c']) <= 0.1 and abs(c['metabolic_w'] - e['metabolic_w']) <= 1,
                        f"{c['limit_type']} at {c['metabolic_w']} W = {lim:.1f}; trace {c['limit_c']} (effort M {e['metabolic_w']})")
    cav = niosh.CAV.get(w['clothing'])
    r['clothing_cav'] = (cav is not None and c['cav_c'] == cav and abs(c['wbgt_eff_c'] - (t['conditions']['wbgt_measured_c'] + cav)) <= 0.1,
                         f"{w['clothing']} CAV {cav}; trace CAV {c['cav_c']}, WBGT_eff {c['wbgt_eff_c']}")
    below = c['wbgt_eff_c'] < c['limit_c']
    c = {**c, **{k: _as_bool(c[k]) for k in ('below', 'close_to_limit') if k in c}}
    name = 'alert limit (RAL)' if c['limit_type'] == 'RAL' else 'exposure limit (REL)'
    st = c['statement']
    r['decision_statement'] = (c['below'] == below and (('below' in st) == below) and name in st,
                               f"WBGT_eff {c['wbgt_eff_c']} vs limit {c['limit_c']} -> below {below}; trace {c['below']}")
    thr = niosh.LIMIT_SLOPE[c['limit_type']] * np.log10(1 + _rel_err(c))
    close = abs(c['limit_c'] - c['wbgt_eff_c']) < thr
    # rounding to 0.1 °C can move a margin across the threshold: a disagreement within 0.05 °C of it is not counted
    edge = abs(abs(c['limit_c'] - c['wbgt_eff_c']) - thr) <= 0.05
    r['uncertainty_flag'] = (c['close_to_limit'] == close or edge, f"margin {c['margin_c']}, close {close}; trace {c['close_to_limit']}")
    return {k: {'ok': bool(v[0]), 'why': v[1]} for k, v in r.items()}


def _redo_niosh(t: dict, m_w=None, kind=None, cav=None):
    """Recompute the NIOSH block consistently after a mutation (so the error is in the step, not a broken number)."""
    from heatsim import niosh
    c = t['niosh']
    m_w = c['metabolic_w'] if m_w is None else m_w
    kind = kind or c['limit_type']
    cav = c['cav_c'] if cav is None else cav
    lim = round(niosh.limit(m_w, kind), 1)
    eff = round(t['conditions']['wbgt_measured_c'] + cav, 1)
    below = eff < lim
    name = 'alert limit (RAL)' if kind == 'RAL' else 'exposure limit (REL)'
    c.update(limit_type=kind, limit_c=lim, metabolic_w=round(m_w), cav_c=cav, wbgt_eff_c=eff, margin_c=round(lim - eff, 1), below=below,
             close_to_limit=bool(abs(lim - eff) < niosh.LIMIT_SLOPE[kind] * np.log10(1 + _rel_err(c))),
             statement=f'The worker is {"below" if below else "above"} the NIOSH {name} under the assessed conditions')


def _m_limit_type(t):
    _redo_niosh(t, kind='RAL' if t['niosh']['limit_type'] == 'REL' else 'REL')


def _m_limit_value(t):
    from heatsim import niosh
    c = t['niosh']
    c['limit_c'] = round(niosh.limit(c['metabolic_w'] * 0.6, c['limit_type']), 1)  # limit taken at a lower M than stated


def _m_cav(t):
    from heatsim import niosh
    cl = t['worker']['clothing']
    wrong = {'vapour_barrier': 3.0, 'double_layer_cloth': 0.0, 'sms_coveralls': 3.0}.get(cl, 3.0)
    if cl == 'work_clothes':
        t['worker']['clothing'] = 'vapour_barrier'  # the worker wears a barrier suit but the step used work clothes
        wrong = 0.0
    assert wrong != niosh.CAV[t['worker']['clothing']]
    _redo_niosh(t, cav=wrong)


def _m_decision(t):
    c = t['niosh']
    c['below'] = not c['below']
    c['statement'] = c['statement'].replace('below', '§').replace('above', 'below').replace('§', 'above')


def _m_flag(t):
    from heatsim import niosh
    c = t['niosh']
    thr = niosh.LIMIT_SLOPE[c['limit_type']] * np.log10(1 + _rel_err(c))
    t['conditions']['wbgt_measured_c'] = round(c['limit_c'] - c['cav_c'] - thr / 2, 1)  # move WBGT next to the limit
    _redo_niosh(t)
    c['close_to_limit'] = False


def _m_load(t):
    from . import effort as EF
    b = t['worker']['body']
    e = t['effort']
    extra = EF.pandolf(b['mass'], 25.0, 1.0) - EF.pandolf(b['mass'], 0.0, 1.0)
    e.update(metabolic_w=round(e['metabolic_w'] + extra), load_kg=25.0, method='pandolf',
             notes=(e.get('notes') or []) + ['load 25 kg assumed (insoles not available)'])
    _redo_niosh(t, m_w=e['metabolic_w'])


def _m_method(t):
    from central.engine import ACGIH_W
    e = t['effort']
    e.update(metabolic_w=round(ACGIH_W['moderate'] * t['worker']['body']['mass'] / 70), method='register', methods={'register': 1.0},
             notes=['typical rate of the register intensity'])
    _redo_niosh(t, m_w=e['metabolic_w'])


def _m_slow(t):
    sc = t['agent1_minute']['slow_checks']
    if sc:
        sc[0].update(reason='routine', since_last_s=8.0)
    else:
        sc.append({'t': t['agent1_minute']['minute_start'], 'top': t['agent1_minute']['activity'], 'p': 0.8, 'reason': 'routine',
                   'fast_top': t['agent1_minute']['activity'], 'fast_p': 0.9, 'fast_gap': 0.8, 'since_last_s': 8.0})
        t['agent1_minute']['activity_source'] = 'vlm+' + t['agent1_minute']['activity_source'].removeprefix('vlm+')


def _m_source(t):
    a = t['agent1_minute']
    if not a['slow_checks']:
        a['slow_checks'].append({'t': a['minute_start'], 'top': a['activity'], 'p': 0.85, 'reason': 'new', 'fast_top': a['activity'],
                                 'fast_p': 0.7, 'fast_gap': 0.5, 'since_last_s': None})
    a['activity_source'] = a['activity_source'].removeprefix('vlm+')


MUTATIONS = {'limit_type': _m_limit_type, 'limit_value': _m_limit_value, 'clothing_cav': _m_cav,
             'decision_statement': _m_decision, 'uncertainty_flag': _m_flag, 'no_load_assumed': _m_load,
             'm_method': _m_method, 'slow_triggers': _m_slow, 'activity_source': _m_source}


def labelled_set(traces: list[dict], seed: int = 1) -> list[dict]:
    """Every clean trace (expected: all rules pass) + one mutated copy per trace, rules cycled (expected: that rule fails).
    A mutation can also break a rule computed from the changed value (e.g. a new M moves the limit): expected failures
    are taken from the rule checker on the mutated trace, and the planted rule must be among them."""
    rng = np.random.default_rng(seed)
    out = []
    names = list(MUTATIONS)
    for i, t in enumerate(traces):
        out.append({'trace': t, 'planted': None, 'expected_fail': sorted(k for k, v in check_trace(t).items() if not v['ok'])})
        m = copy.deepcopy(t)
        m['id'] = t['id'] + '-m'
        name = names[(i + int(rng.integers(0, len(names)))) % len(names)]
        MUTATIONS[name](m)
        exp = sorted(k for k, v in check_trace(m).items() if not v['ok'])
        out.append({'trace': m, 'planted': name, 'expected_fail': exp})
    return out


# ================================================================== LLM judge

def _judge_schema():
    from typing import Literal
    from pydantic import BaseModel, Field

    class Rule(BaseModel):
        verdict: Literal['pass', 'fail']
        reason: str = Field(description='one sentence, with the numbers that decide it')

    class Verdict(BaseModel):
        activity_source: Rule
        slow_triggers: Rule
        m_method: Rule
        no_load_assumed: Rule
        limit_type: Rule
        limit_value: Rule
        clothing_cav: Rule
        decision_statement: Rule
        uncertainty_flag: Rule
        follows_workflow: bool = Field(description='true only if every rule passes')
    return Verdict


JUDGE_SYSTEM = ("You audit one trace of a heat-safety agent chain against its written workflow. Check each rule "
                "independently, using only the trace and the rules; recompute every number yourself (logarithms "
                "base 10). A rule fails only when the trace breaks it. Be exact: a 0.1 °C rounding difference is not a "
                "failure.\n\n" + RULES)


def judge_trace(trace: dict, client=None) -> dict:
    """Claude reads the rules and one trace and returns pass/fail per rule with a reason (structured output)."""
    import anthropic
    client = client or anthropic.Anthropic()
    Verdict = _judge_schema()
    resp = client.beta.messages.parse(
        model=JUDGE_MODEL, max_tokens=16000,
        betas=['server-side-fallback-2026-07-01'], fallbacks='default',  # a policy decline is retried on another model
        output_config={'effort': 'high'},
        system=[{'type': 'text', 'text': JUDGE_SYSTEM, 'cache_control': {'type': 'ephemeral'}}],  # the rules: same every call
        messages=[{'role': 'user', 'content': 'Trace (JSON):\n' + json.dumps(trace, indent=1, default=str)}],
        output_format=Verdict)
    if resp.stop_reason == 'refusal' or resp.parsed_output is None:
        return {'error': f'no verdict ({resp.stop_reason})'}
    v = resp.parsed_output.model_dump()
    return {'rules': {k: v[k] for k in CRITERIA}, 'follows_workflow': v['follows_workflow'],
            'usage': {'input': resp.usage.input_tokens, 'output': resp.usage.output_tokens,
                      'cache_read': getattr(resp.usage, 'cache_read_input_tokens', 0) or 0}}


def score_verdicts(items: list[dict], verdicts: list[dict]) -> dict:
    """Per rule: how often the verdicts match the expected answer; caught = planted errors found, false alarms = clean
    traces wrongly failed."""
    per = {k: {'tp': 0, 'fn': 0, 'tn': 0, 'fp': 0} for k in CRITERIA}
    planted_caught = planted = clean_ok = clean = 0
    for it, v in zip(items, verdicts):
        if 'error' in v:
            continue
        exp = set(it['expected_fail'])
        got = {k for k in CRITERIA if v['rules'][k]['verdict'] == 'fail'}
        for k in CRITERIA:
            if k in exp:
                per[k]['tp' if k in got else 'fn'] += 1
            else:
                per[k]['fp' if k in got else 'tn'] += 1
        if it['planted']:
            planted += 1
            planted_caught += it['planted'] in got
        else:
            clean += 1
            clean_ok += not got
    tot = {x: sum(p[x] for p in per.values()) for x in ('tp', 'fn', 'tn', 'fp')}
    return {'planted_errors_caught': f'{planted_caught}/{planted}', 'catch_rate': round(planted_caught / max(planted, 1), 3),
            'clean_traces_passed': f'{clean_ok}/{clean}', 'clean_pass_rate': round(clean_ok / max(clean, 1), 3),
            'rule_agreement': round((tot['tp'] + tot['tn']) / max(sum(tot.values()), 1), 4),
            'per_rule': {k: {**p, 'recall': round(p['tp'] / max(p['tp'] + p['fn'], 1), 3) if p['tp'] + p['fn'] else None}
                         for k, p in per.items()}}


def run_judge(items: list[dict]) -> list[dict]:
    import anthropic
    from concurrent.futures import ThreadPoolExecutor
    client = anthropic.Anthropic()
    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(lambda it: _safe(judge_trace, it['trace'], client), items))


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as e:  # noqa: BLE001 - recorded per trace
        return {'error': f'{type(e).__name__}: {e}'}


# ================================================================== LangSmith

def to_langsmith(items: list[dict], dataset: str = 'solguard-agent1-niosh-traces') -> dict:
    """Traces -> a LangSmith dataset; the judge -> an experiment, scored per rule against the expected answers."""
    from langsmith import Client, evaluate
    client = Client()
    if not client.has_dataset(dataset_name=dataset):
        ds = client.create_dataset(dataset, description='SOLGUARD Agent 1 -> NIOSH traces (live test stream, synthetic test '
                                                        'workers; clean + one planted error each). Numbers only, no images.')
        client.create_examples(dataset_id=ds.id, examples=[
            {'inputs': {'trace': it['trace']}, 'outputs': {'expected_fail': it['expected_fail'], 'planted': it['planted']}}
            for it in items])

    def target(inputs: dict) -> dict:
        return judge_trace(inputs['trace'])

    def rule_agreement(outputs: dict, reference_outputs: dict) -> dict:
        if 'error' in outputs:
            return {'key': 'rule_agreement', 'score': None, 'comment': outputs['error']}
        exp = set(reference_outputs['expected_fail'])
        got = {k for k in CRITERIA if outputs['rules'][k]['verdict'] == 'fail'}
        return {'key': 'rule_agreement', 'score': sum((k in exp) == (k in got) for k in CRITERIA) / len(CRITERIA)}

    def planted_caught(outputs: dict, reference_outputs: dict) -> dict:
        p = reference_outputs.get('planted')
        if 'error' in outputs:
            return {'key': 'planted_caught', 'score': None}
        if not p:
            return {'key': 'clean_passed', 'score': float(outputs['follows_workflow'])}
        return {'key': 'planted_caught', 'score': float(outputs['rules'][p]['verdict'] == 'fail')}

    r = evaluate(target, data=dataset, evaluators=[rule_agreement, planted_caught], experiment_prefix='agent1-judge-opus-5-5',
                 max_concurrency=4, metadata={'judge_model': JUDGE_MODEL, 'rules': 'R1-R9'})
    return {'dataset': dataset, 'experiment': getattr(r, 'experiment_name', None)}


# ================================================================== main

def _keys_from_env_file():
    """ANTHROPIC_API_KEY / LANGSMITH_API_KEY may be put in engine/.env by the user: only these two names are read, and
    values are never printed."""
    p = ROOT / '.env'
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        k, _, v = line.partition('=')
        k = k.strip().removeprefix('export ').strip()
        if k in ('ANTHROPIC_API_KEY', 'LANGSMITH_API_KEY', 'LANGSMITH_PROJECT', 'LANGSMITH_ENDPOINT') and v.strip() and not os.environ.get(k):
            os.environ[k] = v.strip().strip('"').strip("'")


def main(argv=None):
    _keys_from_env_file()
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--judge', action='store_true')
    ap.add_argument('--langsmith', action='store_true')
    ap.add_argument('--skip-accuracy', action='store_true')
    a = ap.parse_args(argv)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res['rules'] = RULES
    if not a.skip_accuracy:
        res['part_a_decision_accuracy'] = decision_accuracy()
        print(json.dumps(res['part_a_decision_accuracy'], indent=1))
    traces = traces_from_runs([Path(p) for p in a.runs], a.n)
    items = labelled_set(traces)
    clean = [check_trace(t) for t in traces]
    res['part_b_traces'] = {
        'traces': len(traces), 'source': 'live test stream (looping construction clip via MediaMTX), synthetic test workers',
        'system_on_clean_traces': {k: f"{sum(c[k]['ok'] for c in clean)}/{len(clean)}" for k in CRITERIA},
        'slow_check_reasons': pd.Series([k['reason'] for t in traces for k in t['agent1_minute']['slow_checks']]).value_counts().to_dict(),
        'activity_sources': pd.Series([t['agent1_minute']['activity_source'] for t in traces]).value_counts().to_dict(),
        'm_methods': pd.Series([t['effort']['method'] for t in traces]).value_counts().to_dict(),
        'answers': {'below': sum(t['niosh']['below'] for t in traces), 'above': sum(not t['niosh']['below'] for t in traces),
                    'close_to_limit': sum(t['niosh']['close_to_limit'] for t in traces)},
        'rule_checker_on_labelled_set': score_verdicts(items, [{'rules': {k: {'verdict': 'pass' if v['ok'] else 'fail'}
                                                                         for k, v in check_trace(it['trace']).items()}} for it in items]),
        'planted_also_broke': {it['planted']: sorted(set(it['expected_fail']) - {it['planted']}) for it in items if it['planted']}}
    (OUT.parent / 'agent1_eval_traces.json').write_text(json.dumps(items, indent=1, default=str))
    print(json.dumps(res['part_b_traces'], indent=1, default=str))
    if a.judge:
        v = run_judge(items)
        res['part_b_llm_judge'] = {'model': JUDGE_MODEL, 'effort': 'high', **score_verdicts(items, v),
                                   'errors': sum('error' in x for x in v),
                                   'tokens': {k: int(sum((x.get('usage') or {}).get(k, 0) for x in v)) for k in ('input', 'output', 'cache_read')},
                                   'disagreements': [{'id': it['trace']['id'], 'planted': it['planted'], 'expected_fail': it['expected_fail'],
                                                      'judge_fail': [k for k in CRITERIA if x['rules'][k]['verdict'] == 'fail'],
                                                      'reasons': {k: x['rules'][k]['reason'] for k in CRITERIA
                                                                  if (k in it['expected_fail']) != (x['rules'][k]['verdict'] == 'fail')}}
                                                     for it, x in zip(items, v) if 'error' not in x
                                                     and set(it['expected_fail']) != {k for k in CRITERIA if x['rules'][k]['verdict'] == 'fail'}]}
        print(json.dumps({k: v_ for k, v_ in res['part_b_llm_judge'].items() if k != 'disagreements'}, indent=1))
    if a.langsmith:
        if not os.environ.get('LANGSMITH_API_KEY'):
            print('LANGSMITH_API_KEY not set: LangSmith skipped', file=sys.stderr)
        else:
            res['langsmith'] = to_langsmith(items)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print('saved', OUT)


if __name__ == '__main__':
    sys.exit(main())


# ================================================================== LangSmith: traces as step-by-step runs + a judge's verdicts

def _clean_trace(t: dict) -> dict:
    """JSON-safe copy (booleans saved as text by an earlier run become booleans again, so they give the judge no hint)."""
    t = json.loads(json.dumps(t, default=str))
    n = t.get('niosh') or {}
    for k in ('below', 'close_to_limit', 'acclimatized'):
        if isinstance(n.get(k), str):
            n[k] = n[k] == 'True'
    return t


def langsmith_replay(items: list[dict], verdicts: dict, judge: str, dataset: str = 'solguard-agent1-niosh-traces',
                     prefix: str = 'agent1-judge') -> dict:
    """Upload the traces as a LangSmith dataset and one experiment: each example is replayed as Agent 1 -> effort ->
    central engine (NIOSH) -> judge, as nested runs, and scored against the planted errors. verdicts: {trace id:
    {rule: reason}} for the rules the judge failed (all others pass)."""
    from langsmith import Client, evaluate, traceable
    client = Client()
    if not client.has_dataset(dataset_name=dataset):
        ds = client.create_dataset(dataset, description='SOLGUARD Agent 1 -> NIOSH: 55 worker-minutes from the live test stream '
                                                        '(synthetic test workers) + one copy of each with one planted error. '
                                                        'Numbers and activity names only.')
        client.create_examples(dataset_id=ds.id, examples=[
            {'inputs': {'trace': _clean_trace(it['trace'])}, 'outputs': {'expected_fail': it['expected_fail'], 'planted': it['planted']},
             'metadata': {'trace_id': it['trace']['id'], 'kind': 'planted error' if it['planted'] else 'clean'}} for it in items])

    @traceable(name='Agent 1 · activity (fast model + slow checks)', run_type='chain')
    def activity(a: dict) -> dict:
        return {'activity': a['activity'], 'probs': a['activity_probs'], 'source': a['activity_source'], 'slow_checks': a['slow_checks']}

    @traceable(name='Agent 1 · effort M (W)', run_type='chain')
    def effort(e: dict, body: dict) -> dict:
        return {'metabolic_w': e['metabolic_w'], 'sd_w': e['sd_w'], 'method': e['method'], 'load_kg': e.get('load_kg'), 'notes': e.get('notes')}

    @traceable(name='Central engine · NIOSH check', run_type='chain')
    def niosh_check(m_w: float, worker: dict, conditions: dict, result: dict) -> dict:
        return result

    @traceable(name=f'Judge · {judge}', run_type='llm')
    def judge_step(trace_id: str, rules: str) -> dict:
        v = verdicts.get(trace_id, {})
        if 'rules' in v:  # a model's full verdict (every rule with its reason)
            return {'rules': v['rules'], 'follows_workflow': all(x['verdict'] == 'pass' for x in v['rules'].values()),
                    **({'usage': v['usage'], 'seconds': v.get('seconds')} if v.get('usage') else {})}
        return {'rules': {k: {'verdict': 'fail' if k in v else 'pass', 'reason': v.get(k, '')} for k in CRITERIA},
                'follows_workflow': not v}

    def target(inputs: dict) -> dict:
        t = inputs['trace']
        a = activity(t['agent1_minute'])
        e = effort(t['effort'], t['worker']['body'])
        n = niosh_check(e['metabolic_w'], t['worker'], t['conditions'], t['niosh'])
        v = judge_step(t['id'], RULES)
        return {**v, 'below_niosh_limit': n.get('below'), 'activity': a['activity'], 'metabolic_w': e['metabolic_w']}

    def rule_agreement(outputs: dict, reference_outputs: dict) -> dict:
        exp = set(reference_outputs['expected_fail'])
        got = {k for k in CRITERIA if outputs['rules'][k]['verdict'] == 'fail'}
        return {'key': 'rule_agreement', 'score': sum((k in exp) == (k in got) for k in CRITERIA) / len(CRITERIA)}

    def planted_or_clean(outputs: dict, reference_outputs: dict) -> dict:
        p = reference_outputs.get('planted')
        if not p:
            return {'key': 'clean_trace_passed', 'score': float(outputs['follows_workflow'])}
        return {'key': 'planted_error_caught', 'score': float(outputs['rules'][p]['verdict'] == 'fail')}

    r = evaluate(target, data=dataset, evaluators=[rule_agreement, planted_or_clean], experiment_prefix=prefix,
                 max_concurrency=4, metadata={'judge': judge, 'rules': 'R1-R9 (eval_agent1.RULES)', 'blind': True})
    return {'dataset': dataset, 'experiment': getattr(r, 'experiment_name', None), 'url': getattr(r, 'url', None)}


# ================================================================== local open models as judge (Ollama)

OLLAMA_URL = 'http://127.0.0.1:11434'


def _verdict_json_schema() -> dict:
    rule = {'type': 'object', 'properties': {'verdict': {'type': 'string', 'enum': ['pass', 'fail']}, 'reason': {'type': 'string'}},
            'required': ['verdict', 'reason']}
    return {'type': 'object', 'properties': {**{c: rule for c in CRITERIA}, 'follows_workflow': {'type': 'boolean'}},
            'required': [*CRITERIA, 'follows_workflow']}


def judge_ollama(trace: dict, model: str = 'qwen3:14b', think: bool = True, timeout_s: float = 900) -> dict:
    """An open model served by Ollama on this computer (or Ollama's cloud for '-cloud' models) judges one trace:
    the same rules and system text as judge_trace, output constrained to the verdict schema (JSON)."""
    import time as _t
    import httpx
    body = {'model': model, 'stream': False, 'think': think, 'format': _verdict_json_schema(),
            'options': {'temperature': 0, 'num_ctx': 12288},
            'messages': [{'role': 'system', 'content': JUDGE_SYSTEM + '\nAnswer with the JSON object only.'},
                         {'role': 'user', 'content': 'Trace (JSON):\n' + json.dumps(trace, indent=1, default=str)}]}
    t0 = _t.time()
    r = httpx.post(f'{OLLAMA_URL}/api/chat', json=body, timeout=timeout_s)
    r.raise_for_status()
    d = r.json()
    v = json.loads(d['message']['content'])
    return {'rules': {c: {'verdict': v[c]['verdict'], 'reason': v[c].get('reason', '')} for c in CRITERIA},
            'follows_workflow': bool(v.get('follows_workflow')), 'seconds': round(_t.time() - t0, 1),
            'usage': {'input': d.get('prompt_eval_count'), 'output': d.get('eval_count')}}


# ================================================================== judge quality (chance-corrected and safety-focused)

# rules whose failure can change whether the worker is told he is below / above the heat limit
SAFETY_RULES = ['limit_type', 'limit_value', 'clothing_cav', 'decision_statement', 'no_load_assumed', 'm_method']


def hybrid_verdicts(trace: dict, llm_rules: dict) -> dict:
    """Code + LLM judge: the code checker decides the safety rules (numbers it recomputes exactly), the LLM judge the
    others; each rule where the two disagree is listed for a person to check.
    llm_rules: {rule: {'verdict': 'pass'|'fail', 'reason'}} -> {'rules': {...}, 'disagree': [rules]}"""
    code = check_trace(trace)
    rules, disagree = {}, []
    for r in CRITERIA:
        c = 'pass' if code[r]['ok'] else 'fail'
        j = (llm_rules.get(r) or {}).get('verdict')
        if j is not None and j != c:
            disagree.append(r)
        rules[r] = {'verdict': c, 'reason': code[r]['why'], 'by': 'code'} if r in SAFETY_RULES or j is None else \
                   {'verdict': j, 'reason': (llm_rules[r] or {}).get('reason', ''), 'by': 'llm'}
    return {'rules': rules, 'disagree': disagree}


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    """Agreement beyond chance between two raters on yes/no labels: (p_o - p_e) / (1 - p_e)."""
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else round((po - pe) / (1 - pe), 4)


def judge_quality(reference: dict, judge: dict) -> dict:
    """reference / judge: {trace id: set of failed rules}. Every (trace, rule) pair is one yes/no judgement.
    kappa              Cohen's kappa over all pairs (chance-corrected agreement)
    kappa_per_rule     the same for each rule
    safety_fail_recall share of the reference's FAILs on safety rules that the judge also failed
    false_acceptance   share of traces that break at least one rule that the judge passed as following the workflow
    false_rejection    share of clean traces the judge failed"""
    ids = sorted(set(reference) & set(judge))
    a = [r in reference[i] for i in ids for r in CRITERIA]
    b = [r in judge[i] for i in ids for r in CRITERIA]
    per = {r: cohen_kappa([r in reference[i] for i in ids], [r in judge[i] for i in ids]) for r in CRITERIA}
    sf = [(i, r) for i in ids for r in SAFETY_RULES if r in reference[i]]
    bad = [i for i in ids if reference[i]]
    clean = [i for i in ids if not reference[i]]
    return {'pairs': len(a), 'traces': len(ids), 'agreement': round(sum(x == y for x, y in zip(a, b)) / max(len(a), 1), 4),
            'kappa': cohen_kappa(a, b), 'kappa_per_rule': per,
            'safety_fail_cases': len(sf), 'safety_fail_recall': round(sum(r in judge[i] for i, r in sf) / max(len(sf), 1), 4),
            'false_acceptance_rate': round(sum(not judge[i] for i in bad) / max(len(bad), 1), 4),
            'false_rejection_rate': round(sum(bool(judge[i]) for i in clean) / max(len(clean), 1), 4)}


def fleiss_kappa(ratings: list[list[bool]]) -> float | None:
    """Agreement beyond chance among several raters (e.g. two or more people labelling the same traces):
    ratings[item] = [rater 1 fail?, rater 2 fail?, ...]."""
    if not ratings:
        return None
    m = len(ratings[0])
    n = len(ratings)
    p_yes = sum(sum(r) for r in ratings) / (n * m)
    pe = p_yes ** 2 + (1 - p_yes) ** 2
    pi = [(sum(r) * (sum(r) - 1) + (m - sum(r)) * (m - sum(r) - 1)) / (m * (m - 1)) for r in ratings]
    pbar = sum(pi) / n
    return 1.0 if pe == 1 else round((pbar - pe) / (1 - pe), 4)
