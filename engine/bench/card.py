"""Report card: every approval number of today, with how many cases stand behind it and its margin of error.

Reads the stored results (docs/monitoring/*_gate_latest.json, docs/agents/*.json, MLflow); runs nothing again.
For each number:
  cases       how many independent cases it rests on. When the cases are not independent (minutes inside one shift,
              judgements of one person), the smaller count of whole units (shifts, people) is used: the honest one
  margin      95 % range (exact for rates, Poisson for rates per hour); for safety numbers with 0 failures, the highest
              failure rate still possible (95 % sure) and how many cases would be needed to claim below 1 %
  caveat      what the number does not show
Writes docs/bench/<version>/report_card.{json,md,html} and an MLflow run 'bench-report-card'.
"""
import datetime as dt
import html
import json
from pathlib import Path

from bench import VERSION
from bench import stats as S

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs'
OUT = DOCS / 'bench' / VERSION


def _json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def _gates(name: str) -> dict:
    g = _json(DOCS / 'monitoring' / name)
    return {r['gate']: r for r in g.get('gates', [])}


def _mlflow_metrics(exp: str, run: str) -> dict:
    try:
        from workload.mlops import mlflow
        df = mlflow().search_runs(experiment_names=[exp], order_by=['attributes.start_time DESC'])
        df = df[df['tags.mlflow.runName'].str.startswith(run)]
        r = df.iloc[0]
        return {c[8:]: float(r[c]) for c in df.columns if c.startswith('metrics.') and r[c] == r[c]}
    except Exception:  # noqa: BLE001 - no MLflow store: the card says the count is missing
        return {}


def zero(k: int, n: int, unit: str) -> dict:
    """A safety count that must be 0: k failures in n cases."""
    up = S.upper(k, n) if n else None
    return {'k': k, 'n': n, 'unit': unit, 'kind': 'zero', 'upper': up,
            'claim': (f'{k} failures in {n} {unit}: the true failure rate is below {100 * up:.1f} % (95 % sure)' if n else
                      'number of cases not stored: no claim possible'),
            'need_1pct': S.n_for_zero(0.01)}


def rate(k: int, n: int, unit: str) -> dict:
    lo, hi = S.rate_interval(k, n)
    return {'k': k, 'n': n, 'unit': unit, 'kind': 'rate', 'lo': lo, 'hi': hi,
            'claim': f'{k} of {n} {unit} = {100 * k / n:.1f} %, 95 % range {100 * lo:.1f} - {100 * hi:.1f} %'}


def rate_p(p: float, n: int, unit: str, note: str = '') -> dict:
    """Only the rate is stored, over linked cases: the range counts whole units (shifts, person-conditions) as n."""
    lo, hi = S.wilson(p, n)
    return {'p': p, 'n': n, 'unit': unit, 'kind': 'rate', 'lo': lo, 'hi': hi,
            'claim': f'{100 * p:.1f} %, 95 % range {100 * lo:.1f} - {100 * hi:.1f} % counting {n} {unit} as the cases{note}'}


def none(why: str) -> dict:
    return {'kind': 'none', 'claim': f'no margin of error yet: {why}'}


def entries() -> list[dict]:
    rows = []

    def add(part, name, gate: dict | None, margin: dict, caveat: str, value: str | None = None):
        g = gate or {}
        limit = f"<= {g['max']}" if 'max' in g else f">= {g['min']}" if 'min' in g else ''
        rows.append({'part': part, 'name': name, 'gate': g.get('gate'), 'value': value if value is not None else g.get('value'),
                     'limit': limit, 'min': g.get('min'), 'max': g.get('max'), 'status': g.get('status', 'info'),
                     'safety': bool(g.get('safety')), 'margin': margin,
                     'caveat': caveat})

    # ---------------------------------------------------------------- Agent 1 (camera)
    g1 = _gates('gate_latest.json')
    det = _mlflow_metrics('agent1-detector', 'yolo11m')
    n_p = 4674  # persons in CHVG (eval_yolo.py, docs/agents: 1,699 images, 4,674 persons)
    rec = det.get('person_recall', g1.get('detector.person_recall', {}).get('value'))
    add('Agent 1 camera', 'Finds people in construction photos (recall)', g1.get('detector.person_recall'),
        rate(round(rec * n_p), n_p, 'people') if rec else none('recall not stored'),
        'Public photos (CHVG), not our sites; people in the same photo are not independent, so the range is a bit too narrow.')
    pz = _json(ROOT / 'engine' / 'data' / 'eval' / 'coco' / 'rtmpose_results.json')
    add('Agent 1 camera', 'Body points (pose AP on COCO)', g1.get('pose.keypoint_AP'),
        {'kind': 'bootstrap', 'lo': pz['kp_AP_range95'][0], 'hi': pz['kp_AP_range95'][1],
         'claim': f"{pz['images']:,} images, {pz['people']:,} people; 95 % range {pz['kp_AP_range95'][0]:.3f} - {pz['kp_AP_range95'][1]:.3f} "
                  'by re-drawing the images 200 times'} if pz.get('kp_AP_range95') else
        none('the per-image matches were not kept; re-run .venv/bin/python -m workload.eval_pose (a few minutes) to get the range'),
        'General photos, not construction sites.')
    vlm = _json(DOCS / 'agents' / 'vlm_comparison.json')
    folds = [v['lora'] for v in vlm.get('paired', {}).get('per_fold', {}).values()]
    add('Agent 1 camera', 'Recognises activities (macro-F1, video sources never seen)', g1.get('activity.macro_f1_unseen_sources'),
        {'kind': 'spread', 'claim': f'3,157 windows in 5 groups of video sources; accuracy per group {min(folds):.2f} - {max(folds):.2f}'
         if folds else 'per-group results not stored'},
        'Public videos (SARD, VTT, ...), not labelled site video yet. Groups differ a lot: the score depends on the video source.')
    ps = (_json(DOCS / 'agents' / 'energy_camera_results.json').get('by_noise', {}).get('5_deg', {}).get('methods', {})
          .get('PS_pose_speed', {}))
    if ps.get('per_person_mae_w'):
        per = list(ps['per_person_mae_w'].values())
        lo, hi = S.bootstrap(per, lambda xs: sum(xs) / len(xs))
        k = ps['mape_pct'] / ps['mae_w']  # watts -> percent at this data's typical effort
        m = {'kind': 'bootstrap', 'lo': lo, 'hi': hi,
             'claim': f"average error {ps['mae_w']} W ({ps['mape_pct']} %), 95 % range {lo:.0f} - {hi:.0f} W (about {k * lo:.1f} - "
                      f"{k * hi:.1f} %) by re-drawing the {len(per)} people; worst person {max(per):.0f} W"}
    else:
        m = none('per-person errors not stored')
    add('Agent 1 camera', 'Effort error when walking (MAPE)', g1.get('effort.mape_walking'), m,
        'Lab data (Slade 2021, 13 people, gas analyser), leave one person out; all walking / running / carrying conditions.')
    d1 = _json(DOCS / 'agents' / 'agent1_eval_results.json').get('part_a_decision_accuracy', {}).get('datasets', {})
    cam = d1.get('slade2021_walk_run_load', {}).get('camera_pose_speed (live method for walking)', {})
    if cam:
        m = rate_p(cam['missed_exceedance_rate'], cam['person_conditions'], 'person-conditions',
                   f" (the {cam['judgements']:,} judgements come from {cam['person_conditions']} person-conditions of 13 people, "
                   'so they are not independent)')
    else:
        m = none('decision results not stored')
    add('Agent 1 camera', 'Says "below the limit" when the worker is above it (missed exceedance)', g1.get('decision.missed_exceedance_rate'), m,
        'Simple methods on the same data: walking formula alone 8.3 %, fixed 300 W 7.8 %. Lab walking only.')
    add('Agent 1 camera', 'Checking code catches planted mistakes', g1.get('workflow.planted_errors_caught'),
        zero(0, 55, 'planted mistakes'),
        'The mistakes were planted by the same author who wrote the checks (not independent).')
    add('Agent 1 camera', 'AI grader agrees with the checking code (kappa)', g1.get('judge.kappa'),
        none('compared with the checking code on 110 traces, never with people (the two human answer files are empty)'),
        'Same author for rules, mistakes and answers. Needs 2 people labelling (plan step 4).')
    pb = _json(DOCS / 'agents' / 'agent1_eval_results.json').get('part_b_traces', {}).get('rule_checker_on_labelled_set', {})
    n_bad = int(str(pb.get('planted_errors_caught', '0/0')).split('/')[1])  # traces with a planted broken rule
    fa = (g1.get('judge.false_acceptance_rate') or {}).get('value')
    add('Agent 1 camera', 'AI grader never accepts a safety failure', g1.get('judge.false_acceptance_rate'),
        zero(round(fa * n_bad), n_bad, 'traces with a broken rule') if fa is not None and n_bad else none('number of broken traces not stored'),
        'Measured against the checking code, not people; the broken rules were planted by the same author.')

    # ---------------------------------------------------------------- strain model + Agent 3
    g3 = _gates('agent3_gate_latest.json')
    a3 = _json(DOCS / 'agents' / 'agent3_eval.json')
    gen = a3.get('generated', {})
    seed = gen.get('total') or {}
    note3 = (f"{seed.get('shifts', 0)} generated shifts from {len(gen.get('seeds', []))} seeds; each seed draws different shifts "
             '(kind, faults, length, heart-rate level).')
    add('Body signals (Agent 3)', 'Stop-work from motion spikes alone', g3.get('artefact_only_stop'),
        zero(seed.get('artefact_only_stop', 0), seed.get('artefact_shifts', 0), 'shifts with motion spikes'), note3)
    add('Body signals (Agent 3)', 'Poor signal shown as "normal"', g3.get('poor_signal_shown_normal'),
        zero(seed.get('poor_signal_shown_normal', 0), seed.get('poor_signal_shifts', 0), 'shifts with a poor signal'), note3)
    ns = seed.get('strain_shifts', 0)
    add('Body signals (Agent 3)', 'Heat strain caught (generated shifts)', g3.get('strain_caught_pct'),
        rate(round(seed.get('strain_caught_pct', 0) / 100 * ns), ns, 'strain shifts') if ns else none('not stored'), note3)
    ts = a3.get('prospie', {}).get('twoStep', {}).get('twoStep', {})
    if ts:
        hours = ts['forNothing'] / ts['forNothingPerHour'] if ts.get('forNothingPerHour') else 0
        events = round(ts['falsePerHour'] * hours)
        lo, hi = S.count_interval(events, hours)
        add('Body-heat model', 'Hot trials warned in time (yellow or orange)', g3.get('two_step.warned_caught_pct'),
            rate(ts['warnedCaught'], ts['eventTrials'], 'hot trials'), 'PROSPIE lab trials (40 people), tested on people left out.')
        add('Body-heat model', 'Hot trials where stop-work came in time', g3.get('two_step.stop_caught_pct'),
            rate(ts['caught'], ts['eventTrials'], 'hot trials'),
            '7 of 31 hot trials reached the danger line without a stop-work in time (most were warned in yellow first).')
        add('Body-heat model', 'Stop-work false alarms per hour', g3.get('two_step.false_per_h'),
            {'kind': 'per_hour', 'claim': f'about {events} false alarms in {hours:.0f} h, 95 % range {lo:.2f} - {hi:.2f} per hour '
             '(hours worked out from the stored rates)'}, 'Lab trials, readings every 6 min.')
    add('Body-heat model', 'Core >= 38.5 C read as below 38.0 C (ECTemp)', g3.get('ectemp_missed_hot_pct'),
        none('number of hot readings not stored with this figure'), 'Formula fallback; the trained model is used when present.')

    # ---------------------------------------------------------------- Agent 2
    g2 = _gates('agent2_gate_latest.json')
    m2 = _mlflow_metrics('agent2-exposure', 'evaluation (generated shifts)')
    sh, mins = int(m2.get('shifts', 0)), int(m2.get('minutes', 0))
    add('Exposure (Agent 2)', 'Rest counted that was not a real cool-down', g2.get('false_rested_minutes'),
        zero(0, sh, 'shifts') if sh else none('not stored'),
        f'{mins:,} minutes in {sh} generated shifts, one random seed; counted per shift because minutes of one shift are linked.')
    add('Exposure (Agent 2)', 'Rest counted that no sensor could confirm', g2.get('unobservable_rest_counted'),
        zero(0, sh, 'shifts') if sh else none('not stored'), 'Generated shifts, one seed.')
    acc = m2.get('minute_state_accuracy')
    add('Exposure (Agent 2)', 'Minute state right (work / hot rest / recovery)', g2.get('minute_state_accuracy'),
        rate_p(acc, sh, 'shifts') if acc and sh else none('not stored'),
        'Generated shifts; the per-shift accuracy is not stored, so the range uses the shift count.')

    # ---------------------------------------------------------------- Agent 4
    g4 = _gates('agent4_gate_latest.json')
    t4 = _json(DOCS / 'agents' / 'agent4_eval.json').get('total', {})
    hist = t4.get('histories', 0)
    add('Acclimatization (Agent 4)', 'Normal limit (REL) given before enough heat days', g4.get('unsafe_rel_days'),
        zero(t4.get('unsafe_rel_days', 0), hist, 'worker histories'),
        f"{t4.get('days', 0):,} days in {hist} generated histories (3 different seeds); counted per history.")
    add('Acclimatization (Agent 4)', '... also with GPS lost indoors', g4.get('stress_unsafe_rel_days'),
        zero(0, hist, 'worker histories'), f"{t4.get('stress_days', 0):,} stress-test days.")
    add('Acclimatization (Agent 4)', 'Today\'s hot-work count below the true minutes', g4.get('budget_below_truth_days'),
        zero(0, hist, 'worker histories'), 'Generated histories.')
    tn = t4.get('trend_n', {})
    if tn:
        add('Acclimatization (Agent 4)', 'Falling heart rate over the days is seen', g4.get('trend_improving_detected_pct'),
            rate(round(t4['trend_improving_detected_pct'] / 100 * tn['improving']), tn['improving'], 'improving cases'), 'Generated.')
        add('Acclimatization (Agent 4)', 'Never says "improving" when it is not', g4.get('trend_false_improving_pct'),
            zero(round(t4['trend_false_improving_pct'] / 100 * tn['false_improving']), tn['false_improving'], 'non-improving cases'), 'Generated.')
        add('Acclimatization (Agent 4)', 'A rising heart rate is flagged', g4.get('trend_worsening_flagged_pct'),
            rate(round(t4['trend_worsening_flagged_pct'] / 100 * tn['worsening']), tn['worsening'], 'worsening cases'), 'Generated.')

    # ---------------------------------------------------------------- whole chain
    gc = _gates('chain_gate_latest.json')
    ch = _json(DOCS / 'agents' / 'chain_eval.json')
    haz = sum(c.get('hazard', False) for c in ch.get('cases', [])) + sum(d.get('hazard', False) for d in ch.get('degraded', []))
    scen = ch.get('metrics', {}).get('scenarios', 0)
    add('Whole chain', 'Dangerous day shown as "normal work"', gc.get('hazard_shown_normal'),
        zero(ch.get('metrics', {}).get('hazard_shown_normal', 0), haz, 'dangerous runs'),
        f'{haz} dangerous runs = 12 dangerous days x (normal + no camera + GPS lost + weak signal); one seed each. '
        'Over-caution (stopped for nothing) is not measured yet (step 2).')
    add('Whole chain', 'Health values on a supervisor screen', gc.get('privacy_leaks'),
        zero(ch.get('metrics', {}).get('privacy_leaks', 0), scen, 'supervisor views'), 'Generated site days.')
    add('Whole chain', 'Expected level / instruction / limit not met', gc.get('checks_failed'),
        zero(0, len(ch.get('cases', [])), 'site days'), 'Each day checked against expectations written by hand.')
    return rows


def crosses(r: dict) -> bool:
    """The margin of error reaches past the required limit: the pass is not sure."""
    m = r['margin']
    if m['kind'] != 'rate':
        return False
    scale = 100.0 if max(abs(r.get('min') or 0), abs(r.get('max') or 0), abs(float(r['value'] or 0))) > 1.0 else 1.0
    lo, hi = m['lo'] * scale, m['hi'] * scale
    return (r.get('min') is not None and lo < r['min']) or (r.get('max') is not None and hi > r['max'])


def build() -> dict:
    rows = entries()
    for r in rows:
        r['range_crosses_limit'] = crosses(r)
    card = {'version': VERSION, 'made': dt.datetime.now().isoformat(timespec='minutes'), 'rows': rows,
            'summary': {'numbers': len(rows), 'with_margin': sum(r['margin']['kind'] != 'none' for r in rows),
                        'safety_upper_bounds': {r['name']: r['margin']['upper'] for r in rows
                                                if r['safety'] and r['margin'].get('upper') is not None},
                        'cases_needed_for_1pct': S.n_for_zero(0.01),
                        'pass_not_sure': [r['name'] for r in rows if r['range_crosses_limit']]},
            'benchmarks': benchmarks()}
    return card


NAMES = {'solguard': 'SOLGUARD', 'always_normal': 'Always "normal"', 'always_stop': 'Always "stop"',
         'niosh_site_only': 'NIOSH table, site heat only', 'strain_only': 'Body-heat model only',
         'heat_index_nws': 'Heat Index (NWS / OSHA-NIOSH app)', 'hong_kong': 'Hong Kong Heat Stress at Work Warning',
         'acgih_body': 'ACGIH body limits (wristband)', 'psi_moran': 'Physiological Strain Index (Moran)',
         'twl': 'Thermal Work Limit (TWL)'}


def benchmarks(out: Path = OUT) -> dict:
    """Step 2 results, when they exist: whole-chain benchmark, rules vs documents, always-true rules, planted bugs."""
    b = {}
    cb = _json(out / 'chain_bench.json')
    if cb:
        from bench import chain_bench as B
        body = {'core_high_unacclimatized', 'heat_strain', 'hr_sustained_above_limit', 'slow_hr_recovery', 'symptoms'}
        st = [r for r in cb['rows'] if r['ref']['label'] == 'safe' and (r['result'].get('solguard') or 0) >= 2]
        by_body = sum(1 for r in st if body & set(r['result'].get('factors') or []))
        b['chain_stop_causes'] = {'stopped': len(st), 'body_signs': by_body, 'other': len(st) - by_body}
        b['chain'] = {'drawn': cb['drawn'], 'days': cb['days'], 'errors': cb['errors'], 'privacy_leaks': cb['privacy_leaks'],
                      'scores': cb['scores'], 'by_reason': B.by_reason(cb['rows']), 'speed': cb.get('speed'),
                      'groups_with_problems': {g: v for g, v in cb['groups'].items() if v['missed'] or v['stopped_for_nothing']}}
    orc = _json(out / 'rules_oracle.json')
    if orc:
        b['oracle'] = {k: orc[k] for k in ('compared', 'differences', 'less_strict_than_document', 'not_covered')}
    pr = _json(out / 'properties.json')
    if pr:
        b['properties'] = {k: {'tried': v['tried'], 'broken': v['broken']} for k, v in pr['properties'].items()}
    hard = {k: _json(out / f'chain_hard_{k}.json') for k in ('borderline', 'close', 'shift', 'phs', 'prospie')}
    b['hard'] = {k: {x: v[x] for x in ('summary', 'by_closeness', 'by_hour', 'niosh_label_vs_phs_label', 'first_danger_hour_missed') if x in v}
                 for k, v in hard.items() if v}
    mu = _json(out / 'mutants.json')
    if mu:
        b['mutants'] = {k: mu[k] for k in ('planted', 'caught', 'safety_planted', 'safety_caught', 'days_used')} | {
            'list': [{k: m[k] for k in ('id', 'what', 'caught', 'by')} for m in mu['mutants']]}
    return b


def _pct(x):
    return '' if x is None else f'{100 * x:.1f} %'


def write(card: dict, out: Path = OUT) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    pj, pm, ph = out / 'report_card.json', out / 'report_card.md', out / 'report_card.html'
    pj.write_text(json.dumps(card, indent=1, default=str))
    md = [f"# SOLGUARD report card {card['version']} ({card['made']})", '',
          'Every approval number of today, with the cases behind it and its margin of error (95 %).', '',
          '| Part | What is measured | Value | Required | Status | Cases and margin of error | What it does not show |',
          '|---|---|---|---|---|---|---|']
    for r in card['rows']:
        md.append(f"| {r['part']} | {r['name']}{' (safety)' if r['safety'] else ''} | {r['value']} | {r['limit']} | {r['status']} "
                  f"| {r['margin']['claim']} | {r['caveat']} |")
    pm.write_text('\n'.join(md) + '\n')
    ph.write_text(_html(card))
    return [pj, pm, ph]


def _html(card: dict) -> str:
    e = html.escape
    rows, last = [], None
    for r in card['rows']:
        if r['part'] != last:
            rows.append(f'<tr class="part"><td colspan="6">{e(r["part"])}</td></tr>')
            last = r['part']
        m = r['margin']
        badge = ('<span class="b none">no margin yet</span>' if m['kind'] == 'none' else
                 f'<span class="b warn">could be up to {_pct(m["upper"])}</span>' if m['kind'] == 'zero' and (m.get('upper') or 0) > 0.01 else
                 f'<span class="b ok">below {_pct(m["upper"])}</span>' if m['kind'] == 'zero' else
                 '<span class="b warn">range crosses the limit</span>' if r.get('range_crosses_limit') else '')
        rows.append(f'<tr><td>{e(r["name"])}{" <b>(safety)</b>" if r["safety"] else ""}</td><td class="num">{e(str(r["value"]))}</td>'
                    f'<td class="num">{e(r["limit"])}</td><td><span class="s {e(r["status"])}">{e(r["status"])}</span></td>'
                    f'<td>{badge} {e(m["claim"])}</td><td class="cav">{e(r["caveat"])}</td></tr>')
    s = card['summary']
    extra = _bench_html(card.get('benchmarks') or {})
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SOLGUARD report card</title><style>
:root{{--bg:#fff;--fg:#1d1d1f;--mut:#5f6368;--line:#e3e3e3;--part:#f6f1ec;--ok:#1e7d3a;--warn:#b3401a;--none:#7a7a7a}}
@media (prefers-color-scheme:dark){{:root{{--bg:#16181b;--fg:#ececec;--mut:#a0a4a8;--line:#30343a;--part:#24211e;--ok:#5cc27c;--warn:#ff8a5c;--none:#9a9a9a}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,'Segoe UI',Arial,sans-serif;margin:24px 16px;max-width:1300px}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:18px;margin:28px 0 6px}} h3{{font-size:15px;margin:16px 0 6px}} p{{color:var(--mut);margin:4px 0 14px}}
.wrap{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;min-width:900px}}
th,td{{border-bottom:1px solid var(--line);padding:7px 8px;text-align:left;vertical-align:top}}
th{{font-size:12px;color:var(--mut);text-transform:uppercase;letter-spacing:.03em}}
tr.part td{{background:var(--part);font-weight:600}} .num{{white-space:nowrap;font-variant-numeric:tabular-nums}}
.cav{{color:var(--mut);font-size:13px}} .s{{font-size:12px;padding:1px 6px;border-radius:9px;border:1px solid var(--line)}}
.s.pass{{color:var(--ok)}} .s.FAIL{{color:var(--warn)}} .b{{font-size:12px;font-weight:600;margin-right:4px}}
.b.ok{{color:var(--ok)}} .b.warn{{color:var(--warn)}} .b.none{{color:var(--none)}}
.box{{border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin:0 0 16px}}
</style></head><body>
<h1>SOLGUARD report card {e(card['version'])}</h1>
<p>Made {e(card['made'])} from the stored results (nothing re-run). For each approval number: how many cases stand behind it and its
margin of error (95 %). For safety numbers with no failure, "could be up to" is the highest failure rate still possible with this many cases;
claiming below 1 % needs {s['cases_needed_for_1pct']} cases with no failure.</p>
<div class="box">{s['numbers']} numbers, {s['with_margin']} with a margin of error. The others say what is missing to compute one.
{('<br><b>Pass not sure</b> (the margin of error reaches past the required limit): ' + e('; '.join(s['pass_not_sure']))) if s['pass_not_sure'] else ''}</div>
<div class="wrap"><table><thead><tr><th>What is measured</th><th>Value</th><th>Required</th><th>Status</th>
<th>Cases and margin of error</th><th>What it does not show</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
{extra}
</body></html>"""


def _speed_html(sp: dict | None) -> str:
    if not sp:
        return ''
    return (f"<p>Speed (this computer, whole dashboard path including writing the uploads): median {sp['median_s_per_day']} s per "
            f"worker-day (95 % of days under {sp['p95_s_per_day']} s), {sp['median_ms_per_worker_minute']} ms per simulated worker-minute, "
            f"processor {sp['median_cpu_s_per_day']} s per day. The live system adds one minute at a time, so this is an upper bound. "
            f"No paid service is called (cost per day: 0).</p>")


def _reason_html(br: dict | None) -> str:
    if not br:
        return ''
    from bench.chain_bench import REASONS
    e = html.escape
    trs = ''.join(f'<tr><td>{e(REASONS[k])}</td><td class="num">{v["days"]}</td><td class="num">{v["niosh_site_only"]}</td>'
                  f'<td class="num">{v["strain_only"]}</td><td class="num">{v["solguard"]}</td></tr>' for k, v in br['reasons'].items())
    o = br['caught_only_by']
    return f"""<h3>Missed dangerous days, by why the day is dangerous</h3>
<div class="wrap"><table><thead><tr><th>Why the day is dangerous (a day can have several reasons)</th><th>Days</th>
<th>NIOSH table, site heat only, misses</th><th>Body-heat model only misses</th><th>SOLGUARD misses</th></tr></thead><tbody>{trs}</tbody></table></div>
<p>The two single methods find <b>different</b> dangers: {o['niosh_site_only']} dangerous days are caught only by the NIOSH table (it reads the site:
the heat is over the limit before the body shows it), {o['strain_only']} only by the body-heat model (it reads the person: a worker heating up
on a day the average-person table calls acceptable), and {o['neither']} by neither (mostly new and returning workers: caught in SOLGUARD by
Agent 4's used-to-the-heat status and Agent 2's real rest; SOLGUARD misses {o['neither_solguard_missed']} of them). The NIOSH table looks better
overall because most days here are "above the limit" days and the reference labels are themselves computed with the NIOSH formulas,
which favours it; only measured body temperatures on a real site remove that bias.</p>"""


def _hard_html(h: dict) -> str:
    """Harder tests (bench/chain_hard.py): the five weaknesses of the main benchmark, one table each."""
    if not h:
        return ''
    e = html.escape
    out = ['<h2>Harder tests (version 2.0.0)</h2><p>The main benchmark above has five known weaknesses: it leaves out the days '
           'close to the limit, its two groups are easy to tell apart, each day is one worker for 1.5-3 h, the bodies are invented, '
           'and the reference uses the same NIOSH formulas as the system. Each test below answers one of them.</p>']

    def row(name, s, p='solguard'):
        return (f'<tr><td>{e(name)}</td><td class="num">{s.get(f"{p}_missed")}</td><td class="num">{s.get(f"{p}_stopped_for_nothing")}</td>'
                f'<td class="num">{s.get(f"{p}_slow_down_for_nothing")}</td></tr>')
    bl = h.get('borderline')
    if bl:
        trs = ''.join(f'<tr><td>{e(k)}</td><td class="num">{v["days"]}</td><td class="num">{v["carry_on"]}</td><td class="num">{v["slow_down"]}</td>'
                      f'<td class="num">{v["stop"]}</td><td class="num">{v["niosh_site_only_stop"]}</td></tr>' for k, v in bl['by_closeness'].items())
        out.append(f"""<h3>1. Borderline days (left out of the main benchmark): {bl['summary']['days']}</h3>
<p>No right answer here, so this shows what SOLGUARD says as the day gets closer to the limit. Over the limit but by less than 1 C:
{bl['summary']['over_limit_shown_normal']} of {bl['summary']['over_limit_days']} days told to carry on.</p>
<div class="wrap"><table><thead><tr><th>Heat vs limit, last hour</th><th>Days</th><th>Carry on</th><th>Slow down</th><th>Stop</th>
<th>NIOSH table alone: stop</th></tr></thead><tbody>{trs}</tbody></table></div>""")
    for key, title, note in (('close', '2. Close calls only', 'Dangerous days only 1-2 C over the limit (no other reason) and safe days only 2-3 C under'),):
        c = h.get(key)
        if c:
            s = c['summary']
            trs = ''.join(row(NAMES.get(k, k), s, k) for k in ('solguard', 'niosh_site_only', 'strain_only'))
            out.append(f"""<h3>{title}: 300 dangerous + 300 safe days</h3><p>{note}. SOLGUARD misses {s['solguard_missed']} of 300
(could be up to {_pct(s['solguard_missed_upper_95'])}). This test found a real mistake in version 1: after a break, work that no camera
saw (inside the building) was given the effort measured while the worker rested; 7 of 300 days were shown as "back to work".
Fixed (the trade's typical effort, else very heavy) and kept as a planted bug below.</p>
<div class="wrap"><table><thead><tr><th>System</th><th>Dangerous missed</th><th>Safe stopped</th><th>Safe slowed</th></tr></thead>
<tbody>{trs}</tbody></table></div>""")
    sh = h.get('shift')
    if sh:
        s = sh['summary']
        trs = ''.join(row(NAMES.get(k, k), s, k) for k in ('solguard', 'niosh_site_only', 'strain_only'))
        hrs = ''.join(f'<tr><td class="num">{k}</td><td class="num">{v["missed"]} of {v["dangerous_days"]}</td>'
                      f'<td class="num">{v["stopped_for_nothing"]} of {v["safe_days"]}</td></tr>' for k, v in sh['by_hour'].items())
        out.append(f"""<h3>3. Full shifts: {s['shifts']} shifts of 8 h, 3 workers each, judged every hour</h3>
<p>{s['checks']} worker-hours ({s['solguard_dangerous_days']} dangerous, {s['solguard_safe_days']} safe). Dangerous hours missed:
<b>{s['solguard_missed']}</b> (could be up to {_pct(s['solguard_missed_upper_95'])}). Workers who became in danger: {s['workers_in_danger']};
missed in their first dangerous hour: {s['first_danger_hour_missed']}. Health values on supervisor screens: {s['privacy_leaks']}.</p>
<div class="wrap"><table><thead><tr><th>System</th><th>Dangerous hours missed</th><th>Safe hours stopped</th><th>Safe hours slowed</th></tr></thead>
<tbody>{trs}</tbody></table></div>
<div class="wrap"><table><thead><tr><th>Hour of the shift</th><th>SOLGUARD missed</th><th>SOLGUARD stopped for nothing</th></tr></thead><tbody>{hrs}</tbody></table></div>""")
    pr = h.get('prospie')
    if pr:
        s = pr['summary']
        trs = ''.join(row(NAMES.get(k, k), s, k) for k in ('solguard', 'niosh_site_only', 'strain_only'))
        out.append(f"""<h3>4. Real bodies: {s['trials']} PROSPIE trials, {s['people']} people</h3>
<p>Measured heart rate replayed as the wristband; the referee is the measured rectal temperature (dangerous from 38.5 C, safe
under 38.0 C), not a formula. The body-heat models were retrained without the people being replayed (2 groups of people).
Dangerous trials: {s['dangerous_trials']} (checked the minute the core reached 38.5 C); safe trials: {s['safe_trials']}
({s['safe_checks']} checks every 30 min); in between: {s['borderline_trials']}. SOLGUARD misses <b>{s['solguard_missed']}</b> of
{s['dangerous_trials']} (could be up to {_pct(s['solguard_missed_upper_95'])}). On the safe trials it stops almost always: the chamber
heat is over the NIOSH limit for these unacclimatized people, and body signs also fire (the body model raises false alarms on
real people: a known weakness, too few safe trials here to tune it).</p>
<div class="wrap"><table><thead><tr><th>System</th><th>Dangerous missed</th><th>Safe checks stopped</th><th>Safe checks slowed</th></tr></thead>
<tbody>{trs}</tbody></table></div>""")
    ph = h.get('phs')
    if ph:
        s, a = ph['summary'], ph['niosh_label_vs_phs_label']
        trs = ''.join(row(NAMES.get(k, k), s, k) for k in ('solguard', 'niosh_site_only', 'strain_only'))
        agree = ''.join(f'<tr><td>NIOSH reference: {k}</td>' + ''.join(f'<td class="num">{a[k][j]}</td>' for j in ('dangerous', 'safe', 'borderline')) + '</tr>' for k in a)
        out.append(f"""<h3>5. A second referee from another standard: ISO 7933 (Predicted Heat Strain)</h3>
<p>A heat-balance model of the body (sweat, skin, core), not the NIOSH formulas: a day is dangerous when the predicted rectal
temperature reaches 38.0 C, safe under 37.6 C. Applied to all {s['days']} generated days above. Dangerous by ISO 7933:
{s['phs_dangerous']}; SOLGUARD misses <b>{s['solguard_missed']}</b> (could be up to {_pct(s['solguard_missed_upper_95'])}): all are days the
NIOSH reference calls safe or borderline, with a predicted core just over the line (38.0-38.3 C), mostly carrying or digging in the sun.
The two referees disagree on many days (table below): which days are "dangerous" depends on the standard, so a single reference
overstates how sure any score is. Inputs ISO 7933 needs and the site does not give were estimated (radiant temperature from the WBGT,
wind 1 m/s, clothing 0.6 clo, standard body), so its labels carry that uncertainty too. SOLGUARD follows NIOSH for stops; the
ISO 7933 prediction now goes to the supervisor (next section), so the days it alone flags still count as missed here.</p>
<div class="wrap"><table><thead><tr><th>System (ISO 7933 labels)</th><th>Dangerous missed</th><th>Safe stopped</th><th>Safe slowed</th></tr></thead>
<tbody>{trs}</tbody></table></div>
<div class="wrap"><table><thead><tr><th>The two referees</th><th>ISO 7933: dangerous</th><th>safe</th><th>in between</th></tr></thead>
<tbody>{agree}</tbody></table></div>""")
    return '\n'.join(out)


def _false_alarm_html(out: Path = OUT) -> str:
    """Before / after the false-alarm changes of 13 Nov 2026, on the same days, and the gated false-alarm numbers."""
    before = out / 'before_false_alarm_changes'
    if not before.exists():
        return ''
    e = html.escape
    variants = [('ISO 7933 on the wristband, 30 min', out / 'iso_ahead_30min'), ('... 15 min', out / 'iso_ahead_15min'),
                ('... 5 min', out / 'iso_ahead_5min')]
    sets = [('Main benchmark (300 dangerous, 300 safe days)', 'chain_bench.json', lambda d: d['scores']['all']['solguard']),
            ('Close calls (300 + 300)', 'chain_hard_close.json', lambda d: {k.removeprefix('solguard_'): v for k, v in d['summary'].items() if k.startswith('solguard_')}),
            ('Full shifts (worker-hours)', 'chain_hard_shift.json', lambda d: {k.removeprefix('solguard_'): v for k, v in d['summary'].items() if k.startswith('solguard_')}),
            ('Real bodies (PROSPIE checks)', 'chain_hard_prospie.json', lambda d: {k.removeprefix('solguard_'): v for k, v in d['summary'].items() if k.startswith('solguard_')}),
            ('ISO 7933 referee (1500 days)', 'chain_hard_phs.json', lambda d: {k.removeprefix('solguard_'): v for k, v in d['summary'].items() if k.startswith('solguard_')})]
    trs = []
    for name, f, get in sets:
        if not (before / f).exists() or not (out / f).exists():
            continue
        a, b = get(json.loads((before / f).read_text())), get(json.loads((out / f).read_text()))
        cell = lambda k: f'{a.get(k)} &rarr; <b>{b.get(k)}</b>'
        trs.append(f'<tr><td>{e(name)}</td><td class="num">{cell("missed")}</td><td class="num">{cell("stopped_for_nothing")}</td>'
                   f'<td class="num">{cell("slow_down_for_nothing")}</td></tr>')
    def per_day(f):
        if not f.exists():
            return None
        x = json.loads(f.read_text())['summary']
        h = x['solguard_safe_days']
        return (round(8 * x['solguard_stopped_for_nothing'] / h, 2), round(8 * x['solguard_slow_down_for_nothing'] / h, 2), x['solguard_missed'])
    pd_rows = [('Before the changes', before / 'chain_hard_shift.json'), *[(n, d / 'chain_hard_shift.json') for n, d in variants],
               ('Chosen: ISO 7933 to the supervisor only', out / 'chain_hard_shift.json')]
    pdt = ''.join(f'<tr><td>{e(n)}</td><td class="num">{v[2]}</td><td class="num">{v[0]}</td><td class="num">{v[1]}</td></tr>'
                  for n, f in pd_rows if (v := per_day(f)))
    from chain import lifecycle as L
    bv = L.bench_values()
    lim = lambda g: f'at least {g["min"]}' if 'min' in g else f'at most {g["max"]}'
    gates = ''.join(f'<tr><td>{e(k)}</td><td class="num">{bv.get(k)}</td><td class="num">{lim(g)}</td></tr>' for k, g in L.BENCH_GATES.items())
    return f"""<h2>False alarms: before and after the changes of 13 Nov 2026</h2>
<p>A device that stops work for nothing is soon ignored. Changes, each checked on all the sets above:
(1) ISO 7933 near its limit (within 30 min of the present work, or of going back to it): on the supervisor's list only
("plan this worker's next break earlier, by HH:MM"); it never changes the worker's level or wristband message. On the
wristband it was tested at 30, 15 and 5 min and added 0.6-1.1 mild messages per worker-day (table below), so it was moved
to the supervisor; it still counts as a second kind of sign for a body-only stop. (2) A stop from body signs alone needs a heart-rate sign and a
core sign together (or a heat sign beside them); one kind alone is "cool off 5 min, the wristband checks again".
Emergencies and "I feel unwell" are never held back. (3) The false-alarm numbers below are approval gates. (4) On a
site, stop alerts still working 10 min later with nothing logged are counted as ignored (Measures tab). Tested on PROSPIE
and not adopted: correcting the core estimate for each person's resting pulse (false 38 C readings 5.8 % &rarr; 7.1 %);
waiting for a second reading before the core estimate's 38.5 C stop (23 instead of 24 of 31 hot trials stopped in time,
false stops 0.243 &rarr; 0.274 per hour).</p>
<div class="wrap"><table><thead><tr><th>Set (before &rarr; after)</th><th>Dangerous missed</th><th>Safe stopped</th><th>Safe slowed</th></tr></thead>
<tbody>{''.join(trs)}</tbody></table></div>
<h3>Per worker per 8-hour day (full shifts, hours the reference calls safe)</h3>
<div class="wrap"><table><thead><tr><th>Version</th><th>Dangerous hours missed</th><th>Needless stops</th><th>Needless mild messages</th></tr></thead>
<tbody>{pdt}</tbody></table></div>
<p>Approval gates (14 Nov 2026): no danger missed on any set, and at least {L.RIGHT_MIN:g} % of stop alerts and of mild messages given at a
dangerous time (sources in the next section). The earlier limits (2.0 needless stops per worker-week, 1.7 mild messages per
worker-day, 7.5 % safe days stopped) were our own results plus a small margin, not research, and were removed.</p>
<div class="wrap"><table><thead><tr><th>Approval gate (SOLGUARD-Bench)</th><th>Now</th><th>Limit</th></tr></thead><tbody>{gates}</tbody></table></div>"""


RESEARCH = [  # (system, who uses it, source)
    ('niosh_site_only', 'A careful site today: one heat reading for the whole site, NIOSH work/rest table',
     'NIOSH 2016, Criteria for a Recommended Standard: Occupational Exposure to Heat and Hot Environments'),
    ('heat_index_nws', 'The most common US practice: weather Heat Index (OSHA-NIOSH Heat Safety Tool)',
     'US National Weather Service (Rothfusz regression, categories); OSHA: less accurate than WBGT'),
    ('hong_kong', 'Hong Kong government warning for outdoor work (Amber / Red / Black) with hourly rest',
     'Labour Department, Guidance Notes on Prevention of Heat Stroke at Work, 2nd ed. 2024; HKHI: Lee et al. 2016, Int J Biometeorol 60:1029'),
    ('twl', 'Australian mining, self-paced work: highest sustainable work rate in the climate, with protocol zones',
     'Brake & Bates 2002, Appl Occup Environ Hyg 17:176 (equations and Table II); ours matches its Table I within 10 W/m2'),
    ('acgih_body', 'Textbook wristband rule: heart rate over 180 - age, core over 38.5 C (38.0 C not used to heat)',
     'ACGIH TLV, as quoted in NIOSH 2016 chapter 7'),
    ('psi_moran', 'Research strain index behind the US Army field monitor',
     'Moran, Shitzer & Pandolf 1998, Am J Physiol 275:R129; Buller et al. (US Army, USARIEM)'),
    ('strain_only', "SOLGUARD's own body model alone (no heat map, no rules)", '-'),
]
SETS = [('Main (600 days)', 'chain_bench.json', lambda d: d['scores']['all']), ('Close calls (600 days)', 'chain_hard_close.json', lambda d: d['scores']),
        ('Full shifts (worker-hours)', 'chain_hard_shift.json', lambda d: d['scores']),
        ('Real bodies (PROSPIE; dangerous = measured core 38.5 C)', 'chain_hard_prospie.json', lambda d: d['scores'])]


def _research_html(out: Path = OUT) -> str:
    """SOLGUARD next to published methods on the same days: danger missed and how often each one's alerts are right."""
    from chain import lifecycle as L
    e = html.escape
    sc = {n: get(json.loads((out / f).read_text())) for n, f, get in SETS if (out / f).exists()}
    if not sc or 'stops_right_share' not in next(iter(sc.values()))['solguard']:
        return ''
    p = lambda x: '-' if x is None else f'{100 * x:.0f} %'
    tables = []
    for n, s in sc.items():
        trs = []
        for k in ['solguard'] + [k for k, _, _ in RESEARCH]:
            v = s.get(k)
            if not v:
                continue
            bad = lambda x: x is not None and 100 * x < L.RIGHT_MIN
            cell = lambda x, cnt: f'<td class="num">{"<b>" if k == "solguard" else ""}{p(x)}{"</b>" if k == "solguard" else ""} ({cnt})' + \
                                  (' <span class="b warn">below 70 %</span>' if bad(x) else '') + '</td>'
            trs.append(f'<tr><td>{"<b>SOLGUARD</b>" if k == "solguard" else e(NAMES.get(k, k))}</td>'
                       f'<td class="num">{v["missed"]} of {v["dangerous_days"]}</td>{cell(v["stops_right_share"], v["stops"])}'
                       f'{cell(v["mild_right_share"], v["mild"])}</tr>')
        tables.append(f'<h3>{e(n)}</h3><div class="wrap"><table><thead><tr><th>System</th><th>Dangerous missed</th>'
                      f'<th>Stop alerts right (number of stops)</th><th>Mild messages right (number)</th></tr></thead><tbody>{"".join(trs)}</tbody></table></div>')
    src = ''.join(f'<tr><td>{e(NAMES.get(k, k))}</td><td>{e(who)}</td><td class="cav">{e(s)}</td></tr>' for k, who, s in RESEARCH)
    return f"""<h2>SOLGUARD against published methods</h2>
<p>The same days run through methods a site or a researcher uses today. "Right" = the alert was given at a time the reference calls
dangerous (borderline times count as not right). Required for SOLGUARD: no danger missed, and at least {L.RIGHT_MIN:g} % of its alerts right,
{L.RIGHT_TARGET:g} % as a target. Why 70 %: below it people do worse with a warning system than without one (Wickens &amp; Dixon 2007,
review of imperfect warning systems), because about 90 % of people obey alerts about as often as the alerts turn out right
(Bliss, Gilson &amp; Deaton 1995); benefits held above 80 % (Xu, Wickens &amp; Rantanen 2007). A supervisor's load is limited by the
industrial alarm standards (ISA-18.2 / IEC 62682 / EEMUA 191: about 6 alerts an hour acceptable, more than 10 in 10 minutes a flood); it
depends on crew size and is measured on a site (Measures tab).</p>
<p><b>Fairness:</b> the generated days are labelled from NIOSH, so a method built on another standard (Heat Index, Hong Kong) looks wrong where
it disagrees with NIOSH even if it is right, and SOLGUARD, built on NIOSH, has an advantage. The ACGIH heart-rate rule is also part of the
reference label (on the generator's planned heart rate, not the measured one). The real-body set is the fair comparison: its answer is
the core temperature that was measured. Not included: machine-learning studies and commercial devices (models and data not public).</p>
{''.join(tables)}
<div class="wrap"><table><thead><tr><th>Method</th><th>Who uses it</th><th>Source</th></tr></thead><tbody>{src}</tbody></table></div>"""


def _bench_html(b: dict) -> str:
    e = html.escape
    parts = []
    c = b.get('chain')
    if c:
        trs = []
        chk = c['scores']['all'].get('checks', {})
        for k, v in c['scores']['all'].items():
            if k == 'checks':
                continue
            up = v['missed_upper_95']
            rng = v['stopped_range_95']
            trs.append(f'<tr><td>{e(NAMES.get(k, k))}</td><td class="num">{v["missed"]} of {v["dangerous_days"]}'
                       f'{f" (could be up to {_pct(up)})" if up is not None and v["missed"] == 0 else ""}</td>'
                       f'<td class="num">{v["stopped_for_nothing"]} of {v["safe_days"]} ({_pct(v["stopped_rate"])}, range {_pct(rng[0])} - {_pct(rng[1])})</td>'
                       f'<td class="num">{v["slow_down_for_nothing"]}</td></tr>')
        grp = ''.join(f'<tr><td>{e(g)}</td><td class="num">{v["missed"]} of {v["dangerous_days"]}</td>'
                      f'<td class="num">{v["stopped_for_nothing"]} of {v["safe_days"]}</td><td class="num">{v["slow_down_for_nothing"]}</td></tr>'
                      for g, v in c['groups_with_problems'].items())
        d = c['drawn']
        parts.append(f"""<h2>Whole-chain benchmark: {c['days']} invented site days</h2>
<p>Each day is labelled "dangerous" or "safe" by an independent reference written from NIOSH 2016 (the real places, a standard effort
per activity, the worker's limit and build-up), not by the system. Drawn {sum(d.values())}: {d['dangerous']} dangerous, {d['safe']} safe,
{d['borderline']} too close to the limit to call (left out). Errors while running: {c['errors']}. Health values on supervisor screens: {c['privacy_leaks']}.</p>
<div class="wrap"><table><thead><tr><th>System</th><th>Dangerous days shown as "normal"</th><th>Safe days told to stop</th>
<th>Safe days told to slow down</th></tr></thead><tbody>{''.join(trs)}</tbody></table></div>
<p>SOLGUARD's {b.get('chain_stop_causes', {}).get('stopped', 0)} stops on safe days: {b.get('chain_stop_causes', {}).get('body_signs', 0)} come from
body signs (core estimate or heart rate), which the reference cannot judge because it knows the heat, not the body; {b.get('chain_stop_causes', {}).get('other', 0)}
come from the heat and rest rules (mostly rest counted only in a cool place, stricter than NIOSH's hour average).</p>
<p>Further checks on all {chk.get('days', 0)} days: level 2 or more with a soft instruction (slow down, normal, back to work):
<b>{chk.get('instruction_too_soft', 'n/a')}</b>; cool rest counted more than the real cool rest (+{2} min): <b>{chk.get('rest_overcounted', 'n/a')}</b>.</p>
{_speed_html(c.get('speed'))}
<p><img src="chain_tradeoff.png" alt="Trade-off chart: danger missed against safe days stopped, one point per system" style="max-width:640px;width:100%"></p>
{_reason_html(c.get('by_reason'))}
{f'<h3>SOLGUARD by group (only groups with a miss or a needless stop)</h3><div class="wrap"><table><thead><tr><th>Group</th><th>Missed</th><th>Stopped for nothing</th><th>Slowed for nothing</th></tr></thead><tbody>{grp}</tbody></table></div>' if grp else ''}""")
    o = b.get('oracle')
    if o:
        trs = ''.join(f'<tr><td>{e(k)}</td><td class="num">{o["compared"][k]}</td><td class="num">{o["differences"][k]}</td></tr>' for k in o['compared'])
        parts.append(f"""<h2>Engine rules vs an independent copy written from the documents</h2>
<div class="wrap"><table><thead><tr><th>Rule</th><th>Combinations compared</th><th>Differences</th></tr></thead><tbody>{trs}</tbody></table></div>
<p>Differences less strict than the documents: <b>{o['less_strict_than_document']}</b>. Not covered: {e('; '.join(o['not_covered']))}.</p>""")
    pr = b.get('properties')
    if pr:
        trs = ''.join(f'<tr><td>{e(k)}</td><td class="num">{v["tried"]}</td><td class="num">{v["broken"]}</td></tr>' for k, v in pr.items())
        parts.append(f'<h2>Always-true rules (random situations)</h2><div class="wrap"><table><thead><tr><th>Rule</th><th>Tried</th>'
                     f'<th>Broken</th></tr></thead><tbody>{trs}</tbody></table></div>')
    parts.append(_hard_html(b.get('hard') or {}))
    parts.append(_false_alarm_html())
    parts.append(_research_html())
    m = b.get('mutants')
    if m:
        trs = ''.join(f'<tr><td>{e(x["what"])}</td><td><span class="b {"ok" if x["caught"] else "warn"}">{"caught" if x["caught"] else "MISSED"}</span></td>'
                      f'<td class="cav">{e("; ".join(x["by"]))}</td></tr>' for x in m['list'])
        parts.append(f"""<h2>Planted bugs: {m['caught']} of {m['planted']} caught</h2>
<p>Realistic mistakes switched on one at a time (in memory only); caught when any test gets worse ({m['days_used']} benchmark days,
the named whole-chain days, the always-true rules, the rules vs the documents).</p>
<div class="wrap"><table><thead><tr><th>Planted bug</th><th>Result</th><th>Caught by</th></tr></thead><tbody>{trs}</tbody></table></div>""")
    return '\n'.join(parts)


def main() -> dict:
    card = build()
    paths = write(card)
    try:
        from workload.mlops import log_run
        log_run('bench-report-card', f'report card {VERSION}', {'version': VERSION},
                {'numbers': card['summary']['numbers'], 'with_margin': card['summary']['with_margin']},
                artifacts=paths, tags={'stage': 'report card'})
    except Exception as e:  # noqa: BLE001 - the card files are the result; MLflow is a copy
        print('MLflow not updated:', e)
    for p in paths:
        print(p)
    return card
