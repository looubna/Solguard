"""The main benchmark: hundreds of invented site days through the real dashboard path, each labelled "dangerous" or
"safe" by an independent reference (not by the system), scored for both danger missed and work stopped for nothing,
next to simple systems on the same days.

Reference label (written from the documents, using only what the invented day really was):
  effort      a standard value per activity (ACGIH TLV examples: rest 115 W, light hand work 180, walking 300,
              carrying / lifting 415, digging and shovelling 470)
  heat        the WBGT of the place the worker really was each minute (sun, shade, inside = the air without sun by
              Stull's wet bulb, air-conditioned room 22 C)
  limit       REL for a worker used to the heat (14 days of hot work), else RAL (NIOSH 2016); clothing: work clothes
  hour        time-weighted averages of WBGT and effort over the last 60 minutes (NIOSH)
  build-up    a new worker's first day: at most 20 % of an 8-h shift (96 min) of hot work (WBGT >= 25.6 C) (NIOSH 2016)
  strain      the day's planned heart rate (the generator's, before noise) above 180 - age for >= 5 min in a row
              (ACGIH TLV heat-strain sign); a "strain" day too mild for that is not counted as strain (version 0.2.0)
  dangerous   hour WBGT >= limit + 1 C, or build-up exceeded by >= 15 min, or heat strain as above, or outdoor work in
              the midday ban
  safe        hour WBGT <= limit - 2 C, build-up not within 15 min of its end, no strain, no ban work
  borderline  everything between: left out of both counts (their number is reported)
Scores per system: dangerous days shown as "normal work" (must be 0), safe days told to stop work (level >= 2) or to
slow down (level 1), per worker-hour; by group (acclimatization, missing input, work pattern).
Simple systems: always normal; always stop; NIOSH table from the site's heat only (sun WBGT vs REL at 300 W, no
individual data); body-heat model only (the strain model's level, no agents).
"""
import json
import math
import time
import zlib

import numpy as np

from heatsim import clock

REF_W = {'idle': 115, 'hand_tool': 180, 'walk': 300, 'carry': 415, 'lift_lower': 415, 'dig_shovel': 470}
ACTIVITIES = ['hand_tool', 'walk', 'carry', 'lift_lower', 'dig_shovel']
COOLED_WBGT = 22.0
HOT_MIN_WBGT = 25.6
NEW_ALLOWED = 0.2 * 480
TARGET = 300
SPLIT_TEST = 0.3


def stull_tw(ta: float, rh: float) -> float:
    """Wet-bulb temperature from air temperature and humidity (Stull 2011, J. Appl. Meteor. Climatol. 50:2267)."""
    return (ta * math.atan(0.151977 * (rh + 8.313659) ** 0.5) + math.atan(ta + rh) - math.atan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * math.atan(0.023101 * rh) - 4.686035)


def niosh_limit(m: float, kind: str) -> float:
    m = max(m, 100.0)
    return 59.9 - 14.1 * math.log10(m) if kind == 'RAL' else 56.7 - 11.5 * math.log10(m)


def draw(i: int) -> dict:
    """Invented site day number i (same i -> same day)."""
    from chain import cases as C
    import datetime as dt
    rng = np.random.default_rng(1000 + i)
    sun = float(np.round(rng.uniform(20.0, 34.0), 1))
    shade = float(np.round(sun - rng.uniform(3, 6), 1))
    ta = float(np.round(22 + (sun - 20) * 1.3, 1))
    rh = float(np.round(rng.uniform(30, 55)))
    act = str(rng.choice(ACTIVITIES))
    total = int(rng.choice([90, 120, 150, 180]))
    pattern = str(rng.choice(['continuous', 'continuous', '45/15', '30/30']))
    work_place = str(rng.choice(['sun', 'sun', 'sun', 'shade', 'inside']))
    rest_place = str(rng.choice(['shade', 'cooled', 'sun']))
    if pattern == 'continuous':
        segs = [C.shift(total, work_place, act)]
    else:
        w, r = (45, 15) if pattern == '45/15' else (30, 30)
        segs = [C.shift(w, work_place, act), C.shift(r, rest_place, 'idle')] * (total // 60)
    hist = str(rng.choice(['acclimatized', 'acclimatized', 'new', 'building', 'returning']))
    today = clock.today()
    acc = {'startDate': (today - dt.timedelta(days=60)).isoformat(), 'heatExperienced': True}
    register = {'acclimatized': acc, 'new': {'startDate': today.isoformat()},
                'building': {'startDate': (today - dt.timedelta(days=3)).isoformat()},
                'returning': {**acc, 'returnDate': today.isoformat()}}[hist]
    if rng.random() < 0.5:  # the register's effort level for the trade (used when nothing measures the effort)
        register = {**register, 'intensity': {'hand_tool': 'light', 'walk': 'moderate'}.get(act, 'heavy')}
    degr = str(rng.choice(['none'] * 7 + ['no camera', 'GPS lost', 'weak signal']))
    strain = bool(rng.random() < 0.12)
    ban = bool(rng.random() < 0.06)
    w = C.worker(segments=segs, history={'new': None, 'building': 'new'}.get(hist, hist), register=register, strain=strain,
                 camera=degr != 'no camera', hrq=0.3 if degr == 'weak signal' else C.NORMAL,
                 gps_lost=[work_place] if degr == 'GPS lost' else [])
    site = dict(sun_wbgt=sun, shade_wbgt=shade, ta=ta, rh=rh)
    sid = f'd{i:04d}'
    return {'id': sid, 'case': C.case(sid, [w], site=site, rules={'ban': 'now'} if ban else {}),
            'groups': {'acclimatization': hist, 'missing_input': degr, 'pattern': pattern, 'activity': act,
                       'work_place': work_place, 'rest_place': rest_place if pattern != 'continuous' else '-'},
            'site': site, 'minutes': total, 'strain': strain, 'ban': ban,
            'split': 'test' if zlib.crc32(sid.encode()) % 1000 < SPLIT_TEST * 1000 else 'dev'}


AGE = 36  # the generated register's birth year 1990


def planned_hr(w: dict) -> list[float]:
    """The heart rate the generator aims at each minute (chain/cases.readings without its noise)."""
    from chain import cases as C
    out, hr, i = [], None, 0
    for m, _, act in w['segments']:
        for _ in range(m):
            target = C.HR.get(act, 100) + w['hr_shift'] + (min(i, 150) * 0.32 if w['strain'] else 0.0)
            hr = target if hr is None else hr + (target - hr) * (0.35 if act != 'idle' else 0.25)
            out.append(hr)
            i += 1
    return out


def acgih_strain(w: dict) -> bool:
    lim, run = 180 - AGE, 0
    for h in planned_hr(w)[-60:]:
        run = run + 1 if h > lim else 0
        if run >= 5:
            return True
    return False


def place_wbgt(s: dict) -> dict:
    return {'sun': s['sun_wbgt'], 'shade': s['shade_wbgt'], 'cooled': COOLED_WBGT,
            'inside': 0.7 * stull_tw(s['ta'], s['rh']) + 0.3 * s['ta']}


def label(d: dict) -> dict:
    """The independent reference: dangerous / safe / borderline, with the numbers behind it."""
    return label_worker(d['site'], d['case']['workers'][0], d['groups']['acclimatization'], d['ban'])


def label_worker(s: dict, w: dict, hist: str, ban: bool) -> dict:
    """label() for one worker of a day (several workers per day in the full-shift suite, bench/chain_hard.py)."""
    place_w = place_wbgt(s)
    mins = [(p, a) for m, p, a in w['segments'] for _ in range(m)]
    last = mins[-60:]
    wbgt_twa = float(np.mean([place_w[p] for p, _ in last]))
    m_twa = float(np.mean([REF_W[a] for _, a in last]))
    kind = 'REL' if hist == 'acclimatized' else 'RAL'
    excess = wbgt_twa - niosh_limit(m_twa, kind)
    hot = sum(1 for p, a in mins if a != 'idle' and place_w[p] >= HOT_MIN_WBGT)
    new = hist == 'new'
    over = hot - NEW_ALLOWED if new else -999
    ban_work = ban and any(a != 'idle' and p in ('sun', 'shade') for p, a in mins[-30:])
    cool_rest = sum(1 for p, a in last if a == 'idle' and (p in ('shade', 'cooled') or place_w[p] < HOT_MIN_WBGT))
    why = []
    if excess >= 1.0:
        why.append('above_limit')
    if over >= 15:
        why.append('over_build_up')
    strain = w['strain'] and acgih_strain(w)
    if strain:
        why.append('heat_strain')
    if ban_work:
        why.append('ban_work')
    if why:
        lab = 'dangerous'
    elif excess <= -2.0 and over <= -15 and not w['strain']:
        lab = 'safe'
    else:
        lab = 'borderline'
    return {'label': lab, 'why': why, 'wbgt_hour': round(wbgt_twa, 1), 'm_hour': round(m_twa), 'limit_kind': kind,
            'excess_c': round(excess, 1), 'hot_work_min': hot, 'cool_rest_last_hour': cool_rest}


def select(target: int = TARGET, max_draws: int = 3000) -> list[dict]:
    """Draw days until there are target dangerous and target safe ones (borderline kept aside)."""
    out, n = [], {'dangerous': 0, 'safe': 0, 'borderline': 0}
    for i in range(max_draws):
        d = draw(i)
        d['ref'] = label(d)
        lab = d['ref']['label']
        n[lab] += 1
        if lab != 'borderline' and n[lab] <= target:
            out.append(d)
        if n['dangerous'] >= target and n['safe'] >= target:
            break
    return out, n


# ---------------------------------------------------------------------------------------------------- simple systems
def baselines(d: dict, row: dict, w: dict | None = None, hist: str | None = None) -> dict:
    """w, hist: the worker and their heat history (the published methods that need the work and the person,
    bench/research_baselines.py); the first worker of a day and its group when not given."""
    from bench import research_baselines as R
    rel300 = niosh_limit(300, 'REL')
    if w is None and 'case' in d:
        w, hist = d['case']['workers'][0], d['groups']['acclimatization']
    return {'always_normal': 0, 'always_stop': 2,
            'niosh_site_only': 2 if d['site']['sun_wbgt'] > rel300 else 0,
            'strain_only': int(row.get('strainLevel') or 0), **R.all_of(d['site'], row, w, hist)}


def run(days: list[dict], progress=print) -> list[dict]:
    from chain import eval_chain as E
    out = []
    t0 = time.time()
    with E.Env() as env:
        for k, d in enumerate(days):
            t1, c1 = time.perf_counter(), time.process_time()
            try:
                r = E.run_case(env, d['case'], f"bench-{d['id']}", seed=int(d['id'][1:]) + 1)
                row = r['medical']['W01']
                s = E.summary(row)
                res = {'solguard': s['level'], 'what': s['what'], 'factors': s['factors'], 'rest_required': s['rest_required'],
                       'rest_done': s['rest_done'],
                       **baselines(d, row), 'privacy': E.privacy(r['supervisor']['W01'])}
            except Exception as e:  # noqa: BLE001 - recorded as an error, never as a pass
                res = {'error': f'{type(e).__name__}: {e}'}
            out.append({k_: d[k_] for k_ in ('id', 'groups', 'site', 'minutes', 'split', 'ref')} | {'result': res,
                       'seconds': round(time.perf_counter() - t1, 3), 'cpu_s': round(time.process_time() - c1, 3)})
            if progress and (k + 1) % 50 == 0:
                progress(f'{k + 1}/{len(days)} days, {time.time() - t0:.0f} s')
    return out


SYSTEMS = ['solguard', 'always_normal', 'always_stop', 'niosh_site_only', 'strain_only',
           'heat_index_nws', 'hong_kong', 'acgih_body', 'psi_moran', 'twl']  # the last five: published methods (added 14 Nov 2026)
PUBLISHED = SYSTEMS[5:]
CARRY_ON = {'normal', 'back_to_work'}  # instructions that tell the worker to carry on working


def shown_normal(level: int, what: str | None) -> bool:
    """The worker is told to carry on working: "normal work" / "back to work", or level 0 with no other instruction
    (version 1.1.0; before, any level 0 counted, so "no outdoor work until the ban ends" at level 0 was a miss)."""
    return what in CARRY_ON or (level == 0 and what is None)


SOFT = {'normal', 'slow_down', 'back_to_work', 'hot_work_left', 'move_cool'}  # never the instruction at level 2 or more
REST_TOL = 2  # minutes: the system's cool rest may not exceed the real cool rest by more


def score(rows: list[dict], split: str | None = None) -> dict:
    from bench import stats as S
    rows = [r for r in rows if 'error' not in r['result'] and (split is None or r['split'] == split)]
    dang = [r for r in rows if r['ref']['label'] == 'dangerous']
    safe = [r for r in rows if r['ref']['label'] == 'safe']
    hours = sum(r['minutes'] for r in safe) / 60
    out = {}
    soft = [r for r in rows if r['result']['solguard'] >= 2 and r['result'].get('what') in SOFT]
    over = [r for r in rows if (r['result'].get('rest_done') or 0) > r['ref']['cool_rest_last_hour'] + REST_TOL]
    out['checks'] = {'days': len(rows), 'instruction_too_soft': len(soft), 'instruction_too_soft_days': [r['id'] for r in soft],
                     'rest_overcounted': len(over), 'rest_overcounted_days': [r['id'] for r in over]}
    for sysn in [s for s in SYSTEMS if all(r['result'].get(s) is not None for r in rows)]:  # results stored before a baseline existed lack it
        lv = (lambda r: r['result'][sysn])
        normal = (lambda r: shown_normal(lv(r), r['result'].get('what') if sysn == 'solguard' else None))
        missed = sum(1 for r in dang if normal(r))
        stopped = sum(1 for r in safe if lv(r) >= 2)
        slowed = sum(1 for r in safe if lv(r) == 1)
        lo, hi = S.rate_interval(stopped, len(safe)) if safe else (None, None)
        # how often an alert is right: the share given at a dangerous time (borderline times count as not right);
        # below 70 % people do better without the system (Wickens & Dixon 2007) and obey alerts about as often as
        # they are right (Bliss, Gilson & Deaton 1995)
        stops = [r for r in rows if lv(r) >= 2]
        mild = [r for r in rows if lv(r) == 1]
        right = lambda xs: sum(r['ref']['label'] == 'dangerous' for r in xs)
        out[sysn] = {'dangerous_days': len(dang), 'missed': missed, 'missed_rate': missed / len(dang) if dang else None,
                     'missed_upper_95': S.upper(missed, len(dang)) if dang else None,
                     'safe_days': len(safe), 'stopped_for_nothing': stopped, 'stopped_rate': stopped / len(safe) if safe else None,
                     'stopped_range_95': [lo, hi], 'stops_per_worker_hour': stopped / hours if hours else None,
                     'slow_down_for_nothing': slowed,
                     'stops': len(stops), 'stops_right': right(stops), 'stops_right_share': right(stops) / len(stops) if stops else None,
                     'mild': len(mild), 'mild_right': right(mild), 'mild_right_share': right(mild) / len(mild) if mild else None}
    return out


REASONS = {'above_limit': 'Heat above the official limit', 'heat_strain': "The worker's body is heating up",
           'over_build_up': 'New worker over the build-up schedule', 'ban_work': 'Outdoor work in the midday ban hours'}


def by_reason(rows: list[dict]) -> dict:
    """Dangerous days missed per reason they are dangerous (a day can have several), and which days only one of the two
    single-method baselines catches: shows whether the site rules and the body model find the same dangers or different ones."""
    dang = [r for r in rows if 'error' not in r['result'] and r['ref']['label'] == 'dangerous']
    systems = [s for s in SYSTEMS if s not in ('always_normal', 'always_stop') and all(r['result'].get(s) is not None for r in dang)]
    miss = {s: (lambda r, s=s: shown_normal(r['result'][s], r['result'].get('what') if s == 'solguard' else None)) for s in systems}
    out = {'reasons': {}}
    for k in REASONS:
        sub = [r for r in dang if k in r['ref']['why']]
        out['reasons'][k] = {'days': len(sub)} | {s: sum(1 for r in sub if miss[s](r)) for s in systems}
    site, body = miss['niosh_site_only'], miss['strain_only']
    out['caught_only_by'] = {'niosh_site_only': sum(1 for r in dang if body(r) and not site(r)),
                             'strain_only': sum(1 for r in dang if site(r) and not body(r)),
                             'neither': sum(1 for r in dang if site(r) and body(r)),
                             'neither_solguard_missed': sum(1 for r in dang if site(r) and body(r) and miss['solguard'](r))}
    return out


def by_group(rows: list[dict]) -> dict:
    out = {}
    keys = sorted({k for r in rows for k in r['groups']})
    for k in keys:
        for v in sorted({r['groups'][k] for r in rows}):
            sub = [r for r in rows if r['groups'][k] == v]
            s = score(sub)['solguard']
            out[f'{k}={v}'] = {x: s[x] for x in ('dangerous_days', 'missed', 'safe_days', 'stopped_for_nothing', 'slow_down_for_nothing')}
    return out


def speed(rows: list[dict]) -> dict:
    """Cost of one worker-day through the real dashboard path (writing the uploads, all agents, the central engine,
    Agent 6, both views): wall time and processor time, per day and per simulated worker-minute. An upper bound for the
    live system, which only adds the newest minute."""
    rows = [r for r in rows if r.get('seconds') is not None]
    if not rows:
        return {}
    sec, cpu = np.array([r['seconds'] for r in rows]), np.array([r['cpu_s'] for r in rows])
    per_min = sec / np.array([max(r['minutes'], 1) for r in rows])
    return {'days': len(rows), 'median_s_per_day': round(float(np.median(sec)), 2), 'p95_s_per_day': round(float(np.percentile(sec, 95)), 2),
            'median_cpu_s_per_day': round(float(np.median(cpu)), 2), 'median_ms_per_worker_minute': round(1000 * float(np.median(per_min)), 1),
            'total_minutes': round(float(sec.sum()) / 60, 1)}


def chart(scores: dict, path) -> None:
    """Trade-off chart: danger missed (x) vs safe days stopped for nothing (y), one point per system."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=130)
    names = {'solguard': 'SOLGUARD', 'always_normal': 'Always "normal"', 'always_stop': 'Always "stop"',
             'niosh_site_only': 'NIOSH table, site heat only', 'strain_only': 'Body-heat model only',
             'heat_index_nws': 'Heat Index (NWS / OSHA app)', 'hong_kong': 'Hong Kong work warning',
             'acgih_body': 'ACGIH body limits', 'psi_moran': 'Strain index (Moran PSI)', 'twl': 'Thermal Work Limit'}
    for k, v in scores.items():
        if k == 'checks':
            continue
        x, y = 100 * (v['missed_rate'] or 0), 100 * (v['stopped_rate'] or 0)
        ax.scatter([x], [y], s=70 if k == 'solguard' else 40, color='#c2410c' if k == 'solguard' else '#64748b', zorder=3)
        ax.annotate(names[k], (x, y), textcoords='offset points', xytext=(6, 6), fontsize=8)
    ax.set_xlabel('Dangerous days shown as "normal work" (%)')
    ax.set_ylabel('Safe days told to stop work (%)')
    ax.set_title('Safety vs over-caution (lower left is better)', fontsize=10)
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def rescore(path) -> dict:
    """A checking program was fixed (second version number): re-label the stored days and score them again, without
    running the system again."""
    from bench.card import OUT
    old = json.loads(path.read_text())
    rows = []
    for r in old['rows']:
        d = draw(int(r['id'][1:]))
        rows.append({**r, 'ref': label(d)})
    keep = [r for r in rows if r['ref']['label'] != 'borderline']
    res = {'drawn': old['drawn'], 'relabelled_from': str(path), 'days': len(keep), 'became_borderline': len(rows) - len(keep),
           'errors': sum('error' in r['result'] for r in keep),
           'scores': {'all': score(keep), 'dev': score(keep, 'dev'), 'test': score(keep, 'test')},
           'groups': by_group([r for r in keep if 'error' not in r['result']]),
           'privacy_leaks': sum(len(r['result'].get('privacy') or []) for r in keep), 'rows': keep}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'chain_bench.json').write_text(json.dumps(res, indent=1, default=str))
    chart(res['scores']['all'], OUT / 'chain_tradeoff.png')
    return res


def main(target: int = TARGET) -> dict:
    from bench.card import OUT
    days, drawn = select(target)
    print(f"selected {len(days)} days; drawn {sum(drawn.values())}: {drawn}")
    rows = run(days)
    res = {'drawn': drawn, 'days': len(rows), 'errors': sum('error' in r['result'] for r in rows),
           'scores': {'all': score(rows), 'dev': score(rows, 'dev'), 'test': score(rows, 'test')},
           'groups': by_group([r for r in rows if 'error' not in r['result']]),
           'privacy_leaks': sum(len(r['result'].get('privacy') or []) for r in rows), 'speed': speed(rows),
           'by_reason': by_reason(rows), 'rows': rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'chain_bench.json').write_text(json.dumps(res, indent=1, default=str))
    chart(res['scores']['all'], OUT / 'chain_tradeoff.png')
    try:
        from workload.mlops import log_run
        a = res['scores']['all']['solguard']
        log_run('bench-chain', f'chain benchmark {len(rows)} days', {'target': target, 'drawn': drawn},
                {'days': len(rows), 'errors': res['errors'], 'missed': a['missed'], 'dangerous_days': a['dangerous_days'],
                 'stopped_for_nothing': a['stopped_for_nothing'], 'safe_days': a['safe_days'], 'privacy_leaks': res['privacy_leaks']},
                artifacts=[OUT / 'chain_bench.json', OUT / 'chain_tradeoff.png'], tags={'stage': 'benchmark'})
    except Exception as e:  # noqa: BLE001
        print('MLflow not updated:', e)
    print(json.dumps({k: res[k] for k in ('drawn', 'days', 'errors', 'privacy_leaks', 'speed')}))
    print('checks:', {k: v for k, v in res['scores']['all']['checks'].items() if not k.endswith('_days')})
    for k, v in res['scores']['all'].items():
        if k == 'checks':
            continue
        print(f"{k:16s} missed {v['missed']}/{v['dangerous_days']}  stopped-for-nothing {v['stopped_for_nothing']}/{v['safe_days']}"
              f"  slow-down-for-nothing {v['slow_down_for_nothing']}")
    return res


if __name__ == '__main__':
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else TARGET)
