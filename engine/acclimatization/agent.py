"""SOLGUARD Agent 4, Acclimatization Assessment: is this worker used to working in this heat yet?

Rules from occupational heat-stress guidance, no machine learning:
  NIOSH 2016 (Criteria for a Recommended Standard, Occupational Exposure to Heat and Hot Environments, ch. 4):
    acclimatization takes about 7-14 days of work in the heat; a new worker starts at 20 % of the usual heat exposure
    on day 1 and adds 20 % a day; a worker with previous heat experience (or returning) goes 50 / 60 / 80 / 100 %
    over days 1-4; it can be lost after about a week away from hot work.
  ACGIH TLV (Heat Stress and Strain): a noticeable loss after 4 days away; unacclimatized workers are judged against
    the Action Limit (NIOSH: Recommended Alert Limit, RAL), acclimatized ones against the TLV (NIOSH: REL).
Three kinds of evidence, as the brief asks:
  heat-exposure history   days with hot work, their length, consecutive days, whether the build-up was gradual, days
                          away. A heat day is >= 60 working minutes with the wristband worn while it was hot (NIOSH
                          category >= 1). Measured: Agent 2's minutes at the worker's position. Estimated: minutes
                          the wristband was worn and moving while the GPS had no fix (indoors, under slabs, beside
                          steel), counted only when the site's shade WBGT was >= 3 C into category 1 and the last fix before
                          the gap was not a cool place, so a GPS gap does not make a worker "acclimatized" sooner. Today's build-up budget counts every worn minute of a GPS gap
                          in a hot hour as hot work (the other cautious side: an earlier break, never a later one).
  physiological trend     heart rate while working in comparable heat and effort (2 C WBGT bands x 100 W effort bands,
                          Agent 1's watts), from Agent 3's cleaned readings only, at least 5 readings per band and day;
                          and the 1-min recovery heart rate when the wristband sends a reading every 1-2 min
                          (acclimatization lowers both); a rise is flagged for health staff. Not checked for a worker
                          whose heart rate is not a heat sign (the register's medicine flag)
  profile and absences    the register's start date on this site, previous heat experience, a return date, and the
                          supervisor's "treat as not used to the heat" (stricter only: it can never skip the build-up)
Output: status, which limit applies (REL or RAL), today's step in the build-up with the hot-work minutes it allows
(the NIOSH percentages of the site's shift length, Heat rules), and how sure the agent is. Daily summaries are derived
values only (no raw readings); 60 days are kept. The heart-rate trend is health data: medical staff only.
"""
import datetime as dt

import numpy as np

VERSION = '0.2.0'
HEAT_DAY_MIN = 60          # working minutes at category >= 1 that make a "heat day"
FULL_DAY_MIN = 480         # the usual full exposure the NIOSH percentages refer to (an 8 h shift; the site can set its own)
ACCLIMATIZED_DAYS = 7      # heat days in a row (gaps <= GAP_OK) to count as acclimatized (NIOSH 7-14 days)
GAP_OK = 3                 # days without heat that do not break the run (ACGIH: noticeable loss after 4)
LOSS_DAYS = 4              # this many days away: partly lost
RESET_DAYS = 7             # a week or more away: start again (NIOSH)
NEW_SCHEDULE = [0.2, 0.4, 0.6, 0.8, 1.0]
EXPERIENCED_SCHEDULE = [0.5, 0.6, 0.8, 1.0]
KEEP_DAYS = 60
HR_TREND_BPM_DAY = 1.0     # heart rate at comparable work changing by more than this per day counts as a trend
MIN_READINGS = 5           # cleaned heart-rate readings per comparable band and day for that day's median to count
EFFORT_BAND_W = 100        # effort bands for comparable work (Agent 1's watts)
WORN_MAX_GAP_MIN = 10      # a reading stands for the minutes until the next one, at most this long (the wristband was worn)
ESTIMATE_MARGIN_C = 3.0    # GPS-gap minutes count toward heat days only when the site's shade WBGT is this far above
                           # NIOSH category 1: an interior can be cooler than the site's shade (basements, deep floors);
                           # 3 C keeps interiors up to 3 C cooler from making anyone "acclimatized" early (eval_agent4)


def _d(s: str) -> dt.date:
    return dt.date.fromisoformat(s[:10])


def comparable_key(wbgt: float, effort_w: float) -> str:
    """Bins in which daily heart rates are compared: WBGT 2 C bands x effort 100 W bands (e.g. '28|300-400W')."""
    lo = int(np.floor(effort_w / EFFORT_BAND_W) * EFFORT_BAND_W)
    return f'{int(np.floor(wbgt / 2) * 2)}|{lo}-{lo + EFFORT_BAND_W}W'


def run_of_heat_days(days: list[dt.date], today: dt.date) -> tuple[int, int | None, list[dt.date]]:
    """(heat days in the current run, days since the last heat day before today, the run's dates). A run allows
    gaps of up to GAP_OK days and must reach today (or end within GAP_OK days before it)."""
    past = sorted(d for d in days if d < today)
    if not past:
        return 0, None, []
    since = (today - past[-1]).days
    if since - 1 > GAP_OK:
        return 0, since, []
    run = [past[-1]]
    for d in reversed(past[:-1]):
        if (run[-1] - d).days - 1 > GAP_OK:
            break
        run.append(d)
    return len(run), since, sorted(run)


def _hr_trend(history: dict, run: list[dt.date], hr_ok: bool = True) -> dict:
    """Day-by-day heart rate at comparable work (the most common WBGT/effort bin of the run) and recovery heart rate."""
    if not hr_ok:
        return {'bin': None, 'days': 0, 'slope_bpm_per_day': None, 'trend': 'not_checked', 'why': 'hr_not_a_heat_sign',
                'recovery': 'not_checked'}
    bins = {}
    for d in run:
        for k, v in (history.get(d.isoformat(), {}).get('hrWork') or {}).items():
            if v.get('n', 0) >= MIN_READINGS and k.endswith('W'):  # older summaries used workload words: not comparable
                bins.setdefault(k, []).append((d, v['median']))
    out = {'bin': None, 'days': 0, 'slope_bpm_per_day': None, 'trend': 'unknown'}
    if bins:
        k, pts = max(bins.items(), key=lambda kv: len(kv[1]))
        out.update(bin=k, days=len(pts))
        if len(pts) >= 3:
            x = np.array([(d - pts[0][0]).days for d, _ in pts], float)
            s = float(np.polyfit(x, [h for _, h in pts], 1)[0])
            out.update(slope_bpm_per_day=round(s, 2), first=round(pts[0][1]), last=round(pts[-1][1]),
                       trend='improving' if s <= -HR_TREND_BPM_DAY else 'worsening' if s >= HR_TREND_BPM_DAY else 'no change')
    rec = [(d, history[d.isoformat()]['hr1Rec']) for d in run if history.get(d.isoformat(), {}).get('hr1Rec')]
    out['recovery'] = 'not_checked'  # needs a reading every 1-2 min around the stops (Agent 3's dense check)
    if len(rec) >= 3:
        x = np.array([(d - rec[0][0]).days for d, _ in rec], float)
        r = float(np.polyfit(x, [h for _, h in rec], 1)[0])
        out['recovery_slope_bpm_per_day'] = round(r, 2)
        out['recovery'] = 'improving' if r <= -HR_TREND_BPM_DAY else 'worsening' if r >= HR_TREND_BPM_DAY else 'no change'
    elif rec:
        out['recovery'] = 'unknown'
    return out


def assess(history: dict, profile: dict | None, today: dt.date, today_heat_min: float = 0.0,
           full_day_min: float = FULL_DAY_MIN) -> dict:
    """history: {date: daily summary}; profile: register entry (startDate, heatExperienced, returnDate, heatHoldBack,
    hrUnreliable); today_heat_min: hot working minutes so far today (Agent 2, with a GPS gap's worn minutes counted
    as hot); full_day_min: the site's shift length, which the NIOSH percentages refer to."""
    profile = profile or {}
    full_day_min = float(full_day_min or FULL_DAY_MIN)
    heat_days = [_d(k) for k, v in history.items() if (v.get('heatMin') or 0) >= HEAT_DAY_MIN]
    present = [_d(k) for k, v in history.items() if v.get('present')]
    n_run, since, run = run_of_heat_days(heat_days, today)
    last14 = [d for d in heat_days if 0 < (today - d).days <= 14]
    start = _d(profile['startDate']) if profile.get('startDate') else None
    ret = _d(profile['returnDate']) if profile.get('returnDate') else None
    experienced = bool(profile.get('heatExperienced'))
    reasons = []
    away = None if since is None else since - 1          # whole days without hot work before today
    if ret is not None and ret <= today and (today - ret).days < RESET_DAYS:   # back from an absence (register)
        run = [d for d in run if d >= ret]
        n_run, returning = len(run), True
    else:
        returning = away is not None and away >= RESET_DAYS                    # a week or more away: start again
    if not returning and run:  # building back up after time away from an earlier run that had reached "used to the heat"
        prev = [d for d in heat_days if d < run[0]]
        if prev and (run[0] - prev[-1]).days - 1 >= LOSS_DAYS:
            returning = run_of_heat_days(prev, prev[-1] + dt.timedelta(days=1))[0] >= (
                len(EXPERIENCED_SCHEDULE) if experienced else ACCLIMATIZED_DAYS)
    fast = experienced or returning or (away is not None and away >= LOSS_DAYS)
    need = len(EXPERIENCED_SCHEDULE) if fast and (returning or experienced) else ACCLIMATIZED_DAYS
    new = start is not None and (today - start).days < 14
    if n_run >= need and not (away is not None and away >= LOSS_DAYS) and profile.get('heatHoldBack'):
        status, schedule = 'held_back', EXPERIENCED_SCHEDULE   # the supervisor's stricter choice: RAL, full build-up kept
        reasons.append('held_back_by_supervisor')
    elif n_run >= need and not (away is not None and away >= LOSS_DAYS):
        status, schedule = 'acclimatized', None
        reasons.append('heat_days_in_a_row')
    elif returning:
        status, schedule = 'returning', EXPERIENCED_SCHEDULE
        reasons.append('back_after_absence')
    elif away is not None and away >= LOSS_DAYS:
        status, schedule = 'losing', EXPERIENCED_SCHEDULE
        reasons.append('days_away')
    elif n_run > 0:
        status, schedule = ('new' if new else 'acclimatizing'), (EXPERIENCED_SCHEDULE if experienced else NEW_SCHEDULE)
        reasons.append('new_on_site' if new else 'building_up')
    else:
        status = 'new' if new else 'not_acclimatized' if heat_days or present else 'unknown'
        schedule = EXPERIENCED_SCHEDULE if experienced else NEW_SCHEDULE
        reasons.append('new_on_site' if new else 'no_recent_heat' if heat_days or present else 'no_history')
    plan = None
    if schedule is not None:
        day = 2 if status == 'losing' else min(n_run + 1, len(schedule))  # partly lost: second step of the faster schedule
        share = schedule[day - 1]
        allowed = round(share * full_day_min)
        plan = {'day': day, 'of': len(schedule), 'share': share, 'allowed_min': allowed, 'used_min': round(today_heat_min),
                'left_min': max(0, allowed - round(today_heat_min)), 'over': today_heat_min > allowed,
                'schedule': 'experienced' if schedule is EXPERIENCED_SCHEDULE else 'new', 'full_day_min': round(full_day_min)}
    # was the build-up gradual? each day of the current run within its step's allowance
    gradual = None
    if run and status not in ('acclimatized', 'held_back'):
        sch = EXPERIENCED_SCHEDULE if fast else NEW_SCHEDULE
        gradual = all((history[d.isoformat()].get('heatMin') or 0) <= sch[min(i, len(sch) - 1)] * full_day_min * 1.1
                      for i, d in enumerate(run))
        if not gradual:
            reasons.append('not_gradual')
    hr = _hr_trend(history, (run if run else sorted(d for d in heat_days if d < today))[-14:],  # the last 2 weeks, complete days
                   hr_ok=not profile.get('hrUnreliable'))
    if hr['trend'] == 'worsening':
        reasons.append('hr_rising_over_days')
    limit = 'REL' if status == 'acclimatized' else 'RAL'
    known = bool(history) or bool(start) or bool(ret)
    conf = 0.2 if not known else min(1.0, 0.4 + 0.05 * len([k for k in history if (today - _d(k)).days <= 14]) + (0.1 if start else 0))
    # heat days reached only with estimated minutes (GPS gaps) make the count less sure
    est = [d for d in run if (history[d.isoformat()].get('heatMinMeasured', history[d.isoformat()].get('heatMin')) or 0) < HEAT_DAY_MIN]
    if run:
        conf -= 0.2 * len(est) / len(run)
    if status == 'acclimatized' and hr['trend'] == 'worsening':
        conf = min(conf, 0.5)
    conf = max(conf, 0.1)
    sim = sum(1 for k, v in history.items() if v.get('simulated') and (today - _d(k)).days <= 14)
    recent = [k for k in history if 0 < (today - _d(k)).days <= 14]
    return {
        'agent': 'acclimatization', 'version': VERSION, 'date': today.isoformat(), 'status': status, 'limit': limit,
        'acclimatized': status == 'acclimatized',
        'history': {'heat_days_14': len(last14), 'run_days': n_run, 'days_since_heat': since,
                    'days_on_site_14': len([d for d in present if 0 < (today - d).days <= 14]),
                    'heat_min_by_day': {d.isoformat(): round(history[d.isoformat()].get('heatMin') or 0) for d in sorted(heat_days)[-14:]},
                    'heat_min_estimated_14': round(sum(history[k].get('heatMinEstimated') or 0 for k in recent)),
                    'estimated_heat_days': len(est), 'gradual': gradual, 'simulated_days': sim},
        'profile': {'start': profile.get('startDate'), 'experienced': experienced, 'return': profile.get('returnDate'),
                    'held_back': bool(profile.get('heatHoldBack'))},
        'today': plan, 'physiology': hr, 'reasons': reasons, 'confidence': round(conf, 2),
        'kind': 'rule (NIOSH 2016 acclimatization schedule, ACGIH TLV)',
    }


def daily_summary(minutes, readings, rec_bouts: list[dict] | None = None, site=None, hr_ok: bool = True) -> dict:
    """One day of one worker, derived. minutes: Agent 2's per-minute frame (time, state, cat, wbgt, effort_w), only
    where the GPS gave a position; readings: the wristband's (time, hr, and hrq / steps / acc when sent);
    rec_bouts: Agent 3's recovery bouts from the cleaned readings; site(t) -> {'shade': the site's WBGT without sun,
    'p95': the hour's map 95th percentile} for the minutes without a position; hr_ok: False when the register says heart
    rate is not a heat sign for this worker (no heart-rate values kept).
    heatMin = heatMinMeasured + heatMinEstimated (the heat-day count); budgetMin: the build-up budget's hot minutes."""
    import pandas as pd
    from heatsim import niosh as N
    from physiology import agent as A3
    out = {'present': True, 'heatMin': 0, 'heatMinMeasured': 0, 'heatMinEstimated': 0, 'budgetMin': 0, 'workMin': 0,
           'wornMin': 0, 'wbgtMax': None, 'hrWork': {}, 'hr1Rec': None, 'hrChecked': bool(hr_ok)}
    m = minutes.copy() if minutes is not None and len(minutes) else pd.DataFrame(columns=['time', 'state', 'cat', 'wbgt', 'effort_w'])
    if len(m):
        m['time'] = pd.to_datetime(m['time']).dt.floor('min')
        work = m['state'] == 'work'
        # measured: at a fresh GPS fix only (Agent 2 holds the last position 10 min; the worker may have gone indoors)
        hot = work & (m['cat'] >= 1) & m['wbgt'].notna() & (m['fresh'].eq(True) if 'fresh' in m else True)
        out['heatMinMeasured'] = int(hot.sum())
        out['workMin'] = int(work.sum())
        w = m['wbgt'].dropna()
        out['wbgtMax'] = None if w.empty else round(float(w.max()), 1)
    x = None
    if readings is not None and len(readings) and 'hr' in readings:
        x = readings.assign(time=pd.to_datetime(readings['time'])).dropna(subset=['hr']).sort_values('time').reset_index(drop=True)
    if x is not None and len(x):
        # minutes the wristband was worn: each reading stands for the minutes until the next one (at most 10)
        x['move'] = A3.movement(x)
        every = x['time'].diff().dt.total_seconds().div(60).median() if len(x) > 1 else 1.0
        tail = int(min(max(round(every or 1) - 1, 0), WORN_MAX_GAP_MIN - 1))  # the last reading covers its own interval
        grid = pd.DataFrame({'time': pd.date_range(x['time'].iloc[0].floor('min'),
                                                   x['time'].iloc[-1].floor('min') + pd.Timedelta(minutes=tail), freq='1min')})
        r = x[['time', 'move']].assign(time=x['time'].dt.floor('min')).drop_duplicates('time', keep='last')
        g = pd.merge_asof(grid, r.assign(worn=True), on='time', direction='backward',
                          tolerance=pd.Timedelta(minutes=WORN_MAX_GAP_MIN - 1))
        g = g[g['worn'].eq(True)]
        out['wornMin'] = int(len(g))
        fixed = m['wbgt'].notna() & (m['fresh'].eq(True) if 'fresh' in m else True) if len(m) else None
        st = dict(zip(m['time'], m['state'])) if len(m) else {}
        held_hot = set(m.loc[~fixed & (m['state'] == 'work') & (m['cat'] >= 1) & m['wbgt'].notna(), 'time']) if len(m) else set()
        hours = {}

        def cat(t, k):
            h = t.floor('h')
            if h not in hours:
                hours[h] = site(t) if site else None
            v = (hours[h] or {}).get(k)
            return -1 if v is None or not np.isfinite(v) else int(N.category(v))
        def shade_wbgt(t):
            cat(t, 'shade')  # fills the hour cache
            v = (hours[t.floor('h')] or {}).get('shade')
            return -np.inf if v is None or not np.isfinite(v) else float(v)
        gap = g[~g['time'].isin(set(m.loc[fixed, 'time']) if len(m) else set())]  # no fresh fix (lost or held)
        if len(gap):
            moving = gap['move'].eq('active').to_numpy() | np.array([st.get(t) == 'work' for t in gap['time']])
            # a gap that starts in a cool place (an air-conditioned office the GPS cannot see into) is not hot work
            if len(m):
                kn = m.loc[fixed, ['time', 'state']].sort_values('time')  # a held position is not a fix
                prev = pd.merge_asof(gap[['time']], kn.rename(columns={'state': 'before'}), on='time', direction='backward')['before']
                moving &= ~prev.eq('recovery').to_numpy()
            shade_hot = np.array([shade_wbgt(t) >= N.BOUNDS[0] + ESTIMATE_MARGIN_C for t in gap['time']])
            out['heatMinEstimated'] = int((moving & shade_hot).sum())
        # the budget: hot work at a fresh fix, plus every minute without a fresh fix (GPS lost, or a position held
        # from before) that was not rest, in an hour when the site was hot (the cautious side: an earlier break)
        fix_set = set(m.loc[fixed, 'time']) if len(m) else set()
        loose = (set(g['time']) | held_hot) - fix_set
        out['budgetMin'] = int(sum(1 for t in loose if st.get(t) not in ('recovery', 'hot_rest')
                                   and (t in held_hot or (bool(site) and cat(t, 'p95') >= 1))))  # no heat map: nothing known
        if len(m):
            out['budgetMin'] += int(((m['state'] == 'work') & (m['cat'] >= 1) & fixed).sum())
        if hr_ok and len(m):
            ok = A3.clean(x).eq('').to_numpy()
            c = x.loc[ok, ['time', 'hr']].assign(time=lambda d: d['time'].dt.floor('min'))
            wk = m.loc[(m['state'] == 'work') & m['wbgt'].notna() & m['effort_w'].notna(), ['time', 'wbgt', 'effort_w']]
            j = c.merge(wk, on='time', how='inner')  # one row per cleaned reading: n counts readings, not minutes
            if len(j):
                j['k'] = [comparable_key(a, b) for a, b in zip(j['wbgt'], j['effort_w'])]
                out['hrWork'] = {k: {'median': round(float(v['hr'].median()), 1), 'n': int(len(v))} for k, v in j.groupby('k')}
    elif len(m):
        out['budgetMin'] = int(((m['state'] == 'work') & (m['cat'] >= 1) & m['wbgt'].notna()).sum())
    out['heatMin'] = out['heatMinMeasured'] + out['heatMinEstimated']
    if out['budgetMin'] == 0 and out['wornMin'] == 0 and len(m) == 0 and (x is None or not len(x)):
        out['present'] = False
    good = [b['hr1'] for b in rec_bouts or [] if b.get('hr1') is not None]
    if good and hr_ok:
        out['hr1Rec'] = round(float(np.mean(good)), 1)
    return out


def prune(history: dict, today: dt.date) -> dict:
    return {k: v for k, v in history.items() if (today - _d(k)).days <= KEEP_DAYS}
