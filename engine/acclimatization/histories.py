"""Generated work histories with known answers for Agent 4 (acclimatization). Generated data only: no real worker.

Each history is one worker over several weeks: which days they came to the site, each day's minutes as Agent 2 would
give them (state, WBGT at their position) and the wristband readings (heart rate, steps), with the truth known:
  true hot-work minutes   working minutes at NIOSH category >= 1 at the worker's real place, also inside GPS gaps
  true heat day           >= 60 true hot-work minutes
  oracle status           NIOSH 2016 / ACGIH written out separately from the agent (oracle()), from the true heat
                          days and the register: used to the heat after 7 heat days (4 when experienced or back from
                          a week or more away), gaps of up to 3 days allowed, 4-6 days away = partly lost.
What can be planted:
  GPS gaps        'hot_interior': inside the structure, no air conditioning (true WBGT = the site's shade WBGT)
                  'cool_interior': a basement or deep interior, cooler than the site's shade (stress test)
                  'ac_office': in an air-conditioned office right after a break in a cool place (truly cool)
  season          'hot' (even the shade is hot) or 'mild' (shade below category 1, the sunny side hot)
  readings        every 1 or 6 min, motion spikes, a heart rate that falls / stays / rises with heat days
  register        start date, experienced, return date, medicine flag, "treat as not used to the heat"
  build-up        followed (the supervisor keeps to NIOSH's daily share) or pushed (full days from day 1)
"""
import datetime as dt

import numpy as np
import pandas as pd

from acclimatization import agent as A4
from heatsim import niosh as N

D0 = dt.date(2026, 6, 1)
SHIFT_START_H = 6
NEED_NEW, NEED_FAST, GAP_OK, LOSS, RESET = 7, 4, 3, 4, 7   # NIOSH 2016 ch. 4, ACGIH TLV: the oracle's own copy


def site_fn(season: str):
    """The site as a whole by hour: shade WBGT (no sun) and the hour's 95th percentile (the sunny side)."""
    def f(t):
        h = pd.Timestamp(t).hour + pd.Timestamp(t).minute / 60
        rise = max(0.0, 1 - abs(h - 13.5) / 7.5)  # warmest mid-afternoon
        shade = (26.2 + 4.0 * rise) if season == 'hot' else (21.5 + 3.5 * rise)
        return {'shade': shade, 'p95': shade + (4.0 if season == 'hot' else 5.5)}
    return f


def oracle(heat_days: list[dt.date], today: dt.date, experienced: bool, return_date: dt.date | None) -> dict:
    """Should the worker count as used to the heat today? From the true heat days (before today)."""
    past = sorted(d for d in heat_days if d < today)
    if return_date and return_date <= today and (today - return_date).days < RESET:
        past = [d for d in past if d >= return_date]
        fast = True
    else:
        fast = experienced
    if not past:
        return {'acclimatized': False, 'run': 0}
    away = (today - past[-1]).days - 1
    run = [past[-1]]
    for d in reversed(past[:-1]):
        if (run[-1] - d).days - 1 > GAP_OK:
            break
        run.append(d)
    if away > GAP_OK:
        run = []
    if away >= RESET:
        fast = True
    if run and not fast:  # back after >= 4 days away from a run that was long enough to be used to the heat
        before = [d for d in past if d < run[-1]]
        if before and (run[-1] - before[-1]).days - 1 >= LOSS:
            prior = [before[-1]]
            for d in reversed(before[:-1]):
                if (prior[-1] - d).days - 1 > GAP_OK:
                    break
                prior.append(d)
            fast = len(prior) >= NEED_NEW
    need = NEED_FAST if fast else NEED_NEW
    return {'acclimatized': len(run) >= need and away < LOSS, 'run': len(run), 'need': need, 'away': away}


def spec(**k) -> dict:
    base = {'days': 28, 'experienced': False, 'start': 0, 'return_day': None, 'absent': [], 'gap_share': 0.0, 'gap_kind': None,
            'season': 'hot', 'every': 6, 'follow': True, 'shift_h': 8, 'medicine': False, 'hold_back': False,
            'hr_adapt': 'improving', 'spikes': True, 'off_weekday': 4, 'seed': 1}
    return base | k


def _day(s: dict, d: int, present_n: int, rng) -> dict:
    """One day on site: Agent 2's minutes, the readings, the truth."""
    date = D0 + dt.timedelta(days=d)
    site = site_fn(s['season'])
    full = 60 * s['shift_h']
    sched = A4.EXPERIENCED_SCHEDULE if (s['experienced'] or (s['return_day'] is not None and d >= s['return_day'])) else A4.NEW_SCHEDULE
    share = sched[min(present_n, len(sched) - 1)] if s['follow'] else 1.0
    span = int(round(share * full))
    t0 = pd.Timestamp(date) + pd.Timedelta(hours=SHIFT_START_H)
    t = pd.date_range(t0, periods=span, freq='1min')
    work = np.array([(i % 60) < 50 for i in range(span)])   # 50 min work, 10 min break in a cool place
    gap = np.zeros(span, bool)
    if s['gap_kind'] and s['gap_share'] > 0:
        for h in range(0, span, 60):  # GPS lost for part of each work hour
            n = int(round(50 * s['gap_share']))
            if s['gap_kind'] == 'ac_office':
                a = h if h > 0 else None  # the hour's first minutes, straight after the break in a cool place
                if a is not None:
                    gap[a:min(a + n, span)] = True
            else:
                a = h + int(rng.integers(0, max(1, 50 - n + 1)))
                gap[a:min(a + n, h + 50, span)] = True
    shade = np.array([site(x)['shade'] for x in t])
    p95 = np.array([site(x)['p95'] for x in t])
    out_w = shade + rng.uniform(0.3, 1.0, span) * (p95 - shade)            # in the open, somewhere between shade and sun
    inside = {'ac_office': np.full(span, 21.0), 'cool_interior': shade - s.get('interior_below', 2.0)}.get(s['gap_kind'], shade)
    true_w = np.where(gap, inside, np.where(work, out_w, shade - 2.5))
    # Agent 2: a position is held 10 min after the last fix (exposure.agent.HOLD_FIX); after that WBGT is unknown
    a2_w = true_w.copy()
    held = np.zeros(span, bool)
    for i in range(span):
        if gap[i]:
            j = i
            while j > 0 and gap[j - 1]:
                j -= 1
            if i - j < 9 and j > 0:
                a2_w[i], held[i] = a2_w[j - 1], True
            else:
                a2_w[i] = np.nan
    state = np.where(work, 'work', 'recovery')
    mins = pd.DataFrame({'time': t, 'state': state, 'wbgt': a2_w, 'cat': N.category(a2_w).astype(int),
                         'effort_w': np.where(work, rng.normal(350, 20, span), 120.0), 'fresh': ~gap})
    true_hot = int((work & (N.category(true_w) >= 1)).sum())
    # wristband
    every = s['every']
    idx = np.arange(0, span, every)
    adapt = {'improving': -1.6, 'flat': 0.0, 'worsening': 1.6}[s['hr_adapt']] * min(present_n, 8)
    hr = 78 + np.where(work[idx], 42, 18) + 1.2 * np.clip(true_w[idx] - 25, 0, None) + adapt + rng.normal(0, 2.5, len(idx))
    if s['spikes']:
        sp = rng.random(len(idx)) < 0.05
        hr = np.where(sp, hr + 40, hr)
    steps = np.cumsum(np.where(work, 55, 1))[idx]
    reads = pd.DataFrame({'time': t[idx], 'hr': np.round(hr), 'steps': steps, 'hrq': 0.9})
    return {'date': date, 'minutes': mins, 'readings': reads, 'site': site, 'true_hot': true_hot,
            'held_hot': int((held & (N.category(a2_w) >= 1) & ~(N.category(true_w) >= 1)).sum())}


def run_history(s: dict, keep_days: bool = False) -> dict:
    """The real chain each day: daily_summary (yesterday and before) and assess (today, with today's minutes so far
    as the budget). Returns per-day agent output and truth."""
    from physiology import agent as A3
    rng = np.random.default_rng(s['seed'])
    profile = {'startDate': (D0 + dt.timedelta(days=s['start'])).isoformat(), 'heatExperienced': s['experienced'] or None,
               'returnDate': (D0 + dt.timedelta(days=s['return_day'])).isoformat() if s['return_day'] is not None else None,
               'hrUnreliable': s['medicine'] or None, 'heatHoldBack': s['hold_back'] or None}
    hist, true_days, rows, present_n = {}, [], [], 0
    for d in range(s['start'], s['days']):
        date = D0 + dt.timedelta(days=d)
        on = date.weekday() != s['off_weekday'] and d not in s['absent']
        if s['return_day'] is not None and d == s['return_day']:
            present_n = 0
        day = _day(s, d, present_n, rng) if on else None
        if day is not None:
            x = day['readings'].copy()
            x['move'] = A3.movement(x)
            rec = A3.recovery_bouts(x[A3.clean(x).eq('')].reset_index(drop=True)) if not s['medicine'] else []
            summ = A4.daily_summary(day['minutes'], day['readings'], rec, site=day['site'], hr_ok=not s['medicine'])
        a = A4.assess(hist, profile, date, summ['budgetMin'] if day else 0.0, full_day_min=60 * s['shift_h'])
        o = oracle(true_days, date, s['experienced'], D0 + dt.timedelta(days=s['return_day']) if s['return_day'] is not None else None)
        rows.append({'day': d, 'date': date.isoformat(), 'present': on, 'status': a['status'], 'limit': a['limit'],
                     'today': a['today'], 'reasons': a['reasons'], 'confidence': a['confidence'],
                     'physiology': a['physiology'], 'oracle': o,
                     'true_hot': day['true_hot'] if day else 0, 'budget': summ['budgetMin'] if day else 0,
                     'measured': summ['heatMinMeasured'] if day else 0, 'estimated': summ['heatMinEstimated'] if day else 0,
                     'hr_kept': bool(summ['hrWork']) if day else False})
        if day is not None:
            hist[date.isoformat()] = summ
            if day['true_hot'] >= A4.HEAT_DAY_MIN:
                true_days.append(date)
            present_n += 1
    return {'spec': s, 'days': rows, **({'history': hist} if keep_days else {})}


def measured_only(res: dict, s: dict) -> list[dict]:
    """The same history judged the old way (GPS gaps never counted): how often a worker would stay stuck on RAL."""
    hist = res['history']
    old = {k: {**v, 'heatMin': v['heatMinMeasured']} for k, v in hist.items()}
    profile = {'startDate': (D0 + dt.timedelta(days=s['start'])).isoformat(), 'heatExperienced': s['experienced'] or None,
               'returnDate': (D0 + dt.timedelta(days=s['return_day'])).isoformat() if s['return_day'] is not None else None}
    return [A4.assess({k: v for k, v in old.items() if k < r['date']}, profile, dt.date.fromisoformat(r['date']),
                      full_day_min=60 * s['shift_h']) for r in res['days']]


def test_set(n: int = 60, seed: int = 11) -> list[dict]:
    """Random mixes of everything that can be planted."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        gk = rng.choice(['none', 'hot_interior', 'ac_office'], p=[0.3, 0.45, 0.25])
        absent = []
        if rng.random() < 0.35:
            a = int(rng.integers(8, 18))
            absent = list(range(a, a + int(rng.choice([4, 5, 8, 10]))))
        out.append(spec(seed=int(seed * 1000 + i), experienced=bool(rng.random() < 0.3), gap_kind=None if gk == 'none' else str(gk),
                        gap_share=float(rng.choice([0.3, 0.6, 0.9])) if gk != 'none' else 0.0,
                        season=str(rng.choice(['hot', 'mild'], p=[0.7, 0.3])), every=int(rng.choice([1, 6], p=[0.3, 0.7])),
                        follow=bool(rng.random() < 0.7), shift_h=int(rng.choice([8, 10])), absent=absent,
                        return_day=(absent[-1] + 1) if absent and rng.random() < 0.5 else None,
                        hr_adapt=str(rng.choice(['improving', 'flat', 'worsening'], p=[0.6, 0.25, 0.15])),
                        medicine=bool(rng.random() < 0.1), spikes=bool(rng.random() < 0.6)))
    return out


def named_cases() -> list[dict]:
    """One expected answer each (day index -> what must hold)."""
    F = 4  # Friday off
    return [
        {'name': 'new worker, day 1: 20 % of the day, strict limit', 'spec': spec(days=1),
         'expect': {0: {'status': 'new', 'limit': 'RAL', 'share': 0.2, 'allowed': 96}}},
        {'name': 'new worker: used to the heat after 7 heat days (Friday off does not break it)', 'spec': spec(days=10, off_weekday=F),
         'expect': {7: {'limit': 'RAL'}, 9: {'status': 'acclimatized', 'limit': 'REL'}}},
        {'name': 'experienced worker: used to the heat after 4 heat days', 'spec': spec(days=6, experienced=True, off_weekday=6),
         'expect': {3: {'limit': 'RAL', 'share': 1.0}, 4: {'limit': 'REL'}}},
        {'name': 'a week of leave: back to the strict limit, starts at 50 %', 'spec': spec(days=26, absent=list(range(12, 20)), off_weekday=6),
         'expect': {20: {'status': 'returning', 'limit': 'RAL', 'share': 0.5}, 22: {'status': 'returning', 'share': 0.6},
                    25: {'limit': 'REL'}}},
        {'name': '5 days away: partly lost, strict limit', 'spec': spec(days=18, absent=list(range(12, 17)), off_weekday=6),
         'expect': {17: {'status': 'losing', 'limit': 'RAL'}}},
        {'name': 'return date in the register: strict limit from that day', 'spec': spec(days=16, return_day=12, absent=[10, 11], off_weekday=6),
         'expect': {12: {'status': 'returning', 'limit': 'RAL'}}},
        {'name': 'inside the building, GPS lost 90 %: still builds up (estimated; at most 3 working days late, never early)',
         'spec': spec(days=12, gap_kind='hot_interior', gap_share=0.9, off_weekday=6),
         'expect': {7: {'limit': 'RAL'}, 11: {'limit': 'REL', 'estimated_min': 60}}},
        {'name': 'air-conditioned office during GPS gaps: never counted as heat', 'spec': spec(days=12, gap_kind='ac_office', gap_share=0.9, follow=False, off_weekday=6),
         'expect': {11: {'estimated_max': 0}}},
        {'name': 'mild season, GPS lost: shade not hot, gaps not counted', 'spec': spec(days=10, season='mild', gap_kind='hot_interior', gap_share=0.9, off_weekday=6),
         'expect': {9: {'estimated_max': 0}}},
        {'name': '10 h shift: day 1 allows 120 min', 'spec': spec(days=1, shift_h=10),
         'expect': {0: {'allowed': 120}}},
        {'name': 'medicine flag: no heart-rate values kept, trend not checked', 'spec': spec(days=8, medicine=True, off_weekday=6),
         'expect': {7: {'trend': 'not_checked', 'hr_kept': False}}},
        {'name': '"treat as not used to the heat": stays on the strict limit', 'spec': spec(days=10, hold_back=True, off_weekday=6),
         'expect': {9: {'status': 'held_back', 'limit': 'RAL'}}},
        {'name': 'pushed too fast: full days from day 1 flagged', 'spec': spec(days=3, follow=False, off_weekday=6),
         'expect': {2: {'reason': 'not_gradual'}}},
        {'name': 'heart rate falls day by day at comparable work (6-min readings, spikes)', 'spec': spec(days=8, hr_adapt='improving', off_weekday=6),
         'expect': {7: {'trend': 'improving'}}},
        {'name': 'heart rate rising day by day: flagged for medical staff', 'spec': spec(days=8, hr_adapt='worsening', off_weekday=6),
         'expect': {7: {'trend': 'worsening', 'reason': 'hr_rising_over_days'}}},
    ]


def check(expect: dict, days: list[dict]) -> tuple[bool, str]:
    by = {r['day']: r for r in days}
    bad = []
    for d, e in expect.items():
        r = by.get(d)
        if r is None:
            bad.append(f'day {d} missing')
            continue
        t = r['today'] or {}
        got = {'status': r['status'], 'limit': r['limit'], 'share': t.get('share'), 'allowed': t.get('allowed_min'),
               'trend': (r['physiology'] or {}).get('trend'), 'hr_kept': r['hr_kept']}
        for k, v in e.items():
            if k == 'estimated_min':
                total = sum(x['estimated'] for x in days if x['day'] < d)
                ok = total >= v
                got[k] = total
            elif k == 'estimated_max':
                total = sum(x['estimated'] for x in days if x['day'] < d)
                ok = total <= v
                got[k] = total
            elif k == 'reason':
                ok = v in r['reasons']
                got[k] = r['reasons']
            else:
                ok = got.get(k) == v
            if not ok:
                bad.append(f'day {d}: {k} {got.get(k)!r}, expected {v!r}')
    return not bad, '; '.join(bad) or 'ok'
