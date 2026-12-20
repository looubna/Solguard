"""Work/rest: the hour as NIOSH judges it, the work allowed per hour, and the site's heat rules (Gulf countries).

NIOSH 2016 (Criteria for a Recommended Standard, ch. 8, Figures 8-1/8-2) and ISO 7243 judge an hour, not a moment:
both the metabolic rate and the WBGT are time-weighted averages over 60 min, rest included,
    M_TWA = Σ M_i t_i / 60,   WBGT_TWA = Σ WBGT_i t_i / 60,
and the worker is below the limit when WBGT_TWA + CAV < RAL or REL at M_TWA. The work/rest curves of NIOSH (continuous,
45/15, 30/30, 15/45) and of ISO 7243 / Holmér 2010 Fig. 1 follow from this. NIOSH's figures and equations differ
slightly; the equations are used (as in CDC's later analyses).

Here each minute of the last hour is classed by Agent 2 (work, rest in the cool, rest in the heat, unknown):
    work     M from Agent 1 (camera, else wristband) for that minute, else the hour's mean working M; WBGT where they are
    rest     M from the camera if it saw that minute, else 115 W x body mass / 70 kg (ACGIH resting); WBGT where they are
    unknown  the site's planned work/rest regime (continuous if none: the cautious choice)
allowed_work() then finds the most work per hour that keeps the hour below the limit, for this worker's working and
resting M and the WBGT at their work and rest places.

Site heat rules (per site, editable): the country preset fills the midday outdoor-work ban, Qatar's WBGT stop and
Abu Dhabi's TWL zones (heatsim/twl.py). Sources and the dates checked are in docs/agents/work-rest-and-gulf-rules.md.
"""
import datetime as dt

import numpy as np

from . import niosh

M_REST_70KG = 115.0  # W, ACGIH "rest" class (central.engine.ACGIH_W)
REGIMES = {'continuous': 60, '45/15': 45, '30/30': 30, '15/45': 15, '20/40': 20}


def regime_work(r: str | None) -> int | None:
    """Work minutes per hour of a regime: one of REGIMES, or a supervisor's own 'work/rest' (e.g. '35/25')."""
    if not r:
        return None
    if r in REGIMES:
        return REGIMES[r]
    try:
        w, rest = (int(x) for x in str(r).split('/'))
    except ValueError:
        return None
    return w if w + rest == 60 and 0 <= w <= 60 else None


STEPS = [(60, 'continuous'), (45, '45/15'), (30, '30/30'), (15, '15/45')]  # NIOSH / ACGIH curves
HEAVY_ACTIVITIES = {'carry', 'climb', 'lift_lower', 'push_pull', 'dig_shovel'}  # ADOSH-SF: "heavy work"

# country presets, checked 8 November 2026 (see the doc); the site can edit every field
PRESETS = {
    'none': {'ban': None, 'wbgtStop': None, 'twl': False, 'source': None},
    'qatar': {'ban': {'from': '06-01', 'to': '09-15', 'start': '10:00', 'end': '15:30'}, 'wbgtStop': 32.1, 'twl': False,
              'source': 'Qatar Ministerial Decision 17/2021 (outdoor work 10:00-15:30, 1 Jun-15 Sep; stop when WBGT > 32.1 °C)'},
    'uae': {'ban': {'from': '06-15', 'to': '09-15', 'start': '12:30', 'end': '15:00'}, 'wbgtStop': None, 'twl': False,
            'source': 'UAE MoHRE midday break (12:30-15:00, 15 Jun-15 Sep)'},
    'abu_dhabi': {'ban': {'from': '06-15', 'to': '09-15', 'start': '12:30', 'end': '15:00'}, 'wbgtStop': None, 'twl': True,
                  'source': 'UAE MoHRE midday break + ADOSH-SF CoP 11.0 / Technical Guideline "Safety in the Heat" v4.0 (15 Jul 2024): TWL zones'},
    'saudi': {'ban': {'from': '06-15', 'to': '09-15', 'start': '12:00', 'end': '15:00'}, 'wbgtStop': None, 'twl': False,
              'source': 'Saudi MHRSD midday work ban (12:00-15:00, 15 Jun-15 Sep)'},
    'kuwait': {'ban': {'from': '06-01', 'to': '08-31', 'start': '11:00', 'end': '16:00'}, 'wbgtStop': None, 'twl': False,
               'source': 'Kuwait Public Authority for Manpower (11:00-16:00, 1 Jun-31 Aug)'},
    'oman': {'ban': {'from': '06-01', 'to': '08-31', 'start': '12:30', 'end': '15:30'}, 'wbgtStop': None, 'twl': False,
             'source': 'Oman Ministry of Labour (12:30-15:30, 1 Jun-31 Aug)'},
    'bahrain': {'ban': {'from': '06-15', 'to': '08-31', 'start': '12:00', 'end': '16:00'}, 'wbgtStop': None, 'twl': False,
                'source': 'Bahrain Ministry of Labour (12:00-16:00, mid-June to end of August; dates set each year: check)'},
}


def site_rules(saved: dict | None) -> dict:
    """The site's rules: its country preset with the site's own edits on top."""
    s = saved or {}
    country = s.get('country') if s.get('country') in PRESETS else 'none'
    base = PRESETS[country]
    out = {'country': country, 'plannedRegime': s.get('plannedRegime') if regime_work(s.get('plannedRegime')) is not None else None,
           'ban': s['ban'] if 'ban' in s else base['ban'], 'wbgtStop': s['wbgtStop'] if 'wbgtStop' in s else base['wbgtStop'],
           'twl': bool(s['twl']) if 'twl' in s else base['twl'], 'source': base['source'],
           'cooledRest': s.get('cooledRest') or [], 'firstAider': s.get('firstAider'),
           'shiftHours': float(s['shiftHours']) if s.get('shiftHours') else 8.0,  # the full day when no shift times are set
           'shift': s.get('shift')}  # the site's working hours {start, end} 'HH:MM': outside them nothing is read or kept  # air-conditioned rest places the site marked: [{name, lat, lon, radiusM}]
    return out


def _min(hm: str) -> int:
    return int(hm[:2]) * 60 + int(hm[3:5])


def ban_today(rules: dict, d: dt.date) -> dict | None:
    """The midday ban's hours {start, end} on day d, or None when the ban does not apply that day."""
    b = rules.get('ban')
    if not b:
        return None
    md = d.strftime('%m-%d')
    on = b['from'] <= md <= b['to'] if b['from'] <= b['to'] else (md >= b['from'] or md <= b['to'])
    return {'start': b['start'], 'end': b['end']} if on else None


def full_day_min(rules: dict, d: dt.date) -> float:
    """The full working day the NIOSH build-up percentages refer to (Agent 4): the shift less the midday break that day,
    else the site's set day length."""
    sh = rules.get('shift')
    if not sh:
        return 60.0 * rules['shiftHours']
    a, b = _min(sh['start']), _min(sh['end'])
    total = max(b - a, 60)
    ban = ban_today(rules, d)
    if ban:
        total -= max(0, min(b, _min(ban['end'])) - max(a, _min(ban['start'])))
    return float(max(total, 60))


def ban_active(rules: dict, t: dt.datetime) -> bool:
    """Is the midday outdoor-work ban on at local time t?"""
    b = rules.get('ban')
    if not b:
        return False
    md = t.strftime('%m-%d')
    hm = t.strftime('%H:%M')
    in_dates = b['from'] <= md <= b['to'] if b['from'] <= b['to'] else (md >= b['from'] or md <= b['to'])
    return in_dates and b['start'] <= hm < b['end']


def rest_w(body: dict | None) -> float:
    mass = (body or {}).get('mass') or 70.0
    return M_REST_70KG * mass / 70.0


def hour_twa(minutes: list[dict], m_series: list[dict], body: dict | None, planned: str | None,
             m_default: float | None = None) -> dict | None:
    """The last hour as NIOSH judges it.
    minutes: Agent 2's last 60 minutes [{time, state, wbgt}] (state work / recovery / hot_rest / unknown);
    m_series: Agent 1's minutes [{time, w, activity}] (camera or wristband M). Times are local, naive, to the minute.
    m_default: the working M when no minute has one (the register's typical rate, or the engine's moderate default)."""
    if not minutes:
        return None
    mw_by = {m['time']: m for m in m_series}
    work_w = [m['w'] for m in m_series if m.get('activity') != 'idle']
    m_work = float(np.mean(work_w)) if work_w else m_default
    m_rest0 = rest_w(body)
    known_wbgt = [x['wbgt'] for x in minutes if x['wbgt'] is not None and np.isfinite(x['wbgt'])]
    if not known_wbgt:
        return None
    wbgt_mean = float(np.mean(known_wbgt))
    f_plan = (regime_work(planned) if regime_work(planned) is not None else 60) / 60.0
    rows, n = [], {'work': 0, 'rest': 0, 'unknown': 0}
    for x in minutes:
        w = x['wbgt'] if x['wbgt'] is not None and np.isfinite(x['wbgt']) else wbgt_mean
        a1 = mw_by.get(x['time'])
        st = x['state']
        if st == 'work':
            m = a1['w'] if a1 else m_work
            n['work'] += 1
        elif st in ('recovery', 'hot_rest'):
            m = a1['w'] if a1 and a1.get('activity') == 'idle' else m_rest0
            n['rest'] += 1
            st = 'rest'
        else:
            n['unknown'] += 1
            m = None if m_work is None else f_plan * m_work + (1 - f_plan) * m_rest0
            st = 'unknown'
        rows.append((st, m, w))
    if m_work is None:
        return {'minutes': n, 'mTwa': None, 'note': 'no working M (no camera or wristband effort this hour)'}
    ms = np.array([r[1] for r in rows], float)
    ws = np.array([r[2] for r in rows], float)
    wk = np.array([r[0] == 'work' for r in rows])
    rs = np.array([r[0] == 'rest' for r in rows])
    return {'minutes': n, 'mTwa': round(float(ms.mean())), 'wbgtTwa': round(float(ws.mean()), 1),
            'mWork': round(m_work), 'mRest': round(float(ms[rs].mean())) if rs.any() else round(m_rest0),
            'wbgtWork': round(float(ws[wk].mean()), 1) if wk.any() else round(wbgt_mean, 1),
            'wbgtRest': round(float(ws[rs].mean()), 1) if rs.any() else None,
            'unknownAs': planned or 'continuous', 'span': len(rows), 'mWorkFrom': 'measured' if work_w else 'default'}


def allowed_work(m_work: float, m_rest: float, wbgt_work: float, wbgt_rest: float, kind: str, cav: float = 0.0) -> dict:
    """Most work minutes per hour (rest for the remainder) that keep the hour's average below the NIOSH limit:
    WBGT_TWA(w) + CAV < limit(M_TWA(w)), w = 0..60. Also the standard regime (continuous, 45/15, 30/30, 15/45) that
    fits, or 'stop' when even 15 min of work per hour is too much. Every step is checked: when the rest place is hotter
    than the work place, more rest makes the hour worse, so the answer is not always the first stretch that fits."""
    best = 0.0
    for w in np.arange(0, 60.01, 0.5):
        m = (w * m_work + (60 - w) * m_rest) / 60
        e = (w * wbgt_work + (60 - w) * wbgt_rest) / 60 + cav
        if e < niosh.limit(m, kind):
            best = float(w)
    regime = next((name for mins, name in STEPS if best >= mins), 'stop')
    return {'workMin': round(best), 'restMin': round(60 - best), 'regime': regime, 'kind': kind}


LAW_SOURCES = ('wbgt_stop', 'twl_zone')  # rest a country's rule requires (law), not only advised (NIOSH, the site's plan)


def rest_needed(hour: dict | None, kind: str, cav: float, rules: dict | None, wbgt_now: float | None,
                twl_zone: dict | None = None) -> dict:
    """Rest minutes this hour: the strictest of
      niosh      NIOSH at this worker's effort and WBGT (allowed_work on the hour from hour_twa)
      wbgt_stop  the country's WBGT stop (Qatar 32.1 °C): no work at all above it
      twl_zone   Abu Dhabi's TWL zone: its work/rest for the work type (high zone, heavy work: 20/40)
      planned    the site's own planned regime
    The midday ban is not a rest ratio (no outdoor work at all in its hours) and is checked on its own.
    On a tie the country's rule is named, so the supervisor sees the legal requirement."""
    rules = rules or {}
    wr = None
    cands = []
    if rules.get('wbgtStop') is not None and wbgt_now is not None and np.isfinite(wbgt_now) and wbgt_now > rules['wbgtStop']:
        cands.append((60, 'wbgt_stop'))
    if twl_zone and twl_zone.get('workRest') in REGIMES:
        cands.append((60 - REGIMES[twl_zone['workRest']], 'twl_zone'))
    if hour and hour.get('mWork') is not None and hour.get('wbgtWork') is not None:
        wr = allowed_work(hour['mWork'], hour['mRest'], hour['wbgtWork'],
                          hour['wbgtRest'] if hour.get('wbgtRest') is not None else hour['wbgtWork'], kind, cav)
        cands.append((wr['restMin'], 'niosh'))
    if regime_work(rules.get('plannedRegime')) is not None:
        cands.append((60 - regime_work(rules['plannedRegime']), 'planned'))
    minutes, source = max(cands, key=lambda c: c[0]) if cands else (0, None)
    if minutes == 0:
        source = None
    return {'minutes': int(minutes), 'source': source, 'law': source in LAW_SOURCES,
            'niosh': wr['restMin'] if wr else None, 'allowed': wr,
            'twlZone': (twl_zone or {}).get('zone'), 'kind': kind}


def is_heavy(activity: str | None, m_work: float | None) -> bool:
    """ADOSH-SF: heavy = carrying, climbing, lifting, pushing, whole-body work; light = sitting or standing, light arm
    work. From the camera's activity when known, else from the working M (moderate or more, >= 300 W)."""
    if activity:
        return activity in HEAVY_ACTIVITIES
    return (m_work or 0) >= 300
