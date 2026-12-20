"""SOLGUARD Agent 2, Exposure & Recovery: how long has each worker been in hazardous heat, and have they recovered?

No machine learning: measured positions x the site's simulated heat maps x NIOSH work/rest guidance and the site's
country rules, all rules, so every number can be traced. For every minute of a worker's shift:
  where      wristband GPS; when it has no fix, the position of the worker's linked camera track (the camera is
             calibrated to the ground; 'src' = 'camera'), so a worker beside steel or cranes keeps a position
  how hot    WBGT, radiant temperature and shade at that spot and hour (SOLWEIG maps; the live map when recent);
             indoors (under a roof of the site model): the WBGT of the site's air without sun (the roof's map value
             is the roof top, not the room); inside a mapped cool area, an air-conditioned rest place, a risk zone?
  doing      working or resting: Agent 1's activity, else wristband steps, else GPS movement, else unknown.
             A camera "idle" is rest only when the camera is sure (confidence >= REST_MIN_CONF) and the wristband
             steps do not say moving; otherwise the minute falls through to steps, GPS, unknown (never rest).
             Few steps alone prove rest only in a place made for resting (mapped cool area, air-conditioned rest place)
  minute     work (any place) | hot rest (resting but not cool: NOT recovery) | recovery (resting in a cool spot) | unknown
A cool spot: an air-conditioned rest place marked by the site; outdoors: below NIOSH category 1 (WBGT < 25.6 C), a
mapped cool area or mostly in shade; indoors without air conditioning: only below category 1 (a closed container can be
hotter than the shade outside). Conditions are averaged over the few metres a wrist GPS fix may be off.

Rest needed in the last hour: heatsim/workrest.rest_needed, the strictest of NIOSH at the worker's effort (Agent 1's
watts) and WBGT, the country's rule (Qatar WBGT stop, Abu Dhabi TWL zone) and the site's planned regime; the same
function the central engine uses, so there is one number. Given by the caller (rest_rule) with the worker's context;
without one: NIOSH only, alert limit (RAL), work clothes.

Outputs per worker (labelled; none is a physiological dose or illness probability):
  cumulative exposure   E = sum(WBGT_i x dt_i) in WBGT-hours, and the share of it above 25.6 C (excess, C-hours)
  high-risk time        minutes at category >= 1 and >= 2; in risk zones; hot periods >= 10 min (repetition)
  recovery              rest minutes in cool spots over the last 60 min vs the rest needed (above) and which rule set
                        it; adequacy ratio and status; time since the last adequate recovery bout; idle minutes not
                        counted (camera unsure or steps say moving); outdoor work minutes in the midday ban
  work/rest pattern     bouts of work / hot rest / recovery / unknown
  current exposure      the latest minute's WBGT, Tmrt, shade, zone, cool area and state
"""
import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from heatsim import niosh

STEP = pd.Timedelta(minutes=1)
HOLD_FIX = pd.Timedelta(minutes=10)     # a GPS fix stands for at most this long
ACTIVE_STEPS_PER_MIN = 20               # wristband steps: more than this per minute = working (moving)
ACTIVE_SPEED_MPS = 0.5                  # GPS movement above this = working (walking)
REST_MIN_CONF = 0.6                     # a camera "idle" period counts as rest only from this confidence
REST_MAX_W = 200.0                      # a minute whose measured effort (Agent 1, camera or wrist) is above this is not rest
TRIM_BEFORE_WORK = True                 # the first and last cool-rest minutes next to work are not counted (the switch is inside them)
MIN_RECOVERY_RUN = 3                    # cool rest counts only in stretches this long (a 1-2 min pause does not cool the body)
FRESH_FIX = pd.Timedelta(minutes=2)     # recovery needs a GPS fix this recent: a held position cannot earn it
SHADE_COOL = 0.5                        # outdoors, a place this shaded or more (SOLWEIG shadow fraction <= this) is cool
HOT_BOUT_MIN = 10                       # a hot period counts as a repeated exposure from this length
ADEQUATE_MIN_FLOOR = 5                  # a recovery bout counts from at least this many minutes
TOLERANCE = 0.9                         # 90 % of the required rest counts as done (minute-level detection of work/rest switches)
M_DEFAULT_W = 300.0                     # working effort when nothing measured it (ACGIH moderate, 70 kg)


@dataclass
class Heat:
    """Thermal conditions at a place and time: callable (lat, lon, time) -> dict(wbgt, tmrt, shade)."""
    at: callable
    cool_areas: list = field(default_factory=list)   # shapely polygons (lon, lat)
    zones: list = field(default_factory=list)        # (label, category, polygon)
    cooled: list = field(default_factory=list)       # air-conditioned rest places marked by the site: polygons (lon, lat)
    forecast_err: dict | None = None                 # the forecast weather's WBGT error on this site {hours, rmse, bias}
    places: list = field(default_factory=list)       # cool places to send a worker to: {kind 'cooled'|'shade', name, n, poly}
    site: callable = None                            # t -> {'shade': site WBGT without sun, 'p95': the hour's map 95th pct} (no position)


def _minutes(gps: pd.DataFrame) -> pd.DataFrame:
    """One row per minute from the first to the last fix; position held up to HOLD_FIX after a fix."""
    g = gps.assign(lat=pd.to_numeric(gps['lat'], errors='coerce'), lon=pd.to_numeric(gps['lon'], errors='coerce'),
                   time=pd.to_datetime(gps['time'])).sort_values('time').dropna(subset=['lat', 'lon'])
    if g.empty:
        return pd.DataFrame(columns=['time', 'lat', 'lon', 'speed', 'src'])
    grid = pd.date_range(g['time'].iloc[0].floor('min'), g['time'].iloc[-1].ceil('min'), freq=STEP)
    if 'src' not in g:
        g = g.assign(src='gps')
    m = pd.merge_asof(pd.DataFrame({'time': grid}), g[['time', 'lat', 'lon', 'src']], on='time', direction='nearest', tolerance=HOLD_FIX)
    near = pd.merge_asof(pd.DataFrame({'time': grid}), g[['time']].assign(fix=g['time']), on='time', direction='nearest')['fix']
    m['fresh'] = (near - m['time']).abs() <= FRESH_FIX
    # GPS speed (m/s) from successive fixes, smoothed over 2 min
    k = 111_320.0
    lat0 = float(g['lat'].mean())
    x = (m['lon'] - m['lon'].mean()) * k * np.cos(np.radians(lat0))
    y = (m['lat'] - m['lat'].mean()) * k
    sp = np.sqrt(x.diff().astype(float) ** 2 + y.diff().astype(float) ** 2) / 60.0
    m['speed'] = sp.rolling(2, min_periods=1).mean()
    return m


def _activity(m: pd.DataFrame, agent1: pd.DataFrame | None, steps: pd.DataFrame | None, effort_w: pd.Series | None = None,
              steps_thr: float | None = None, rest_max_w: float | None = None):
    """'work' | 'rest' | None per minute, its source, and the camera-idle minutes not trusted as rest.
    Priority: Agent 1 activity, then steps, then GPS movement. A camera "idle" is rest only when its period's confidence
    is at least REST_MIN_CONF and the steps (when there are any) do not say moving; a low-confidence "work" is kept
    (counting work, never extra rest, is the cautious side). effort_w: Agent 1's watts per minute (camera or wrist
    model); a minute above REST_MAX_W is never rest, whatever the steps say (hand-tool work moves the arms, not the feet)."""
    act = pd.Series([None] * len(m), index=m.index, dtype=object)
    src = pd.Series([None] * len(m), index=m.index, dtype=object)
    rate = pd.Series(np.nan, index=m.index)
    if steps is not None and len(steps):
        s = steps.sort_values('time').copy()
        dtm = s['time'].diff().dt.total_seconds().div(60).clip(lower=0.1)
        s['rate'] = s['steps'].diff().where(s['steps'].diff() >= 0, s['steps']) / dtm  # cumulative counters or per reading
        rate = pd.merge_asof(m[['time']], s[['time', 'rate']], on='time', direction='backward',
                             tolerance=pd.Timedelta(minutes=10))['rate'].set_axis(m.index)
    steps_thr = ACTIVE_STEPS_PER_MIN if steps_thr is None else steps_thr  # the site's tuned values (exposure/calibrate.py)
    rest_max_w = REST_MAX_W if rest_max_w is None else rest_max_w
    untrusted = pd.Series(False, index=m.index)
    if agent1 is not None and len(agent1):
        cols = ['time', 'activity'] + (['conf'] if 'conf' in agent1 else [])
        a = pd.merge_asof(m[['time']], agent1.sort_values('time')[cols], on='time', direction='backward',
                          tolerance=pd.Timedelta(minutes=2)).set_axis(m.index)
        conf = a['conf'] if 'conf' in a else pd.Series(np.nan, index=m.index)
        idle = a['activity'] == 'idle'
        moving = rate > steps_thr
        sure_rest = idle & (conf >= REST_MIN_CONF) & ~moving
        work = a['activity'].notna() & ~idle
        act[work], src[work] = 'work', 'camera'
        act[sure_rest], src[sure_rest] = 'rest', 'camera'
        untrusted = idle & ~sure_rest
    use = act.isna() & rate.notna()
    act[use] = np.where(rate[use] > steps_thr, 'work', 'rest')
    src[use] = 'steps'
    if effort_w is not None:
        busy = effort_w.reindex(m.index) > rest_max_w
        flip = (act == 'rest') & busy
        untrusted |= flip & (src == 'camera')
        act[flip], src[flip] = 'work', 'effort'
    use = act.isna() & m['speed'].notna() & (m['speed'] > ACTIVE_SPEED_MPS)
    act[use] = 'work'  # moving; being still alone does not prove rest
    src[use] = 'gps'
    m['steps_rate'] = rate
    return act, src, untrusted & (act != 'rest')


def niosh_only(m_series: list[dict] | None = None, m_default: float = M_DEFAULT_W):
    """The rest rule without the worker's context: NIOSH at the measured effort, alert limit (RAL), work clothes."""
    from heatsim import workrest

    def rule(rows: list[dict], t) -> dict:
        hour = workrest.hour_twa(rows, m_series or [], None, None, m_default)
        return workrest.rest_needed(hour, 'RAL', 0.0, None, rows[-1]['wbgt'] if rows else None) | {'hour': hour}
    return rule


def _key(t) -> str:
    return pd.Timestamp(t).strftime('%Y-%m-%dT%H:%M')  # the minute key Agent 1's series uses


def analyse_worker(gps: pd.DataFrame, heat: Heat, agent1: pd.DataFrame | None = None, steps: pd.DataFrame | None = None,
                   m_series: list[dict] | None = None, rest_rule=None, ban=None, now: pd.Timestamp | None = None,
                   keep_minutes: bool = False, thresholds: dict | None = None, off=None) -> dict | None:
    """One worker's exposure and recovery. gps: time, lat, lon (local naive times); agent1: time, activity, conf (Agent 1's
    activity periods, one row per minute); steps: time, steps; m_series: Agent 1's effort per minute
    [{time 'YYYY-MM-DDTHH:MM', w, activity}]; rest_rule(rows, t) -> workrest.rest_needed (+ 'hour'), rows = the last
    60 minutes [{time, state, wbgt, tmrt}] (niosh_only() when not given); ban(t) -> True in the midday ban's hours;
    thresholds: the site's tuned ACTIVE_STEPS_PER_MIN / REST_MAX_W (exposure/calibrate.py), else the defaults."""
    from shapely.geometry import Point
    from heatsim import niosh as N
    from workload.workload import NIOSH_WORKLOAD, class_from_watts
    m = _minutes(gps)
    if off is not None and len(m):  # outside working time (midday break, off shift): those minutes do not exist
        m = m[~np.asarray(off(m['time']), dtype=bool)].reset_index(drop=True)
    if m.empty:
        return None
    rest_rule = rest_rule or niosh_only(m_series)
    w_by = {x['time']: x['w'] for x in m_series or [] if x.get('w') is not None}
    effort_w = pd.Series([w_by.get(_key(t), np.nan) for t in m['time']], index=m.index) if w_by else None
    th = thresholds or {}
    m['act'], m['act_src'], m['untrusted'] = _activity(m, agent1, steps, effort_w, th.get('ACTIVE_STEPS_PER_MIN'), th.get('REST_MAX_W'))
    m['effort_w'] = effort_w if effort_w is not None else np.nan
    vals = [heat.at(la, lo, t) if pd.notna(la) else None for la, lo, t in zip(m['lat'], m['lon'], m['time'])]
    m['indoor'] = [v.get('indoor', np.nan) if v else np.nan for v in vals]
    m['measured'] = [bool(v.get('measured')) if v else False for v in vals]  # the map's hour used the station's weather
    indoor = (m['indoor'] >= 0.5).to_numpy()
    # indoors the roof's map value is the roof top in the sun: the room gets the site air's WBGT without sun
    m['wbgt'] = [(v.get('wbgt_indoor', np.nan) if ind and np.isfinite(v.get('wbgt_indoor', np.nan)) else v['wbgt']) if v else np.nan
                 for v, ind in zip(vals, indoor)]
    m['tmrt'] = [v.get('tmrt') if v else np.nan for v in vals]
    m['shade'] = [v.get('shade') if v else np.nan for v in vals]
    pts = [Point(lo, la) if pd.notna(la) else None for la, lo in zip(m['lat'], m['lon'])]
    m['cool_area'] = [bool(p is not None and any(c.contains(p) for c in heat.cool_areas)) for p in pts]
    m['cooled'] = [bool(p is not None and any(c.contains(p) for c in heat.cooled)) for p in pts]
    m['zone'] = [next((lab for lab, _, poly in heat.zones if p is not None and poly.contains(p)), None) for p in pts]
    m['cat'] = [int(N.category(w)) if np.isfinite(w) else -1 for w in m['wbgt']]
    below1 = m['wbgt'] < N.BOUNDS[0]
    outdoor_cool = ~m['indoor'].ge(0.5) & (m['cool_area'] | (m['shade'] <= SHADE_COOL))
    cool = (m['cooled'] | below1 | outdoor_cool) & m['fresh']  # a held (old) position cannot prove a cool spot
    # few steps alone do not prove rest (standing hand-tool work takes few steps): out of the camera's view, a cool
    # "rest" from the step count is recovery only in a place made for resting (a mapped cool area or the air-conditioned
    # rest place); at a cool work place (a mild room, the open site on a mild day) the minute is unknown, never recovery
    unproven = ((m['act'] == 'rest') & (m['act_src'] == 'steps') & cool & ~m['cooled'] & ~m['cool_area']).to_numpy()
    m['state'] = np.where(m['act'] == 'work', 'work',
                          np.where(m['act'] == 'rest', np.where(cool, 'recovery', 'hot_rest'), 'unknown'))
    m.loc[unproven, 'state'] = 'unknown'
    m.loc[unproven, 'untrusted'] = True
    col = m.columns.get_loc('state')
    for a, b in _runs((m['state'] == 'recovery').to_numpy()):
        if TRIM_BEFORE_WORK and b < len(m) and m.iat[b, col] == 'work':  # work started somewhere in the run's last minute: not counted
            b -= 1
            m.iat[b, col] = 'unknown'
        if TRIM_BEFORE_WORK and a > 0 and a < b and m.iat[a - 1, col] == 'work':  # straight after work: the switch is inside
            # this first minute, as in the last minute before work (a quiet work minute looks like rest; seen in 1 of 1,000 shifts)
            m.iat[a, col] = 'unknown'
            a += 1
        if b - a < MIN_RECOVERY_RUN:  # isolated minutes inside work are noise of the effort or step estimate
            m.iloc[a:b, col] = 'unknown'
    # Agent 4 compares heart rates within effort bands: the band word per minute, from the watts (70 kg scale)
    w_all = [x['w'] for x in m_series or [] if x.get('w') is not None and x.get('activity') != 'idle']
    w_mean = float(np.mean(w_all)) if w_all else M_DEFAULT_W
    m['niosh_wl'] = [NIOSH_WORKLOAD[class_from_watts(w_by.get(_key(t), w_mean))] for t in m['time']]
    st = m['state'].to_numpy()
    rows = [{'time': _key(t), 'state': s_, 'wbgt': None if not np.isfinite(w) else float(w),
             'tmrt': None if pd.isna(tm) else float(tm)} for t, s_, w, tm in zip(m['time'], st, m['wbgt'], m['tmrt'])]

    tt = m['time'].to_numpy()

    def lo_at(i: int) -> int:  # the last 60 minutes by the clock (a long break leaves fewer minutes, never older ones)
        return int(np.searchsorted(tt, tt[i] - np.timedelta64(59, 'm'), side='left'))

    def rest_at(i: int) -> dict:
        return rest_rule(rows[lo_at(i):i + 1], m['time'].iloc[i])

    def done_at(i: int) -> int:
        return int((st[lo_at(i):i + 1] == 'recovery').sum())

    known = m['wbgt'].notna()
    E = float((m.loc[known, 'wbgt'] / 60.0).sum())
    excess = float((m.loc[known, 'wbgt'] - N.BOUNDS[0]).clip(lower=0).sum() / 60.0)
    hot = (m['cat'] >= 1).to_numpy()
    bouts = _bouts(m)
    hot_bouts = _runs(hot)
    adequate_end = None
    for b in bouts:
        if b['state'] != 'recovery':
            continue
        i = int(np.searchsorted(m['time'].to_numpy(), np.datetime64(b['end'] - STEP), side='right')) - 1
        need = max(ADEQUATE_MIN_FLOOR, rest_at(i)['minutes'])
        if b['minutes'] >= TOLERANCE * need:
            adequate_end = b['end']
    last = m.iloc[-1]
    now = now or last['time']
    rest = rest_at(len(m) - 1)
    need, done = int(rest['minutes']), done_at(len(m) - 1)
    ratio = 1.0 if need == 0 else min(done / need, 1.0)
    status = 'not_required' if need == 0 else 'ok' if ratio >= TOLERANCE else 'short' if ratio >= 0.5 else 'insufficient'
    hour_mask = (m['time'] > last['time'] - pd.Timedelta(minutes=60)).to_numpy()
    outdoors_work = (st == 'work') & ~indoor
    ban_min = int(sum(1 for t, w in zip(m['time'], outdoors_work) if w and ban(t))) if ban else 0
    return {
        'from': m['time'].iloc[0].isoformat(timespec='minutes'), 'to': m['time'].iloc[-1].isoformat(timespec='minutes'),
        'cumulative': {'wbgt_hours': round(E, 2), 'excess_c_hours': round(excess, 2), 'kind': 'derived',
                       'note': 'WBGT-hours indicator (sum of WBGT x time) from simulated maps at measured positions; not a heat dose'},
        'high_risk': {'minutes_cat1_plus': int(hot.sum()), 'minutes_cat2_plus': int((m['cat'] >= 2).sum()),
                      'minutes_work_cat1_plus': int((hot & (st == 'work')).sum()),
                      'minutes_in_zones': int(m['zone'].notna().sum()),
                      'hot_periods': int(sum(1 for a, b in hot_bouts if b - a >= HOT_BOUT_MIN)),
                      'longest_hot_period_min': int(max([b - a for a, b in hot_bouts], default=0)),
                      'ban_work_min': ban_min},
        'recovery': {'required_last_hour_min': need, 'required_source': rest['source'], 'required_by_law': rest['law'],
                     'required_niosh_min': rest['niosh'], 'twl_zone': rest.get('twlZone'), 'limit_kind': rest.get('kind'),
                     'done_last_hour_min': done, 'adequacy': round(ratio, 2), 'status': status,
                     'not_counted_last_hour_min': int((m['untrusted'].to_numpy() & hour_mask).sum()),
                     'minutes_since_adequate': (int((now - adequate_end).total_seconds() // 60) if adequate_end is not None else None),
                     'hot_rest_minutes_today': int((st == 'hot_rest').sum()),
                     'recovery_minutes_today': int((st == 'recovery').sum())},
        'pattern': bouts,
        'current': {'time': last['time'].isoformat(timespec='minutes'), 'wbgt': _r(last['wbgt']), 'tmrt': _r(last['tmrt']),
                    'wbgt_60': _r(m.loc[m['time'] > last['time'] - pd.Timedelta(minutes=60), 'wbgt'].mean()),
                    'shade': None if pd.isna(last['shade']) else bool(last['shade'] <= SHADE_COOL), 'category': int(last['cat']),
                    'zone': last['zone'], 'cool_area': bool(last['cool_area']), 'cooled': bool(last['cooled']), 'state': last['state'],
                    'indoor': None if pd.isna(last['indoor']) else bool(last['indoor'] >= 0.5),
                    'position_source': None if pd.isna(last['lat']) else last['src'],
                    'weather': 'measured' if last['measured'] else 'forecast',
                    'wbgt_err_c': None if last['measured'] else (heat.forecast_err or {}).get('rmse'),
                    'lat': _r(last['lat'], 6), 'lon': _r(last['lon'], 6),
                    'cool_place': nearest_cool(heat, last['lat'], last['lon'])},
        'quality': {'minutes': int(len(m)), 'position_known_pct': round(100 * float(m['lat'].notna().mean()), 1),
                    'position_sources': {k: int(v) for k, v in m.loc[m['lat'].notna(), 'src'].value_counts().items()},
                    'activity_known_pct': round(100 * float(m['act'].notna().mean()), 1),
                    'weather_measured_pct': round(100 * float(m.loc[known, 'measured'].mean()), 1) if known.any() else 0.0,
                    'forecast_err': heat.forecast_err,
                    'activity_sources': {k: int(v) for k, v in m['act_src'].value_counts().items()}},
        '_hour': rest.get('hour'), '_rest': {k: v for k, v in rest.items() if k != 'hour'},
        'thresholds': {'ACTIVE_STEPS_PER_MIN': th.get('ACTIVE_STEPS_PER_MIN', ACTIVE_STEPS_PER_MIN),
                       'REST_MAX_W': th.get('REST_MAX_W', REST_MAX_W), 'tuned': sorted(th)},
        **({'_minutes': m[['time', 'state', 'cat', 'wbgt', 'niosh_wl', 'steps_rate', 'effort_w', 'fresh', 'tmrt', 'indoor', 'cooled']].copy()}
           if keep_minutes else {}),
    }


WALK_MPS = 1.0  # walking speed to a cool place (a hot, tired worker; normal walking is about 1.3 m/s)
DIRS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']


def nearest_cool(heat: Heat, lat: float, lon: float) -> dict | None:
    """The nearest cool place to send this worker to (air-conditioned rooms first when within 1.5 x the distance of the
    nearest shade): kind, name or number, metres, compass direction, walking minutes."""
    from shapely.geometry import Point
    if not heat.places or lat is None or lon is None or not np.isfinite(lat) or not np.isfinite(lon):
        return None
    k = np.cos(np.radians(lat))
    p = Point(lon, lat)
    best = []
    for pl in heat.places:
        poly = pl['poly']
        d_deg = poly.distance(p)
        q = poly.exterior.interpolate(poly.exterior.project(p)) if d_deg > 0 else p
        dx, dy = (q.x - lon) * 111_320 * k, (q.y - lat) * 111_320
        d = float(np.hypot(dx, dy)) if d_deg > 0 else 0.0
        c = poly.centroid
        ang = np.degrees(np.arctan2((c.x - lon) * k, c.y - lat)) % 360
        best.append({'kind': pl['kind'], 'name': pl.get('name'), 'n': pl.get('n'), 'dist_m': round(d), 'dir': DIRS[int((ang + 22.5) // 45) % 8],
                     'walk_min': max(1, int(np.ceil(d / WALK_MPS / 60))) if d > 0 else 0})
    best.sort(key=lambda b: b['dist_m'])
    ac = [b for b in best if b['kind'] == 'cooled']
    if ac and ac[0]['dist_m'] <= 1.5 * best[0]['dist_m'] + 20:
        return ac[0]
    return best[0]


def _r(v, n=1):
    return None if v is None or pd.isna(v) else round(float(v), n)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    return out


def _bouts(m: pd.DataFrame) -> list[dict]:
    out = []
    for s, g in m.groupby((m['state'] != m['state'].shift()).cumsum()):
        out.append({'state': g['state'].iloc[0], 'start': g['time'].iloc[0], 'end': g['time'].iloc[-1] + STEP,
                    'minutes': int(len(g)), 'wbgt_mean': _r(g['wbgt'].mean())})
    return out


def message(worker: str, r: dict, ts: dt.datetime) -> dict:
    """Agent 2's message to the central heat-risk engine."""
    return {'agent': 'exposure-recovery', 'version': '0.2.0', 'ts': ts.isoformat(timespec='seconds'), 'worker_id': worker,
            'current': {**r['current'], 'kind': 'derived (simulated map at measured position)'},
            'cumulative': r['cumulative'], 'high_risk': r['high_risk'],
            'recovery': {**r['recovery'], 'kind': 'rule (strictest of NIOSH work/rest, the country rule, the site plan)'},
            'pattern': [{**b, 'start': b['start'].isoformat(timespec='minutes'), 'end': b['end'].isoformat(timespec='minutes')}
                        for b in r['pattern']],
            'quality': r['quality']}
