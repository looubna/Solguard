"""Worker monitoring for the dashboard: wristband readings -> per-worker heat strain, next-reading risk, level and action.

Two models, each for what it is good at:
- Heat strain: core temperature estimated from the heart-rate series (ECTemp, Buller et al. 2013, Physiol. Meas.
  34:781; validated by Cheuvront et al. 2014 on 83 lab/field sessions: bias -0.03 C, 95 % within +/-0.63 C), then the
  Physiological Strain Index (Moran et al. 1998, Am. J. Physiol. 275:R129) from that core temperature and heart rate.
- (The vital-sign tier model of worker/study.py needs blood pressure and SpO2, which a wristband does not give: it is
  not part of the live path; the study stays in docs/worker.)
- Heart-rate readings are cleaned first (physiology/agent.py clean: weak signal, stuck sensor, unconfirmed jumps); only
  the used readings feed ECTemp, PSI and the forecast. A worker whose heart rate is not reliable (register flag set by
  health staff, e.g. a medicine that changes heart rate) gets no heart-rate alerts: the site's heat rules protect them.
- Heat-risk forecast: core temperature 15 min ahead (XGBoost trained on PROSPIE, worker/heat_model.py): heart rate,
  wrist skin temperature and the site's WBGT, sun and clothing; validated on unseen people (RMSE 0.30 C).

Levels for supervisors (no medical values): 0 normal work, 1 slow down, 2 stop and rest, 3 emergency; Agent 6 turns
them into one instruction.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = Path(__file__).resolve().parents[1] / 'data' / 'models' / 'worker_risk' / 'model.joblib'
HEAT_MODEL = Path(__file__).resolve().parents[1] / 'data' / 'models' / 'heat_risk' / 'model.joblib'
CORE_NOW_MODEL = Path(__file__).resolve().parents[1] / 'data' / 'models' / 'core_now' / 'model.joblib'
HOLD_MIN = 10  # a reading stands for the next 10 minutes at most
HR_REST_MAX = 75  # bpm, upper end of a normal resting heart rate (PSI baseline)
STOP_MARGIN = 0.15  # deg C over the stop line that stops work on one reading (chosen on training people: eval_agent3.two_step;
                   # 0.3 before the forecast's trend limit, 10 Nov 2026)
CONFIRM_MIN = 5    # just over the line: stop work when it was also over at least this many minutes ago (and in between).
#                    Time-based, whatever the wristband's interval: confirming on the next reading at 1 or 3 min
#                    doubled the false alarms (docs/agents/agent3-lifecycle.md, Tests 6-8)
PSI_RATE_ACT = 0.09  # PSI per minute, over at least RATE_WINDOW_MIN (Davey et al. 2021, Fig. 3)
RATE_WINDOW_MIN = 12
TREND_WINDOW_MIN = 30   # the forecast's rise is limited by the core estimate's own trend over this long
TREND_GAIN = 3.0        # ... it may rise up to this many times the current trend over 15 min (PROSPIE: x2 lost a catch)
TREND_SLACK = 0.2       # ... plus this much (deg C): the forecast is trained on lab trials where the core always rose, so on a
                        # steady shift it read 0.4-0.7 C high (chain evaluation, 10 Nov 2026)
OFF_SHIFT_MIN = 60  # silent longer than this: the wristband was taken off (shift over), not a dropout
OFF_SHIFT_ACTION = 'Off shift: wristband off.'
NO_SIGNAL_ACTION = ('No wristband signal for {m} min: follow this zone\'s heat rules (work/rest and water) and check on the '
                    'worker in person.')
LEVELS = ['Normal work', 'Slow down', 'Stop and rest', 'Emergency']
POOR_SIGNAL_ACTION = 'Check on the worker in person and fix the wristband.'
RULES_ONLY_ACTION = "Follow this zone's heat rules (work/rest and water)."
ACTIONS = [  # when heat strain sets the level
    'Normal work; drink water regularly.',
    'Slow down: extra breaks in shade, drink 0.5–1 L per hour, check again in 15 min.',
    'Stop heavy work now: rest in shade, cool down and drink; supervisor checks in 10 min.',
    'Stop work, start cooling (shade, cold water, fan) and call the first aider.',
]
VITAL_ACTIONS = [  # when the vital-sign model sets it (a single wrist reading can be a motion artefact: confirm first)
    'Normal work; drink water regularly.',
    'Keep an eye on this worker; ask how they feel at the next break.',
    'Check the worker now: rest 5 min in shade and measure again.',
    'Call the first aider: vital signs out of range on two readings in a row.',
]
# ECTemp (Buller et al. 2013): HR = b2*CT^2 + b1*CT + b0, random-walk core temperature, Kalman filter per minute
ECT = dict(gamma=0.022 ** 2, b0=-7887.1, b1=384.4286, b2=-4.5714, sigma=18.88 ** 2, ct0=37.1)
RESTART_GAP_MIN = 120  # wristband off this long: start the estimate again from 37.1 C
COLUMNS = {'worker': ('worker', 'id', 'worker_id', 'badge'), 'time': ('time', 'timestamp', 't'), 'hr': ('hr', 'heart_rate', 'heartrate'),
           'temp': ('temp', 'body_temp', 'bodytemp', 'skin_temp'), 'sbp': ('sbp', 'systolic', 'systolicbp'),
           'dbp': ('dbp', 'diastolic', 'diastolicbp'), 'spo2': ('spo2',), 'steps': ('steps', 'stepcount'),
           'lat': ('lat', 'latitude'), 'lon': ('lon', 'lng', 'longitude'), 'lang': ('lang', 'language'),
           'battery': ('battery', 'battery_pct'), 'hrq': ('hrq', 'hr_quality', 'ppg_quality', 'signal_quality'),
           'acc': ('acc', 'activity_counts', 'motion'), 'symptom': ('symptom', 'symptoms'),
           # wristband movement summaries per minute (accelerometer magnitude in g; workload.effort wrist model)
           **{k: (k,) for k in ('acc_enmo', 'acc_mag_sd', 'acc_p10', 'acc_p90', 'acc_sd_x', 'acc_sd_y', 'acc_sd_z',
                                'acc_cadence', 'acc_cadence_power')}}


def ectemp(hr: np.ndarray, minutes: np.ndarray) -> np.ndarray:
    """Core temperature (C) from a heart-rate series (bpm) at times in minutes; the filter's process noise grows with the gap."""
    g, b0, b1, b2, s, ct0 = (ECT[k] for k in ('gamma', 'b0', 'b1', 'b2', 'sigma', 'ct0'))
    ct, v, out, prev = ct0, 0.0, np.empty(len(hr)), None
    for i, (h, t) in enumerate(zip(hr, minutes)):
        dt = 1.0 if prev is None else max(t - prev, 1.0)
        if dt > RESTART_GAP_MIN:
            ct, v = ct0, 0.0
        prev = t
        v += g * dt                       # predict
        c = 2 * b2 * ct + b1              # update with this heart rate
        k = v * c / (c * c * v + s)
        ct += k * (h - (b2 * ct * ct + b1 * ct + b0))
        v *= 1 - k * c
        out[i] = ct
    return out


def ectemp_readings(hr: np.ndarray, minutes: np.ndarray, hold: int = HOLD_MIN) -> np.ndarray:
    """ECTemp at each reading, run on a 1-minute grid with each reading held until the next (at most `hold` min), as the
    filter's settings are per minute (Buller et al. 2013). Fed the raw readings every 6 min it reads 0.4 C low and missed
    59 % of the minutes with a measured core >= 38.5 C on PROSPIE; on the held grid: bias -0.04 C, 12 % missed
    (docs/agents/agent3-lifecycle.md)."""
    if len(hr) == 0:
        return np.empty(0)
    m0 = np.floor(minutes).astype(int)
    grid = np.arange(m0.min(), m0.max() + 1)
    held = pd.Series(hr, index=m0).groupby(level=0).last().reindex(grid).ffill(limit=hold)
    ok = held.notna().values
    est = pd.Series(np.nan, index=grid)
    est[ok] = ectemp(held.values[ok], grid[ok].astype(float))
    return est.reindex(m0).values


def psi(core: np.ndarray, hr: np.ndarray, hr_rest: float, core_rest: float = ECT['ct0']) -> np.ndarray:
    """Physiological Strain Index 0-10 (Moran et al. 1998): 5 x core rise / (39.5 - rest) + 5 x HR rise / (180 - rest)."""
    p = 5 * (core - core_rest) / (39.5 - core_rest) + 5 * (hr - hr_rest) / (180 - hr_rest)
    return np.clip(p, 0, 10)


def _local_tz():
    """This computer's time zone (times with an offset or in UTC are shown in it)."""
    import datetime
    return datetime.datetime.now().astimezone().tzinfo


def read_csv(text: str) -> pd.DataFrame:
    raw = pd.read_csv(io.StringIO(text))
    lower = {c.strip().lower().replace(' ', '_'): c for c in raw.columns}
    d = pd.DataFrame()
    for name, alts in COLUMNS.items():
        src = next((lower[a] for a in alts if a in lower), None)
        if src is not None:
            d[name] = raw[src]
    missing = [c for c in ('worker', 'time', 'hr') if c not in d]
    if missing:
        raise ValueError(f'The wristband file needs the columns worker, time and hr (heart rate); missing: {", ".join(missing)}.')
    t = pd.to_datetime(d['time'], errors='coerce', format='ISO8601')
    if getattr(t.dt, 'tz', None) is not None:  # times with an offset: the site's local clock (this server's zone)
        t = t.dt.tz_convert(_local_tz()).dt.tz_localize(None)
    d['time'] = t
    d['worker'] = d['worker'].astype(str)
    d = d.dropna(subset=['time', 'hr']).sort_values(['worker', 'time']).drop_duplicates(['worker', 'time'])
    if {'sbp', 'dbp'} <= set(d):  # some wristband exports swap the two pressures (study finding 1)
        sw = d.sbp < d.dbp
        d.loc[sw, ['sbp', 'dbp']] = d.loc[sw, ['dbp', 'sbp']].values
    if d.empty:
        raise ValueError('No readings with a time and a heart rate.')
    return d.reset_index(drop=True)


def _wrist_features(x: pd.DataFrame):
    """The forecast's wristband features on a 1-min grid, each reading held until the next (at most HOLD_MIN)."""
    from .heat_model import features
    grid = pd.date_range(x.time.min().floor('min'), x.time.max().ceil('min'), freq='1min')
    held = x.set_index(x.time.dt.floor('min')).groupby(level=0).last().reindex(grid).ffill(limit=HOLD_MIN)
    g = pd.DataFrame({'minutes': np.arange(len(grid), dtype=float), 'hr': held.hr.values, 'core': np.nan,
                      'skin_wrist': held['temp'].values if 'temp' in held else np.nan}, index=grid)
    f = features(g.reset_index(drop=True))
    f.index = grid
    return grid, held, f


def core_now(x: pd.DataFrame) -> tuple[np.ndarray, float | None]:
    """Core temperature now at each reading from the model trained on measured core (physiology/core_now.py), and the
    model's "cooled enough" cut for the body-recovery check. No model: ECTemp and no cut (the check uses 38.0 C)."""
    if not CORE_NOW_MODEL.exists() or x.empty:
        return ectemp_readings(x.hr.values.astype(float), ((x.time - x.time.iloc[0]).dt.total_seconds() / 60).values), None
    import joblib
    b = joblib.load(CORE_NOW_MODEL)
    grid, _, f = _wrist_features(x)
    est = pd.Series(b['model'].predict(f[b['features']].values.astype(float)), index=grid)
    est[f.hr_now.isna().values] = np.nan
    return est.reindex(x.time.dt.floor('min')).values, float(b['cutC'])


def trend_cap(core: np.ndarray, minutes: np.ndarray, fc: np.ndarray) -> np.ndarray:
    """The 15-min forecast limited to core + TREND_SLACK + TREND_GAIN x the core estimate's rise over 15 min at its
    trend of the last TREND_WINDOW_MIN (no limit until 10 min of trend exist, so a fresh rise is never held back)."""
    out = np.asarray(fc, float).copy()
    core, minutes = np.asarray(core, float), np.asarray(minutes, float)
    for i in range(len(out)):
        if not np.isfinite(out[i]) or not np.isfinite(core[i]):
            continue
        w = (minutes >= minutes[i] - TREND_WINDOW_MIN) & (minutes <= minutes[i]) & np.isfinite(core)
        if w.sum() < 2 or minutes[i] - minutes[w].min() < 10:
            continue
        slope = float(np.polyfit(minutes[w], core[w], 1)[0])
        out[i] = min(out[i], core[i] + TREND_SLACK + TREND_GAIN * max(slope, 0.0) * 15)
    return out


def _core_forecast(x: pd.DataFrame, site: dict | None, wbgt_at) -> tuple[np.ndarray, str | None]:
    """Core temperature in 15 min at each reading of one worker (heat model), and which model version was used."""
    if not HEAT_MODEL.exists():
        return np.full(len(x), np.nan), None, np.nan
    import joblib
    b = joblib.load(HEAT_MODEL)
    grid, held, f = _wrist_features(x)
    site = site or {}
    wb = None
    if wbgt_at and {'lat', 'lon'} <= set(held):  # the WBGT where the worker is
        wb = np.array([wbgt_at(a, o, t) if pd.notna(a) else None for a, o, t in zip(held.lat, held.lon, grid)], dtype=float)
    if (wb is None or np.isnan(wb).all()) and site.get('wbgt_hour'):  # else the site's WBGT that hour
        wb = np.array([site['wbgt_hour'](t) for t in grid], dtype=float)
    version = 'site' if wb is not None and np.isfinite(wb).mean() > 0.8 else 'wristband'
    m = b['models'][version]
    if version == 'site':
        f['wbgt'] = pd.Series(wb, index=grid).ffill().bfill().values
        f['solar'] = [int(bool(site['sun_hour'](t))) if site.get('sun_hour') else 1 for t in grid]
        f['impermeable'] = int(bool(site.get('impermeable')))
    pred = pd.Series(m['model'].predict(f[m['features']].values.astype(float)), index=grid)
    pred[f.hr_now.isna().values] = np.nan
    return pred.reindex(x.time.dt.floor('min')).values, m['name'], m.get('actAtC', 38.5)


def analyse(text: str, wbgt_at=None, site: dict | None = None, now: pd.Timestamp | None = None,
            devices: dict | None = None, profiles: dict | None = None) -> dict:
    """Everything the Workers tab shows. wbgt_at(lat, lon, time) -> WBGT at that place and hour, or None;
    site: {'wbgt_hour': f(time) -> site WBGT that hour, 'sun_hour': f(time) -> sunny?, 'impermeable': bool};
    now: the current time for live data (a file uses its latest reading);
    devices: wristband ID -> worker code from the site's register (readings may name the device instead of the worker);
    profiles: worker code -> register entry: measured resting heart rate (PSI baseline) and personal alert limits
    (hrLow/hrHigh in bpm, tempLow/tempHigh in °C skin) set by health staff; crossing one makes the worker at least Watch."""
    profiles = profiles or {}
    d = read_csv(text)
    if devices:
        d['worker'] = d.worker.map(lambda w: devices.get(w, w))
        d = d.sort_values(['worker', 'time']).drop_duplicates(['worker', 'time']).reset_index(drop=True)
    d['minutes'] = (d.time - d.time.min()).dt.total_seconds() / 60
    from physiology import agent as A3
    now_t = now if now is not None else d.time.max()  # a file: its latest reading stands for "now"; live: the clock
    parts, quality = [], {}
    for w, x in d.groupby('worker', sort=False):
        x = x.copy()
        prof = profiles.get(w) or {}
        x['move'] = A3.movement(x)
        x['why'] = A3.clean(x)
        x['ok'] = x.why.eq('')
        quality[w] = A3.quality(x, now_t)
        hr_rest, _ = A3.resting_hr(x, prof, now_t)
        g = x[x.ok]
        cols = ['core', 'psi', 'psi_rate', 'core15']
        if len(g) and not prof.get('hrUnreliable'):
            g = g.copy()
            g['core'] = ectemp_readings(g.hr.values.astype(float), g.minutes.values)
            hr_smooth = g.hr.rolling(3, min_periods=1).median().values  # one spike is not strain
            g['psi'] = psi(g.core.values, hr_smooth, hr_rest)
            # strain index change over at least RATE_WINDOW_MIN: the latest reading that far back (none yet: no rate)
            ref = pd.merge_asof(g[['time']].assign(tq=g.time - pd.Timedelta(minutes=RATE_WINDOW_MIN)),
                                g[['time', 'psi']].rename(columns={'time': 'tr', 'psi': 'psi0'}), left_on='tq', right_on='tr', direction='backward')
            span = (g.time.values - ref.tr.values).astype('timedelta64[s]').astype(float) / 60
            g['psi_rate'] = (g.psi.values - ref.psi0.values) / span
            g['core15'], used, act_at = _core_forecast(g, site, wbgt_at)
            g['core15'] = trend_cap(g.core.values, g.minutes.values, g.core15.values)
            x[cols] = g[cols].reindex(x.index).ffill()  # a reading not used holds the last estimate
        else:
            x[cols], used, act_at = np.nan, None, np.nan
        x['forecastModel'], x['actAt'], x['rulesOnly'] = used, act_at, bool(prof.get('hrUnreliable'))
        parts.append(x)
    d = pd.concat(parts)
    d['tier'], d['alert'] = np.nan, np.nan
    # Tested on PROSPIE out-of-fold (docs/worker/psi-vs-forecast.md, 9 Nov 2026): the 15-min forecast is the main
    # stop-work alert (81 % caught, 18 min ahead, 0.37 false alarms/h). PSI rising fast (Davey et al. 2021) warns about
    # 12 min earlier but triples false alarms at stop-work level, so it is the early warning (1); PSI >= 5 added nothing
    # (removed); the estimated core now >= 38.5 C is the back-up when the forecast cannot run; 39 C stays urgent.
    # one reading at 38.5 C stops work: waiting for a second one (tried 13 Nov 2026) caught one fewer hot trial in time
    # (23 vs 24 of 31) and gave more false stops (0.274 vs 0.243 per hour) on PROSPIE (physiology/eval_agent3.CORE_CONFIRM)
    heat_now = np.select([d.core >= 39.0, d.core >= 38.5, d.psi_rate >= PSI_RATE_ACT], [3, 2, 1], 0)
    act_at = d.actAt.fillna(38.5)
    # forecast, 15 min ahead, in two steps (docs/agents/agent3-lifecycle.md, tested on left-out people): clearly over the
    # stop line (by STOP_MARGIN) stops work at once; just over it gives "slow down" first and stops work when the next
    # reading is still over. Stop-work false alarms 0.37 -> 0.24 per hour, every hot trial still warned as early.
    over = (d.core15 >= act_at).fillna(False)
    stop = over & ((d.core15 >= act_at + STOP_MARGIN) | _held_over(d.worker, d.time, over))
    d['near'] = over & ~stop
    ahead = np.select([d.core15 >= 39.0, stop, (d.core15 >= 38.0) | over], [3, 2, 1], 0)
    heat = np.maximum(heat_now, ahead)
    d['level'] = heat
    d['by'] = 'heat'
    d['personal'] = _personal_limits(d, profiles)
    d.loc[d.personal & (d.level < 1), ['level', 'by']] = [1, 'vitals']
    if wbgt_at and {'lat', 'lon'} <= set(d):
        d['wbgt'] = [wbgt_at(a, o, t) for a, o, t in zip(d.lat, d.lon, d.time)]
    workers = []
    for w, x in d.groupby('worker', sort=False):
        last = x.iloc[-1]
        silent = (now_t - last.time).total_seconds() / 60
        off = silent > OFF_SHIFT_MIN  # wristband off for good: shift over (not counted, no alert)
        lost = HOLD_MIN < silent <= OFF_SHIFT_MIN  # safe fallback: a worker without data is never shown as OK
        poor = not (lost or off) and quality[w]['status'] == 'poor'  # readings arrive but cannot be trusted
        level = max(int(last.level), 1) if lost or poor else (0 if off else int(last.level))
        fix = x.dropna(subset=['lat', 'lon']).iloc[-1:] if {'lat', 'lon'} <= set(x) else x.iloc[:0]
        trend = x[x.time.dt.date == last.time.date()]
        workers.append({
            'id': w, 'level': level, 'levelLabel': LEVELS[level], 'signal': 'off' if off else 'lost' if lost else 'ok',
            'action': (NO_SIGNAL_ACTION.format(m=int(silent)) if lost else OFF_SHIFT_ACTION if off else POOR_SIGNAL_ACTION if poor
                       else RULES_ONLY_ACTION if last.rulesOnly and level == 0 else (VITAL_ACTIONS if last.by == 'vitals' else ACTIONS)[level]),
            'actionKey': ('nosignal' if lost else 'offshift' if off else 'checkband' if poor else 'rulesonly' if last.rulesOnly and level == 0
                          else f"{'vital' if last.by == 'vitals' else 'heat'}.{level}"),
            'first': x.time.min().isoformat(timespec='minutes'), 'last': last.time.isoformat(timespec='minutes'), 'peakLevel': int(x.level.max()),
            'reason': f'no wristband reading for {int(silent)} min' if lost else 'wristband off' if off else REASONS['poor_signal'] if poor else _reason(last),
            'reasonKeys': ['nosignal'] if lost else ['offshift'] if off else ['poor_signal'] if poor else _reason_codes(last), 'params': {'m': int(silent)},
            'quality': {k: quality[w][k] for k in ('status', 'confidence', 'flags', 'cadence_min')},
            'lang': str(last.get('lang')) if pd.notna(last.get('lang')) else None,
            'battery': None if pd.isna(last.get('battery')) else int(last.battery),
            # last known place only (no track kept): supervisors and first aiders need to find the worker
            'position': None if fix.empty or off else {'lat': round(float(fix.lat.iloc[0]), 6), 'lon': round(float(fix.lon.iloc[0]), 6),
                                                       'at': fix.time.iloc[0].isoformat(timespec='minutes')},
            'alerts': [episodes(x.level.tolist(), k) for k in (1, 2, 3)],
            'measurements': {'coreC': _r(last.core, 2), 'psi': _r(last.psi, 1), 'hr': int(last.hr), 'rulesOnly': bool(last.rulesOnly),
                             'core15C': None if pd.isna(last.core15) else round(float(last.core15), 2),
                             'nextRisk': None if pd.isna(last.alert) else round(float(last.alert), 2),
                             'wbgt': None if 'wbgt' not in x or pd.isna(last.get('wbgt')) else round(float(last.wbgt), 1),
                             'trend': [{'t': t.isoformat(timespec='minutes'), 'hr': int(h), 'core': _r(c, 2), 'forecast15': _r(fc, 2),
                                        'skin': None if pd.isna(k) else round(float(k), 1), 'level': int(lv)}
                                       for t, h, c, fc, k, lv in zip(trend.time, trend.hr, trend.core, trend.core15,
                                                                 trend['temp'] if 'temp' in trend else [np.nan] * len(trend), trend.level)]},
            'series': [{'t': t.isoformat(timespec='minutes'), 'level': int(l)} for t, l in zip(x.time, x.level)],
        })
    workers.sort(key=lambda r: (-r['level'], -r['peakLevel'], r['id']))
    d['hour'] = d.time.dt.floor('h')
    by_hour = [{'hour': h.isoformat(timespec='minutes'), 'maxLevel': int(x.level.max()), 'workers': int(x.worker.nunique()),
                'counts': [int(((x.groupby('worker')['level'].max()) == k).sum()) for k in range(4)]} for h, x in d.groupby('hour')]
    crew_now = [int(sum(r['level'] == k and r['signal'] != 'off' for r in workers)) for k in range(4)]
    used = sorted({u for u in d.forecastModel.dropna().unique()})
    return {'forecastModel': used, 'day': d.time.min().date().isoformat(), 'from': d.time.min().isoformat(timespec='minutes'),
            'to': d.time.max().isoformat(timespec='minutes'), 'readings': len(d), 'levels': LEVELS, 'actions': ACTIONS,
            'crew': {'now': crew_now, 'byHour': by_hour}, 'workers': workers, 'hasRiskModel': bool(d.alert.notna().any())}


REASONS = {  # code -> English (the dashboard translates the codes)
    'core_high': 'estimated core temperature high', 'strain_fast': 'heat strain rising fast',
    'strain_build': 'heat strain building up (heart rate and core temperature)',
    'forecast_limit': 'core temperature forecast to reach the limit within 15 min',
    'forecast_rise': 'core temperature forecast to rise in the next 15 min',
    'forecast_near': 'core temperature forecast close to the limit: stop work if the next reading confirms it',
    'next_risk': 'signals point to higher risk at the next reading', 'vitals_range': 'several vital signs out of range on this reading',
    'personal_limit': "outside this worker's personal alert limits", 'normal': 'within normal range',
    'poor_signal': 'wristband readings not reliable (weak signal, stuck sensor or jumps)', 'rules_only': "judged by the site's heat rules only",
    'nosignal': 'no wristband reading for {m} min', 'offshift': 'wristband off'}


def _held_over(worker: pd.Series, time: pd.Series, over: pd.Series) -> pd.Series:
    """True where this worker's forecast has also been over the line for the last CONFIRM_MIN minutes: some earlier
    reading at least CONFIRM_MIN old (up to 2 x CONFIRM_MIN + 2, so a 6-min wristband's previous reading counts) and every
    reading since over."""
    out = pd.Series(False, index=over.index)
    for _, idx in over.groupby(worker).groups.items():
        t, o = time[idx].values, over[idx].values
        for k in range(len(idx)):
            back = (t[k] - t[:k]) / np.timedelta64(1, 'm')
            old = (back >= CONFIRM_MIN) & (back <= 2 * CONFIRM_MIN + 2)
            if old.any():  # the latest reading old enough, and every reading after it, over the line
                out[idx[k]] = bool(o[:k][back <= back[old].min()].all())
    return out


def _r(v, n):
    return None if pd.isna(v) else round(float(v), n)


def _reason_codes(r) -> list[str]:
    """Why the worker is at this level (no numbers: those are for health staff)."""
    if r.get('rulesOnly'):
        return ['personal_limit'] if r.get('personal') else ['rules_only']
    why = []
    if pd.notna(r.core) and r.core >= 38.5:
        why.append('core_high')
    if pd.notna(r.get('psi_rate')) and r.psi_rate >= PSI_RATE_ACT:
        why.append('strain_fast')
    if pd.notna(r.get('core15')) and r.core15 >= 38.0:
        why.append('forecast_near' if r.get('near') else 'forecast_limit' if r.core15 >= r.get('actAt', 38.5) else 'forecast_rise')
    if not pd.isna(r.get('alert')) and r.alert >= 0.5:
        why.append('next_risk')
    if r.get('tier') == 3:
        why.append('vitals_range')
    if r.get('personal'):
        why.append('personal_limit')
    return why or ['normal']


def _personal_limits(d: pd.DataFrame, profiles: dict) -> pd.Series:
    """Readings outside a worker's own limits from the register (heart rate, skin temperature)."""
    out = pd.Series(False, index=d.index)
    for w, p in profiles.items():
        rows = d.worker == w
        if not rows.any():
            continue
        for col, lo, hi in (('hr', 'hrLow', 'hrHigh'), ('temp', 'tempLow', 'tempHigh')):
            if col not in d:
                continue
            v = d.loc[rows, col]
            if p.get(lo):
                out.loc[rows] |= (v < p[lo]).fillna(False)
            if p.get(hi):
                out.loc[rows] |= (v > p[hi]).fillna(False)
    return out


def _reason(r) -> str:
    return '; '.join(REASONS[c] for c in _reason_codes(r))


def episodes(levels: list[int], k: int) -> int:
    """Times a worker entered level k or above (an alert issued), from below."""
    n, prev = 0, 0
    for lv in levels:
        n += lv >= k > prev
        prev = lv
    return n


def strip(result: dict, include_forecast: bool = False) -> dict:
    """The supervisor's view: levels and actions; optionally only the core-estimate/forecast series for the strain chart."""
    workers = []
    for w in result['workers']:
        row = {k: v for k, v in w.items() if k not in ('measurements', 'physio')}
        if include_forecast:
            measurements = w.get('measurements') or {}
            trend = [{k: p.get(k) for k in ('t', 'core', 'forecast15')} for p in measurements.get('trend') or []]
            latest = {'t': w.get('last'), 'core': measurements.get('coreC'), 'forecast15': measurements.get('core15C')}
            if latest['t'] and latest['core'] is not None:
                if trend and trend[-1]['t'] == latest['t']:
                    trend[-1] = latest
                else:
                    trend.append(latest)
            row['heatTrend'] = trend
        workers.append(row)
    return {**result, 'workers': workers}
