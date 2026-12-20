"""SOLGUARD Agent 3, Physiological Monitoring: how is the worker's body responding to the heat and the work?

Inputs per wristband reading: heart rate (PPG) with an optional signal quality 0-1 ('hrq'), wrist skin temperature,
movement (step counter or an accelerometer's activity counts 'acc') and optional worker-reported symptoms. Movement is
there to read the heart rate: a high heart rate while walking with a load is expected, the same rate while standing
still is not.

Transparent signal processing and published criteria, no machine learning here (the heat-strain and core-temperature
forecast models in worker/monitor.py are separate and their result is passed through):
  ACGIH TLV heat-strain signs (ACGIH 2022, Heat Stress and Strain): sustained heart rate above 180 - age (several
  minutes); heart rate above 120 bpm one minute after a peak work effort; symptoms.
  Age-predicted maximum heart rate 208 - 0.7 x age (Tanaka et al. 2001, JACC 37:153).
Every output says how sure it is: sensor coverage, signal quality, artefacts.
"""
import numpy as np
import pandas as pd

VERSION = '0.2.0'
ACTIVE_STEPS_PER_MIN = 20       # same rule as Agent 2: more than this = moving/working
ACTIVE_ACC = 100                # accelerometer activity counts per minute (device-specific scale; 'acc' column)
SUSTAINED_MIN = 5               # ACGIH "sustained" heart rate: at least this long
RECOVERY_HR_LIMIT = 120         # ACGIH: heart rate one minute after peak work above this = excessive strain
BODY_REST_HR = 90               # Brouha recovery method (in ACGIH / NIOSH guidance): about 90 bpm 3 min into rest = recovered
BODY_ABOVE_BASE = 10            # ... or within this of the worker's own resting heart rate when that is higher (no published source)
BODY_STILL_MIN = 3              # judged only after this long still (the 3-minute point of the recovery method)
TREND_WINDOW_MIN = 20
SKIN_WINDOW_MIN = 30
QUALITY_WINDOW_MIN = 30
ELEVATED_HRR = 0.5              # heart-rate reserve used while still: above half of it at rest is unusual
AGE_DEFAULT = 40                # age unknown: the limits use 40 years (stated as an assumption)
FLATLINE_N = 6                  # this many identical readings in a row ...
FLATLINE_MIN = 10               # ... spanning at least this long: the sensor is stuck
JUMP_BPM = 35                   # a change this big between readings without a change in movement: probable artefact
JUMP_WITHIN_MIN = 7             # ... when the readings are this close (one 6-min interval)
LOW_SIGNAL = 0.6                # PPG signal quality below this: the reading is not used
DENSE_MIN = 2                   # readings at most this far apart: the 1-min checks (recovery heart rate, body recovery) can run
HR_REST_ASSUMED = 70            # resting heart rate when neither the register nor earlier shifts give one (stated as assumed)
LEARN_MIN_READINGS = 20         # still readings from earlier days needed to learn a worker's resting heart rate
BODY_CORE_MAX = 38.0            # body recovered also needs the core estimate (ECTemp) below this and not rising
BODY_CORE_RISE = 0.02           # deg C per minute: more than this = still rising
SYMPTOMS = {  # code -> severity (2 Act, 3 Urgent); heat stroke signs are urgent
    'thirst': 1, 'tired': 1, 'cramps': 2, 'headache': 2, 'dizzy': 2, 'nausea': 2, 'weak': 2, 'heavy_sweating': 2,
    'unwell': 2, 'confused': 3, 'fainted': 3, 'vomiting': 3, 'no_sweating': 3, 'collapse': 3}


def _rate(times: pd.Series, counter: pd.Series) -> pd.Series:
    """Per-minute rate from a cumulative counter or per-reading counts (as Agent 2 reads steps)."""
    dtm = times.diff().dt.total_seconds().div(60).clip(lower=0.1)
    d = counter.diff()
    return d.where(d >= 0, counter) / dtm  # a counter that went down was reset: the new value is the count


def movement(x: pd.DataFrame) -> pd.Series:
    """'active' | 'still' | None per reading, from the accelerometer if present, else the step counter."""
    out = pd.Series([None] * len(x), index=x.index, dtype=object)
    if 'acc' in x and x['acc'].notna().any():
        a = x['acc']
        out[a.notna()] = np.where(a[a.notna()] > ACTIVE_ACC, 'active', 'still')
    if 'steps' in x and x['steps'].notna().any():
        s = x[['time', 'steps']].dropna()
        r = _rate(s['time'], s['steps'].astype(float))
        miss = out.isna() & x['steps'].notna()
        out[miss] = np.where(r.reindex(x.index)[miss] > ACTIVE_STEPS_PER_MIN, 'active', 'still')
    return out


def clean(x: pd.DataFrame) -> pd.Series:
    """Why each heart-rate reading is not used ('' = used): 'low_signal' (PPG quality < 0.6), 'flatline' (the same value
    FLATLINE_N times over >= FLATLINE_MIN: the first is kept), 'jump' (more than JUMP_BPM from the last used reading
    within JUMP_WITHIN_MIN while the movement stayed the same (or changed the other way: up on stopping, down on
    starting), and the next reading does not confirm it; the latest
    reading waits for the next one). Needs 'time', 'hr' and 'move'. Every heart-rate result (ECTemp, PSI, the
    forecast, the strain signs) uses only the readings marked ''."""
    hr = x['hr'].astype(float).values
    t = x['time'].values
    mv = x['move'].tolist() if 'move' in x else [None] * len(x)
    why = [''] * len(x)
    if 'hrq' in x:
        for i, q in enumerate(x['hrq'].tolist()):
            if pd.notna(q) and q < LOW_SIGNAL:
                why[i] = 'low_signal'
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and hr[j + 1] == hr[i]:
            j += 1
        if j - i + 1 >= FLATLINE_N and (t[j] - t[i]) / np.timedelta64(1, 'm') >= FLATLINE_MIN:
            for k in range(i + 1, j + 1):
                why[k] = why[k] or 'flatline'
        i = j + 1
    last = None
    for i in range(len(x)):
        if why[i]:
            continue
        if last is not None:
            close = (t[i] - t[last]) / np.timedelta64(1, 'm') <= JUMP_WITHIN_MIN
            same = mv[i] is None or mv[last] is None or mv[i] == mv[last]
            # a change of movement explains a jump only in its own direction: up when starting, down when stopping
            odd = (mv[last] == 'active' and mv[i] == 'still' and hr[i] > hr[last]) or (mv[last] == 'still' and mv[i] == 'active' and hr[i] < hr[last])
            if close and (same or odd) and abs(hr[i] - hr[last]) > JUMP_BPM:
                nxt = next((k for k in range(i + 1, len(x)) if not why[k]), None)
                confirmed = nxt is not None and abs(hr[nxt] - hr[i]) <= JUMP_BPM / 2
                if not confirmed:
                    why[i] = 'jump'
                    continue
        last = i
    return pd.Series(why, index=x.index)


def cadence(x: pd.DataFrame, now: pd.Timestamp) -> float | None:
    """Typical minutes between readings over the last 30 min (None with fewer than 2 readings)."""
    w = x[x['time'] >= now - pd.Timedelta(minutes=QUALITY_WINDOW_MIN)]
    d = w['time'].diff().dt.total_seconds().dropna() / 60
    return round(float(d.median()), 1) if len(d) else None


def resting_hr(x: pd.DataFrame, profile: dict | None, now: pd.Timestamp) -> tuple[float, str]:
    """One resting heart rate for PSI and the strain signs: the register's measured value; else the worker's own low
    while still on earlier days (10th percentile of >= 20 still readings); else 70 bpm (assumed). Today's readings are
    not used: in the heat, today's lowest heart rate is already raised."""
    p = profile or {}
    if p.get('hrRest'):
        return float(p['hrRest']), 'register'
    if 'move' in x and len(x):
        old = x[(x['time'].dt.date < now.date()) & (x['move'] == 'still')]
        if 'ok' in x:
            old = old[old['ok']]
        if len(old) >= LEARN_MIN_READINGS:
            return float(np.clip(np.percentile(old['hr'], 10), 40, 90)), 'earlier shifts'
    return float(HR_REST_ASSUMED), 'assumed'


def _slope_per(t: pd.Series, v: pd.Series, per_min: float) -> float | None:
    ok = v.notna()
    if ok.sum() < 3:
        return None
    m = (t[ok] - t[ok].iloc[0]).dt.total_seconds() / 60
    if m.iloc[-1] - m.iloc[0] < per_min * 0.4:
        return None
    return float(np.polyfit(m, v[ok].astype(float), 1)[0] * per_min)


def _trend(s: float | None, step: float) -> str:
    if s is None:
        return 'unknown'
    return 'rising' if s > step else 'falling' if s < -step else 'steady'


def recovery_bouts(x: pd.DataFrame) -> list[dict]:
    """Heart-rate recovery each time the worker stops after at least 5 min of activity: peak in the 3 min before,
    heart rate about 1 min and 3 min into the rest. Needs readings at least every 2 min to be judged."""
    out = []
    mv = x['move'].tolist()
    for i in range(1, len(x)):
        if mv[i] != 'still' or mv[i - 1] != 'active':
            continue
        t0 = x['time'].iloc[i]
        before = x[(x['time'] >= t0 - pd.Timedelta(minutes=5)) & (x['time'] < t0)]
        if (before['move'] != 'active').any() or before.empty or (t0 - before['time'].iloc[0]).total_seconds() < 180:
            continue
        peak = float(before.loc[before['time'] >= t0 - pd.Timedelta(minutes=3), 'hr'].max())
        after = x[(x['time'] >= t0) & (x['time'] <= t0 + pd.Timedelta(minutes=4))]
        after = after[after['move'] == 'still']

        def near(k):
            g = after[(after['time'] - t0 - pd.Timedelta(minutes=k)).abs() <= pd.Timedelta(seconds=60)]
            return None if g.empty else float(g['hr'].iloc[(g['time'] - t0 - pd.Timedelta(minutes=k)).abs().argmin()])
        hr1, hr3 = near(1), near(3)
        status = 'unknown' if hr1 is None else 'slow' if hr1 > RECOVERY_HR_LIMIT else 'good'
        out.append({'at': t0.isoformat(timespec='minutes'), 'peak': round(peak), 'hr1': None if hr1 is None else round(hr1),
                    'hr3': None if hr3 is None else round(hr3), 'drop3': None if hr3 is None else round(peak - hr3),
                    'status': status})
    return out


def body_recovery(x: pd.DataFrame, rest: float, now: pd.Timestamp, core_max: float = BODY_CORE_MAX) -> dict:
    """Has the body come back to normal during the current rest? Judged while the worker has been still for at least
    BODY_STILL_MIN: heart rate at or below the target (Brouha's 90 bpm, or the worker's own resting rate + 10 when that
    is higher) and not rising, and, when x has the core estimate ('core', ECTemp), the core below 38.0 C and not rising
    (PROSPIE: it helps little, as the estimate is made from heart rate; a break the check calls over can still end
    with the real core >= 38.0 C in 6 of 31 such rests: docs/agents/agent3-lifecycle.md).
    Readings every <= 2 min: the median of the last 2 min (confidence 'normal'). Sparser readings (e.g. every 6 min):
    the latest reading at least 3 min into the rest, if one is at most 6 min old (confidence 'low'); otherwise
    'not_checked' (readings too far apart). Used only to make a break longer, never shorter."""
    target = max(BODY_REST_HR, rest + BODY_ABOVE_BASE)
    if 'ok' in x:
        x = x[x['ok']]
    if x.empty or x['move'].iloc[-1] != 'still':
        return {'state': 'working', 'target': round(target)}
    i = len(x) - 1
    while i > 0 and x['move'].iloc[i - 1] == 'still':
        i -= 1
    since = x['time'].iloc[i]
    still_min = (now - since).total_seconds() / 60
    seg = x[x['time'] >= since]
    base = {'target': round(target), 'still_min': round(still_min, 1)}
    if still_min < BODY_STILL_MIN:
        return {'state': 'unknown', **base}
    step = cadence(x, now)
    if step is not None and step <= DENSE_MIN:
        last2 = x[x['time'] >= now - pd.Timedelta(minutes=2)]
        if len(last2) < 2:
            return {'state': 'unknown', **base}
        hr, conf = float(last2['hr'].median()), 'normal'
    else:
        late = seg[(seg['time'] >= since + pd.Timedelta(minutes=BODY_STILL_MIN)) & (seg['time'] >= now - pd.Timedelta(minutes=6))]
        if late.empty:
            return {'state': 'not_checked', 'why': 'readings_too_far_apart', **base}
        hr, conf = float(late['hr'].iloc[-1]), 'low'
    slope = _slope_per(seg['time'], seg['hr'], 1)  # bpm per minute during this rest
    ok = hr <= target and (slope is None or slope <= 0.5)
    core = None
    if 'core' in seg and seg['core'].notna().any():
        c = seg['core'].dropna()
        core = float(c.iloc[-1])
        cs = _slope_per(seg.loc[c.index, 'time'], c, 1) if len(c) >= 3 else None
        ok = ok and core < core_max and (cs is None or cs <= BODY_CORE_RISE)
    return {'state': 'recovered' if ok else 'not_yet', 'hr': round(hr), 'core_ok': None if core is None else core < core_max,
            'confidence': conf, 'falling': slope is not None and slope < -0.5, **base}


def quality(x: pd.DataFrame, now: pd.Timestamp) -> dict:
    """How far the heart-rate signal can be trusted over the last 30 min."""
    w = x[x['time'] >= now - pd.Timedelta(minutes=QUALITY_WINDOW_MIN)]
    age = (now - x['time'].iloc[-1]).total_seconds() / 60 if len(x) else None
    covered = set()
    for t in w['time']:  # a reading stands for its minute and the next one
        m = int((t - (now - pd.Timedelta(minutes=QUALITY_WINDOW_MIN))).total_seconds() // 60)
        covered.update({m, m + 1})
    coverage = len([m for m in covered if 0 <= m < QUALITY_WINDOW_MIN]) / QUALITY_WINDOW_MIN
    if len(w) >= 2:  # sparse but regular readings (e.g. every 6 min) are fine for trends: judge by the expected interval
        step = float(np.median(w['time'].diff().dt.total_seconds().dropna() / 60))
        coverage = max(coverage, min(1.0, len(w) * step / QUALITY_WINDOW_MIN)) if step > 2 else coverage
    why = x['why'] if 'why' in x else clean(x)
    flat = bool((why[x['time'] >= now - pd.Timedelta(minutes=QUALITY_WINDOW_MIN)] == 'flatline').any() or
                (len(x) and why.iloc[-1] == 'flatline'))
    recent = why[x['time'] >= now - pd.Timedelta(minutes=QUALITY_WINDOW_MIN)]
    jump_share = float((recent == 'jump').mean()) if len(recent) else 0.0
    bad_share = float((recent != '').mean()) if len(recent) else 0.0
    hrq = float(w['hrq'].mean()) if 'hrq' in w and w['hrq'].notna().any() else None
    conf = coverage * (1 - min(1.0, 2 * bad_share)) * (hrq if hrq is not None else 1.0) * (0.3 if flat else 1.0)
    if age is not None and age > 10:
        conf = 0.0
    flags = [k for k, on in (('stale', age is not None and age > 10), ('gaps', coverage < 0.6), ('flatline', flat),
                             ('artefacts', jump_share > 0.1), ('low_signal', hrq is not None and hrq < LOW_SIGNAL),
                             ('no_movement_data', x['move'].isna().all()),
                             ('battery_low', 'battery' in x and pd.notna(x['battery'].iloc[-1]) and x['battery'].iloc[-1] < 20)) if on]
    return {'coverage': round(coverage, 2), 'signal': None if hrq is None else round(hrq, 2), 'last_reading_min': None if age is None else round(age, 1),
            'artefact_share': round(jump_share, 2), 'not_used_share': round(bad_share, 2), 'cadence_min': cadence(x, now), 'flags': flags, 'confidence': round(float(np.clip(conf, 0, 1)), 2),
            'status': 'good' if conf >= 0.7 else 'fair' if conf >= 0.4 else 'poor'}


def analyse_worker(x: pd.DataFrame, profile: dict | None = None, symptoms: list[dict] | None = None,
                   now: pd.Timestamp | None = None, strain: dict | None = None) -> dict:
    """One worker's message. x: time, hr and optional temp (wrist skin), steps, acc, hrq, battery, symptom (one
    worker, local naive times); profile: register entry (hrRest, birthYear, hrLow/hrHigh, tempLow/tempHigh);
    symptoms: reported today [{at, symptoms: [codes], source}]; strain: the heat-strain model's result for the worker."""
    profile = profile or {}
    x = x.sort_values('time').reset_index(drop=True).copy()
    now = now if now is not None else x['time'].iloc[-1]
    x['move'] = movement(x)
    x['why'] = clean(x)
    x['ok'] = x['why'].eq('')
    full = x
    rules_only = bool(profile.get('hrUnreliable'))  # health staff: this worker's heart rate is not a heat sign (e.g. medicine)
    if x['ok'].any():
        x = x[x['ok']].reset_index(drop=True)
    from worker.monitor import core_now  # core now from the model trained on measured core, for body recovery
    x['core'], core_cut = core_now(x)
    age = (now.year - int(profile['birthYear'])) if profile.get('birthYear') else None
    a = age if age is not None else AGE_DEFAULT
    hr_max = 208 - 0.7 * a
    rest, rest_src = resting_hr(full, profile, now)
    step = cadence(full, now)
    dense = step is not None and step <= DENSE_MIN
    recent = x[x['time'] >= now - pd.Timedelta(minutes=5)]
    hr_now = float(recent['hr'].median()) if len(recent) else float(x['hr'].iloc[-1])
    move_now = full['move'].iloc[-1]
    win = x[x['time'] >= now - pd.Timedelta(minutes=TREND_WINDOW_MIN)]
    hr_slope = _slope_per(win['time'], win['hr'], 10)
    hrr = (hr_now - rest) / max(hr_max - rest, 1)
    # ACGIH sustained heart rate: every reading over the last SUSTAINED_MIN above 180 - age, spanning most of it
    # (readings every 6 min: two readings in a row, 6 min apart, both above)
    limit = 180 - a
    sus = x[x['time'] >= now - pd.Timedelta(minutes=max(SUSTAINED_MIN, (step or 0) + 1))]
    sustained = bool(len(sus) >= 2 and (sus['hr'] > limit).all()
                     and (sus['time'].iloc[-1] - sus['time'].iloc[0]).total_seconds() >= 0.6 * SUSTAINED_MIN * 60)
    still_high = bool(move_now == 'still' and len(sus) >= 2 and (sus['move'] == 'still').all()
                      and ((sus['hr'] - rest) / max(hr_max - rest, 1) > ELEVATED_HRR).all())
    bouts = recovery_bouts(x)
    judged = [b for b in bouts if b['status'] != 'unknown']
    last_rec = judged[-1] if judged else (bouts[-1] if bouts else None)
    not_checked = [] if dense else ['recovery_hr_1min', 'body_recovery_2min']  # need a reading every <= 2 min
    skin = {'now': None, 'trend': 'unknown', 'slope_per_15min': None}
    if 'temp' in x and x['temp'].notna().any():
        sw = x[x['time'] >= now - pd.Timedelta(minutes=SKIN_WINDOW_MIN)]
        s = _slope_per(sw['time'], sw['temp'], 15)
        skin = {'now': round(float(x['temp'].dropna().iloc[-1]), 1), 'trend': _trend(s, 0.3), 'slope_per_15min': None if s is None else round(s, 2)}
    # symptoms: from the device ('symptom' column) and from the supervisor's log
    rep = list(symptoms or [])
    if 'symptom' in x:
        for t, s in x[['time', 'symptom']].dropna().itertuples(index=False):
            codes = [c.strip() for c in str(s).replace(';', ',').split(',') if c.strip()]
            if codes:
                rep.append({'at': t.isoformat(timespec='minutes'), 'symptoms': codes, 'source': 'device'})
    sev = max([max([SYMPTOMS.get(c, 2) for c in r['symptoms']] or [2]) for r in rep] or [0])
    q = quality(full, now)
    personal = []
    for col, lo, hi, val in (('hr', 'hrLow', 'hrHigh', hr_now), ('temp', 'tempLow', 'tempHigh', skin['now'])):
        if val is None:
            continue
        if profile.get(lo) and val < profile[lo] or profile.get(hi) and val > profile[hi]:
            personal.append(col)
    if rules_only:
        sustained = still_high = False
        hr_slope = None
        last_rec = None
    anomalies = [k for k, on in (('hr_above_limit', sustained), ('high_hr_while_still', still_high),
                                 ('slow_recovery', bool(last_rec and last_rec['status'] == 'slow')),
                                 ('outside_personal_limits', bool(personal)),
                                 ('hr_rising_fast', hr_slope is not None and hr_slope > 15 and move_now != 'active')) if on]
    severity = max([2 if a_ in ('hr_above_limit', 'slow_recovery') else 1 for a_ in anomalies] or [0])
    return {
        'agent': 'physiological', 'version': VERSION, 'ts': now.isoformat(timespec='seconds'),
        'heart_rate': {'now': round(hr_now), 'trend': _trend(hr_slope, 5), 'slope_per_10min': None if hr_slope is None else round(hr_slope, 1),
                       'baseline': round(rest), 'baseline_source': rest_src, 'usable': not rules_only,
                       'readings_every_min': step, 'checks_not_run': not_checked,
                       'above_baseline': round(hr_now - rest), 'reserve_used': round(float(np.clip(hrr, 0, 1.5)), 2),
                       'sustained_limit': round(limit), 'sustained_above_limit': sustained, 'age_assumed': age is None,
                       'movement': move_now, 'kind': 'measured'},
        'recovery': {'last': last_rec, 'bouts_today': len(bouts), 'slow_today': sum(b['status'] == 'slow' for b in bouts),
                     'body': ({'state': 'unknown', 'why': 'heart rate not used'} if rules_only else
                              body_recovery(x, rest, now, core_max=core_cut or BODY_CORE_MAX) if q['status'] != 'poor'
                              else {'state': 'unknown', 'why': 'signal poor'}),
                     'kind': 'derived (ACGIH 1-min recovery heart rate; Brouha 3-min target + core estimate)'},
        'skin': {**skin, 'kind': 'measured (wrist)'},
        'symptoms': {'reports': rep[-5:], 'severity': sev, 'kind': 'reported'},
        'anomaly': {'codes': anomalies, 'severity': severity, 'personal_limits': personal, 'kind': 'rule'},
        'strain': strain or None,
        'quality': q,
    }
