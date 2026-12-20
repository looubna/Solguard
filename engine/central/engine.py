"""SOLGUARD Central Heat-Risk Assessment Engine: one risk level per worker from the four agents, with its reasons.

Steps (all rules, each one traceable in the output):
  1. check each agent's message is there, fresh and good enough (missing inputs are listed, never silently OK)
  2. the heat limit for this worker: NIOSH 2016 REL (acclimatized) or RAL (not acclimatized, Agent 4), at the
     worker's metabolic rate M (Agent 1's estimate in W when there is one; else the typical rate of its workload class
     or of the register's intensity; else very heavy, 520 W, the cautious side):
         RAL = 59.9 - 14.1 log10(M)    REL = 56.7 - 11.5 log10(M)    [deg C WBGT, M in W]
     against the effective WBGT where the worker is: WBGT_eff = WBGT (Agent 2, last hour's average when known)
     + the clothing adjustment value (NIOSH 2016 Table 3-2) -> 'niosh': below the limit true / false.
     With Agent 2's minutes (hour): M and WBGT are both the last hour's time-weighted averages over work and rest
     (heatsim/workrest.hour_twa), and the work allowed per hour comes from the same equations (allowed_work)
  2b. the site's heat rules (heatsim/workrest.site_rules): midday outdoor-work ban, WBGT stop (Qatar), TWL zones
     (Abu Dhabi, heatsim/twl.py)
  3. risk factors, each with a severity 0-3 (OK / Watch / Act / Urgent):
       environment     WBGT where the worker is (Agent 2) above the limit while working (> 2 C above: Act)
       recovery        cool rest this hour short of what NIOSH asks (Agent 2)
       acclimatization not yet used to the heat and working above the RAL; hot work beyond today's build-up step
       heat strain     the validated core-temperature / strain model (worker/monitor.py) as it is
       body response   ACGIH strain signs (Agent 3): sustained heart rate > 180 - age, recovery heart rate > 120,
                       core estimate >= 38.0 C for a worker who is not acclimatized; symptoms (Urgent for heat-stroke
                       signs); fast-rising heart rate in the heat
       data quality    the wristband's readings cannot be trusted (weak signal, stuck sensor, jumps): check the band
  3b. ISO 7933 (heatsim/iso7933.py): predicted rectal temperature at or near 38.0 C within 30 min of the present work
       (or of going back to it): severity 0, for the supervisor only (plan the next break earlier); it never changes the
       worker's level or wristband message, but it does confirm a body sign (a second kind of sign)
  4. overall level = the highest factor (never below the heat-strain model's level); urgency from the level. A stop from
     body signs alone needs a heart-rate sign and a core sign together, else it is level 1 (check and cool off);
     emergencies and symptoms are never held back
  5. the explanation: the factors in order of severity, as codes the dashboard translates
"""

import numpy as np

from heatsim import niosh, workrest

VERSION = '0.3.0'
LEVELS = ['Normal work', 'Slow down', 'Stop and rest', 'Emergency']  # Agent 6 turns each into one instruction
URGENCY = ['routine', 'check within 15 min', 'act within 10 min', 'now']
ACGIH_W = {'rest': 115, 'light': 180, 'moderate': 300, 'heavy': 415, 'very_heavy': 520}  # typical rates (ACGIH TLV)
UNKNOWN_EFFORT = 'very_heavy'  # nothing measures the effort and the register gives none: assume the highest typical rate
ENV_ACT_EXCESS = 2.0
POSITION_UNKNOWN_MIN = 10   # minutes without a position (GPS or camera) before it counts as unknown
UNACCLIMATIZED_CORE = 38.0  # ACGIH: core above 38.0 C for unacclimatized workers (38.5 C acclimatized)
ISO_CORE = 38.0             # ISO 7933 predicted rectal temperature limit
ISO_AHEAD_MIN = 30          # ... tell the supervisor when it is reached within this many minutes at the present work
#                             (supervisor only: on the wristband it added 0.6-1.1 mild messages per worker-day, 13 Nov 2026)
BODY_HR = {'hr_sustained_above_limit', 'slow_hr_recovery', 'high_hr_while_still'}   # signs read from the heart rate
BODY_CORE = {'core_high_unacclimatized', 'heat_strain'}                              # from the core estimate / forecast
BODY_MINOR = {'hr_rising_over_days', 'body_not_recovered', 'sensor_unreliable', 'sensor_unreliable_in_heat',
              'no_signal_in_heat'}  # body or sensor notes that do not confirm a stop
# Preventive notes go to the supervisor's list only (severity 0, params.supervisorOnly), not to the worker (14 Nov 2026):
# on the wristband they were right (at a dangerous time) 10-26 % of the time in SOLGUARD-Bench; below 70 % people do
# worse with a warning system than without (Wickens & Dixon 2007) and obey alerts as often as they are right (Bliss et
# al. 1995). Rest owed stays on the wristband once the hour's average is over the limit.
SUPERVISOR_ONLY = {'body_not_recovered', 'resting_in_heat', 'sensor_unreliable', 'hr_rising_over_days'}
# B (tested 14 Nov 2026, off): a stop from the heat and rest rules alone, with no body sign at all and a calm body
# (Moran PSI below this), becomes "take the rest owed" (level 1). None = off.
CALM_BODY_PSI = None
HEAT_RULE_STOP = {'heat_above_limit', 'recovery_insufficient', 'work_rest_exceeded'}


def limits(m_watts: float) -> dict:
    return {k: round(niosh.limit(m_watts, k), 1) for k in ('RAL', 'REL')}


def _f(code, agent, sev, **params):
    return {'code': code, 'agent': agent, 'severity': int(sev), 'params': {k: v for k, v in params.items() if v is not None}}


def assess(worker: str, *, workload: dict | None = None, exposure: dict | None = None, physio: dict | None = None,
           acclim: dict | None = None, strain: dict | None = None, clothing: str | None = None, hour: dict | None = None,
           site: dict | None = None, rest: dict | None = None, iso: dict | None = None) -> dict:
    """workload: Agent 1 brief {class, metabolicW, mMethod, activity, source}; exposure: Agent 2 brief {wbgt, wbgt60,
    state, recovery, ...}; clothing: a key of niosh.CAV (work clothes when unknown);
    physio: Agent 3 message; acclim: Agent 4 message; strain: the monitor's row {level, reasonKeys, signal};
    hour: workrest.hour_twa (the last hour, work and rest minute by minute); site: {banActive, wbgtStop, twl (zone at the
    worker's place), heavy, country}; rest: workrest.rest_needed as Agent 2 worked it out for this hour (the strictest of
    NIOSH, the country rule and the site's plan): the work/rest shown and acted on is that one number;
    iso: heatsim/iso7933.predict on today's blocks {coreC, minutesTo38} (a second opinion, never a stop on its own)."""
    factors, missing = [], []
    # 1. inputs
    signal = (strain or {}).get('signal')
    if not strain or (signal in ('off', None) and not physio):
        missing.append('wristband')
    elif signal == 'lost':
        missing.append('wristband_signal')
    if not exposure or exposure.get('wbgt') is None:
        missing.append('position')
    wl_src = (workload or {}).get('source')
    if wl_src != 'camera':
        missing.append('camera_workload')
    if not acclim or acclim.get('status') == 'unknown':
        missing.append('acclimatization_history')
    # 2. limit
    wl_class = (workload or {}).get('class') or UNKNOWN_EFFORT
    m = (workload or {}).get('metabolicW')
    m_method = (workload or {}).get('mMethod') if m else None
    if not m:  # effort unknown: the cautious side (a lower assumed effort would raise the limit)
        m, m_method = ACGIH_W.get(wl_class, ACGIH_W[UNKNOWN_EFFORT]), (
            'class typical rate' if workload and workload.get('class') else 'default (very heavy: effort unknown)')
    acclimatized = bool(acclim and acclim.get('acclimatized'))
    lim = limits(m)
    use = 'REL' if acclimatized else 'RAL'
    limit = lim[use]
    # 3. factors
    ex = exposure or {}
    wbgt, state = ex.get('wbgt'), ex.get('state')
    wbgt_avg = ex.get('wbgt60') if ex.get('wbgt60') is not None else wbgt
    hr = hour if hour and hour.get('mTwa') and hour.get('wbgtTwa') is not None else None
    if hr:  # NIOSH: the hour's averages over work and rest, minute by minute; every limit below is taken at M_TWA
        m, wbgt_avg = float(hr['mTwa']), float(hr['wbgtTwa'])
        lim = limits(m)
        limit = lim[use]
    # close-to-limit uses the error of the method that gave M (camera pose + speed ~10 %, wristband ~38 %, typical
    # rate ~30 %), not one fixed 10 %: a less exact M needs a wider margin before the answer can be trusted
    sd_w, m_w0 = (workload or {}).get('sdW'), (workload or {}).get('metabolicW')
    m_rel_err = float(np.clip(sd_w / m_w0, 0.05, 0.6)) if sd_w and m_w0 else 0.30
    check = niosh.alert_check(m, acclimatized, wbgt_avg, clothing, m_rel_err=m_rel_err)
    check['m_rel_err'] = round(m_rel_err, 2)
    check['wbgt_basis'] = 'hour TWA (work + rest)' if hr else 'last hour average' if ex.get('wbgt60') is not None else 'now'
    check['m_method'] = m_method
    cav = check['cav_c']
    wr = None
    if hr:
        wr = dict(rest['allowed']) if rest and rest.get('allowed') else workrest.allowed_work(  # Agent 2's, when it worked it out
            hr['mWork'], hr['mRest'], hr['wbgtWork'], hr['wbgtRest'] if hr.get('wbgtRest') is not None else hr['wbgtWork'], use, cav)
        wr.update(workedMin=hr['minutes']['work'], restedMin=hr['minutes']['rest'], unknownMin=hr['minutes']['unknown'],
                  mWork=hr['mWork'], mRest=hr['mRest'], wbgtWork=hr['wbgtWork'], wbgtRest=hr.get('wbgtRest'),
                  mTwa=hr['mTwa'], wbgtTwa=hr['wbgtTwa'], unknownAs=hr.get('unknownAs'), mWorkFrom=hr.get('mWorkFrom'))
        if rest and rest.get('minutes') is not None:  # a country rule or the site's plan can ask for more rest than NIOSH
            src = rest.get('source')
            work = 60 - int(rest['minutes'])
            regime = ('stop' if src == 'wbgt_stop' else ((site or {}).get('twl') or {}).get('workRest') if src == 'twl_zone'
                      else next((name for mins, name in workrest.STEPS if work >= mins), 'stop'))
            wr.update(nioshWorkMin=wr['workMin'], workMin=work, restMin=int(rest['minutes']), regime=regime or wr['regime'],
                      restSource=src, restByLaw=bool(rest.get('law')))
        if ex.get('restDone') is not None:
            wr['coolRestMin'] = ex['restDone']  # rest that counts as recovery (cool spot, confident rest; Agent 2)
        check['m_twa_w'] = hr['mTwa']
    excess = None if wbgt is None else round(wbgt + cav - limit, 1)
    if excess is not None and excess > 0 and state == 'work':
        factors.append(_f('heat_above_limit', 'exposure', 2 if excess > ENV_ACT_EXCESS else 1, wbgt=round(wbgt + cav, 1), limit=limit,
                          kind=use, excess=excess))
    rec = ex.get('recovery')
    if rec in ('short', 'insufficient'):
        need = max((ex.get('restRequired') or 0) - (ex.get('restDone') or 0), 0)
        sev = 2 if rec == 'insufficient' and excess is not None and excess > 0 and (ex.get('minutesSinceRecovery') or 999) > 90 else 1
        factors.append(_f('recovery_' + rec, 'exposure', sev, need=need, done=ex.get('restDone'), required=ex.get('restRequired')))
    # the rest minutes can be done while the body is not back to normal (Agent 3): the break is made longer, never shorter
    body = ((physio or {}).get('recovery') or {}).get('body') or {}
    if state in ('recovery', 'hot_rest') and body.get('state') == 'not_yet' and rec in ('ok', 'not_required', None):
        factors.append(_f('body_not_recovered', 'physiological', 1, still=body.get('still_min')))
    if state == 'hot_rest' and wbgt is not None and wbgt > lim['RAL']:
        factors.append(_f('resting_in_heat', 'exposure', 1, wbgt=wbgt))
    a = acclim or {}
    if a and not acclimatized and a.get('status') != 'unknown':
        plan = a.get('today') or {}
        if plan.get('over'):
            factors.append(_f('over_acclimatization_step', 'acclimatization', 2, day=plan.get('day'), allowed=plan.get('allowed_min'),
                              used=plan.get('used_min'), status=a.get('status')))
        elif wbgt is not None and wbgt > lim['RAL'] and state == 'work':
            factors.append(_f('not_acclimatized_in_heat', 'acclimatization', 1, status=a.get('status'), day=plan.get('day'),
                              left=plan.get('left_min')))
    if a.get('physiology', {}).get('trend') == 'worsening':
        factors.append(_f('hr_rising_over_days', 'physiological', 1))  # health data: supervisors see the sign, not its values
    st = strain or {}
    if st.get('level', 0) > 0 and signal == 'ok':
        factors.append(_f('heat_strain', 'physiological', st['level'], reasons=st.get('reasonKeys')))
    p = physio or {}
    if p:
        hr = p['heart_rate']
        if hr.get('sustained_above_limit'):
            factors.append(_f('hr_sustained_above_limit', 'physiological', 2, limit=hr.get('sustained_limit')))
        last = (p.get('recovery') or {}).get('last') or {}
        if last.get('status') == 'slow':
            factors.append(_f('slow_hr_recovery', 'physiological', 2, hr1=last.get('hr1')))
        if 'high_hr_while_still' in p['anomaly']['codes']:
            factors.append(_f('high_hr_while_still', 'physiological', 1))
        if hr.get('trend') == 'rising' and excess is not None and excess > 0:
            factors.append(_f('hr_rising_in_heat', 'physiological', 1))
        core = ((p.get('strain') or {}).get('coreC'))
        if core is not None and not acclimatized and core >= UNACCLIMATIZED_CORE:
            factors.append(_f('core_high_unacclimatized', 'physiological', 2))
        sym = p['symptoms']
        if sym['severity'] >= 1:
            codes = sorted({c for r in sym['reports'] for c in r['symptoms']})
            factors.append(_f('symptoms', 'physiological', sym['severity'], symptoms=codes))
        q = p['quality']
        if q['status'] == 'poor':  # readings arrive but cannot be trusted: a worker is never shown as fine on them
            hot = excess is not None and excess > 0
            factors.append(_f('sensor_unreliable_in_heat' if hot else 'sensor_unreliable', 'physiological', 1, flags=q.get('flags')))
    if 'wristband_signal' in missing and excess is not None and excess > 0:
        factors.append(_f('no_signal_in_heat', 'physiological', 1))
    if wr and state == 'work' and wr['workedMin'] > wr['workMin'] + 5:
        factors.append(_f('work_rest_exceeded', 'exposure', 2 if excess is not None and excess > 0 else 1, worked=wr['workedMin'],
                          allowed=wr['workMin'], regime=wr['regime']))
    si = site or {}
    # no position (no GPS fix, no camera) for a while on a site whose hot side is over this worker's limit: where they
    # are cannot be judged, so they are never shown as fine (the midday ban is not applied: indoors it does not hold)
    if (si.get('positionUnknownMin') or 0) >= POSITION_UNKNOWN_MIN and si.get('hotSideWbgt') is not None \
            and si['hotSideWbgt'] + cav > limit and 'wristband' not in missing:
        factors.append(_f('position_unknown_in_heat', 'exposure', 1, minutes=round(si['positionUnknownMin']),
                          hot=round(si['hotSideWbgt'], 1), limit=limit))
    if si.get('banActive') and state == 'work':
        factors.append(_f('midday_ban_work', 'site_rules', 2, until=si.get('banEnd'), country=si.get('country')))
    if si.get('wbgtStop') is not None and wbgt is not None and wbgt > si['wbgtStop'] and state == 'work':
        factors.append(_f('wbgt_stop', 'site_rules', 2, wbgt=wbgt, stop=si['wbgtStop'], country=si.get('country')))
    tz = si.get('twl')
    if tz:
        if tz['zone'] != 'low' and not acclimatized and state == 'work':
            factors.append(_f('twl_unacclimatized', 'site_rules', 2, twl=tz['twl'], zone=tz['zone']))
        elif tz['zone'] == 'high' or (tz['zone'] == 'medium' and tz['workRest'] != 'continuous'):
            factors.append(_f('twl_zone', 'site_rules', 1, twl=tz['twl'], zone=tz['zone'], regime=tz['workRest'],
                              water=tz['waterLPerH']))
    if iso and state == 'work' and (iso['coreC'] >= ISO_CORE or (iso.get('minutesTo38') is not None and iso['minutesTo38'] <= ISO_AHEAD_MIN)):
        factors.append(_f('iso7933_near_limit', 'exposure', 0, core=iso['coreC'], minutes=iso.get('minutesTo38')))
    elif iso and state in ('recovery', 'hot_rest') and iso.get('backToWorkMinutesTo38') is not None \
            and iso['backToWorkMinutesTo38'] <= ISO_AHEAD_MIN:  # resting: back at work, the limit would come soon
        factors.append(_f('iso7933_near_limit', 'exposure', 0, core=iso['coreC'], minutes=iso['backToWorkMinutesTo38'], resting=True))
    # 4. level. A stop from body signs alone (no heat, rule or ISO 7933 sign beside them) needs a heart-rate sign and a
    # core-temperature sign together; one kind alone is "check and cool off", not "stop" (SOLGUARD-Bench 2.0.0: the
    # heart-rate-based core estimate alone stopped 14-37 safe days per 300; it is an estimate, +-0.3 C).
    # Emergencies (level 3) and reported symptoms are never held back.
    codes = {f_['code'] for f_ in factors if f_['severity'] >= 1 or f_['code'] == 'iso7933_near_limit'}
    body2 = [f_ for f_ in factors if f_['severity'] == 2 and f_['code'] in BODY_HR | BODY_CORE]
    strain_lv = st.get('level', 0) if signal in ('ok', 'lost') else 0
    confirmed = bool(codes - BODY_HR - BODY_CORE - BODY_MINOR) or (bool(codes & BODY_HR) and bool(codes & BODY_CORE))
    if (body2 or strain_lv == 2) and not confirmed:
        for f_ in body2:
            f_['severity'] = 1
            f_['params']['unconfirmed'] = True
        strain_lv = min(strain_lv, 1)
    # preventive notes: the supervisor's list only (see SUPERVISOR_ONLY); the strain model's first step (1) too
    personal = 'personal_limit' in (st.get('reasonKeys') or [])  # a limit the medical staff set for this worker: always shown
    # heat not clearly under the official limit (over it, or within the error of the effort estimate): the body's first
    # step is told to the worker too
    at_limit = (excess is not None and excess >= 0) or check.get('below') is not True or bool(check.get('close_to_limit'))
    quiet = lambda f_: (f_['code'] in SUPERVISOR_ONLY
                        or (f_['code'] == 'heat_strain' and not f_['params'].get('unconfirmed') and not personal and not at_limit)
                        or (f_['code'] in ('recovery_short', 'recovery_insufficient') and check.get('below') is True))
    for f_ in factors:
        if f_['severity'] == 1 and quiet(f_):
            f_['severity'] = 0
            f_['params']['supervisorOnly'] = True
    if strain_lv == 1 and signal == 'ok' and not personal and not at_limit and not any(f_['params'].get('unconfirmed') for f_ in factors):
        strain_lv = 0
    if CALM_BODY_PSI is not None:
        psi = ((p.get('strain') or {}).get('psi')) if p else None
        sev2 = {f_['code'] for f_ in factors if f_['severity'] >= 2}
        body_any = {f_['code'] for f_ in factors if f_['severity'] >= 1 and f_['agent'] == 'physiological'}
        if sev2 and sev2 <= HEAT_RULE_STOP and not body_any and strain_lv < 2 and psi is not None and psi < CALM_BODY_PSI:
            for f_ in factors:
                if f_['severity'] == 2:
                    f_['severity'] = 1
                    f_['params']['calmBody'] = True
    level = max([f_['severity'] for f_ in factors] + [strain_lv])
    factors.sort(key=lambda f_: -f_['severity'])
    conf_parts = [p['quality']['confidence'] if p else 0.3, 0.9 if 'position' not in missing else 0.4,
                  0.8 if wl_src == 'camera' else 0.6, a.get('confidence', 0.3) if a else 0.3]
    return {
        'engine': 'central-heat-risk', 'version': VERSION, 'worker': worker, 'level': level, 'label': LEVELS[level],
        'urgency': URGENCY[level], 'factors': factors,
        'limit': {'kind': use, 'wbgt': limit, 'metabolic_w': round(m), 'm_method': m_method, 'workload': wl_class,
                  'workload_source': wl_src or 'default', 'all': lim, 'wbgt_here': wbgt, 'clothing': check['clothing'],
                  'cav': cav, 'wbgt_eff': None if wbgt is None else round(wbgt + cav, 1), 'excess': excess},
        'bodyRecovery': body.get('state') if body else None,
        'niosh': check, 'workRest': wr, 'siteRules': {k: si.get(k) for k in ('country', 'banActive', 'banHours', 'banEnd', 'wbgtStop', 'twl')} if si else None,
        'missing': missing, 'confidence': round(sum(conf_parts) / len(conf_parts), 2),
    }
