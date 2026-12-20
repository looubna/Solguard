"""SOLGUARD Agent 6, Preventive Intervention: what to do about the central engine's assessment, and who must do it.

Rules, no machine learning. From the engine's level and factors (and Agents 2 and 4 for the numbers) it picks:
  instruction        THE one thing to do now, for the worker and the supervisor: what, where (the nearest cool place
                     from Agent 2), how long, by when, why; then a re-check time (instruction(), shown instead of a level)
  worker warning     one short message for the wristband/phone, in the worker's language (the dashboard and the
                     device translate the key; numbers are parameters); buzz: the band vibrates ONCE when this message
                     changes, then the worker presses the side button to hear it read aloud (for workers who cannot read)
  supervisor actions the interventions, most important first: cool break of the length NIOSH asks for, lighter task,
                     water per NIOSH, acclimatization limit for today, check the worker, first aid, emergency call
  escalation         Urgent: at once to the first aider and the site manager (emergency services for heat-stroke
                     signs). Act: the stop counts as done by itself when GPS and wristband show the worker resting in a
                     cool place (Agent 2's 'recovery' state); otherwise, if nobody records "action done" or "worker
                     fine" within 10 min, it goes to the site manager. Watch: next check in 15 min.
  compliance         while a rest is asked: is the worker on the break (cool place, resting), resting in the sun, or
                     still working, with the rest minutes done so far (shown green / orange / red on the dashboard)
"""
import pandas as pd

from heatsim import clock, niosh

VERSION = '0.1.0'
ACT_RESPONSE_MIN = 10
BODY_EXTRA_MIN = 5  # rest added when the rest minutes are done but the heart rate is not back to normal (checked again after)
QT_L = 0.946
NIOSH_WL = {'rest': 'easy', 'light': 'easy', 'moderate': 'moderate', 'heavy': 'hard', 'very_heavy': 'hard'}
CHECK_IN = [None, 15, 10, 0]


def _water_l(wbgt, workload: str) -> float | None:
    if wbgt is None:
        return None
    c = int(niosh.category(wbgt))
    a = niosh.advice(c, NIOSH_WL.get(workload, 'moderate'))
    return None if a['waterQtPerH'] is None else round(a['waterQtPerH'] * QT_L, 1)


def plan(assessment: dict, exposure: dict | None = None, acclim: dict | None = None, events: list[dict] | None = None,
         since: dict | None = None, now: pd.Timestamp | None = None, site: dict | None = None) -> dict:
    """assessment: the central engine's output; exposure: Agent 2 brief; acclim: Agent 4; events: this worker's log
    entries today ({at, kind}); since: {'2': iso, '3': iso} when the worker reached Act / Urgent."""
    now = now or clock.now()
    lv = assessment['level']
    quiet = {f['code']: f for f in assessment['factors'] if f['params'].get('supervisorOnly')}  # supervisor's list only
    codes = {f['code']: f for f in assessment['factors'] if f['code'] not in quiet}
    lim = assessment['limit']
    ex = exposure or {}
    water = _water_l(ex.get('wbgt'), lim['workload'])
    sup, worker = [], {'key': 'w.ok', 'params': {}}
    severe = 'symptoms' in codes and codes['symptoms']['severity'] >= 3

    def add(key, **p):
        if all(s['key'] != key for s in sup):
            sup.append({'key': key, 'params': {k: v for k, v in p.items() if v is not None}})

    if lv >= 3:
        worker = {'key': 'w.stop_cool', 'params': {}}
        if severe:
            add('s.emergency')
        add('s.first_aid')
    plan_ = (acclim or {}).get('today') or {}
    need = max((ex.get('restRequired') or 0) - (ex.get('restDone') or 0), 0)
    wr = assessment.get('workRest')
    if wr:  # the rest this hour still owes: the strictest rule's rest minus the rest that counted as recovery
        need = max(wr['restMin'] - wr.get('coolRestMin', wr['restedMin']), 0)
    if 'wbgt_stop' in codes:
        f_ = codes['wbgt_stop']['params']
        worker = {'key': 'w.stop_cool', 'params': {}}
        add('s.stop_work_wbgt', wbgt=f_.get('wbgt'), stop=f_.get('stop'))
    if 'midday_ban_work' in codes:
        until = codes['midday_ban_work']['params'].get('until')
        worker = {'key': 'w.midday_break', 'params': {'until': until}} if worker['key'] == 'w.ok' else worker
        add('s.midday_ban', until=until)
    if 'heat_strain' in quiet:  # the strain model's first step: watch this worker, nothing on the wristband
        add('s.watch_strain')
    if {'recovery_short', 'recovery_insufficient'} & set(quiet):  # rest owed while the hour is still under the limit
        add('s.plan_rest', m=max(need, 10))
    if 'resting_in_heat' in quiet:
        add('s.move_to_cool')
    if 'body_not_recovered' in quiet:
        add('s.extend_break', m=BODY_EXTRA_MIN)
    if 'sensor_unreliable' in quiet:
        add('s.check_band')
    if 'hr_rising_over_days' in quiet:
        add('s.health_review')
    if 'iso7933_near_limit' in codes:  # supervisor only: plan this worker's next break earlier (ISO 7933 near its limit)
        left = codes['iso7933_near_limit']['params'].get('minutes')
        by = max(0, min(left if left is not None else 0, ISO_LEAD_MAX) - ISO_LEAD)
        add('s.break_earlier', m=ISO_BREAK_MIN, left=left, at=_hm(now + pd.Timedelta(minutes=by)))
    if 'twl_unacclimatized' in codes:
        add('s.twl_unacclimatized', twl=codes['twl_unacclimatized']['params'].get('twl'))
    if 'twl_zone' in codes:
        f_ = codes['twl_zone']['params']
        add('s.twl_zone', twl=f_.get('twl'), regime=f_.get('regime'), water=f_.get('water'))
    if lv == 2:
        if {'symptoms', 'hr_sustained_above_limit', 'slow_hr_recovery', 'core_high_unacclimatized', 'heat_strain'} & set(codes):
            worker = {'key': 'w.stop_heavy', 'params': {}}
            add('s.check_now')
        if 'over_acclimatization_step' in codes:
            worker = {'key': 'w.acclim_limit', 'params': {}} if worker['key'] == 'w.ok' else worker
            add('s.no_more_hot_work', day=plan_.get('day'), of=plan_.get('of'))
    if lv >= 1:
        if {'recovery_short', 'recovery_insufficient', 'work_rest_exceeded'} & set(codes) or 'heat_above_limit' in codes:
            m = max(need, 10)
            if worker['key'] == 'w.ok':
                worker = {'key': 'w.cool_break', 'params': {'m': m}}
            add('s.cool_break', m=m)
        if 'heat_above_limit' in codes and lim['workload'] in ('heavy', 'very_heavy'):
            add('s.lighter_task')
        if wr and wr['regime'] != 'continuous' and ({'heat_above_limit', 'work_rest_exceeded'} & set(codes)):
            add('s.work_rest', work=wr['workMin'], rest=wr['restMin'], kind=wr['kind'])
        if 'not_acclimatized_in_heat' in codes:
            add('s.limit_hot_work', left=plan_.get('left_min'), day=plan_.get('day'), of=plan_.get('of'))
        if 'resting_in_heat' in codes:
            add('s.move_to_cool')
        if 'body_not_recovered' in codes:  # rest minutes done, heart rate not back to normal yet (Agent 3)
            if worker['key'] in ('w.ok', 'w.slow_down'):
                worker = {'key': 'w.extend_break', 'params': {'m': BODY_EXTRA_MIN}}
            add('s.extend_break', m=BODY_EXTRA_MIN)
        if {'sensor_unreliable_in_heat', 'sensor_unreliable', 'no_signal_in_heat'} & set(codes):
            add('s.check_band')
            if worker['key'] == 'w.ok':
                worker = {'key': 'w.check_band', 'params': {}}
        if 'hr_rising_over_days' in codes:
            add('s.health_review')
        if worker['key'] == 'w.ok':
            worker = {'key': 'w.slow_down', 'params': {}}
        if water:
            add('s.water', l=water)
        if lv == 1:
            add('s.buddy')
    elif water:
        worker = {'key': 'w.water', 'params': {'l': water}}
    # escalation
    ev = events or []
    since = since or {}
    esc = {'state': 'none', 'to': [], 'reason': None, 'since': None, 'waiting_min': None}
    if lv >= 3:
        esc = {'state': 'escalated', 'to': ['first_aider', 'site_manager'] + (['emergency'] if severe else []),
               'reason': 'urgent', 'since': since.get('3'), 'waiting_min': 0}
    elif lv == 2 and since.get('2'):
        t0 = pd.Timestamp(since['2'])
        answered = any(e['kind'] in ('done', 'fine', 'firstaid') and pd.Timestamp(e['at']) >= t0 for e in ev)
        on_break = ex.get('state') == 'recovery'   # GPS in a cool place + wristband at rest: the stop was followed
        waited = (now - t0).total_seconds() / 60
        if answered or on_break:
            esc = {'state': 'handled', 'to': [], 'reason': 'on_break' if on_break else 'response_logged', 'since': since['2'],
                   'waiting_min': None}
        elif waited >= ACT_RESPONSE_MIN:
            esc = {'state': 'escalated', 'to': ['site_manager'], 'reason': 'no_response', 'since': since['2'], 'waiting_min': round(waited)}
            add('s.escalated_no_response', m=round(waited))
        else:
            esc = {'state': 'waiting', 'to': ['supervisor'], 'reason': 'act', 'since': since['2'],
                   'waiting_min': round(waited), 'left_min': round(ACT_RESPONSE_MIN - waited)}
    ins = instruction(assessment, ex, acclim, need, water, now, site, esc)
    return {'agent': 'intervention', 'version': VERSION, 'level': lv, 'instruction': ins,
            'worker_message': {'key': ins['worker_key'], 'params': ins['params'], 'buzz': 'once_on_change', 'speak': True},
            'supervisor': sup, 'escalation': esc, 'check_in_min': CHECK_IN[lv], 'compliance': compliance(ins, ex, esc)}


REST_ASKED = {'stop_rest', 'rest_owed', 'move_cool', 'extend', 'body_check', 'urgent_cool', 'emergency', 'stop_zone', 'ban',
              'no_more_hot_work'}
STATE_TO_COMPLIANCE = {'recovery': 'on_break', 'hot_rest': 'resting_in_sun', 'work': 'working'}


def compliance(ins: dict, ex: dict, esc: dict) -> dict | None:
    """While a rest or stop is asked: what GPS + wristband show the worker doing (Agent 2's state this minute)."""
    if ins['what'] not in REST_ASKED:
        return None
    need = ins['params'].get('m') or ex.get('restRequired')
    return {'state': STATE_TO_COMPLIANCE.get(ex.get('state'), 'unknown'), 'restDone': ex.get('restDone'),
            'restNeed': need, 'since': esc.get('since'), 'confirmBy': ins.get('confirm_by')}


STOP_REST_MIN = 15      # a stop-work break when no rest rule gives a longer one
BODY_CHECK_MIN = 5      # one kind of body sign alone: minutes of cool-off before the wristband reads again
ISO_BREAK_MIN = 10      # ISO 7933 near its limit (supervisor's list): a break this long ...
ISO_LEAD = 5            # ... starting this many minutes before the predicted limit
ISO_LEAD_MAX = 30       # ... and never planned further ahead than this
CONFIRM_MIN = ACT_RESPONSE_MIN
HEAT_STOP = {'symptoms', 'hr_sustained_above_limit', 'slow_hr_recovery', 'core_high_unacclimatized', 'heat_strain',
             'heat_above_limit'}


def _hm(t: pd.Timestamp) -> str:
    return t.strftime('%H:%M')


def instruction(a: dict, ex: dict, acclim: dict | None, need: int, water: float | None, now: pd.Timestamp,
                site: dict | None, esc: dict) -> dict:
    """The one instruction to show for a worker (replaces the level word): the most important rule that applies.
    key 'i.<what>' for the supervisor, worker_key 'iw.<what>' for the wristband (both translated with params);
    params carry the place (nearest cool place), minutes and times; why = the reason code; confirm_by = the time the
    supervisor must press Done (else it escalates); recheck = when the system looks again."""
    lv = a['level']
    codes = {f['code']: f for f in a['factors'] if not f['params'].get('supervisorOnly')}
    pl = ex.get('coolPlace') or {}
    place = {'place_kind': pl.get('kind') or 'any', 'place_name': pl.get('name') or '', 'place_n': pl.get('n') or '',
             'dist': pl.get('dist_m'), 'dir': pl.get('dir') or '', 'walk': pl.get('walk_min')}
    fa = (site or {}).get('firstAider') or {}
    plan_ = (acclim or {}).get('today') or {}
    wr = a.get('workRest') or {}

    asked = pd.Timestamp(esc['since']) if esc.get('since') else now   # the deadline counts from when the stop was first asked

    def out(what, why=None, confirm=None, recheck=None, **p):
        return {'key': f'i.{what}', 'worker_key': f'iw.{what}', 'what': what, 'tone': lv,
                'params': {k: v for k, v in p.items() if v is not None and v != ''}, 'why': why,
                'confirm_by': _hm(max(asked, now - pd.Timedelta(hours=1)) + pd.Timedelta(minutes=confirm)) if confirm is not None else None,
                'recheck': _hm(now + pd.Timedelta(minutes=recheck)) if recheck is not None else None}

    shown = [f for f in a['factors'] if not f['params'].get('supervisorOnly')]
    first = max(shown, key=lambda f: f['severity'])['code'] if shown else None
    if lv >= 3:
        severe = 'symptoms' in codes and codes['symptoms']['severity'] >= 3
        return out('emergency' if severe else 'urgent_cool', first, confirm=0, fa=fa.get('name'), phone=fa.get('phone'))
    body = (HEAT_STOP - {'heat_above_limit'}) & set(codes)  # signs from the body, not from the place
    if lv == 2 and body:  # the body is struggling: rest first, before any site rule
        m = max(need, STOP_REST_MIN)
        why = next(c for c in ('heat_strain', 'core_high_unacclimatized', 'slow_hr_recovery', 'hr_sustained_above_limit',
                               'symptoms') if c in codes)
        return out('stop_rest', why, confirm=CONFIRM_MIN, recheck=m, m=m, l=0.5, **place)
    if 'wbgt_stop' in codes:
        return out('stop_zone', 'wbgt_stop', confirm=CONFIRM_MIN, stop=codes['wbgt_stop']['params'].get('stop'), **place)
    if 'midday_ban_work' in codes:
        return out('ban', 'midday_ban_work', confirm=CONFIRM_MIN, until=codes['midday_ban_work']['params'].get('until'))
    if lv == 2:
        m = max(need, STOP_REST_MIN)
        why = next((c for c in ('heat_strain', 'heat_above_limit', 'core_high_unacclimatized', 'slow_hr_recovery',
                                 'hr_sustained_above_limit', 'symptoms', 'recovery_insufficient', 'over_acclimatization_step') if c in codes), first)
        if 'over_acclimatization_step' in codes:
            return out('no_more_hot_work', why, confirm=CONFIRM_MIN, day=plan_.get('day'), of=plan_.get('of'), **place)
        return out('stop_rest', why, confirm=CONFIRM_MIN, recheck=m, m=m, l=0.5, **place)
    if 'body_not_recovered' in codes:
        return out('extend', 'body_not_recovered', recheck=BODY_EXTRA_MIN, m=BODY_EXTRA_MIN, **place)
    unconfirmed = next((f['code'] for f in a['factors'] if f['params'].get('unconfirmed')), None)
    if unconfirmed:  # one kind of body sign without a second: a short cool-off and a new reading, not a stop
        return out('body_check', unconfirmed, recheck=BODY_CHECK_MIN, m=BODY_CHECK_MIN, **place)
    if {'sensor_unreliable_in_heat', 'sensor_unreliable', 'no_signal_in_heat'} & set(codes):
        return out('check_band', first, confirm=CONFIRM_MIN)
    if 'position_unknown_in_heat' in codes:  # the rest of the picture is out of date: first find where they work
        return out('find_worker', 'position_unknown_in_heat', confirm=CONFIRM_MIN, m=codes['position_unknown_in_heat']['params'].get('minutes'))
    if lv >= 1 and ({'recovery_short', 'recovery_insufficient', 'work_rest_exceeded'} & set(codes) or 'heat_above_limit' in codes):
        m = max(need, 10)
        return out('rest_owed', next(c for c in ('recovery_insufficient', 'recovery_short', 'work_rest_exceeded', 'heat_above_limit') if c in codes),
                   recheck=m, m=m, **place)
    if 'resting_in_heat' in codes:
        return out('move_cool', 'resting_in_heat', recheck=5, **place)
    if (a.get('siteRules') or {}).get('banActive'):  # resting outdoors in the ban's hours: no outdoor work until it ends
        return out('ban', 'midday_ban_work', confirm=CONFIRM_MIN, until=(a.get('siteRules') or {}).get('banEnd'))
    if 'not_acclimatized_in_heat' in codes:
        return out('hot_work_left', 'not_acclimatized_in_heat', left=plan_.get('left_min'), day=plan_.get('day'), of=plan_.get('of'), **place)
    if lv >= 1:
        return out('slow_down', first, recheck=15, l=water)
    if (a.get('siteRules') or {}).get('banHours') and ex.get('state') != 'work':  # resting indoors in the ban's hours
        return out('ban', 'midday_ban_work', confirm=CONFIRM_MIN, until=(a.get('siteRules') or {}).get('banEnd'))
    if ex.get('state') in ('recovery', 'hot_rest') and any(f['params'].get('supervisorOnly') for f in a['factors']):
        return out('rest_on', None)  # a supervisor note is open on this break: no alert, but not "back to work" either
    if ex.get('state') in ('recovery', 'hot_rest') and need == 0 and a.get('bodyRecovery') in (None, 'recovered', 'unknown', 'working'):
        nxt = now + pd.Timedelta(minutes=wr['workMin']) if wr.get('restMin') else None
        return out('back_to_work', None, next=_hm(nxt) if nxt is not None else None)
    nxt = now + pd.Timedelta(minutes=max(0, wr['workMin'] - wr.get('workedMin', 0))) if wr.get('restMin') else None
    return out('normal', None, next=_hm(nxt) if nxt is not None else None, l=water)
