"""Agents 3 (physiology), 4 (acclimatization), the central engine and Agent 6 (intervention) on scripted cases."""
import datetime as dt

import numpy as np
import pandas as pd

from acclimatization import agent as A4
from central import engine as CE
from intervention import agent as A6
from physiology import agent as A3

T0 = pd.Timestamp('2026-07-10 08:00')


def readings(hr, steps_per_min, every=1, temp=None, start=T0):
    n = len(hr)
    t = [start + pd.Timedelta(minutes=every * i) for i in range(n)]
    d = pd.DataFrame({'time': t, 'hr': hr, 'steps': np.cumsum(np.array(steps_per_min, float) * every)})
    if temp is not None:
        d['temp'] = temp
    return d


# ---------------- Agent 3

def test_recovery_slow_vs_good():
    work = [150] * 10
    good = readings(work + [118, 105, 98, 95, 92], [60] * 10 + [0] * 5)
    slow = readings(work + [140, 135, 130, 128, 126], [60] * 10 + [0] * 5)
    g = A3.analyse_worker(good, {'birthYear': 1986})
    s = A3.analyse_worker(slow, {'birthYear': 1986})
    assert g['recovery']['last']['status'] == 'good'
    assert s['recovery']['last']['status'] == 'slow' and 'slow_recovery' in s['anomaly']['codes']


def test_sustained_above_180_minus_age():
    d = readings([160, 162, 161, 163] * 3, [70] * 12)  # > 180 - 30 (varying: identical readings would be a stuck sensor)
    m = A3.analyse_worker(d, {'birthYear': T0.year - 30})
    assert m['heart_rate']['sustained_limit'] == 150 and m['heart_rate']['sustained_above_limit']
    m2 = A3.analyse_worker(d, {'birthYear': T0.year - 15})  # limit 165: not above
    assert not m2['heart_rate']['sustained_above_limit']


def test_movement_explains_heart_rate():
    walking = A3.analyse_worker(readings([125] * 10, [90] * 10), {'hrRest': 60})
    still = A3.analyse_worker(readings([125] * 10, [0] * 10), {'hrRest': 60})
    assert 'high_hr_while_still' not in walking['anomaly']['codes']
    assert 'high_hr_while_still' in still['anomaly']['codes']


def test_trends_and_skin():
    d = readings(list(range(90, 130, 2)), [40] * 20, temp=list(np.linspace(33, 35, 20)))
    m = A3.analyse_worker(d)
    assert m['heart_rate']['trend'] == 'rising' and m['skin']['trend'] == 'rising'


def test_quality_flags():
    d = readings([100] * 12, [10] * 12)  # the same value 12 times over 11 min: stuck
    m = A3.analyse_worker(d, now=T0 + pd.Timedelta(minutes=11))
    assert 'flatline' in m['quality']['flags']
    old = A3.analyse_worker(readings([90, 95, 92], [10] * 3), now=T0 + pd.Timedelta(minutes=40))
    assert old['quality']['confidence'] == 0 and 'stale' in old['quality']['flags']
    sparse = A3.analyse_worker(readings([90, 95, 92, 94, 96, 93], [10] * 6, every=6))  # one reading every 6 min
    assert sparse['quality']['coverage'] >= 0.9


def test_symptoms_from_device_and_log():
    d = readings([100] * 5, [10] * 5)
    d['symptom'] = [None, None, 'headache', None, None]
    m = A3.analyse_worker(d, symptoms=[{'at': 'x', 'symptoms': ['confused'], 'source': 'supervisor'}])
    assert m['symptoms']['severity'] == 3 and len(m['symptoms']['reports']) == 2


# ---------------- Agent 4

TODAY = dt.date(2026, 7, 20)


def hist(days_heat: dict) -> dict:
    return {(TODAY - dt.timedelta(days=k)).isoformat(): {'present': True, 'heatMin': v} for k, v in days_heat.items()}


def test_new_worker_schedule():
    a = A4.assess({}, {'startDate': TODAY.isoformat()}, TODAY)
    assert a['status'] == 'new' and a['limit'] == 'RAL' and a['today']['share'] == 0.2 and a['today']['allowed_min'] == 96
    a3 = A4.assess(hist({1: 100, 2: 90}), {'startDate': (TODAY - dt.timedelta(days=2)).isoformat()}, TODAY, today_heat_min=150)
    assert a3['today']['day'] == 3 and a3['today']['share'] == 0.6 and not a3['today']['over']


def test_acclimatized_after_a_week_with_weekend():
    h = hist({1: 300, 2: 300, 3: 300, 4: 300, 7: 300, 8: 300, 9: 300})  # gap of 2 days (weekend) does not break the run
    a = A4.assess(h, {}, TODAY)
    assert a['status'] == 'acclimatized' and a['limit'] == 'REL' and a['today'] is None


def test_loss_and_return():
    h = hist({k: 300 for k in range(5, 16)})  # acclimatized, then 4 days away
    assert A4.assess(h, {}, TODAY)['status'] == 'losing'
    h2 = hist({k: 300 for k in range(9, 20)})  # 8 days away
    a = A4.assess(h2, {}, TODAY)
    assert a['status'] == 'returning' and a['today']['share'] == 0.5


def test_experienced_reach_acclimatized_faster():
    h = hist({1: 200, 2: 200, 3: 200, 4: 200})
    assert A4.assess(h, {'heatExperienced': True}, TODAY)['status'] == 'acclimatized'
    assert A4.assess(h, {}, TODAY)['status'] == 'acclimatizing'


def test_not_gradual_and_hr_trend():
    h = hist({1: 400, 2: 400})  # 400 min on days 1-2 of a new worker: too fast
    a = A4.assess(h, {'startDate': (TODAY - dt.timedelta(days=2)).isoformat()}, TODAY)
    assert a['history']['gradual'] is False and 'not_gradual' in a['reasons']
    h = hist({k: 200 for k in range(1, 6)})
    for i, k in enumerate(range(5, 0, -1)):
        h[(TODAY - dt.timedelta(days=k)).isoformat()]['hrWork'] = {'28|300-400W': {'median': 130 - 3 * i, 'n': 60}}
    assert A4.assess(h, {}, TODAY)['physiology']['trend'] == 'improving'
    assert A4.assess(h, {'hrUnreliable': True}, TODAY)['physiology']['trend'] == 'not_checked'  # medicine: not a heat sign
    for v in h.values():
        v['hrWork']['28|300-400W']['n'] = 3  # fewer than 5 cleaned readings a day: no trend
    assert A4.assess(h, {}, TODAY)['physiology']['trend'] == 'unknown'


def _day(n=120, work=90, gps=True, hr=None):
    t = pd.date_range('2026-07-19 08:00', periods=n, freq='1min')
    mins = pd.DataFrame({'time': t, 'state': ['work'] * work + ['recovery'] * (n - work), 'cat': [2] * n, 'wbgt': [28.5] * n,
                         'effort_w': [350.0] * n}) if gps else None
    r = pd.DataFrame({'time': t, 'hr': hr if hr is not None else [118 + i % 5 for i in range(n)], 'steps': np.arange(n) * 40})
    return mins, r


def test_daily_summary():
    mins, r = _day()
    s = A4.daily_summary(mins, r)
    assert s['heatMin'] == 90 and s['heatMinEstimated'] == 0 and s['hrWork']['28|300-400W']['median'] == 120
    assert s['hrWork']['28|300-400W']['n'] == 90  # counts readings
    r6 = r.iloc[::6].reset_index(drop=True)  # a reading every 6 min: n is the readings, not the minutes they cover
    assert A4.daily_summary(mins, r6)['hrWork']['28|300-400W']['n'] == 15
    assert A4.daily_summary(mins, r, hr_ok=False)['hrWork'] == {}  # medicine flag: no heart-rate values kept


def test_daily_summary_gps_gap():
    """Wristband worn and moving, no GPS (inside the structure): heat minutes estimated from the site's shade WBGT only."""
    _, r = _day(n=120)
    hot = lambda t: {'shade': 29.0, 'p95': 33.0}       # the shade is >= 3 C into category 1
    mild = lambda t: {'shade': 24.0, 'p95': 29.0}      # shade below category 1, the sunny side hot
    s = A4.daily_summary(None, r, site=hot)
    # the first reading has no step count before it to say "moving": 119 of 120
    assert s['heatMinMeasured'] == 0 and s['heatMinEstimated'] == 119 and s['heatMin'] == 119 and s['budgetMin'] == 120
    s = A4.daily_summary(None, r, site=mild)
    assert s['heatMin'] == 0 and s['budgetMin'] == 120  # not a heat day, but today's budget still counts it as hot
    still = r.assign(steps=0)
    assert A4.daily_summary(None, still, site=hot)['heatMinEstimated'] == 0  # not moving: not counted as hot work
    assert A4.daily_summary(None, still, site=hot)['budgetMin'] == 120
    assert A4.daily_summary(None, r)['budgetMin'] == 0  # no heat map: nothing is known about the heat
    near = lambda t: {'shade': 27.0, 'p95': 31.0}      # category 1, but an interior may be up to 3 C cooler
    assert A4.daily_summary(None, r, site=near)['heatMinEstimated'] == 0


def test_held_back_and_shift_length():
    h = hist({k: 300 for k in range(1, 9)})
    assert A4.assess(h, {}, TODAY)['limit'] == 'REL'
    a = A4.assess(h, {'heatHoldBack': True}, TODAY)
    assert a['status'] == 'held_back' and a['limit'] == 'RAL' and not a['acclimatized']
    a = A4.assess({}, {'startDate': TODAY.isoformat()}, TODAY, full_day_min=600)
    assert a['today']['allowed_min'] == 120 and a['today']['full_day_min'] == 600  # 20 % of a 10 h day


def test_body_recovery_during_rest():
    work = [150 + (i % 3) for i in range(15)]   # a real signal varies (identical readings look like a stuck sensor)
    calm = A3.analyse_worker(readings(work + [125, 105, 95, 88, 86, 85], [80] * 15 + [0] * 6), {'hrRest': 70})
    high = A3.analyse_worker(readings(work + [140, 135, 132, 130, 131, 130], [80] * 15 + [0] * 6), {'hrRest': 70})
    early = A3.analyse_worker(readings(work + [120, 110], [80] * 15 + [0] * 2), {'hrRest': 70})
    busy = A3.analyse_worker(readings(work, [80] * 15), {'hrRest': 70})
    assert calm['recovery']['body']['state'] == 'recovered' and calm['recovery']['body']['target'] == 90
    assert high['recovery']['body']['state'] == 'not_yet'
    assert early['recovery']['body']['state'] == 'unknown'       # still for less than 3 min
    assert busy['recovery']['body']['state'] == 'working'
    fit = A3.analyse_worker(readings(work + [125, 105, 98, 96, 95, 95], [80] * 15 + [0] * 6), {'hrRest': 88})
    assert fit['recovery']['body']['target'] == 98 and fit['recovery']['body']['state'] == 'recovered'  # own resting rate + 10


def test_body_not_recovered_extends_a_finished_break_but_never_shortens_one():
    ex = {'wbgt': 24.0, 'state': 'recovery', 'recovery': 'ok', 'restRequired': 20, 'restDone': 20}
    phys = {'recovery': {'body': {'state': 'not_yet', 'still_min': 21}}, 'heart_rate': {}, 'anomaly': {'codes': []},
            'symptoms': {'reports': [], 'severity': 0}, 'quality': {'status': 'good', 'confidence': 0.9, 'flags': []}}
    a = CE.assess('W', exposure=ex, physio=phys, acclim={'status': 'acclimatized', 'acclimatized': True}, strain={'level': 0, 'signal': 'ok'})
    assert any(f['code'] == 'body_not_recovered' for f in a['factors']) and a['bodyRecovery'] == 'not_yet'
    p = A6.plan(a, ex)
    # a preventive note (14 Nov 2026): the supervisor extends the break; the wristband says keep resting, no alert
    assert a['level'] == 0 and p['worker_message']['key'] == 'iw.rest_on'
    assert any(s['key'] == 's.extend_break' and s['params']['m'] == 5 for s in p['supervisor'])
    done = {**phys, 'recovery': {'body': {'state': 'recovered'}}}
    short = {**ex, 'recovery': 'short', 'restDone': 8}
    b = CE.assess('W', exposure=short, physio=done, acclim={'status': 'acclimatized', 'acclimatized': True}, strain={'level': 0, 'signal': 'ok'})
    assert any(f['code'] == 'recovery_short' for f in b['factors'])      # a calm heart does not end a break the rules ask for
    assert not any(f['code'] == 'body_not_recovered' for f in b['factors'])


# ---------------- central engine

def test_limits_niosh():
    lim = CE.limits(300)
    assert abs(lim['RAL'] - 25.0) < 0.1 and abs(lim['REL'] - 28.2) < 0.1


def test_engine_acclimatization_changes_limit():
    ex = {'wbgt': 27.0, 'state': 'work', 'recovery': 'not_required'}
    wl = {'class': 'moderate', 'source': 'camera'}
    st = {'level': 0, 'signal': 'ok'}
    new = CE.assess('W', workload=wl, exposure=ex, acclim={'status': 'new', 'acclimatized': False, 'today': {'day': 1, 'over': False}}, strain=st)
    old = CE.assess('W', workload=wl, exposure=ex, acclim={'status': 'acclimatized', 'acclimatized': True}, strain=st)
    assert new['level'] >= 1 and new['limit']['kind'] == 'RAL'
    assert old['level'] == 0 and old['limit']['kind'] == 'REL'


def test_heat_more_than_2_c_over_the_limit_means_stop():
    acc, st = {'status': 'acclimatized', 'acclimatized': True}, {'level': 0, 'signal': 'ok'}
    wl = {'class': 'moderate', 'source': 'camera', 'metabolicW': 300}      # REL 28.2 C
    lvl = {}
    for wbgt in (29.0, 30.7):                                             # 0.8 and 2.5 C over the limit
        r = CE.assess('W', workload=wl, exposure={'wbgt': wbgt, 'state': 'work', 'recovery': 'not_required'}, acclim=acc, strain=st)
        lvl[wbgt] = next(f['severity'] for f in r['factors'] if f['code'] == 'heat_above_limit')
    assert lvl == {29.0: 1, 30.7: 2}


def test_engine_never_below_strain_and_explains():
    r = CE.assess('W', strain={'level': 3, 'signal': 'ok', 'reasonKeys': ['core_high']})
    assert r['level'] == 3 and r['factors'][0]['code'] == 'heat_strain'
    assert 'position' in r['missing'] and 'camera_workload' in r['missing']


def test_a_body_only_stop_needs_two_kinds_of_sign():
    # the core estimate alone: check and cool off (level 1, marked), not a stop; never lower than 1
    r = CE.assess('W', strain={'level': 2, 'signal': 'ok', 'reasonKeys': ['core_high']})
    assert r['level'] == 1 and r['factors'][0]['params'].get('unconfirmed')
    assert A6.plan(r, None, None)['instruction']['what'] == 'body_check'
    # the same with heat over the limit beside it: a stop
    hot = {'wbgt': 31.0, 'state': 'work'}
    r = CE.assess('W', exposure=hot, workload={'class': 'heavy', 'metabolicW': 415, 'source': 'camera'},
                  acclim={'status': 'acclimatized', 'acclimatized': True}, strain={'level': 2, 'signal': 'ok', 'reasonKeys': ['core_high']})
    assert r['level'] == 2 and not any(f['params'].get('unconfirmed') for f in r['factors'])
    # a heart-rate sign and a core sign together: a stop with no heat sign
    d = readings([150] * 30, [10] * 30)
    p = A3.analyse_worker(d)
    p['heart_rate']['sustained_above_limit'] = True
    r = CE.assess('W', physio=p, strain={'level': 2, 'signal': 'ok', 'reasonKeys': ['core_high']})
    assert r['level'] == 2


def test_iso7933_near_its_limit_tells_the_supervisor_only():
    iso = {'coreC': 37.9, 'minutesTo38': 20}
    ex = {'wbgt': 24.0, 'state': 'work'}
    kw = dict(workload={'class': 'light', 'metabolicW': 180, 'source': 'camera'}, acclim={'status': 'acclimatized', 'acclimatized': True})
    r = CE.assess('W', exposure=ex, strain={'level': 0, 'signal': 'ok'}, iso=iso, **kw)
    assert r['level'] == 0 and r['factors'][0]['code'] == 'iso7933_near_limit'   # the worker's level does not change
    p = A6.plan(r, ex, None)
    assert p['instruction']['what'] == 'normal'                                    # nor the wristband message
    s = next(x for x in p['supervisor'] if x['key'] == 's.break_earlier')         # the supervisor plans the break
    assert s['params']['m'] == 10 and s['params']['at']
    # resting, or far from the limit: nothing
    assert not CE.assess('W', exposure={'wbgt': 24.0, 'state': 'recovery'}, iso=iso, strain={'level': 0, 'signal': 'ok'})['factors']
    assert not CE.assess('W', exposure=ex, iso={'coreC': 37.4, 'minutesTo38': None}, strain={'level': 0, 'signal': 'ok'}, **kw)['factors']
    # it is a second kind of sign: with one body sign it confirms a stop
    r = CE.assess('W', exposure=ex, strain={'level': 2, 'signal': 'ok', 'reasonKeys': ['core_high']}, iso=iso, **kw)
    assert r['level'] == 2


def test_engine_symptoms_urgent():
    d = readings([100] * 5, [10] * 5)
    p = A3.analyse_worker(d, symptoms=[{'at': 'x', 'symptoms': ['fainted'], 'source': 'supervisor'}])
    r = CE.assess('W', physio=p, strain={'level': 0, 'signal': 'ok'})
    assert r['level'] == 3 and r['urgency'] == 'now'



def test_niosh_check_rel_ral_and_clothing():
    from heatsim import niosh
    assert abs(niosh.limit(300, 'REL') - 28.2) < 0.05 and abs(niosh.limit(300, 'RAL') - 25.0) < 0.05
    # acclimatized, double-layer cloth: 26 + 3 = 29 > REL 28.2 -> above
    a = niosh.alert_check(300, True, 26.0, 'double_layer_cloth')
    assert a['limit_type'] == 'REL' and a['wbgt_eff_c'] == 29.0 and a['below'] is False and 'above' in a['statement']
    # same heat in work clothes -> below; not acclimatized -> RAL 25.0 -> above
    assert niosh.alert_check(300, True, 26.0, 'work_clothes')['below'] is True
    assert niosh.alert_check(300, False, 26.0)['limit_type'] == 'RAL' and niosh.alert_check(300, False, 26.0)['below'] is False
    assert niosh.alert_check(300, True, 20.0, 'vapour_barrier')['wbgt_eff_c'] == 31.0
    # unknown clothing counts as work clothes; no WBGT -> not assessed; close to the limit within the M error
    assert niosh.alert_check(300, True, 20.0, 'space suit')['cav_c'] == 0.0
    assert niosh.alert_check(300, True, None)['below'] is None
    assert niosh.alert_check(300, False, 24.8)['close_to_limit'] is True and niosh.alert_check(300, False, 22.0)['close_to_limit'] is False


def test_engine_uses_metabolic_watts_clothing_and_hour_average():
    st = {'level': 0, 'signal': 'ok'}
    acc = {'status': 'acclimatized', 'acclimatized': True}
    ex = {'wbgt': 27.0, 'wbgt60': 26.0, 'state': 'work', 'recovery': 'not_required'}
    r = CE.assess('W', workload={'class': 'moderate', 'metabolicW': 415, 'mMethod': 'camera estimate', 'source': 'camera'},
                  exposure=ex, acclim=acc, strain=st, clothing='double_layer_cloth')
    n = r['niosh']
    assert n['metabolic_w'] == 415 and n['m_method'] == 'camera estimate' and n['wbgt_basis'] == 'last hour average'
    assert n['wbgt_eff_c'] == 29.0 and abs(n['limit_c'] - 26.6) < 0.05 and n['below'] is False
    assert r['limit']['cav'] == 3.0 and r['factors'][0]['code'] == 'heat_above_limit'
    # no camera watts -> the class typical rate; work clothes, cool -> below
    r2 = CE.assess('W', workload={'class': 'light', 'source': 'register'}, exposure={'wbgt': 22.0, 'state': 'work'}, acclim=acc, strain=st)
    assert r2['niosh']['metabolic_w'] == 180 and r2['niosh']['m_method'] == 'class typical rate' and r2['niosh']['below'] is True

# ---------------- Agent 6

def test_intervention_cool_break_and_water():
    ex = {'wbgt': 30.0, 'state': 'work', 'recovery': 'short', 'restRequired': 30, 'restDone': 12, 'minutesSinceRecovery': 50}
    a = CE.assess('W', workload={'class': 'heavy', 'source': 'camera'}, exposure=ex,
                  acclim={'status': 'acclimatized', 'acclimatized': True}, strain={'level': 0, 'signal': 'ok'})
    p = A6.plan(a, ex)
    keys = [s['key'] for s in p['supervisor']]
    assert 's.cool_break' in keys and 's.lighter_task' in keys and 's.water' in keys
    assert next(s for s in p['supervisor'] if s['key'] == 's.cool_break')['params']['m'] == 18


def test_engine_and_agent_6_use_agent_2s_single_rest_number():
    # Abu Dhabi high zone, heavy work: the law asks for 40 min rest though NIOSH asks for 29; 22 min of cool rest done
    hour = {'minutes': {'work': 38, 'rest': 22, 'unknown': 0}, 'mTwa': 290, 'wbgtTwa': 29.0, 'mWork': 400, 'mRest': 115,
            'wbgtWork': 30.0, 'wbgtRest': 27.0}
    rest = {'minutes': 40, 'source': 'twl_zone', 'law': True, 'niosh': 29, 'allowed': {'workMin': 31, 'restMin': 29, 'regime': '30/30', 'kind': 'REL'}}
    ex = {'wbgt': 30.0, 'state': 'work', 'recovery': 'short', 'restRequired': 40, 'restDone': 22, 'minutesSinceRecovery': 50}
    site = {'country': 'abu_dhabi', 'twl': {'twl': 110, 'zone': 'high', 'workRest': '20/40', 'waterLPerH': '>1.2'}}
    a = CE.assess('W', workload={'class': 'heavy', 'source': 'camera', 'metabolicW': 400}, exposure=ex, hour=hour, rest=rest, site=site,
                  acclim={'status': 'acclimatized', 'acclimatized': True}, strain={'level': 0, 'signal': 'ok'})
    wr = a['workRest']
    assert wr['restMin'] == 40 and wr['workMin'] == 20 and wr['regime'] == '20/40' and wr['restSource'] == 'twl_zone' and wr['restByLaw']
    assert wr['nioshWorkMin'] == 31 and wr['coolRestMin'] == 22
    p = A6.plan(a, ex)
    assert next(s for s in p['supervisor'] if s['key'] == 's.cool_break')['params']['m'] == 18   # 40 - 22, not 40 - all rest


def test_intervention_escalates_without_response():
    a = CE.assess('W', exposure={'wbgt': 31.0, 'state': 'work'}, workload={'class': 'heavy', 'metabolicW': 415, 'source': 'camera'},
                  acclim={'status': 'acclimatized', 'acclimatized': True}, strain={'level': 2, 'signal': 'ok', 'reasonKeys': ['core_high']})
    assert a['level'] == 2
    t0 = pd.Timestamp('2026-07-20 13:00')
    waiting = A6.plan(a, since={'2': t0.isoformat()}, now=t0 + pd.Timedelta(minutes=5))
    late = A6.plan(a, since={'2': t0.isoformat()}, now=t0 + pd.Timedelta(minutes=12))
    done = A6.plan(a, since={'2': t0.isoformat()}, now=t0 + pd.Timedelta(minutes=12),
                   events=[{'kind': 'done', 'at': (t0 + pd.Timedelta(minutes=4)).isoformat()}])
    assert waiting['escalation']['state'] == 'waiting'
    assert late['escalation']['state'] == 'escalated' and late['escalation']['to'] == ['site_manager']
    assert done['escalation']['state'] == 'handled'


def test_intervention_urgent_calls():
    d = readings([100] * 5, [10] * 5)
    p = A3.analyse_worker(d, symptoms=[{'at': 'x', 'symptoms': ['confused'], 'source': 'supervisor'}])
    plan = A6.plan(CE.assess('W', physio=p, strain={'level': 0, 'signal': 'ok'}))
    assert plan['worker_message']['key'] == 'iw.emergency' and plan['instruction']['what'] == 'emergency'
    assert [s['key'] for s in plan['supervisor']][:2] == ['s.emergency', 's.first_aid']
    assert 'emergency' in plan['escalation']['to']


def test_one_clear_instruction_with_place_time_and_confirmation():
    ok = {'status': 'acclimatized', 'acclimatized': True}
    place = {'kind': 'cooled', 'name': 'Site office', 'dist_m': 40, 'dir': 'N', 'walk_min': 1}
    now = pd.Timestamp('2026-07-15 11:40')
    # stop work: forecast heat strain -> rest at the nearest cool place, confirm within 10 min, re-check after the rest
    a = CE.assess('W', exposure={'wbgt': 31, 'state': 'work', 'recovery': 'insufficient', 'restRequired': 20, 'restDone': 0},
                  acclim=ok, strain={'level': 2, 'signal': 'ok', 'reasonKeys': ['forecast_limit']})
    i = A6.plan(a, {'wbgt': 31, 'state': 'work', 'restRequired': 20, 'restDone': 0, 'coolPlace': place}, ok, now=now)['instruction']
    assert i['what'] == 'stop_rest' and i['params']['place_name'] == 'Site office' and i['params']['dist'] == 40
    assert i['params']['m'] == 20 and i['confirm_by'] == '11:50' and i['recheck'] == '12:00'
    # emergency: the site's first aider is named
    p = A3.analyse_worker(readings([100] * 5, [10] * 5), symptoms=[{'at': 'x', 'symptoms': ['confused'], 'source': 'supervisor'}])
    e = A6.plan(CE.assess('W', physio=p, strain={'level': 0, 'signal': 'ok'}), now=now, site={'firstAider': {'name': 'Sami', 'phone': '050 123'}})
    assert e['instruction']['what'] == 'emergency' and e['instruction']['params']['fa'] == 'Sami'
    # rest done after a break: back to work, with the next break time
    b = CE.assess('W', exposure={'wbgt': 24, 'state': 'recovery', 'recovery': 'ok', 'restRequired': 15, 'restDone': 15},
                  acclim=ok, strain={'level': 0, 'signal': 'ok'})
    bi = A6.plan(b, {'wbgt': 24, 'state': 'recovery', 'restRequired': 15, 'restDone': 15}, ok, now=now)['instruction']
    assert bi['what'] == 'back_to_work'
    # nothing wrong: normal work (never a level word)
    n = A6.plan(CE.assess('W', exposure={'wbgt': 22, 'state': 'work'}, acclim=ok, strain={'level': 0, 'signal': 'ok'}), {'wbgt': 22, 'state': 'work'}, ok, now=now)
    assert n['instruction']['what'] == 'normal' and n['worker_message']['key'] == 'iw.normal'


def test_a_struggling_body_comes_before_the_midday_ban():
    ok = {'status': 'acclimatized', 'acclimatized': True}
    a = CE.assess('W', exposure={'wbgt': 31, 'state': 'work'}, acclim=ok, strain={'level': 2, 'signal': 'ok', 'reasonKeys': ['core_high']},
                  site={'country': 'qatar', 'banActive': True, 'banEnd': '15:30'})
    i = A6.plan(a, {'wbgt': 31, 'state': 'work'}, ok)['instruction']
    assert i['what'] == 'stop_rest'                       # rest first; the ban is still in the supervisor's list
    b = CE.assess('W', exposure={'wbgt': 27, 'state': 'work'}, acclim=ok, strain={'level': 0, 'signal': 'ok'},
                  site={'country': 'qatar', 'banActive': True, 'banEnd': '15:30'})
    assert A6.plan(b, {'wbgt': 27, 'state': 'work'}, ok)['instruction']['what'] == 'ban'


# ---------------- Agent 3 fixes (9 Nov 2026): cleaning, reading interval, resting heart rate, body recovery, medicine

def _moved(d):
    d = d.copy()
    d['move'] = A3.movement(d)
    return d


def test_clean_drops_unconfirmed_spike_keeps_confirmed_rise():
    spike = _moved(readings([110, 112, 165, 111, 113, 112], [60] * 6, every=6))
    assert A3.clean(spike).tolist() == ['', '', 'jump', '', '', '']
    rise = _moved(readings([110, 112, 150, 152, 151, 153], [60] * 6, every=6))   # the next reading confirms it
    assert A3.clean(rise).tolist() == [''] * 6
    weak = _moved(readings([110, 111, 112], [60] * 3)).assign(hrq=[0.9, 0.3, 0.9])
    assert A3.clean(weak).tolist() == ['', 'low_signal', '']


def test_ectemp_on_held_grid_does_not_lag_with_sparse_readings():
    from worker.monitor import ectemp, ectemp_readings
    m = np.arange(0, 120, 6, dtype=float)
    hr = np.full(len(m), 150.0)
    assert ectemp_readings(hr, m)[-1] > ectemp(hr, m)[-1] + 0.3        # raw 6-min readings: the filter lags far behind


def test_body_recovery_with_six_minute_readings():
    rest_at = T0 + pd.Timedelta(minutes=60)
    d = readings([140] * 10 + [88, 86], [60] * 10 + [0, 0], every=6)       # rest starts at 60 min; readings at 60 and 66
    d['hr'] = d['hr'] + np.arange(len(d)) % 2                              # not a stuck sensor
    d = _moved(d)
    b = A3.body_recovery(d, 62, rest_at + pd.Timedelta(minutes=7))
    assert b['state'] == 'recovered' and b['confidence'] == 'low'
    far = A3.body_recovery(d.iloc[:-1], 62, rest_at + pd.Timedelta(minutes=5))   # only the reading at the start of rest
    assert far['state'] == 'not_checked' and far['why'] == 'readings_too_far_apart'


def test_body_recovery_waits_for_the_core():
    d = _moved(readings([140] * 10 + [92, 90, 88, 87, 86, 85], [60] * 10 + [0] * 6))
    d['core'] = [38.2] * 10 + [38.3, 38.3, 38.25, 38.2, 38.2, 38.2]          # heart rate back, core still >= 38.0
    assert A3.body_recovery(d, 62, d['time'].iloc[-1])['state'] == 'not_yet'
    d['core'] = [37.6] * 10 + [37.6, 37.55, 37.5, 37.5, 37.45, 37.4]
    assert A3.body_recovery(d, 62, d['time'].iloc[-1])['state'] == 'recovered'


def test_resting_heart_rate_sources():
    today = _moved(readings([95, 97, 96], [0] * 3))
    assert A3.resting_hr(today, {'hrRest': 58}, T0) == (58.0, 'register')
    assert A3.resting_hr(today, {}, T0) == (70.0, 'assumed')               # today's heart rate is raised by the heat
    old = _moved(readings([60 + i % 5 for i in range(30)], [0] * 30, start=T0 - pd.Timedelta(days=1)))
    rest, src = A3.resting_hr(pd.concat([old, today]), {}, T0)
    assert src == 'earlier shifts' and 59 <= rest <= 62


def test_heart_rate_not_reliable_means_rules_only():
    from worker.monitor import analyse
    rows = ['worker,time,hr'] + [f'M,2026-07-10T{8 + m // 60:02d}:{m % 60:02d},{160 + m // 6 % 3}' for m in range(0, 180, 6)]
    w = analyse('\n'.join(rows), profiles={'M': {'hrUnreliable': True}})['workers'][0]
    assert w['level'] == 0 and w['actionKey'] == 'rulesonly' and w['reasonKeys'] == ['rules_only']
    msg = A3.analyse_worker(readings([170, 172, 171, 173] * 3, [0] * 12), {'hrUnreliable': True})
    assert msg['anomaly']['codes'] == [] and msg['heart_rate']['usable'] is False


def test_poor_signal_is_never_normal_work():
    p = {'heart_rate': {'trend': 'steady'}, 'recovery': {}, 'anomaly': {'codes': []}, 'symptoms': {'severity': 0, 'reports': []},
         'quality': {'status': 'poor', 'confidence': 0.1, 'flags': ['flatline']}, 'strain': None}
    r = CE.assess('W', physio=p, strain={'level': 0, 'signal': 'ok'}, exposure={'wbgt': 22.0, 'state': 'work'})
    # effort unknown -> very heavy assumed, so 22 C can already be above the strict limit: either sensor factor
    assert r['level'] >= 1 and {'sensor_unreliable', 'sensor_unreliable_in_heat'} & {f['code'] for f in r['factors']}
    assert A6.plan(r)['instruction']['what'] == 'check_band'


def test_stop_work_in_two_steps(monkeypatch):
    """Forecast just over the stop line: slow down first, stop work if the next reading confirms; clearly over: stop."""
    from worker import monitor
    rows = ['worker,time,hr'] + [f'{w},2026-07-10T08:{m:02d},{110 + m // 6 % 3}' for w in ('N', 'C') for m in range(0, 30, 6)]
    f = {'N': [37.6, 37.6, 37.6, 38.45, 38.45], 'C': [37.6, 37.6, 37.6, 37.6, 38.75]}   # stop line 38.4
    monkeypatch.setattr(monitor, '_core_forecast', lambda g, site, wb: (np.array(f[g.worker.iloc[0]]), 'test', 38.4))
    monkeypatch.setattr(monitor, 'trend_cap', lambda core, minutes, fc: fc)  # the stop rule alone (the cap: its own test)
    w = {x['id']: x for x in monitor.analyse('\n'.join(rows))['workers']}
    assert [s['level'] for s in w['N']['series']][-2:] == [1, 2]       # just over: slow down, then stop when confirmed
    assert w['C']['series'][-1]['level'] == 2                           # 0.35 over: stop at once
    f['N'] = f['N'][:4]
    near = {x['id']: x for x in monitor.analyse('\n'.join(rows[:5] + rows[6:]))['workers']}['N']   # just over once so far
    assert near['level'] == 1 and near['reasonKeys'] == ['forecast_near']


def test_core_now_used_for_body_recovery():
    from worker import monitor
    d = readings([150 + i % 3 for i in range(30)] + [88, 86, 85, 84, 83, 82], [60] * 30 + [0] * 6, temp=[35.5] * 36)
    est, cut = monitor.core_now(d)
    assert len(est) == len(d) and (cut is None or 37.5 <= cut <= 38.0)


def test_confirmation_is_time_based_not_next_reading(monkeypatch):
    """A wristband sending every minute: just over the line must stay over 5 min before stop-work (not the next reading)."""
    from worker import monitor
    rows = ['worker,time,hr'] + [f'Q,2026-07-10T08:{m:02d},{110 + m % 3}' for m in range(12)]
    fc = [37.6] * 4 + [38.45] * 8                                          # just over the line (38.4) from minute 4
    monkeypatch.setattr(monitor, '_core_forecast', lambda g, site, wb: (np.array(fc), 'test', 38.4))
    monkeypatch.setattr(monitor, 'trend_cap', lambda core, minutes, fc: fc)  # the stop rule alone (the cap: its own test)
    lv = [s['level'] for s in monitor.analyse('\n'.join(rows))['workers'][0]['series']]
    assert lv[4:9] == [1] * 5 and lv[9] == 2                                # yellow for 5 min, then stop work
    fc[6] = 38.3                                                           # dipped under the line: the wait starts again
    lv = [s['level'] for s in monitor.analyse('\n'.join(rows))['workers'][0]['series']]
    assert lv[9] == 1 and lv[11] == 1


def test_forecast_follows_a_flat_core():
    """The 15-min forecast is limited by the core estimate's own trend (worker/monitor.trend_cap)."""
    from worker import monitor
    m = np.arange(0, 60, 1.0)
    flat = np.full(60, 37.6)
    assert np.allclose(monitor.trend_cap(flat, m, np.full(60, 38.1))[20:], 37.6 + monitor.TREND_SLACK)
    rising = 37.0 + 0.03 * m   # 0.45 C per 15 min: a forecast of +0.9 C is allowed
    fc = rising + 0.9
    assert np.allclose(monitor.trend_cap(rising, m, fc)[20:], fc[20:])
    assert np.allclose(monitor.trend_cap(flat, m, np.full(60, 38.1))[:5], 38.1)  # no trend yet: not limited


def test_unknown_effort_is_assumed_very_heavy_and_never_lowers_the_level():
    # bench 12 Nov 2026: with no effort data the engine assumed 300 W, so a digging worker got a lower level
    acc = {'status': 'acclimatized', 'acclimatized': True}
    ex = {'wbgt': 27.5, 'state': 'work'}
    none = CE.assess('W', exposure=ex, acclim=acc, strain={'level': 0, 'signal': 'ok'})
    dig = CE.assess('W', workload={'metabolicW': 470, 'source': 'camera'}, exposure=ex, acclim=acc, strain={'level': 0, 'signal': 'ok'})
    assert none['niosh']['metabolic_w'] == CE.ACGIH_W['very_heavy'] and none['level'] >= dig['level']


def test_no_back_to_work_in_the_midday_ban_hours():
    # bench 12 Nov 2026: a worker resting in the ban's hours was told "back to work" (outdoors)
    ok = {'status': 'acclimatized', 'acclimatized': True}
    for site in ({'country': 'qatar', 'banActive': True, 'banHours': True, 'banEnd': '15:30'},     # resting in the shade
                 {'country': 'qatar', 'banActive': False, 'banHours': True, 'banEnd': '15:30'}):   # resting indoors
        a = CE.assess('W', exposure={'wbgt': 26, 'state': 'recovery', 'recovery': 'ok', 'restRequired': 0, 'restDone': 20},
                      acclim=ok, strain={'level': 0, 'signal': 'ok'}, site=site)
        i = A6.plan(a, {'wbgt': 26, 'state': 'recovery', 'restRequired': 0, 'restDone': 20}, ok)['instruction']
        assert i['what'] == 'ban' and i['params']['until'] == '15:30'


def test_feeling_unwell_stops_work_without_a_second_sign():
    d = readings([100] * 5, [10] * 5)
    p = A3.analyse_worker(d, symptoms=[{'at': 'x', 'symptoms': ['unwell'], 'source': 'worker'}])
    r = CE.assess('W', physio=p, strain={'level': 0, 'signal': 'ok'})
    assert r['level'] >= 2 and not any(f['params'].get('unconfirmed') for f in r['factors'])


def test_preventive_notes_go_to_the_supervisor_only():
    """14 Nov 2026: on the wristband these were right 10-26 % of the time (SOLGUARD-Bench); below 70 % alerts get ignored."""
    acc = {'status': 'acclimatized', 'acclimatized': True}
    a = CE.assess('W', exposure={'wbgt': 24.0, 'state': 'work'}, acclim=acc, strain={'level': 1, 'signal': 'ok', 'reasonKeys': ['core_rising']})
    p = A6.plan(a, {'wbgt': 24.0, 'state': 'work'})
    assert a['level'] == 0 and any(s['key'] == 's.watch_strain' for s in p['supervisor'])   # the strain model's first step
    lost = CE.assess('W', exposure={'wbgt': 24.0, 'state': 'work'}, acclim=acc, strain={'level': 1, 'signal': 'lost'})
    assert lost['level'] == 1                                                                 # no signal: still an alert
    own = CE.assess('W', exposure={'wbgt': 24.0, 'state': 'work'}, acclim=acc, strain={'level': 1, 'signal': 'ok', 'reasonKeys': ['personal_limit']})
    assert own['level'] == 1                                                                  # a medical limit: always shown
    lim = a['niosh']['limit_c']
    edge = CE.assess('W', exposure={'wbgt': lim, 'state': 'work'}, acclim=acc, strain={'level': 1, 'signal': 'ok', 'reasonKeys': ['core_rising']})
    assert edge['niosh']['margin_c'] == 0 and edge['level'] == 1                                # heat at the limit: told too
    ex = {'wbgt': 22.0, 'state': 'work', 'recovery': 'short', 'restRequired': 15, 'restDone': 5}
    b = CE.assess('W', exposure=ex, acclim=acc, strain={'level': 0, 'signal': 'ok'})
    assert b['niosh']['below'] and b['level'] == 0                                            # rest owed, hour under the limit
    assert any(s['key'] == 's.plan_rest' for s in A6.plan(b, ex)['supervisor'])
    hot = {**ex, 'wbgt': 33.0}
    assert CE.assess('W', exposure=hot, acclim=acc, strain={'level': 0, 'signal': 'ok'})['level'] >= 1  # over the limit: on the wristband


def test_calm_body_switch_softens_only_rule_stops(monkeypatch):
    acc = {'status': 'acclimatized', 'acclimatized': True}
    ex = {'wbgt': 34.0, 'state': 'work'}
    phys = {'heart_rate': {}, 'anomaly': {'codes': []}, 'symptoms': {'reports': [], 'severity': 0},
            'quality': {'status': 'good', 'confidence': 0.9, 'flags': []}, 'strain': {'psi': 2.0}}
    assert CE.assess('W', exposure=ex, physio=phys, acclim=acc, strain={'level': 0, 'signal': 'ok'})['level'] == 2
    monkeypatch.setattr(CE, 'CALM_BODY_PSI', 5.0)
    assert CE.assess('W', exposure=ex, physio=phys, acclim=acc, strain={'level': 0, 'signal': 'ok'})['level'] == 1
    busy = {**phys, 'strain': {'psi': 6.0}}
    assert CE.assess('W', exposure=ex, physio=busy, acclim=acc, strain={'level': 0, 'signal': 'ok'})['level'] == 2
