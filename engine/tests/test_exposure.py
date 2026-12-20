"""Agent 2 (exposure & recovery) on scripted shifts with known answers."""
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from exposure.agent import Heat, analyse_worker
from heatsim import workrest as WR

LAT0, LON0 = 46.55, 6.57
COOL = box(LON0 + 0.001, LAT0, LON0 + 0.002, LAT0 + 0.001)    # a mapped cool area (shaded rest spot)


def heat_at(lat, lon, t):
    if COOL.contains(__import__('shapely.geometry', fromlist=['Point']).Point(lon, lat)):
        return {'wbgt': 24.0, 'tmrt': 35.0, 'shade': 0.0}
    return {'wbgt': 30.0, 'tmrt': 62.0, 'shade': 1.0}            # category 3 in the sun


def shift(plan, t0='2026-07-10 08:00'):
    """plan: [(minutes, 'work'|'rest', 'hot'|'cool')] -> GPS (every minute), steps (cumulative)."""
    t, rows, steps, s = pd.Timestamp(t0), [], [], 0
    for mins, what, where in plan:
        for k in range(mins):
            lat, lon = (LAT0 + 0.0005, LON0 + 0.0015) if where == 'cool' else (LAT0 + 0.0005, LON0 - 0.002 + 0.00001 * k)
            s += 60 if what == 'work' else 0
            rows.append({'time': t, 'lat': lat, 'lon': lon})
            steps.append({'time': t, 'steps': s})
            t += pd.Timedelta(minutes=1)
    return pd.DataFrame(rows), pd.DataFrame(steps)


H = Heat(at=heat_at, cool_areas=[COOL])


def effort(gps, w, st=None, agent1=None):
    """Agent 1's effort series: w watts while working, 115 W (resting) on the minutes the steps or the camera show rest."""
    rest = set()
    if st is not None:
        d = st.set_index('time')['steps'].diff().fillna(st['steps'].iloc[0])
        rest |= set(d[d <= 20].index)
    if agent1 is not None:
        rest |= set(agent1.loc[agent1['activity'] == 'idle', 'time'])
    return [{'time': t.strftime('%Y-%m-%dT%H:%M'), 'w': 115.0 if t in rest else w, 'activity': 'idle' if t in rest else 'carry'}
            for t in gps['time']]


def test_rest_in_a_cool_area_counts_and_rest_in_heat_does_not():
    gps, st = shift([(50, 'work', 'hot'), (15, 'rest', 'hot'), (40, 'work', 'hot'), (30, 'rest', 'cool')])
    r = analyse_worker(gps, H, steps=st, m_series=effort(gps, 300, st))
    rec = r['recovery']
    assert rec['hot_rest_minutes_today'] == pytest.approx(15, abs=2)      # resting in the sun is not recovery
    assert rec['recovery_minutes_today'] == pytest.approx(30, abs=2)
    assert rec['required_source'] == 'niosh' and rec['required_last_hour_min'] == r['_rest']['allowed']['restMin']
    assert rec['status'] == 'ok' and rec['minutes_since_adequate'] is not None and rec['minutes_since_adequate'] <= 2
    assert r['high_risk']['hot_periods'] == 1   # the cool rest at the end splits nothing after it
    assert r['high_risk']['minutes_cat1_plus'] == pytest.approx(105, abs=3)
    assert r['cumulative']['wbgt_hours'] == pytest.approx((105 * 30 + 30 * 24) / 60, rel=0.03)


def test_20_min_cool_rest_is_short_when_niosh_asks_for_29():
    gps, st = shift([(50, 'work', 'hot'), (15, 'rest', 'hot'), (40, 'work', 'hot'), (20, 'rest', 'cool')])
    rec = analyse_worker(gps, H, steps=st, m_series=effort(gps, 300, st))['recovery']   # 300 W, WBGT 30, alert limit
    assert rec['required_last_hour_min'] == 29 and rec['done_last_hour_min'] == 19 and rec['status'] == 'short'  # first minute after work not counted


def test_only_hot_rest_is_insufficient():
    gps, st = shift([(50, 'work', 'hot'), (15, 'rest', 'hot'), (40, 'work', 'hot'), (10, 'rest', 'hot')])
    r = analyse_worker(gps, H, steps=st, m_series=effort(gps, 300, st))
    assert r['recovery']['done_last_hour_min'] == 0
    assert r['recovery']['status'] == 'insufficient'
    assert r['recovery']['minutes_since_adequate'] is None
    # resting in the sun keeps the exposure going: one unbroken hot period for the whole shift
    assert r['high_risk']['hot_periods'] == 1 and r['high_risk']['longest_hot_period_min'] == pytest.approx(115, abs=3)


def test_heavier_work_needs_more_rest():
    gps, st = shift([(60, 'work', 'hot')])
    hard = analyse_worker(gps, H, steps=st, m_series=effort(gps, 450, st))
    easy = analyse_worker(gps, H, steps=st, m_series=effort(gps, 150, st))
    assert hard['recovery']['required_last_hour_min'] > easy['recovery']['required_last_hour_min']  # from the watts, not a word


def test_unknown_activity_is_never_counted_as_recovery():
    gps, _ = shift([(30, 'work', 'hot'), (30, 'rest', 'cool')])
    r = analyse_worker(gps, H)            # no steps, no camera: still in the cool spot proves nothing
    assert r['recovery']['recovery_minutes_today'] == 0
    assert r['quality']['activity_known_pct'] < 60


def camera(gps, plan):
    """Agent 1's activity per minute: plan [(minutes, activity, confidence)]."""
    rows, i = [], 0
    for mins, act, conf in plan:
        for _ in range(mins):
            rows.append({'time': gps['time'].iloc[i], 'activity': act, 'conf': conf})
            i += 1
    return pd.DataFrame(rows)


def test_an_unsure_camera_idle_is_not_counted_as_rest():
    gps, _ = shift([(40, 'work', 'hot'), (20, 'rest', 'cool')])
    c_sure, c_unsure = camera(gps, [(40, 'carry', 0.9), (20, 'idle', 0.8)]), camera(gps, [(40, 'carry', 0.9), (20, 'idle', 0.4)])
    sure = analyse_worker(gps, H, agent1=c_sure, m_series=effort(gps, 300, agent1=c_sure))
    unsure = analyse_worker(gps, H, agent1=c_unsure, m_series=effort(gps, 300, agent1=c_unsure))
    assert sure['recovery']['done_last_hour_min'] == 19  # 20 min less the first one after work
    assert unsure['recovery']['done_last_hour_min'] == 0 and unsure['recovery']['not_counted_last_hour_min'] == 20


def test_a_sure_camera_idle_is_not_rest_when_the_steps_say_moving():
    gps, st = shift([(40, 'work', 'hot'), (20, 'work', 'cool')])   # walking around inside the cool area
    r = analyse_worker(gps, H, agent1=camera(gps, [(40, 'carry', 0.9), (20, 'idle', 0.9)]), steps=st, m_series=effort(gps, 300, st))
    assert r['recovery']['done_last_hour_min'] == 0


ROOM = box(LON0 + 0.001, LAT0, LON0 + 0.002, LAT0 + 0.001)


def indoor_heat(room_wbgt):
    def at(lat, lon, t):
        from shapely.geometry import Point
        if ROOM.contains(Point(lon, lat)):   # under a roof: the map shows the roof top in the sun
            return {'wbgt': 33.0, 'tmrt': 70.0, 'shade': 1.0, 'indoor': 1.0, 'wbgt_indoor': room_wbgt}
        return {'wbgt': 30.0, 'tmrt': 62.0, 'shade': 1.0, 'indoor': 0.0}
    return at


def test_indoors_counts_as_recovery_only_when_cooled_or_below_category_1():
    gps, st = shift([(40, 'work', 'hot'), (20, 'rest', 'cool')])
    hot_room = analyse_worker(gps, Heat(at=indoor_heat(27.5)), steps=st, m_series=effort(gps, 300, st))
    cooled = analyse_worker(gps, Heat(at=indoor_heat(27.5), cooled=[ROOM]), steps=st, m_series=effort(gps, 300, st))
    mild_room = analyse_worker(gps, Heat(at=indoor_heat(24.5)), steps=st, m_series=effort(gps, 300, st))
    assert hot_room['recovery']['done_last_hour_min'] == 0 and hot_room['current']['wbgt'] == 27.5  # the room, not the roof
    assert cooled['recovery']['done_last_hour_min'] == 19 and cooled['current']['cooled']
    # a mild room that is not a rest place: few steps alone do not prove rest there (standing hand-tool work), so it does
    # not count (bench 12 Nov 2026: light work out of the camera's view was counted as cool rest)
    assert mild_room['recovery']['done_last_hour_min'] == 0 and mild_room['recovery']['not_counted_last_hour_min'] >= 18
    seen = analyse_worker(gps, Heat(at=indoor_heat(24.5)), steps=st, m_series=effort(gps, 300, st),
                          agent1=pd.DataFrame({'time': gps['time'][40:], 'activity': 'idle', 'conf': 0.9}))
    assert seen['recovery']['done_last_hour_min'] == 19   # the camera sees the worker resting: it counts (less the first minute)


def test_outdoor_work_in_the_midday_ban_is_counted_and_cool_rest_in_it_still_recovers():
    gps, st = shift([(30, 'work', 'hot'), (30, 'rest', 'cool')], t0='2026-07-10 11:30')
    ban = lambda t: t.strftime('%H:%M') >= '12:00'   # noqa: E731
    r = analyse_worker(gps, H, steps=st, m_series=effort(gps, 300, st), ban=ban)
    assert r['high_risk']['ban_work_min'] == 0                       # worked 11:30-12:00, rested in the ban
    gps2, st2 = shift([(60, 'work', 'hot')], t0='2026-07-10 11:30')
    r2 = analyse_worker(gps2, H, steps=st2, m_series=effort(gps2, 300, st2), ban=ban)
    assert r2['high_risk']['ban_work_min'] == pytest.approx(30, abs=1)
    assert r['recovery']['done_last_hour_min'] == pytest.approx(30, abs=1)


def test_rest_needed_takes_the_strictest_rule_and_names_it():
    hour = {'mWork': 300, 'mRest': 115, 'wbgtWork': 29.0, 'wbgtRest': 26.0}
    niosh = WR.rest_needed(hour, 'REL', 0.0, {}, 29.0)
    assert niosh['source'] == 'niosh' and niosh['minutes'] == niosh['allowed']['restMin'] and not niosh['law']
    high_heavy = WR.rest_needed(hour, 'REL', 0.0, {'twl': True}, 29.0, {'zone': 'high', 'workRest': '20/40'})
    assert high_heavy['minutes'] == max(40, niosh['minutes']) and high_heavy['law'] == (high_heavy['source'] == 'twl_zone')
    qatar = WR.rest_needed(hour, 'REL', 0.0, {'wbgtStop': 32.1}, 32.5)
    assert qatar['minutes'] == 60 and qatar['source'] == 'wbgt_stop' and qatar['law']
    hot = {'mWork': 450, 'mRest': 115, 'wbgtWork': 32.0, 'wbgtRest': 31.0}   # NIOSH asks for more than the zone
    s = WR.rest_needed(hot, 'RAL', 0.0, {'twl': True}, 32.0, {'zone': 'medium', 'workRest': '45/15'})
    assert s['source'] == 'niosh' and s['minutes'] > 15
    plan = WR.rest_needed({'mWork': 200, 'mRest': 115, 'wbgtWork': 24.0, 'wbgtRest': 24.0}, 'REL', 0.0, {'plannedRegime': '45/15'}, 24.0)
    assert plan['minutes'] == 15 and plan['source'] == 'planned'


def test_the_country_rule_reaches_agent_2s_rest_needed():
    gps, st = shift([(60, 'work', 'hot')])
    zone = {'zone': 'high', 'workRest': '20/40'}

    def rule(rows, t):
        hour = WR.hour_twa(rows, effort(gps, 300), None, None, 300)
        return WR.rest_needed(hour, 'REL', 0.0, {'twl': True}, rows[-1]['wbgt'], zone) | {'hour': hour}
    r = analyse_worker(gps, H, steps=st, m_series=effort(gps, 300, st), rest_rule=rule)
    assert r['recovery']['required_last_hour_min'] >= 40 and r['recovery']['twl_zone'] == 'high'


def test_station_hours_keep_the_forecast_they_replace():
    from heatsim import met
    base = [{'time': '2026-07-10T10:00', 'ta': 33.0, 'rh': 40.0, 'ghi': 800, 'ws': 2.0},
            {'time': '2026-07-10T11:00', 'ta': 34.0, 'rh': 38.0, 'ghi': 850, 'ws': 2.0}]
    out = met.merge(base, [{'time': '2026-07-10T10:00', 'ta': 35.5, 'rh': 45.0, 'ghi': None, 'ws': 1.0}])
    assert out[0]['fromStation'] and out[0]['ta'] == 35.5 and out[0]['forecast'] == {'ta': 33.0, 'rh': 40.0, 'ghi': 800, 'ws': 2.0}
    assert 'forecast' not in out[1]


def test_each_wbgt_says_if_its_weather_was_measured():
    gps, st = shift([(30, 'work', 'hot')])
    fc = Heat(at=lambda la, lo, t: {**heat_at(la, lo, t), 'measured': False}, forecast_err={'hours': 12, 'rmse': 0.9, 'bias': -0.4})
    ms = Heat(at=lambda la, lo, t: {**heat_at(la, lo, t), 'measured': True}, forecast_err={'hours': 12, 'rmse': 0.9, 'bias': -0.4})
    a = analyse_worker(gps, fc, steps=st, m_series=effort(gps, 300, st))
    b = analyse_worker(gps, ms, steps=st, m_series=effort(gps, 300, st))
    assert a['current']['weather'] == 'forecast' and a['current']['wbgt_err_c'] == 0.9 and a['quality']['weather_measured_pct'] == 0
    assert b['current']['weather'] == 'measured' and b['current']['wbgt_err_c'] is None and b['quality']['weather_measured_pct'] == 100


def test_measured_effort_above_200_w_is_never_rest_whatever_the_steps_say():
    gps, st = shift([(40, 'work', 'hot'), (20, 'rest', 'cool')])   # few steps in the shade: but the wrist says hand-tool work
    busy = [{**x, 'w': 320.0} for x in effort(gps, 320, st)]
    r = analyse_worker(gps, H, steps=st, m_series=busy)
    assert r['recovery']['done_last_hour_min'] == 0


def test_short_cool_pauses_and_the_minutes_next_to_work_do_not_count():
    gps, st = shift([(30, 'work', 'hot'), (2, 'rest', 'cool'), (20, 'work', 'hot'), (10, 'rest', 'cool'), (5, 'work', 'hot')])
    r = analyse_worker(gps, H, steps=st, m_series=effort(gps, 300, st))
    assert r['recovery']['recovery_minutes_today'] == 8          # the 2-min pause: no; the 10-min rest minus its first and last minutes


def test_a_held_gps_position_cannot_earn_recovery():
    gps, st = shift([(30, 'work', 'hot'), (20, 'rest', 'cool')])
    gap = gps['time'].between(gps['time'].iloc[34], gps['time'].iloc[45])  # no fix for 12 min in the middle of the rest
    r = analyse_worker(gps[~gap], H, steps=st, m_series=effort(gps, 300, st), keep_minutes=True)
    m = r['_minutes'].set_index('time')['state']
    assert (m.iloc[37:43] != 'recovery').all()                     # held position, more than 2 min from a fix
    assert r['recovery']['recovery_minutes_today'] < 20


def test_calibration_tunes_the_effort_line_from_sure_camera_minutes_and_keeps_defaults_without_data():
    from exposure import calibrate as C
    rng = np.random.default_rng(3)
    work = pd.DataFrame({'activity': 'hand_tool', 'conf': 0.9, 'steps_rate': rng.uniform(5, 40, 400), 'effort_w': rng.normal(330, 50, 400)})
    idle = pd.DataFrame({'activity': 'idle', 'conf': 0.9, 'steps_rate': rng.uniform(0, 6, 300), 'effort_w': rng.normal(120, 25, 300)})
    cal = C.tune(pd.concat([work, idle]))
    r = cal['REST_MAX_W']
    assert r['work_as_rest'] <= C.MAX_WORK_AS_REST and r['idle_as_rest'] > 0.9 and C.BOUNDS['REST_MAX_W'][0] <= r['cut'] <= 320
    assert cal['ACTIVE_STEPS_PER_MIN']['cut'] < 6    # still work has 5-40 steps: only a very low cut keeps it out of rest
    few = C.tune(pd.concat([work.head(50), idle.head(50)]))
    assert 'kept' in few['REST_MAX_W'] and C.thresholds(few) == {}


def test_maps_updating_while_the_sites_heat_maps_are_simulated_again(tmp_path, monkeypatch):
    import json
    from heatsim import analysis_api as A
    monkeypatch.setattr(A, 'ROOT', tmp_path)
    f = tmp_path / 'site-1'
    f.mkdir()
    (f / 'analysis.json').write_text(json.dumps({'id': 'site-1', 'name': 'Site'}))
    monkeypatch.setattr(A, 'JOBS', {'j1': {'stage': 'solweig', 'analysisId': 'site-1'}})
    assert A._maps_updating(f)
    monkeypatch.setattr(A, 'JOBS', {'j1': {'stage': 'done', 'analysisId': 'site-1'}, 'j2': {'stage': 'qgis', 'analysisId': 'other'}})
    assert not A._maps_updating(f)


def test_nearest_cool_place_prefers_a_close_air_conditioned_room():
    from exposure.agent import nearest_cool
    shade = box(LON0 + 0.0003, LAT0, LON0 + 0.0004, LAT0 + 0.0001)          # about 25 m east
    room = box(LON0, LAT0 + 0.0003, LON0 + 0.0001, LAT0 + 0.0004)           # about 33 m north
    far_room = box(LON0, LAT0 + 0.002, LON0 + 0.0001, LAT0 + 0.0021)        # about 220 m north
    h = Heat(at=heat_at, places=[{'kind': 'shade', 'n': 1, 'poly': shade}, {'kind': 'cooled', 'name': 'Office', 'poly': room}])
    p = nearest_cool(h, LAT0 + 0.00005, LON0 - 0.00005)
    assert p['kind'] == 'cooled' and p['name'] == 'Office' and p['dir'] in ('N', 'NE') and 25 <= p['dist_m'] <= 45 and p['walk_min'] >= 1
    h2 = Heat(at=heat_at, places=[{'kind': 'shade', 'n': 1, 'poly': shade}, {'kind': 'cooled', 'name': 'Office', 'poly': far_room}])
    q = nearest_cool(h2, LAT0 + 0.00005, LON0 - 0.00005)
    assert q['kind'] == 'shade' and q['n'] == 1 and q['dir'] == 'E'
    assert nearest_cool(Heat(at=heat_at), LAT0, LON0) is None


def test_a_gps_position_is_not_kept_more_than_10_min_after_its_fix():
    gps, st = shift([(20, 'work', 'hot'), (1, 'rest', 'cool'), (40, 'work', 'hot')])
    keep = gps.index.isin(range(21)) | (gps.index == len(gps) - 1)   # last fix at the cool spot, then 40 min without GPS
    r = analyse_worker(gps[keep], H, steps=st, m_series=effort(gps, 300, st), keep_minutes=True)
    w = r['_minutes'].set_index('time')['wbgt']
    assert w.iloc[32:50].isna().all()        # back at work in the sun: heat unknown, never the cool spot's 24 C
