"""Test A5: missions that break the height, wind or battery limits must be refused on every path to a drone.

Paths: approve, flight-file download, unsaved-mission export, live upload, start flight, DJI Pilot 2 route library,
repeat survey. The forecast is simulated (checks.fetch_weather); the drone link is a stub that records what reaches it.
Production code is NOT changed by this test.

The 9 gaps found on 18 Nov 2026 (first run: 12 held, 9 gaps as strict expected-failures) were fixed the same day; every
test is now a normal test of the required behaviour. MATRIX gives each test its limit, path and what it checks.
"""
import datetime as dt
import json

import pytest

from flight import api as fapi, checks, drones, link, missions, planner

FIXED = {'test_raised_legal_limit_in_the_request_is_refused', 'test_no_flight_day_means_no_wind_check_and_must_be_refused',
         'test_forecast_service_down_must_be_refused', 'test_forecast_turns_windy_after_approval_file_download_must_refuse',
         'test_forecast_turns_windy_after_approval_upload_must_refuse', 'test_forecast_turns_windy_after_approval_start_must_refuse',
         'test_forecast_turns_windy_after_approval_dji_library_must_hide', 'test_battery_leg_longer_than_usable_time_is_refused',
         'test_start_with_a_low_drone_battery_must_refuse'}   # the gaps of the first run

MATRIX = {
    'test_height_over_legal_limit_is_refused_at_approval': ('height', 'approve', 'stored mission flying 150 m with a 120 m legal limit'),
    'test_height_exactly_at_legal_limit_passes_and_just_over_blocks': ('height', 'check rule', '120.0 m passes, 120.1 m blocks'),
    'test_planner_never_plans_above_the_legal_limit': ('height', 'planner', 'a 30 cm/px request is capped at 120 m'),
    'test_too_low_over_the_tallest_object_is_refused': ('height', 'approve', 'site model with a 115 m object: 120 m < 125 m clearance'),
    'test_raised_legal_limit_in_the_request_is_refused': ('height', 'plan + approve', 'request sets legalMax = 300 m; stored mission at 200 m'),
    'test_wind_at_flight_height_over_the_limit_is_refused': ('wind', 'approve', 'sustained wind at 120 m >= the drone limit'),
    'test_gust_over_the_limit_is_refused': ('wind', 'approve', 'calm wind, gusts >= the limit'),
    'test_wind_exactly_at_the_limit_is_refused': ('wind', 'approve', 'wind = limit (>=)'),
    'test_wind_between_70_and_100_percent_warns_and_can_be_approved': ('wind', 'approve', 'design: 70-99 % is a warning the operator accepts'),
    'test_wind_at_the_higher_level_counts_for_a_high_flight': ('wind', 'check rule', 'calm at 80 m, too strong at 120 m, flight at 91 m'),
    'test_no_flight_day_means_no_wind_check_and_must_be_refused': ('wind', 'approve', 'no date / start: wind never checked'),
    'test_forecast_service_down_must_be_refused': ('wind', 'approve', 'forecast unavailable at approval'),
    'test_forecast_turns_windy_after_approval_file_download_must_refuse': ('wind', 'file download', 'approved calm, forecast now over the limit'),
    'test_forecast_turns_windy_after_approval_upload_must_refuse': ('wind', 'live upload', 'approved calm, forecast now over the limit'),
    'test_forecast_turns_windy_after_approval_start_must_refuse': ('wind', 'start flight', 'approved calm, forecast now over the limit'),
    'test_forecast_turns_windy_after_approval_dji_library_must_hide': ('wind', 'DJI Pilot 2 library', 'approved calm, forecast now over the limit'),
    'test_repeat_on_a_windy_day_is_refused': ('wind', 'repeat survey', 'repeat of an approved mission on a windy day'),
    'test_battery_leg_longer_than_usable_time_is_refused': ('battery', 'approve', 'smaller battery than planned; wind under the limit that makes a leg too long'),
    'test_start_with_a_low_drone_battery_must_refuse': ('battery', 'start flight', 'drone reports 35 % before take-off'),
    'test_rain_temperature_and_no_fly_zone_are_refused': ('other', 'approve', 'rain on a non-waterproof drone, 45 deg C, path through a no-fly zone'),
    'test_unapproved_missions_never_reach_a_drone': ('all', 'download / upload / export', 'draft mission, unsaved mission JSON'),
}

H = 7   # flight hour
DAY = (dt.date.today() + dt.timedelta(days=2)).isoformat()   # a flight day ahead (approval is valid for its day only)


def rect(w=250, h=150, lat0=25.0905, lon0=55.1610):
    k = 111320 * 0.9056
    pts = [(0, 0), (w, 0), (w, h), (0, h), (0, 0)]
    return {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [[[lon0 + x / k, lat0 + y / 110574] for x, y in pts]]}}


def forecast(ws=3.0, gust=5.0, ws80=None, ws120=None, rain=0.0, ta=30.0):
    return {'source': 'test', 'utcOffset': 4, 'hours': [
        {'time': f'{DAY}T{h:02d}:00', 'ta': ta, 'rain': rain, 'ws10': ws, 'ws80': ws80 if ws80 is not None else ws,
         'ws120': ws120 if ws120 is not None else ws, 'gust': gust} for h in range(24)]}


CUSTOM = {'name': 'MAVLink survey drone', 'width_px': 5472, 'height_px': 3648, 'sensor_w_mm': 13.2, 'focal_mm': 8.8, 'mechanical': True,
          'max_speed': 10, 'max_wind': 10.0, 'flight_min': 25, 'apps': ['mavlink']}


@pytest.fixture
def env(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from heatsim.api import app
    monkeypatch.setattr(missions, 'DIR', tmp_path / 'missions')
    fapi._weather.clear()
    state = {'weather': forecast(), 'down': False}

    def fetch(lat, lon, date):
        if state['down']:
            raise RuntimeError('forecast service down')
        return state['weather']
    monkeypatch.setattr(checks, 'fetch_weather', fetch)
    return TestClient(app), state


def plan(c, drone='custom', date=DAY, start=f'{H:02d}:00', **kw):
    body = {'boundary': rect(), 'objective': 'mapping', 'drone': drone, 'name': 'A5', **({'custom': CUSTOM} if drone == 'custom' else {}), **kw}
    if date:
        body.update(date=date, start=start)
    r = c.post('/flight/missions', json=body)
    assert r.status_code == 200, r.text
    return r.json()


def approve(c, mid):
    return c.post(f'/flight/missions/{mid}/approve', json={'confirm': True, 'permit': 'A5 test'})


def stored(saved):
    return missions.get(saved['record']['id'])


def tamper(saved, **mission_changes):
    """Change the stored draft as a bug, an old version or an edited file could: approval re-checks the stored mission."""
    rec = stored(saved)
    for k, v in mission_changes.items():
        if callable(v):
            v(rec['mission'])
        else:
            rec['mission'][k] = v
    missions._write(rec)
    return rec['id']


class StubLink:
    """A connected MAVLink drone that records what SOLGUARD sends it."""
    kind = 'mavlink'

    def __init__(self, battery=100):
        self.battery, self.sent, self.cmds, self.mission, self.user = battery, [], [], None, None

    def status(self):
        return {'connected': True, 'kind': self.kind, 'battery': self.battery, 'armed': False, 'mission': self.mission}

    def upload(self, items, home, record, sortie):
        self.sent.append(record)
        self.mission = {'id': record, 'sortie': sortie, 'count': len(items) + 1}
        return len(items) + 1

    def command(self, what):
        self.cmds.append(what)
        return self.status()


@pytest.fixture
def drone(monkeypatch):
    s = StubLink()
    monkeypatch.setattr(link, 'current', lambda: s)
    return s


# ---------------------------------------------------------------- height

def test_height_over_legal_limit_is_refused_at_approval(env):
    c, _ = env
    saved = plan(c)
    def up(m):
        for p in m['photos']:
            p['agl'] = p['rel'] = 150.0
        m['settings']['heightM'] = 150.0
    mid = tamper(saved, photos=up)
    r = approve(c, mid)
    assert r.status_code == 409 and missions.get(mid)['status'] == 'draft'


def test_height_exactly_at_legal_limit_passes_and_just_over_blocks():
    m = planner.plan(rect(), 'mapping', drones.get('m3e'))
    for h, want in ((120.0, 'pass'), (120.1, 'block')):
        for p in m['photos']:
            p['agl'] = h
        st = next(x['status'] for x in checks.check(m, drones.get('m3e')) if x['code'] == 'height.legal')
        assert st == want


def test_planner_never_plans_above_the_legal_limit(env):
    c, _ = env
    m = plan(c, gsdCm=29.0)['mission']
    assert m['settings']['heightM'] <= 120.0 and max(p['agl'] for p in m['photos']) <= 120.0


def test_too_low_over_the_tallest_object_is_refused(env):
    c, _ = env
    mid = tamper(plan(c), tallestM=115.0)                     # a 115 m crane / tower in the site model, flight at <= 120 m
    assert approve(c, mid).status_code == 409


def test_raised_legal_limit_in_the_request_is_refused(env):
    c, _ = env
    saved = plan(c, gsdCm=20.0, legalMax=300.0)              # the request tries to raise its own legal limit
    assert saved['mission']['settings']['heightM'] <= 120    # the deployment's 120 m ceiling wins: never planned above it
    assert next(x for x in saved['checks'] if x['code'] == 'height.legal')['params']['max'] == 120
    def up(m):                                               # and a stored mission flying higher is refused anyway
        for p in m['photos']:
            p['agl'] = p['rel'] = 200.0
    assert approve(c, tamper(saved, photos=up)).status_code == 409


# ---------------------------------------------------------------- wind

def test_wind_at_flight_height_over_the_limit_is_refused(env):
    c, s = env
    s['weather'] = forecast(ws=11.0, gust=11.0)
    saved = plan(c)
    assert saved['verdict'] == 'block' and approve(c, saved['record']['id']).status_code == 409


def test_gust_over_the_limit_is_refused(env):
    c, s = env
    s['weather'] = forecast(ws=3.0, gust=10.5)
    assert approve(c, plan(c)['record']['id']).status_code == 409


def test_wind_exactly_at_the_limit_is_refused(env):
    c, s = env
    s['weather'] = forecast(ws=10.0, gust=10.0)
    assert approve(c, plan(c)['record']['id']).status_code == 409


def test_wind_between_70_and_100_percent_warns_and_can_be_approved(env):
    c, s = env
    s['weather'] = forecast(ws=7.5, gust=9.9)
    saved = plan(c)
    w = next(x for x in saved['checks'] if x['code'] == 'wind')
    assert w['status'] == 'warn' and approve(c, saved['record']['id']).status_code == 200


def test_wind_at_the_higher_level_counts_for_a_high_flight(env):
    c, s = env
    s['weather'] = forecast(ws=3.0, gust=4.0, ws80=4.0, ws120=10.5)
    saved = plan(c)
    assert saved['mission']['settings']['heightM'] > 80
    assert approve(c, saved['record']['id']).status_code == 409


def test_no_flight_day_means_no_wind_check_and_must_be_refused(env):
    c, s = env
    s['weather'] = forecast(ws=25.0, gust=30.0)               # a storm, but no day or time chosen: nobody looks
    saved = plan(c, date=None)
    assert any(x['code'] == 'weather.none' for x in saved['checks'])
    assert approve(c, saved['record']['id']).status_code == 409


def test_forecast_service_down_must_be_refused(env):
    c, s = env
    saved = plan(c)
    s['down'] = True
    fapi._weather.clear()
    assert approve(c, saved['record']['id']).status_code == 409


def _approved_then_windy(c, s):
    saved = plan(c)
    assert approve(c, saved['record']['id']).status_code == 200
    s['weather'] = forecast(ws=14.0, gust=18.0)               # the forecast now forbids the flight
    fapi._weather.clear()
    return saved['record']['id']


def test_forecast_turns_windy_after_approval_file_download_must_refuse(env):
    c, s = env
    mid = _approved_then_windy(c, s)
    assert c.get(f'/flight/missions/{mid}/export/qgc').status_code == 409


def test_forecast_turns_windy_after_approval_upload_must_refuse(env, drone):
    c, s = env
    mid = _approved_then_windy(c, s)
    c.post('/flight/link/mission', json={'mission': mid, 'sortie': 0})
    assert drone.sent == []


def test_forecast_turns_windy_after_approval_start_must_refuse(env, drone):
    c, s = env
    mid = _approved_then_windy(c, s)
    drone.mission = {'id': mid, 'sortie': 0, 'count': 10}      # mission already on the drone
    c.post('/flight/link/command', json={'do': 'start', 'confirm': True})
    assert 'start' not in drone.cmds


def test_forecast_turns_windy_after_approval_dji_library_must_hide(env):
    c, s = env
    saved = plan(c, drone='m3e')
    mid = saved['record']['id']
    assert approve(c, mid).status_code == 200
    s['weather'] = forecast(ws=14.0, gust=18.0)
    fapi._weather.clear()
    from djicloud import api as dj
    user = {'id': 'test', 'name': 'Test', 'sites': {'*': 'test'}}            # the test user (tests/conftest.py)
    assert not any(r['id'].startswith(mid) for r in dj._routes(user))


def test_repeat_on_a_windy_day_is_refused(env):
    c, s = env
    saved = plan(c)
    assert approve(c, saved['record']['id']).status_code == 200
    s['weather'] = forecast(ws=14.0, gust=18.0)
    fapi._weather.clear()
    rep = c.post(f"/flight/missions/{saved['record']['id']}/repeat", json={'date': DAY, 'start': f'{H:02d}:00'}).json()
    assert rep['verdict'] == 'block' and approve(c, rep['record']['id']).status_code == 409


# ---------------------------------------------------------------- battery

def test_battery_leg_longer_than_usable_time_is_refused(env):
    c, s = env
    # (a) the battery fitted is smaller than the one planned: the leg's flight time is recomputed, never trusted
    saved = plan(c)
    rec = stored(saved)
    rec['request']['custom']['flight_min'] = 4
    missions._write(rec)
    assert approve(c, rec['id']).status_code == 409
    # (b) wind under the wind limit (warning only) that still makes a planned leg longer than its usable time
    s['weather'] = forecast()
    fapi._weather.clear()
    saved = plan(c, gsdCm=1.5)                               # long legs, planned in calm air
    s['weather'] = forecast(ws=9.0, gust=9.5)                # 90-95 % of the 10 m/s limit
    fapi._weather.clear()
    rec = stored(saved)
    cs = {x['code']: x for x in checks.check(rec['mission'], drones.custom(**rec['request']['custom']), weather=s['weather'],
                                             start=f'{H:02d}:00', permit='A5 test')}
    assert cs['wind']['status'] == 'warn'                     # the wind alone would be allowed
    assert cs['battery']['status'] == 'block' and cs['battery']['params']['over']   # but the legs no longer fit the battery
    assert approve(c, saved['record']['id']).status_code == 409


def test_start_with_a_low_drone_battery_must_refuse(env, drone):
    c, _ = env
    saved = plan(c)
    mid = saved['record']['id']
    assert approve(c, mid).status_code == 200
    c.post('/flight/link/mission', json={'mission': mid, 'sortie': 0})
    drone.battery = 35
    c.post('/flight/link/command', json={'do': 'start', 'confirm': True})
    assert 'start' not in drone.cmds


# ---------------------------------------------------------------- other limits and the approval gate itself

def test_rain_temperature_and_no_fly_zone_are_refused(env):
    c, s = env
    s['weather'] = forecast(rain=2.0)
    assert approve(c, plan(c)['record']['id']).status_code == 409
    s['weather'] = forecast(ta=45.0)
    fapi._weather.clear()
    assert approve(c, plan(c)['record']['id']).status_code == 409
    s['weather'] = forecast()
    fapi._weather.clear()
    zone = rect(80, 60, lat0=25.0908, lon0=55.1615)
    assert approve(c, plan(c, restricted=[zone])['record']['id']).status_code == 409


def test_unapproved_missions_never_reach_a_drone(env, drone):
    c, _ = env
    saved = plan(c)
    mid = saved['record']['id']
    for fmt in ('qgc', 'litchi'):
        assert c.get(f'/flight/missions/{mid}/export/{fmt}').status_code == 409
    assert c.post('/flight/export/qgc', json={'mission': saved['mission'], 'custom': CUSTOM}).status_code == 409
    assert c.post('/flight/link/mission', json={'mission': mid, 'sortie': 0}).status_code == 409 and drone.sent == []
