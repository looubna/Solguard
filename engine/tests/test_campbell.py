"""Campbell Scientific loggers (heatsim/campbell.py + the station routes): SolGuard's side of the integration.

The logger here is a small local web server that answers DataQuery / BrowseSymbols in the JSON layout of Campbell's
web API documentation, with the RawData5Seconds table of the site's station (BattV_Min, AirTC_Max, RH_Max, WS_ms_Max,
SPN1_DIF/DNI/GHI). It checks SolGuard's behaviour (mapping, units, maxima, outages, recovery, duplicates); it is not
evidence that a real CR1000X answers the same way: that is Test A/B on the hardware."""
import datetime as dt
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from heatsim import campbell, clock

FIELDS = [('BattV_Min', 'Volts', 'Min'), ('AirTC_Max', 'Deg C', 'Max'), ('RH_Max', '%', 'Max'), ('WS_ms_Max', 'meters/second', 'Max'),
          ('SPN1_DIF', 'W/m2', 'Smp'), ('SPN1_DNI', 'W/m2', 'Smp'), ('SPN1_GHI', 'W/m2', 'Smp')]


class FakeLogger:
    """Records every 5 s; `down` = the 4G link is off (connection refused); user/password checked (HTTP Basic)."""

    def __init__(self, n=24, user='solguard', password='read-only'):
        t0 = clock.now().replace(microsecond=0) - dt.timedelta(seconds=5 * n)
        self.recs = [{'time': (t0 + dt.timedelta(seconds=5 * i)).isoformat(), 'no': 100 + i,
                      'vals': [12.7, 23.1 + 0.01 * i, 28.6, 1.5, 120.0, 610.0, 700.0 + i]} for i in range(n)]
        self.user, self.password, self.calls = user, password, []
        self.srv = ThreadingHTTPServer(('127.0.0.1', 0), self._handler())
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f'http://127.0.0.1:{self.srv.server_address[1]}'

    def add(self, k=1):
        last = self.recs[-1]
        for _ in range(k):
            t = dt.datetime.fromisoformat(last['time']) + dt.timedelta(seconds=5)
            last = {'time': t.isoformat(), 'no': last['no'] + 1, 'vals': list(last['vals'])}
            self.recs.append(last)

    def _handler(self):
        lg = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                import base64
                q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                lg.calls.append(q)
                auth = self.headers.get('Authorization', '')
                if auth != 'Basic ' + base64.b64encode(f'{lg.user}:{lg.password}'.encode()).decode():
                    self.send_response(401)
                    self.end_headers()
                    return
                if q.get('command') == 'BrowseSymbols':
                    body = {'symbols': [{'name': n, 'uri': f'dl:{n}', 'type': 6, 'is_enabled': True} for n in ('Status', 'RawData5Seconds', 'Public')]}
                elif q.get('command') == 'DataQuery' and q.get('uri') == 'dl:RawData5Seconds':
                    mode, p1 = q.get('mode'), q.get('p1')
                    recs = lg.recs[-int(p1):] if mode == 'most-recent' else [r for r in lg.recs if r['no'] >= int(p1)] if mode == 'since-record' else lg.recs
                    more = len(recs) > 10
                    body = {'head': {'transaction': 0, 'signature': 1, 'environment': {
                        'station_name': 'CR1000XSeries', 'table_name': 'RawData5Seconds', 'model': 'CR1000X', 'serial_no': '1',
                        'os_version': 'CR1000X.Std.07.00', 'prog_name': 'CPU:OnlySensors_2.CR1X'},
                        'fields': [{'name': n, 'type': 'xsd:float', 'units': u, 'process': p, 'settable': False} for n, u, p in FIELDS]},
                        'data': recs[:10], 'more': more}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                b = json.dumps(body).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b)
        return H

    def stop(self):
        self.srv.shutdown()
        self.srv.server_close()


def test_mapping_keeps_maxima_apart_and_checks_units():
    m = campbell.auto_map([{'name': n, 'units': u, 'process': p} for n, u, p in FIELDS])
    mp = m['map']
    assert mp['ta']['field'] == 'AirTC_Max' and mp['ta']['kind'] == 'maximum' and not mp['ta']['forHeat']
    assert mp['ghi']['field'] == 'SPN1_GHI' and mp['dif']['field'] == 'SPN1_DIF' and mp['dni']['field'] == 'SPN1_DNI'
    assert mp['ghi']['forHeat'] and mp['dif']['forHeat'] and mp['batt']['kind'] == 'minimum'
    rows, _ = campbell.to_rows([{'time': '2026-01-19T22:08:10', 'no': 48, 'vals': [12.73, 23.1, 28.67, 0, 0.792, 0, 2.32]}], mp)
    assert rows[0]['ta_max'] == 23.1 and 'ta' not in rows[0] and rows[0]['ghi'] == 2.32 and rows[0]['batt'] == 12.73
    rows, _ = campbell.to_rows([{'time': 't', 'no': 1, 'vals': [12, 23.1, 28.6, 0, 1, 0, 2]}], mp, allow_max={'ta': True})
    assert rows[0]['ta'] == 23.1                                                         # only when a supervisor allows it
    avg = campbell.auto_map([{'name': 'AirTC_Avg', 'units': 'Deg F', 'process': 'Avg'}, {'name': 'AirTC_Max', 'units': 'Deg F', 'process': 'Max'}])['map']
    assert avg['ta']['field'] == 'AirTC_Avg' and avg['ta']['forHeat']                    # an average is preferred
    r, _ = campbell.to_rows([{'time': 't', 'no': 1, 'vals': [95.0, 99.0]}], avg)
    assert r[0]['ta'] == pytest.approx(35.0)                                             # °F -> °C
    bad = campbell.auto_map([{'name': 'AirTC_Avg', 'units': 'furlongs', 'process': 'Avg'}])
    assert 'ta' not in bad['map'] and bad['notes']                                        # unknown units: not guessed
    r, probs = campbell.to_rows([{'time': 't', 'no': 1, 'vals': ['NAN', 99.0]}, {'time': 't2', 'no': 2, 'vals': [-7999, 99.0]}], avg)
    assert 'ta' not in r[0] and 'ta' not in r[1]                                          # NAN and -7999 = missing


def test_toa5_file_from_loggernet():
    text = ('"TOA5","CR1000XSeries","CR1000X","1","CR1000X.Std.07.00","CPU:OnlySensors_2.CR1X","1234","RawData5Seconds"\n'
            '"TIMESTAMP","RECORD",' + ','.join(f'"{n}"' for n, _, _ in FIELDS) + '\n'
            '"TS","RN",' + ','.join(f'"{u}"' for _, u, _ in FIELDS) + '\n'
            '"","",' + ','.join(f'"{p}"' for _, _, p in FIELDS) + '\n'
            '"2023-01-19 22:08:10",48,12.73,23.1,28.67,0,0.792,0,2.32\n')
    d = campbell.parse_toa5(text)
    assert d['table'] == 'RawData5Seconds' and d['environment']['prog_name'] == 'CPU:OnlySensors_2.CR1X'
    assert d['records'][0] == {'time': '2023-01-19T22:08:10', 'no': 48, 'vals': ['12.73', '23.1', '28.67', '0', '0.792', '0', '2.32']}
    with pytest.raises(campbell.LoggerError):
        campbell.parse_toa5('time,ta\n1,2\n')


@pytest.fixture
def site(tmp_path, monkeypatch):
    from heatsim import analysis_api
    from heatsim.api import app
    monkeypatch.setattr(analysis_api, 'ROOT', tmp_path)
    analysis_api._real_schedule_now = analysis_api._schedule_now
    monkeypatch.setattr(analysis_api, '_schedule_now', lambda f: None)
    f = tmp_path / 'site-1'
    f.mkdir()
    (f / 'boundary.geojson').write_text('{}')
    (f / 'analysis.json').write_text(json.dumps({'id': 'site-1', 'name': 'Site', 'date': clock.now().date().isoformat()}))
    return TestClient(app), f, analysis_api


def test_connect_outage_recovery_without_duplicates(site):
    c, f, api = site
    lg = FakeLogger()
    try:
        assert c.post('/analyses/site-1/stations/logger/test', json={'name': 'CR1000X', 'url': lg.url, 'username': 'solguard', 'password': 'nope'}).status_code == 400
        t = c.post('/analyses/site-1/stations/logger/test', json={'name': 'CR1000X', 'url': lg.url, 'username': 'solguard', 'password': 'read-only'}).json()
        assert t['table'] == 'RawData5Seconds' and t['program'] == 'CPU:OnlySensors_2.CR1X' and t['map']['ta']['kind'] == 'maximum'
        st = c.post('/analyses/site-1/stations/logger', json={'name': 'CR1000X', 'url': lg.url, 'username': 'solguard', 'password': 'read-only', 'everyS': 15}).json()
        s = st['stations'][0]
        # Test A: connected, records stored, the password is not in stations.json or the answer
        assert s['logger']['state'] == 'live' and s['readings'] == 24 and s['last']['ghi'] == 723.0 and s['last']['ta'] is None
        assert s['last']['extra']['ta_max'] == pytest.approx(23.3) and s['last']['extra']['dni'] == 610.0
        assert 'read-only' not in (f / 'stations.json').read_text() and 'read-only' not in json.dumps(st)
        assert oct((f / 'station_secrets.json').stat().st_mode)[-3:] == '600'
        assert all(q.get('command') in ('BrowseSymbols', 'DataQuery') for q in lg.calls)   # read-only commands only
        # Test C: the 4G link drops, the logger keeps recording
        lg.stop()
        lg.add(6)
        r = c.post('/analyses/site-1/stations/s1/logger/pull').json()
        assert 'cannot be reached' in r['error']
        s = c.get('/analyses/site-1/stations').json()['stations'][0]
        assert s['logger']['failures'] == 1 and s['logger']['lastError'] and s['readings'] == 24
        # Test D: back online on a new address (same records): only the 6 missed records come in, none twice
        lg2 = FakeLogger()
        lg2.recs = lg.recs
        st = json.loads((f / 'stations.json').read_text())
        st['stations'][0]['url'] = lg2.url
        (f / 'stations.json').write_text(json.dumps(st))
        r = c.post('/analyses/site-1/stations/s1/logger/pull').json()
        assert r['stored'] == 6
        assert c.post('/analyses/site-1/stations/s1/logger/pull').json()['stored'] == 0    # nothing new, nothing twice
        d = pd.read_csv(f / 'station_live.csv')
        assert len(d) == 30 and d.rec.is_unique and d.time.is_unique
        ev = [e['text'] for e in c.get('/analyses/site-1/stations/s1/events').json()]
        assert any('Connection back' in e for e in ev) and any('cannot be reached' in e for e in ev)
        lg2.stop()
    finally:
        try:
            lg.stop()
        except Exception:
            pass


def test_stale_state_and_heat_inputs(site, monkeypatch):
    c, f, api = site
    lg = FakeLogger()
    try:
        c.post('/analyses/site-1/stations/logger', json={'name': 'CR1000X', 'url': lg.url, 'username': 'solguard', 'password': 'read-only', 'everyS': 15})
    finally:
        lg.stop()
    later = clock.now() + dt.timedelta(minutes=45)
    monkeypatch.setattr(api.clock, 'now', lambda: later)
    s = c.get('/analyses/site-1/stations').json()['stations'][0]
    assert s['logger']['state'] == 'offline'                                  # 45 min without contact: never shown as live
    # Test E: maxima only -> no measured air temperature for the heat model (the forecast stays), the split is passed
    day = clock.now().date().isoformat()
    csv_ = api._station_csv(f, day, pd.Timestamp(later))
    assert csv_ is None                                                        # no hour with measured Ta and RH
    c.put('/analyses/site-1/stations/s1/logger', json={'allowMax': {'ta': True, 'rh': True}})
    st = json.loads((f / 'stations.json').read_text())['stations'][0]
    assert st['allowMax'] == {'ta': True, 'rh': True}
    ev = c.get('/analyses/site-1/stations/s1/events').json()
    assert ev[0]['level'] == 'warn' and 'Maxima used for heat' in ev[0]['text']


def test_toa5_upload_through_the_station_link(site):
    c, f, api = site
    key = c.post('/analyses/site-1/stations', json={'name': 'LoggerNet'}).json()['key']
    now = clock.now().replace(microsecond=0)
    lines = '\n'.join(f'"{(now - dt.timedelta(minutes=3 - i)).strftime("%Y-%m-%d %H:%M:%S")}",{10 + i},12.6,24.{i},55.0,2.1,150,500,800'
                      for i in range(3))
    head = ('"TOA5","CR1000XSeries","CR1000X","1","CR1000X.Std.07.00","CPU:OnlySensors_2.CR1X","1","OneMin"\n'
            '"TIMESTAMP","RECORD","BattV_Min","AirTC_Avg","RH","WS_ms_Avg","SPN1_DIF","SPN1_DNI","SPN1_GHI"\n'
            '"TS","RN","Volts","Deg C","%","meters/second","W/m2","W/m2","W/m2"\n'
            '"","","Min","Avg","Smp","Avg","Avg","Avg","Avg"\n')
    r = c.post(f'/s/{key}', content=head + lines + '\n', headers={'Content-Type': 'text/csv'})
    assert r.status_code == 202 and r.json()['accepted'] == 3
    again = c.post(f'/s/{key}', content=head + lines + '\n', headers={'Content-Type': 'text/csv'})   # resent after an outage
    assert again.json()['accepted'] == 0 and len(pd.read_csv(f / 'station_live.csv')) == 3
    s = c.get('/analyses/site-1/stations').json()['stations'][0]
    assert s['last']['ta'] == 24.2 and s['logger']['map']['ta']['kind'] == 'average' and s['logger']['map']['ta']['forHeat']


def test_wrong_logger_clock_is_not_used_and_not_skipped(site):
    c, f, api = site
    lg = FakeLogger()
    try:
        # the logger clock says UTC+0 but the station is set to UTC-12: its records look 12 h ahead of this computer
        here = dt.datetime.now().astimezone().utcoffset().total_seconds() / 3600
        c.post('/analyses/site-1/stations/logger', json={'name': 'CR1000X', 'url': lg.url, 'username': 'solguard', 'password': 'read-only',
                                                          'utcOffset': here - 12})
        s = c.get('/analyses/site-1/stations').json()['stations'][0]
        assert s['readings'] == 0 and s['logger']['state'] == 'waiting' and 'future' in s['logger']['clockProblem']
        st = json.loads((f / 'stations.json').read_text())
        assert st['stations'][0].get('lastRecord') is None                          # nothing skipped
        st['stations'][0]['utcOffset'] = here                                        # the time zone is corrected
        (f / 'stations.json').write_text(json.dumps(st))
        assert c.post('/analyses/site-1/stations/s1/logger/pull').json()['stored'] == 24   # all of them arrive now
    finally:
        lg.stop()


def test_live_heat_map_runs_at_most_every_interval(site, monkeypatch):
    import time as _time
    c, f, api = site
    monkeypatch.setattr(api, '_schedule_now', api._real_schedule_now)
    runs = []
    monkeypatch.setattr(api, '_live_possible', lambda f: True)
    monkeypatch.setattr(api, '_run_now', lambda f: runs.append(_time.time()) or None)
    api._now.pop(f.name, None)
    st = json.loads((f / 'stations.json').read_text()) if (f / 'stations.json').exists() else {'hourly': True, 'stations': []}
    st['liveEveryMin'] = 0.02                                    # 1.2 s for the test (the site setting is in minutes)
    (f / 'stations.json').write_text(json.dumps(st))
    for _ in range(5):                                           # five readings within a moment
        api._schedule_now(f)
        _time.sleep(0.05)
    _time.sleep(0.3)
    assert len(runs) == 1                                        # one run, not five
    _time.sleep(1.4)
    assert len(runs) == 2 and runs[1] - runs[0] >= 1.1           # the waiting readings: one more run after the interval
    assert c.put('/analyses/site-1/stations', json={'liveEveryMin': 15}).json()['liveEveryMin'] == 15
    assert c.put('/analyses/site-1/stations', json={'liveEveryMin': 2}).status_code == 422   # at least 5 min



def test_airport_report_dew_point_gives_humidity(site, monkeypatch):
    c, f, api = site
    class R:
        def raise_for_status(self): pass
        def json(self): return [{'obsTime': int(clock.now().timestamp()) - 3600, 'temp': 25, 'dewp': 23, 'wspd': 10},
                                {'obsTime': int(clock.now().timestamp()) - 7200, 'temp': 24, 'dewp': 'x', 'wspd': 'VRB'}]
    monkeypatch.setattr(api.httpx, 'get', lambda *a, **k: R())
    s = {'id': 's1', 'name': 'Lima airport', 'source': 'metar', 'ref': 'SPJC', 'hash': None, 'created': 'x', 'use': True}
    (f / 'stations.json').write_text(json.dumps({'hourly': True, 'stations': [s]}))
    assert api._pull_metar(f, s) == 1 and api._pull_metar(f, s) == 0            # a bad report skipped; nothing twice
    r = pd.read_csv(f / 'station_live.csv').iloc[0]
    assert r.ta == 25 and abs(r.rh - 88.7) < 0.2 and abs(r.ws - 5.14) < 0.01      # 23 °C dew point at 25 °C; 10 kt
