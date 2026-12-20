"""Drone Operations: camera geometry, mission planner, mission checks and mission files."""
import csv
import io
import json
import math
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
import datetime as _dt
FUTURE = (_dt.date.today() + _dt.timedelta(days=2)).isoformat()
FUTURE2 = (_dt.date.today() + _dt.timedelta(days=3)).isoformat()

import pytest

from flight import checks, drones, export, planner

KML = '{http://www.opengis.net/kml/2.2}'
WPML = '{' + export.WPML_NS + '}'


def rect(w_m: float, h_m: float, lat0: float = 25.2, lon0: float = 55.3) -> dict:
    """A w x h metre site (north up)."""
    dlat, dlon = h_m / 111_320, w_m / (111_320 * math.cos(math.radians(lat0)))
    ring = [[lon0, lat0], [lon0 + dlon, lat0], [lon0 + dlon, lat0 + dlat], [lon0, lat0 + dlat], [lon0, lat0]]
    return {'type': 'Feature', 'properties': {}, 'geometry': {'type': 'Polygon', 'coordinates': [ring]}}


class FakeTerrain:
    """Flat ground at 10 m with one object `tallest` metres high."""
    ok = True

    def __init__(self, tallest: float, slope: float = 0.0):
        self._t, self._s = tallest, slope

    def tallest(self):
        return self._t

    def ground(self, lon, lat):
        return 10.0 + self._s * (lat - 25.2) * 111_320


def test_ground_pixel_from_field_of_view_matches_the_physical_sensor():
    # Zenmuse P1 35 mm, DJI specs: 35.9 mm sensor, 8192 px, FOV 63.5°: both ways give the same pixel size
    by_fov = drones.Camera(8192, 5460, diag_fov_deg=63.5)
    by_sensor = drones.Camera(8192, 5460, sensor_w_mm=35.9, focal_mm=35)
    assert by_sensor.gsd(100) == pytest.approx(0.01252, rel=0.002)
    assert by_fov.gsd(100) == pytest.approx(by_sensor.gsd(100), rel=0.01)
    cam = drones.get('m3e').camera
    assert cam.gsd(cam.height_for_gsd(0.025)) == pytest.approx(0.025)
    with pytest.raises(ValueError):
        drones.Camera(4000, 3000).half_tan()


def test_photo_spacing_gives_the_planned_overlap_and_covers_the_site():
    d = drones.get('m3e')
    p = planner.plan(rect(300, 200), 'mapping', d)
    fw, fh = d.camera.footprint(p['settings']['heightM'])
    assert 1 - p['settings']['photoGap'] / fh == pytest.approx(0.75, abs=0.02)
    assert 1 - p['settings']['lineGap'] / fw == pytest.approx(0.65, abs=0.02)
    assert p['coverage']['coveredPct'] == 100.0 and p['coverage']['gaps'] is None
    assert p['coverage']['medianViews'] >= planner.MIN_VIEWS
    lines = p['passes'][0]['lines']
    assert len(lines) >= 2 and all(ph['pitch'] == -90 for ph in p['photos'])   # straight down, no orbit
    assert p['terrain'] == 'flat' and 'terrain.flat' in p['warnings']


def test_lines_follow_the_long_side_of_the_site():
    p = planner.plan(rect(400, 80), 'mapping', drones.get('m3e'))
    assert p['settings']['angle'] in (pytest.approx(0, abs=2), pytest.approx(180, abs=2))
    q = planner.plan(rect(80, 400), 'mapping', drones.get('m3e'))
    assert q['settings']['angle'] == pytest.approx(90, abs=2)


def test_height_clears_the_tallest_object_and_stays_legal():
    d = drones.get('m3e')
    raised = planner.plan(rect(200, 200), 'mapping', d, terrain=FakeTerrain(60), gsd_cm=1.5)   # 1.5 cm wants about 55 m
    assert raised['settings']['heightM'] == pytest.approx(70)
    assert any(r['code'] == 'height.raised_for_clearance' for r in raised['reasons'])
    capped = planner.plan(rect(200, 200), 'mapping', d, gsd_cm=10)
    assert capped['settings']['heightM'] == 120 and any(r['code'] == 'height.capped_legal' for r in capped['reasons'])
    stuck = planner.plan(rect(200, 200), 'mapping', d, terrain=FakeTerrain(150))
    assert 'height.clearance_over_legal' in stuck['warnings']
    st = {c['code']: c['status'] for c in checks.check(stuck, d)}
    assert st['clearance'] == 'block'


def test_heights_follow_the_ground_from_the_take_off_point():
    p = planner.plan(rect(200, 300), 'mapping', drones.get('m3e'), terrain=FakeTerrain(5, slope=0.1))
    by_lat = sorted(p['photos'], key=lambda ph: ph['lat'])
    assert by_lat[-1]['rel'] - by_lat[0]['rel'] > 20      # uphill: higher above the take-off point
    assert all(ph['agl'] == p['settings']['heightM'] for ph in p['photos'])


def test_3d_adds_one_tilted_cross_pass_and_inspection_needs_marked_areas():
    p = planner.plan(rect(200, 150), '3d', drones.get('m3e'))
    assert [x['pitch'] for x in p['passes']] == [-90, planner.OBLIQUE_PITCH]
    assert abs(p['passes'][1]['angle'] - p['passes'][0]['angle']) % 180 == pytest.approx(90)
    with pytest.raises(ValueError):
        planner.plan(rect(200, 150), 'inspection', drones.get('m3e'))
    zone = rect(30, 30, lat0=25.2005, lon0=55.3005)
    q = planner.plan(rect(200, 150), 'inspection', drones.get('m3e'), inspect_zones=[zone])
    assert q['stats']['photos'] < p['stats']['photos'] and all(ph['pitch'] == planner.OBLIQUE_PITCH for ph in q['photos'])


def test_batteries_respect_wind_waypoint_limit_and_one_camera_angle_per_file():
    d = drones.get('mini4pro')
    site = rect(600, 400)
    calm = planner.plan(site, '3d', d, wind_ms=0)
    windy = planner.plan(site, '3d', d, wind_ms=9)
    assert len(windy['sorties']) >= len(calm['sorties']) > 1
    for p in (calm, windy):
        usable = d.flight_min * 60 * planner.USABLE
        for s in p['sorties']:
            assert s['photos'] <= d.max_waypoints and s['seconds'] <= usable + 1
            assert len({ph['pass'] for ph in p['photos'][s['first']:s['last'] + 1]}) == 1
        assert sum(s['photos'] for s in p['sorties']) == len(p['photos'])


def test_compare_gives_coarser_and_finer_options():
    opts = planner.compare(rect(300, 200), 'mapping', drones.get('m3e'))
    assert [o['option'] for o in opts] == ['faster', 'recommended', 'finer']
    g = [o['settings']['gsdCm'] for o in opts]
    assert g[0] > g[1] > g[2] and opts[1]['settings']['gsdCm'] == 2.5
    assert opts[0]['stats']['photos'] < opts[2]['stats']['photos']


def test_repeat_survey_keeps_the_same_photo_positions():
    p = planner.plan(rect(200, 200), 'progress', drones.get('m3e'))
    p['id'], p['status'] = 'm-1', 'approved'
    r = planner.repeat(p)
    assert r['photos'] == p['photos'] and r['repeatOf'] == 'm-1' and 'status' not in r


def _kmz(data: bytes):
    z = zipfile.ZipFile(io.BytesIO(data))
    assert sorted(z.namelist()) == ['wpmz/template.kml', 'wpmz/waylines.wpml']   # Pilot 2 refuses waylines alone
    ET.fromstring(z.read('wpmz/template.kml'))
    return ET.fromstring(z.read('wpmz/waylines.wpml'))


def test_dji_pilot2_file_flies_through_and_shoots_by_distance():
    d = drones.get('m3e')
    p = planner.plan(rect(300, 200), 'mapping', d)
    out = export.files(p, d, 'dji_pilot2')
    assert len(out) == len(p['sorties'])
    w = _kmz(next(iter(out.values())))
    assert w.find(f'.//{WPML}droneEnumValue').text == '77' and w.find(f'.//{WPML}payloadEnumValue').text == '66'
    idx = [int(e.text) for e in w.iter(f'{WPML}index')]
    assert idx == list(range(len(idx)))
    trig = [e.text for e in w.iter(f'{WPML}actionTriggerType')]
    assert trig.count('multipleDistance') == len(p['passes'][0]['lines'])
    assert {e.text for e in w.iter(f'{WPML}waypointTurnMode')} == {'toPointAndPassWithContinuityCurvature'}
    assert w.find(f'.//{WPML}executeHeightMode').text == 'relativeToStartPoint'


def test_dji_fly_file_stops_and_runs_one_action_per_waypoint():
    d = drones.get('mini4pro')
    p = planner.plan(rect(300, 200), 'mapping', d)
    for data in export.files(p, d, 'dji_fly').values():
        w = _kmz(data)
        marks = w.findall(f'.//{KML}Placemark')
        for m in marks:
            assert len(m.findall(f'.//{WPML}action')) == 1
        funcs = [e.text for e in w.iter(f'{WPML}actionActuatorFunc')]
        assert funcs[0] == 'gimbalRotate' and funcs.count('takePhoto') == len(marks) - 1
        assert w.find(f'.//{WPML}payloadInfo') is None
    with pytest.raises(ValueError):
        export.files(p, d, 'dji_pilot2')                     # DJI Fly drones get no Pilot 2 file


def test_qgc_litchi_kml_geojson_read_back():
    d = drones.custom('Test hexacopter', 6000, 4000, sensor_w_mm=23.5, focal_mm=16, apps=('mavlink', 'litchi'))
    p = planner.plan(rect(250, 150), 'mapping', d)
    plan = json.loads(next(iter(export.files(p, d, 'qgc').values())))
    items = plan['mission']['items']
    assert items[0]['command'] == 22 and items[-1]['command'] == 20
    assert sum(i['command'] == 16 for i in items) == len(p['photos'])
    rows = list(csv.reader(io.StringIO(next(iter(export.files(p, d, 'litchi').values())).decode())))
    assert len(rows[0]) == 46 and rows[0][:3] == ['latitude', 'longitude', 'altitude(m)']
    assert 1 <= len(rows) - 1 <= 99
    k = ET.fromstring(export.files(p, d, 'kml')['solguard-mission.kml'])
    assert len(k.findall(f'.//{KML}LineString')) == len(p['passes'][0]['lines'])
    g = json.loads(export.files(p, d, 'geojson')['solguard-mission.geojson'])
    assert sum(f['properties']['kind'] == 'photo' for f in g['features']) == len(p['photos'])
    name, data = export.bundle({'a-1of2.kmz': b'1', 'a-2of2.kmz': b'2'})
    assert name == 'a.zip' and len(zipfile.ZipFile(io.BytesIO(data)).namelist()) == 2


def test_checks_block_wind_rain_heat_and_no_fly_zones_and_never_pass_airspace_alone():
    d = drones.get('m3e')
    p = planner.plan(rect(200, 200), 'mapping', d)
    hour = {'time': '2026-07-01T09:00', 'ta': 30.0, 'rain': 0.0, 'ws10': 3.0, 'ws80': 4.0, 'ws120': 5.0, 'gust': 6.0}
    calm = {'utcOffset': 4, 'hours': [hour, {**hour, 'time': '2026-07-01T10:00'}]}
    st = {c['code']: c['status'] for c in checks.check(p, d, weather=calm, start='09:00')}
    assert st['wind'] == 'pass' and st['rain'] == 'pass' and st['temperature'] == 'pass' and st['sun'] == 'pass'
    assert st['airspace.no_permit'] == 'warn' and checks.verdict(checks.check(p, d, weather=calm, start='09:00')) == 'warn'
    bad = {'utcOffset': 4, 'hours': [{**hour, 'ws120': 13.0, 'rain': 0.5, 'ta': 41.0}]}
    st = {c['code']: c['status'] for c in checks.check(p, d, weather=bad, start='09:00')}
    assert st['wind'] == st['rain'] == st['temperature'] == 'block'
    zone = rect(50, 50, lat0=25.2008, lon0=55.3008)
    st = {c['code']: c['status'] for c in checks.check(p, d, restricted=[zone], permit='GCAA-123')}
    assert st['restricted'] == 'block' and st['airspace.permit'] == 'pass'
    assert {c['code'] for c in checks.check(p, d)} >= {'weather.none', 'restricted.none_marked', 'obstacles.moving'}


def test_wind_at_flight_height_takes_the_level_above_too():
    h = {'ws10': 3.0, 'ws80': 6.0, 'ws120': 9.0}
    assert checks.wind_at(h, 30) == 6.0 and checks.wind_at(h, 100) == 9.0 and checks.wind_at(h, 10) == 3.0


SITE = Path(__file__).resolve().parents[1] / 'data' / 'test_sites' / 'site-8f0a-july-replay'


@pytest.mark.skipif(not (SITE / 'dtm.tif').exists(), reason='July replay site not on this computer')
def test_real_site_model_sets_the_clearance():
    b = json.loads((SITE / 'boundary.geojson').read_text())
    t = planner.Terrain.for_site(SITE, b)
    assert t.ok and 5 < t.tallest() < 60
    p = planner.plan(b, 'mapping', drones.get('m3e'), terrain=t)
    assert p['terrain'] == 'model' and p['settings']['heightM'] >= t.tallest() + planner.CLEARANCE_M
    assert p['coverage']['coveredPct'] == 100.0


def test_routes_plan_check_and_export(monkeypatch):
    from fastapi.testclient import TestClient
    from heatsim.api import app
    c = TestClient(app)
    cat = c.get('/flight/drones').json()
    assert {d['id'] for d in cat['drones']} >= {'m3e', 'mini4pro'} and cat['link']['connected'] is False
    monkeypatch.setattr(checks, 'fetch_weather', lambda lat, lon, date: {'source': 'test', 'utcOffset': 4, 'hours': [
        {'time': f'{date}T{h:02d}:00', 'ta': 33.0, 'rain': 0.0, 'ws10': 3.0, 'ws80': 4.0, 'ws120': 5.0, 'gust': 6.0} for h in range(24)]})
    body = {'boundary': rect(250, 150), 'objective': 'mapping', 'drone': 'm3e', 'date': FUTURE, 'start': '07:00', 'name': 'Block C'}
    r = c.post('/flight/plan', json=body).json()
    assert r['mission']['stats']['photos'] > 0 and len(r['options']) == 3 and r['verdict'] == 'warn'
    assert {x['code']: x['status'] for x in r['checks']}['wind'] == 'pass' and r['mission']['formats'][0] == 'dji_pilot2'
    assert c.post('/flight/export/dji_pilot2', json={'mission': r['mission']}).status_code == 409   # flight files: approved missions only
    f = c.post('/flight/export/kml', json={'mission': r['mission']})
    assert f.status_code == 200 and 'Block-C' in f.headers['content-disposition']
    assert c.post('/flight/export/kmz', json={'mission': r['mission']}).status_code == 404
    assert c.post('/flight/plan', json={**body, 'objective': 'inspection'}).status_code == 400  # no area marked
    custom = {'width_px': 6000, 'height_px': 4000, 'sensor_w_mm': 23.5, 'focal_mm': 16}
    r2 = c.post('/flight/plan', json={**body, 'drone': 'custom', 'custom': custom}).json()
    assert 'qgc' in r2['mission']['formats']
    assert c.post('/flight/export/geojson', json={'mission': r2['mission'], 'custom': custom}).status_code == 200
    assert c.post('/flight/plan', json={**body, 'drone': 'nope'}).status_code == 400


def test_plan_goes_on_when_the_weather_service_is_down(monkeypatch):
    from fastapi.testclient import TestClient
    from flight import api as fapi
    from heatsim.api import app
    fapi._weather.clear()

    def down(*_):
        raise TimeoutError('handshake timed out')
    monkeypatch.setattr(checks, 'fetch_weather', down)
    r = TestClient(app).post('/flight/plan', json={'boundary': rect(200, 150), 'objective': 'mapping', 'drone': 'm3e',
                                                     'date': FUTURE2, 'start': '07:00'}).json()
    codes = {c['code']: c['status'] for c in r['checks']}
    assert r['mission']['stats']['photos'] > 0 and codes['weather.unavailable'] == 'warn' and 'weather.none' not in codes


# ---------------------------------------------------------------- saved missions and photo checks (D3)

@pytest.fixture
def store(tmp_path, monkeypatch):
    from flight import api as fapi, missions
    from heatsim import analysis_api
    monkeypatch.setattr(missions, 'DIR', tmp_path / 'missions')
    monkeypatch.setattr(analysis_api, 'UPLOADS', tmp_path / 'uploads')
    fapi._weather.clear()
    calm = {'source': 'test', 'utcOffset': 4, 'hours': [
        {'time': f'{FUTURE}T{h:02d}:00', 'ta': 33.0, 'rain': 0.0, 'ws10': 3.0, 'ws80': 4.0, 'ws120': 5.0, 'gust': 6.0} for h in range(24)]}
    state = {'weather': calm}
    monkeypatch.setattr(checks, 'fetch_weather', lambda lat, lon, date: state['weather'])
    from fastapi.testclient import TestClient
    from heatsim.api import app
    return TestClient(app), state


def test_mission_is_saved_approved_by_name_then_its_flight_files_unlock(store):
    c, state = store
    body = {'boundary': rect(250, 150), 'objective': 'mapping', 'drone': 'm3e', 'date': FUTURE, 'start': '07:00', 'name': 'Block C'}
    saved = c.post('/flight/missions', json=body).json()
    mid = saved['record']['id']
    assert saved['record']['status'] == 'draft' and saved['record']['createdBy']['name'] == 'Test'
    assert c.get(f'/flight/missions/{mid}/export/dji_pilot2').status_code == 409          # not approved yet
    assert c.post('/flight/export/dji_pilot2', json={'mission': saved['mission']}).status_code == 409
    assert c.get(f'/flight/missions/{mid}/export/kml').status_code == 200                # the area: any time
    assert c.post(f'/flight/missions/{mid}/approve', json={'confirm': False}).status_code == 400
    state['weather'] = {**state['weather'], 'hours': [{**h, 'ws120': 20.0} for h in state['weather']['hours']]}
    from flight import api as fapi
    fapi._weather.clear()
    assert c.post(f'/flight/missions/{mid}/approve', json={'confirm': True}).status_code == 409   # the forecast turned red
    state['weather'] = {**state['weather'], 'hours': [{**h, 'ws120': 5.0} for h in state['weather']['hours']]}
    fapi._weather.clear()
    ok = c.post(f'/flight/missions/{mid}/approve', json={'confirm': True, 'permit': 'GCAA-1'}).json()
    assert ok['record']['status'] == 'approved' and ok['record']['approvedBy']['name'] == 'Test' and ok['record']['permit'] == 'GCAA-1'
    f = c.get(f'/flight/missions/{mid}/export/dji_pilot2')
    assert f.status_code == 200 and f.headers['content-disposition'].endswith('.kmz"')
    rep = c.post(f'/flight/missions/{mid}/repeat', json={'date': FUTURE}).json()
    assert rep['record']['repeatOf'] == mid and rep['record']['status'] == 'draft' and rep['mission']['photos'] == saved['mission']['photos']
    assert [m['id'] for m in c.get('/flight/missions').json()] == [rep['record']['id'], mid]


@pytest.mark.real_auth
def test_a_new_area_mission_is_only_visible_to_its_author(store, monkeypatch):
    from flight import missions
    rec = missions.save({'id': 'u1', 'name': 'A'}, {'objective': 'mapping', 'site': None, 'date': None},
                        {'mission': planner.plan(rect(100, 100), 'mapping', drones.get('m3e')) | {'name': 'x'}, 'checks': [], 'verdict': 'warn'})
    from flight.api import _may
    assert _may({'id': 'u1'}, None, rec) and not _may({'id': 'u2'}, None, rec)
    assert not _may({'id': 'u2', 'sites': {'site-x': 'medical'}}, 'site-x') and _may({'id': 'u2', 'sites': {'site-x': 'supervisor'}}, 'site-x')


def _photo(path: Path, arr, lat: float | None = None, lon: float | None = None):
    from PIL import Image
    ex = Image.Exif()
    if lat is not None:
        d = lambda v: (float(int(v)), float(int(v * 60 % 60)), round(v * 3600 % 60, 4))
        ex[34853] = {1: 'N', 2: d(lat), 3: 'E', 4: d(lon)}
    Image.fromarray(arr).save(path, quality=92, exif=ex)


def test_photo_checks_find_blur_bad_exposure_missing_gps_and_missing_photos(tmp_path):
    import numpy as np
    from scipy.ndimage import gaussian_filter
    from flight import photos
    rng = np.random.default_rng(1)
    m = planner.plan(rect(200, 150), 'mapping', drones.get('m3e'))
    d = tmp_path / 'up'
    d.mkdir()
    g = gaussian_filter(rng.random((600, 800)), 1.2)
    base = (128 + 40 * (g - g.mean()) / g.std()).clip(0, 255).astype('uint8')   # mid-grey texture
    m = planner.plan(rect(300, 260), 'mapping', drones.get('m3e'), gsd_cm=1.5)   # several lines
    lost = [i for i, ph in enumerate(m['photos']) if ph['line'] == 1]            # a whole line never flown
    taken = [ph for i, ph in enumerate(m['photos']) if i not in lost]
    for i, ph in enumerate(taken):
        img = np.roll(base, i * 7, axis=1)
        if i == 2:
            img = gaussian_filter(img.astype(float), 6).astype('uint8')          # blurred
        if i == 3:
            img = np.full_like(img, 255)                                         # blown out
        _photo(d / f'p{i:03d}.jpg', np.dstack([img] * 3), ph['lat'], ph['lon'])
    _photo(d / 'nogps.jpg', np.dstack([base] * 3))
    r = photos.assess(d, m)
    flags = {p['name']: p['flags'] for p in r['photos']}
    assert 'blurred' in flags['p002.jpg'] and 'overexposed' in flags['p003.jpg'] and flags['nogps.jpg'] == ['no_gps']
    assert sum('blurred' in f for f in flags.values()) <= 2             # the blank white photo may also read as blurred
    assert r['summary']['planned'] == len(m['photos']) and r['summary']['missing'] >= 3
    assert {x['n'] for x in r['missing']} >= set(lost)
    assert r['coverage']['coveredPct'] is not None and r['coverage']['coveredPct'] < 100
    (d / 'gps.json').write_text(json.dumps({p.name: None for p in d.glob('*.jpg')}))
    photos.leave_out(d, ['p002.jpg'])
    assert not (d / 'p002.jpg').exists() and (d / 'left_out' / 'p002.jpg').exists()
    assert 'p002.jpg' not in json.loads((d / 'gps.json').read_text())
    assert photos.assess(d, m)['leftOut'] == ['p002.jpg']
    photos.leave_out(d, ['p002.jpg'], back=True)
    assert (d / 'p002.jpg').exists() and 'p002.jpg' in json.loads((d / 'gps.json').read_text())


TOLEDO = Path.home() / 'Downloads' / 'odm_data_toledo-master' / 'images'


@pytest.mark.skipif(not TOLEDO.exists(), reason='Toledo sample photos not on this computer')
def test_real_drone_photos_pass_and_their_blurred_copy_does_not(tmp_path):
    import shutil
    from PIL import Image, ImageFilter
    from flight import photos
    d = tmp_path / 'toledo'
    d.mkdir()
    real = sorted(TOLEDO.glob('*.JPG'))[:20]
    for p in real:
        shutil.copy(p, d / p.name)
    Image.open(real[0]).filter(ImageFilter.GaussianBlur(4)).save(d / 'blurred_copy.jpg', quality=90, exif=Image.open(real[0]).info.get('exif', b''))
    r = photos.assess(d)
    flags = {p['name']: p['flags'] for p in r['photos']}
    assert flags['blurred_copy.jpg'] == ['blurred']
    assert all(not flags[p.name] for p in real)


# ---------------------------------------------------------------- live link (MAVLink) against a fake ArduCopter

class FakeCopter:
    """A minimal ArduCopter over UDP: heartbeats, the mission protocol, modes, arming, command acks."""
    MODES = {'STABILIZE': 0, 'AUTO': 3, 'GUIDED': 4, 'RTL': 6, 'LAND': 9, 'BRAKE': 17}

    def __init__(self, port):
        import threading
        from pymavlink import mavutil
        self.m = mavutil.mavlink_connection(f'udpout:127.0.0.1:{port}', source_system=1, source_component=1)
        self.mode, self.armed, self.items, self.count, self.started = 0, False, {}, 0, False
        self.stop = threading.Event()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        import time
        last = 0.0
        while not self.stop.is_set():
            if time.time() - last > 0.3:
                last = time.time()
                self.m.mav.heartbeat_send(2, 3, 128 * self.armed | 1, self.mode, 4)          # quadrotor, ArduPilot
                self.m.mav.global_position_int_send(0, 465518000, 65723000, 500000, 30000 if self.started else 0, 0, 0, 0, 9000)
                self.m.mav.sys_status_send(0, 0, 0, 0, 12600, 0, 87, 0, 0, 0, 0, 0, 0)
            msg = self.m.recv_match(blocking=True, timeout=0.1)
            if msg is None:
                continue
            t = msg.get_type()
            if t == 'MISSION_COUNT':
                self.count, self.items = msg.count, {}
                self.m.mav.mission_request_int_send(255, 190, 0, 0)
            elif t == 'MISSION_ITEM_INT':
                self.items[msg.seq] = msg
                if msg.seq + 1 < self.count:
                    self.m.mav.mission_request_int_send(255, 190, msg.seq + 1, 0)
                else:
                    self.m.mav.mission_ack_send(255, 190, 0, 0)
            elif t == 'SET_MODE':
                self.mode = msg.custom_mode
            elif t == 'COMMAND_LONG':
                if msg.command == 176:                                   # MAV_CMD_DO_SET_MODE (custom mode in param2)
                    self.mode = int(msg.param2)
                if msg.command == 400:
                    self.armed = msg.param1 == 1
                if msg.command == 300:
                    self.started = True
                self.m.mav.command_ack_send(msg.command, 0)


def test_live_link_uploads_the_approved_mission_and_flies_it_on_a_fake_copter(tmp_path, monkeypatch):
    import socket
    from flight import export, link
    monkeypatch.setattr(link, 'LOG', tmp_path / 'link_log.jsonl')
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    with pytest.raises(ValueError):
        link.connect('http://evil.example/x', 'sitl', {'id': 'u'})
    lk = link.connect(f'udpin:127.0.0.1:{port}', 'sitl', {'id': 'u', 'name': 'Test'}, wait_s=0)
    fake = FakeCopter(port)
    try:
        import time
        for _ in range(50):
            if lk.status()['connected'] and lk.status().get('battery') is not None:
                break
            time.sleep(0.1)
        st = lk.status()
        assert st['connected'] and st['autopilot'] == 'ardupilot' and st['battery'] == 87 and abs(st['lat'] - 46.5518) < 1e-4
        with pytest.raises(RuntimeError):
            lk.command('start')                                     # nothing on the drone yet
        m = planner.plan(rect(200, 150, lat0=46.5515, lon0=6.5718), 'mapping', drones.get('m3e'))
        items = export.mav_items(m, m['sorties'][0])
        n = lk.upload(items, tuple(m['takeoff']), 'm-0000000001', 0)
        assert n == len(items) + 1 and len(fake.items) == n
        assert fake.items[1].command == 22 and fake.items[n - 1].command == 20 and fake.items[2].frame == 2   # take-off ... return home
        wp = [fake.items[i] for i in range(n) if fake.items[i].command == 16 and i > 0]
        assert len(wp) == len(m['photos'][:m['sorties'][0]['last'] + 1]) and wp[0].frame == 6 and abs(wp[0].x / 1e7 - m['photos'][0]['lat']) < 1e-6
        lk.command('start')
        assert fake.armed and fake.started and fake.mode == FakeCopter.MODES['AUTO']
        lk.command('pause')
        assert fake.mode == FakeCopter.MODES['BRAKE']
        lk.command('rth')
        assert fake.mode == FakeCopter.MODES['RTL']
        log = [json.loads(x)['do'] for x in (tmp_path / 'link_log.jsonl').read_text().splitlines()]
        assert log == ['connect', 'upload', 'start', 'pause', 'rth']
    finally:
        fake.stop.set()
        link.disconnect({'id': 'u'})


# --- Heat Exposure Survey: the dashboard's single mission ---------------------------------------------------------
class _FakeTerrain:
    ok = True

    def __init__(self, tallest):
        self._t = tallest

    def tallest(self):
        return self._t

    def ground(self, lon, lat):
        return 0.0


def test_heat_survey_oblique_from_site_heights():
    d = drones.get('m3e')
    unknown = planner.plan(rect(200, 150), 'heat', d)                       # no 3D model yet: tilted pass, say why
    assert [x['pitch'] for x in unknown['passes']] == [-90, planner.OBLIQUE_PITCH]
    assert any(r['code'] == 'pattern.heat_unknown_heights' for r in unknown['reasons'])
    tall = planner.plan(rect(200, 150), 'heat', d, terrain=_FakeTerrain(18.0))
    assert len(tall['passes']) == 2 and any(r['code'] == 'pattern.heat_vertical' for r in tall['reasons'])
    flat = planner.plan(rect(200, 150), 'heat', d, terrain=_FakeTerrain(1.5))  # nothing taller than 3 m: straight down only
    assert [x['pitch'] for x in flat['passes']] == [-90] and flat['stats']['obliquePhotos'] == 0
    assert flat['stats']['photos'] < tall['stats']['photos']


def test_heat_survey_operator_settings_and_height_from_gsd():
    d = drones.get('m3e')
    off = planner.plan(rect(200, 150), 'heat', d, terrain=_FakeTerrain(18.0), oblique='off')
    assert len(off['passes']) == 1 and 'facades.not_captured' in off['warnings']
    tilt = planner.plan(rect(200, 150), 'heat', d, oblique='on', pitch_deg=-45)
    assert tilt['passes'][1]['pitch'] == -45 and all(p['pitch'] in (-90, -45) for p in tilt['photos'])
    a, b = planner.plan(rect(200, 150), 'heat', d, gsd_cm=2.0), planner.plan(rect(200, 150), 'heat', d, gsd_cm=3.0)
    assert abs(a['settings']['heightM'] - d.camera.height_for_gsd(0.02)) < 0.2       # height comes from the GSD
    assert b['settings']['heightM'] > a['settings']['heightM'] and b['stats']['photos'] < a['stats']['photos']
    capped = planner.plan(rect(200, 150), 'heat', d, gsd_cm=8.0, legal_max_m=60)    # never above the legal height
    assert capped['settings']['heightM'] <= 60 and capped['settings']['gsdCm'] < 8.0


def test_heat_survey_dji_pilot2_files_match_the_plan():
    """Pilot 2 KMZ for a Heat Exposure Survey: one file per battery, WPML structure, every waypoint at its planned
    position and height, and the gimbal set to -90 then to the tilt at the start of each camera angle."""
    d = drones.get('m3e')
    p = planner.plan(rect(250, 180), 'heat', d)
    assert {ph['pitch'] for ph in p['photos']} == {-90, planner.OBLIQUE_PITCH}
    out = export.files(p, d, 'dji_pilot2')
    assert len(out) == len(p['sorties'])
    for s, data in zip(p['sorties'], out.values()):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            assert {'wpmz/template.kml', 'wpmz/waylines.wpml'} <= set(z.namelist())
            for n in ('wpmz/template.kml', 'wpmz/waylines.wpml'):
                ET.fromstring(z.read(n))                                    # well-formed XML
        w = _kmz(data)
        for tag in ('flyToWaylineMode', 'finishAction', 'exitOnRCLost', 'takeOffSecurityHeight', 'globalTransitionalSpeed',
                    'droneEnumValue', 'payloadEnumValue', 'waylineId', 'executeHeightMode'):
            assert w.find(f'.//{WPML}{tag}') is not None, tag
        marks = w.findall(f'.//{KML}Placemark')
        planned = p['photos'][s['first']:s['last'] + 1]
        assert len(marks) <= 65535 and len(marks) >= len(planned)
        pitches = {int(float(e.text)) for e in w.iter(f'{WPML}gimbalPitchRotateAngle')}
        assert pitches <= {-90, planner.OBLIQUE_PITCH} and pitches == {ph['pitch'] for ph in planned}
        coords = [tuple(map(float, m.find(f'.//{KML}coordinates').text.split(',')[:2])) for m in marks]
        for ph in planned:                                                  # every planned photo is a waypoint of the file
            assert any(abs(lon - ph['lon']) < 1e-6 and abs(lat - ph['lat']) < 1e-6 for lon, lat in coords)
