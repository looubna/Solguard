"""DJI Pilot 2 cloud link, against a fake Pilot 2 that follows DJI's published messages (no DJI hardware here)."""
import json
import time

import pytest
from fastapi.testclient import TestClient

from djicloud import api as dapi, config, media, mqtt
from flight import drones, missions, planner
from heatsim import analysis_api, auth
from heatsim.api import app

pytestmark = pytest.mark.real_auth
WS = '6c3c7d4e-0000-4000-8000-000000000001'


def rect(w, h, lat0=25.2, lon0=55.3):
    import math
    dlat, dlon = h / 111_320, w / (111_320 * math.cos(math.radians(lat0)))
    ring = [[lon0, lat0], [lon0 + dlon, lat0], [lon0 + dlon, lat0 + dlat], [lon0, lat0 + dlat], [lon0, lat0]]
    return {'type': 'Feature', 'properties': {}, 'geometry': {'type': 'Polygon', 'coordinates': [ring]}}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'FILE', tmp_path / 'djicloud.json')
    monkeypatch.setattr(missions, 'DIR', tmp_path / 'missions')
    monkeypatch.setattr(media, 'INDEX', tmp_path / 'djicloud' / 'media.json')
    monkeypatch.setattr(analysis_api, 'UPLOADS', tmp_path / 'uploads')
    config.save({'app_id': '123', 'app_key': 'k', 'app_license': 'LICENSE-XYZ', 'workspace_id': WS, 'public_url': 'http://10.0.0.5:8000',
                 'mqtt': {'host': 'tcp://10.0.0.5:1883', 'username': 'pilot', 'password': 'p'},
                 'storage': {'endpoint': 'http://10.0.0.5:9000', 'bucket': 'solguard-media', 'access_key': 'a', 'secret_key': 's'}})
    sup, pw = auth.create_user('sup@x.qa', 'Sup', sites={'*': 'supervisor'})
    med, mpw = auth.create_user('med@x.qa', 'Med', sites={'*': 'medical'})
    mqtt.devices.clear()
    return TestClient(app), pw, mpw


def _login(c, email, pw):
    return c.post('/pilot/login', json={'email': email, 'password': pw})


def test_pilot_page_bootstrap_and_sign_in_are_for_supervisors_only(setup):
    c, pw, mpw = setup
    assert 'platformVerifyLicense' in c.get('/pilot/').text
    b = c.get('/pilot/bootstrap').json()
    assert b['workspace'] == WS and b['wsHost'] == 'ws://10.0.0.5:8000/pilot/ws' and b['license'] == 'LICENSE-XYZ'
    assert _login(c, 'sup@x.qa', 'wrong-password').status_code == 401
    assert _login(c, 'med@x.qa', mpw).status_code == 403                     # medical staff do not fly drones
    r = _login(c, 'sup@x.qa', pw).json()
    assert r['mqtt']['host'] == 'tcp://10.0.0.5:1883' and r['token']
    assert c.get('/pilot/me', headers={'x-auth-token': r['token']}).json()['name'] == 'Sup'
    assert c.get(f'/wayline/api/v1/workspaces/{WS}/waylines').status_code == 401    # no token


def test_approved_pilot2_missions_appear_in_the_route_library_and_download(setup, monkeypatch):
    import datetime as dt
    from flight import api as fapi, checks
    day = (dt.date.today() + dt.timedelta(days=2)).isoformat()   # approval is valid for its flight day only (Test A5)
    calm = {'source': 'test', 'utcOffset': 4, 'hours': [{'time': f'{day}T{hh:02d}:00', 'ta': 30.0, 'rain': 0.0, 'ws10': 3.0, 'ws80': 4.0,
                                                          'ws120': 5.0, 'gust': 6.0} for hh in range(24)]}
    monkeypatch.setattr(checks, 'fetch_weather', lambda lat, lon, date: calm)
    fapi._weather.clear()
    c, pw, _ = setup
    tok = _login(c, 'sup@x.qa', pw).json()['token']
    h = {'x-auth-token': tok}
    m = planner.plan(rect(300, 200), 'mapping', drones.get('m3e'))
    m['name'] = 'Block C'
    u = next(x for x in auth.users() if x['email'] == 'sup@x.qa')
    when = {'objective': 'mapping', 'site': None, 'date': day, 'start': '07:00'}
    rec = missions.save(u, when, {'mission': m, 'checks': [], 'verdict': 'warn'})
    other = missions.save(u, when,
                          {'mission': planner.plan(rect(100, 100), 'mapping', drones.get('mini4pro')) | {'name': 'mini'}, 'checks': [], 'verdict': 'warn'})
    assert c.get(f'/wayline/api/v1/workspaces/{WS}/waylines', headers=h).json()['data']['list'] == []   # drafts are not offered
    missions.approve(rec, u, [], 'warn', None)
    missions.approve(other, u, [], 'warn', None)                    # a DJI Fly drone: not a Pilot 2 route
    lst = c.get(f'/wayline/api/v1/workspaces/{WS}/waylines', headers=h).json()
    assert lst['code'] == 0 and lst['data']['pagination']['total'] == len(m['sorties'])
    row = lst['data']['list'][0]
    assert row['drone_model_key'] == '0-77-0' and row['payload_model_keys'] == ['1-66-0'] and row['name'].startswith('Block C')
    assert c.get(f'/wayline/api/v1/workspaces/{WS}-x/waylines', headers=h).status_code == 404
    r = c.get(f"/wayline/api/v1/workspaces/{WS}/waylines/{row['id']}/url", headers=h, follow_redirects=False)
    assert r.status_code == 302 and r.headers['location'].startswith('http://10.0.0.5:8000/pilot/files/')
    path = r.headers['location'].split('10.0.0.5:8000')[1]
    f = c.get(path)
    assert f.status_code == 200 and f.content[:2] == b'PK'
    assert c.get(path.replace('sig=', 'sig=0')).status_code == 403     # a changed link does not work


def test_pilot2_photos_land_in_a_photo_set(setup, tmp_path, monkeypatch):
    c, pw, _ = setup
    tok = _login(c, 'sup@x.qa', pw).json()['token']
    h = {'x-auth-token': tok}

    class FakeCreds:
        access_key, secret_key, session_token = 'AK', 'SK', 'TOKEN'

    class FakeProvider:
        def retrieve(self):
            return FakeCreds()
    monkeypatch.setattr(media, 'sts', lambda cfg, ws, provider=None, _orig=media.sts: _orig(cfg, ws, provider=FakeProvider()))
    sts = c.post(f'/storage/api/v1/workspaces/{WS}/sts', headers=h).json()['data']
    assert sts['provider'] == 'minio' and sts['object_key_prefix'] == WS and sts['credentials']['security_token'] == 'TOKEN'
    assert sts['endpoint'] == 'http://10.0.0.5:9000'
    assert c.post(f'/media/api/v1/workspaces/{WS}/fast-upload', headers=h, json={'fingerprint': 'f1', 'name': 'a.jpg'}).json()['code'] != 0
    from PIL import Image
    src = tmp_path / 'store.jpg'
    ex = Image.Exif()
    ex[34853] = {1: 'N', 2: (25.0, 12.0, 0.0), 3: 'E', 4: (55.0, 18.0, 0.0)}
    Image.new('RGB', (64, 48), 'gray').save(src, exif=ex)
    monkeypatch.setattr(media, '_copy', lambda cfg, key, d, name, fetch=None, _orig=media._copy:
                        _orig(cfg, key, d, name, fetch=lambda k, dest: dest.write_bytes(src.read_bytes())))
    body = {'result': 0, 'name': 'DJI_0001.JPG', 'object_key': f'{WS}/DJI_0001.JPG', 'fingerprint': 'f1',
            'ext': {'sn': '1581F5BKD225Q00A0', 'tinny_fingerprint': 't1', 'drone_model_key': '0-77-0'},
            'metadata': {'created_time': '2026-07-01T09:12:00+04:00', 'shoot_position': {'lat': 25.2, 'lng': 55.3}}}
    assert c.post(f'/media/api/v1/workspaces/{WS}/upload-callback', headers=h, json={**body, 'object_key': 'elsewhere/x.jpg'}).status_code == 400
    assert c.post(f'/media/api/v1/workspaces/{WS}/upload-callback', headers=h, json=body).json()['code'] == 0
    for _ in range(50):
        sets = media.sets()
        if sets and sets[0]['count'] == 1:
            break
        time.sleep(0.05)
    s = media.sets()[0]
    assert s['drone'] == '1581F5BKD225Q00A0' and s['day'] == '2026-07-01' and s['count'] == 1 and s['failed'] == 0
    d = analysis_api.UPLOADS / s['upload']
    assert (d / 'DJI_0001.JPG').exists() and json.loads((d / 'gps.json').read_text())['DJI_0001.JPG'] is not None
    assert c.post(f'/media/api/v1/workspaces/{WS}/files/tiny-fingerprints', headers=h, json={'tiny_fingerprints': ['t1', 't2']}).json()['data'] == {'tiny_fingerprints': ['t1']}
    assert c.post(f'/media/api/v1/workspaces/{WS}/fast-upload', headers=h, json={'fingerprint': 'f1'}).json()['code'] == 0   # already here


def test_controller_and_drone_status_from_mqtt():
    mqtt.devices.clear()
    online = {'tid': 't1', 'bid': 'b1', 'method': 'update_topo', 'timestamp': 1, 'data': {
        'domain': '2', 'type': 144, 'sub_type': 0, 'sub_devices': [{'sn': 'DRONE1', 'domain': '0', 'type': 77, 'sub_type': 0}]}}
    replies = mqtt.handle('sys/product/RC1/status', json.dumps(online))
    assert replies == [('sys/product/RC1/status_reply', {**replies[0][1], 'tid': 't1', 'bid': 'b1', 'method': 'update_topo', 'data': {'result': 0}})]
    osd = {'tid': 't2', 'bid': 'b2', 'timestamp': 2, 'data': {'latitude': 25.2001, 'longitude': 55.3002, 'elevation': 61.5, 'mode_code': 5,
                                                              'battery': {'capacity_percent': 76}, 'position_state': {'gps_number': 19, 'is_fixed': 2}}}
    assert mqtt.handle('thing/product/DRONE1/osd', json.dumps(osd)) == []
    drone = next(d for d in mqtt.snapshot() if d['sn'] == 'DRONE1')
    assert drone['online'] and drone['model'] == 'Mavic 3E' and drone['telemetry']['mode'] == 'Wayline flight'
    assert drone['telemetry']['battery'] == 76 and drone['telemetry']['satellites'] == 19 and drone['telemetry']['rtk']
    off = {**online, 'data': {**online['data'], 'sub_devices': []}}
    mqtt.handle('sys/product/RC1/status', json.dumps(off))
    assert not next(d for d in mqtt.snapshot() if d['sn'] == 'DRONE1')['online']
    ev = mqtt.handle('thing/product/RC1/events', json.dumps({'tid': 't3', 'bid': 'b3', 'method': 'hms', 'need_reply': 1, 'data': {}}))
    assert ev[0][0] == 'thing/product/RC1/events_reply' and ev[0][1]['data'] == {'result': 0}
    assert mqtt.handle('thing/product/X/osd', b'not json') == []


def test_setup_summary_never_shows_secrets(setup):
    s = config.summary()
    assert s['missing'] == [] and s['pilotUrl'] == 'http://10.0.0.5:8000/pilot/'
    assert 'LICENSE-XYZ' not in json.dumps(s) and 'secret' not in json.dumps(s).lower()
    cfg = config.load()
    cfg.pop('app_license')
    config.save(cfg)
    assert config.missing() == ['app_license']


def test_setup_writes_owner_only_settings_and_a_write_only_photo_key(tmp_path, monkeypatch):
    from djicloud import setup as dsetup
    monkeypatch.setattr(config, 'FILE', tmp_path / 'djicloud.json')
    monkeypatch.setattr(dsetup, 'SECRETS', tmp_path / '.secrets')
    monkeypatch.setattr(dsetup, 'lan_ip', lambda: '192.168.1.20')
    dsetup.files()
    cfg = config.load()
    assert cfg['public_url'] == 'http://192.168.1.20:8000' and cfg['mqtt']['host'] == 'tcp://192.168.1.20:1883'
    assert config.missing() == ['app_id', 'app_key', 'app_license']
    assert oct(config.FILE.stat().st_mode)[-3:] == '600' and oct((tmp_path / '.secrets' / 's3.json').stat().st_mode)[-3:] == '600'
    s3 = json.loads((tmp_path / '.secrets' / 's3.json').read_text())
    pilot = next(i for i in s3['identities'] if i['name'] == 'pilot')
    assert pilot['actions'] == ['Write:solguard-media'] and not any(i['name'] == 'anonymous' for i in s3['identities'])
    first = cfg['mqtt']['password']
    dsetup.files()
    assert config.load()['mqtt']['password'] == first                 # running it again keeps the passwords
    out = media.sts(config.load(), config.workspace())
    assert out['credentials']['access_key_id'] == 'solguard-pilot' and out['endpoint'] == 'http://192.168.1.20:8333'
