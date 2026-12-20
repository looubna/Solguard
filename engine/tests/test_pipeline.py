"""Pipeline after QGIS: UMEP met file, risk (WBGT/UTCI -> zones, alerts, controls) and the dashboard API on SOLWEIG-like rasters."""
import json

import numpy as np
import pandas as pd
import pytest
import rasterio
from fastapi.testclient import TestClient
from pyproj import Transformer
from rasterio.transform import from_origin

from pipeline import met_umep, risk

LAT, LON, N = 43.0, -83.5, 80          # 80 x 80 m site, 1 m cells, UTM 17N
DAY, DOY = '2025-06-23', 174
HOURS = [{'time': f'{DAY}T{h:02d}:00', 'ta': 34.0, 'rh': 50.0, 'ghi': 800.0, 'ws': 1.0, 'pressure': 1000.0} for h in (10, 13, 16)]


def _tif(path, a, tr, crs='EPSG:32617'):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, 'w', driver='GTiff', width=a.shape[1], height=a.shape[0], count=1, dtype='float32', crs=crs, transform=tr) as d:
        d.write(a.astype(np.float32), 1)


@pytest.fixture
def site(tmp_path):
    """SOLWEIG-like analysis folder: flat open ground, a 25 x 25 m sunlit hot corner (Tmrt 72 °C), shade elsewhere (40 °C)."""
    x0, y0 = Transformer.from_crs('EPSG:4326', 'EPSG:32617', always_xy=True).transform(LON, LAT)
    tr = from_origin(round(x0), round(y0), 1, 1)
    flat = np.zeros((N, N))
    for name, a in (('dsm', flat), ('dem', flat), ('landcover', flat + 5)):
        _tif(tmp_path / 'model' / f'{name}.tif', a, tr)
    tm, sun = np.full((N, N), 40.0), np.zeros((N, N))
    tm[:25, :25], sun[:25, :25] = 72.0, 1.0
    for h in HOURS:
        stamp = f'{DOY}_{h["time"][11:13]}00'
        _tif(tmp_path / 'solweig' / f'Tmrt_2025_{stamp}D.tif', tm, tr)
        _tif(tmp_path / 'solweig' / f'Shadow_2025_{stamp}D.tif', sun, tr)
    inv = Transformer.from_crs('EPSG:32617', 'EPSG:4326', always_xy=True)
    ring = [list(inv.transform(tr.c + dx, tr.f - dy)) for dx, dy in ((0, 0), (N, 0), (N, N), (0, N), (0, 0))]
    boundary = {'type': 'Feature', 'properties': {}, 'geometry': {'type': 'Polygon', 'coordinates': [ring]}}
    return tmp_path, boundary


def test_met_file_has_umep_columns(tmp_path):
    p = met_umep.write(HOURS, tmp_path / 'met.txt')
    head, *rows = p.read_text().splitlines()
    assert len(head.split()) == len(rows[0].split()) == 24
    v = rows[1].split()
    assert v[:4] == ['2025', str(DOY), '13', '0'] and float(v[11]) == 34 and float(v[12]) == 100.0 and float(v[14]) == 800


def test_risk_finds_the_hot_corner_and_recommends_shade(site):
    folder, boundary = site
    r = risk.analyse(folder, HOURS, boundary)
    w_hot = float(risk.wbgt.wbgt_paper(np.array([72.0]), 34, 50, 1, 800.0)[0][0])   # 10 m wind brought to the globe with the hour's sunshine
    assert r['summary']['peakWbgt'] == pytest.approx(w_hot, abs=0.1) and r['summary']['category'] >= 1
    assert r['times'] == [h['time'] for h in HOURS]
    hot = max(r['zones'], key=lambda z: z['peakWbgt'])
    assert hot['category'] == r['summary']['category'] and 400 <= hot['areaM2'] <= 900
    assert {'lat', 'lng'} <= set(hot['centroid']) and hot['hoursAtRisk'] == 3
    assert r['alerts'] and r['alerts'][0]['time'] == '10:00'
    kinds = {c['kind'] for c in r['controls']}
    assert 'shade' in kinds and 'schedule' in kinds
    assert len(list((folder / 'risk').glob('WBGT_*.tif'))) == 3


def test_api_serves_the_analysis(site, monkeypatch):
    from heatsim import analysis_api
    from heatsim.api import app
    folder, boundary = site
    (folder / 'analysis.json').write_text(json.dumps({'id': 'test-site', 'name': 'Test site', 'date': DAY}))
    (folder / 'boundary.geojson').write_text(json.dumps(boundary))
    risk.save(folder, risk.analyse(folder, HOURS, boundary))
    monkeypatch.setattr(analysis_api, 'ROOT', folder.parent)
    (folder.parent / 'test-site').symlink_to(folder)
    c = TestClient(app)
    assert c.get('/health').json() == {'ok': True}
    items = {a['id']: a for a in c.get('/analyses').json()}
    assert items['test-site']['ready'] and items['test-site']['summary']['category'] >= 1
    a = c.get('/analyses/test-site').json()
    assert a['zones'] and a['times']
    png = c.get('/analyses/test-site/layer/wbgt/1300')
    assert png.status_code == 200 and png.content[:4] == b'\x89PNG'
    cards = c.get('/validation').json()
    assert {x['id'] for x in cards} >= {'v1_stephenville', 'v2_tamu_quad'} and not any('error' in x for x in cards)


def _photo(lat, lon) -> bytes:
    import io
    from PIL import Image
    im, ex = Image.new('RGB', (64, 48), (120, 110, 90)), Image.Exif()
    dms = lambda v: (int(v), int(v * 60 % 60), round(v * 3600 % 60, 4))
    ex[0x8825] = {1: 'N', 2: dms(lat), 3: 'E', 4: dms(lon)}
    b = io.BytesIO()
    im.save(b, 'JPEG', exif=ex)
    return b.getvalue()


def test_photo_upload_reads_gps_and_needs_enough_photos(tmp_path, monkeypatch):
    from heatsim import analysis_api
    from heatsim.api import app
    monkeypatch.setattr(analysis_api, 'UPLOADS', tmp_path / 'uploads')
    c = TestClient(app)
    uid = c.post('/photo-uploads').json()['uploadId']
    pts = [(46.5490, 6.5705), (46.5528, 6.5756), (46.5510, 6.5730)]
    r = c.post(f'/photo-uploads/{uid}', files=[('files', (f'IMG_{i}.JPG', _photo(*p), 'image/jpeg')) for i, p in enumerate(pts)]).json()
    assert r['count'] == 3 and r['withGps'] == 3
    assert r['extent'] == pytest.approx([6.5705, 46.5490, 6.5756, 46.5528], abs=1e-4)
    assert c.post(f'/photo-uploads/{uid}', files=[('files', ('notes.txt', b'x', 'text/plain'))]).status_code == 400
    bad = c.post('/analyses', json={'name': 'Site', 'boundary': {}, 'date': DAY, 'photoUpload': uid})
    assert bad.status_code == 400 and 'at least 5' in bad.json()['detail']


def test_station_file_must_cover_the_day():
    from heatsim import met
    csv_ = 'time,ta,rh,ghi,ws\n2017-08-03T12:00,30,40,800,2\n2017-08-03T12:10,31,40,810,2\n2017-08-04T00:00,20,60,0,1\n'
    hours = met.parse_station_csv(csv_, '2017-08-03')
    assert [h['time'] for h in hours] == ['2017-08-03T12:00', '2017-08-03T13:00']  # next day's midnight row left out
    with pytest.raises(ValueError, match='2017-08-03'):
        met.parse_station_csv(csv_, '2026-11-01')
    assert met.parse_station_csv('time,ta,rh,ghi,ws\n13:00,30,40,800,2\n', '2026-11-01')[0]['time'] == '2026-11-01T13:00'


def test_downloads_list_and_zip(site, monkeypatch):
    import io
    import zipfile
    from heatsim import analysis_api
    from heatsim.api import app
    folder, boundary = site
    (folder / 'analysis.json').write_text(json.dumps({'id': 'dl-site', 'name': 'Test site', 'date': DAY}))
    (folder / 'boundary.geojson').write_text(json.dumps(boundary))
    (folder / 'report.pdf').write_bytes(b'%PDF-1.4 test')
    risk.save(folder, risk.analyse(folder, HOURS, boundary))
    monkeypatch.setattr(analysis_api, 'ROOT', folder.parent)
    (folder.parent / 'dl-site').symlink_to(folder)
    c = TestClient(app)
    keys = {x['key'] for x in c.get('/analyses/dl-site/files').json()}
    assert {'report', 'heat', 'solweig', 'zones'} <= keys and 'ortho' not in keys
    z = zipfile.ZipFile(io.BytesIO(c.get('/analyses/dl-site/files/heat').content))
    assert len([n for n in z.namelist() if n.startswith('risk/WBGT_')]) == 3
    assert c.get('/analyses/dl-site/files/zones').text.startswith('type,name,category')
    assert c.get('/analyses/dl-site/files/report').content.startswith(b'%PDF')


def test_model_upload_checks_geotiffs(tmp_path, monkeypatch):
    import io
    from heatsim import analysis_api
    from heatsim.api import app
    monkeypatch.setattr(analysis_api, 'UPLOADS', tmp_path / 'uploads')
    x0, y0 = Transformer.from_crs('EPSG:4326', 'EPSG:32617', always_xy=True).transform(LON, LAT)
    tr = from_origin(round(x0), round(y0), 1, 1)

    def tif(bands, crs='EPSG:32617'):
        b = io.BytesIO()
        with rasterio.open(b, 'w', driver='GTiff', width=20, height=20, count=bands, dtype='uint8', crs=crs, transform=tr) as d:
            d.write(np.full((bands, 20, 20), 100, np.uint8))
        return b.getvalue()
    c = TestClient(app)
    ok = c.post('/model-uploads', files=[('files', ('result_dsm.tif', tif(1))), ('files', ('result.tif', tif(3)))])
    assert ok.status_code == 200 and not ok.json()['hasDtm']
    w, s, e, n = ok.json()['extent']
    assert abs(w - LON) < 0.01 and abs(n - LAT) < 0.01 and w < e and s < n
    no_crs = c.post('/model-uploads', files=[('files', ('dsm.tif', tif(1, None))), ('files', ('ortho.tif', tif(3)))])
    assert no_crs.status_code == 400 and 'coordinate system' in no_crs.json()['detail']
    grey = c.post('/model-uploads', files=[('files', ('dsm.tif', tif(1))), ('files', ('o.tif', tif(1)))])
    assert grey.status_code == 400 and 'RGB' in grey.json()['detail']
    assert len(list((tmp_path / 'uploads').iterdir())) == 1  # refused uploads are not kept


def test_rerun_keeps_the_station_weather(tmp_path, monkeypatch):
    from heatsim import analysis_api
    from heatsim.api import app
    monkeypatch.setattr(analysis_api, 'ROOT', tmp_path)
    seen = {}
    monkeypatch.setattr(analysis_api, '_launch', lambda jid, aid, q, user=None: seen.update(q=q))
    f = tmp_path / 'site-1'
    f.mkdir()
    station = 'time,ta,rh,ghi,ws\n2017-08-03T13:00,31,40,800,2\n'
    (f / 'analysis.json').write_text(json.dumps({'id': 'site-1', 'name': 'Site', 'date': '2017-08-03'}))
    (f / 'station.csv').write_text(station)
    c = TestClient(app)
    body = {'name': 'Site', 'boundary': {}, 'date': '2017-08-03', 'analysisId': 'site-1'}
    assert c.post('/analyses', json=body).status_code == 200
    assert seen['q'].stationCsv == station                      # e.g. "Add shade and re-run"
    assert c.post('/analyses', json={**body, 'date': '2017-08-04'}).status_code == 200
    assert seen['q'].stationCsv is None                         # another day: that file does not apply


def test_shades_added_once_and_removed(tmp_path, monkeypatch):
    from heatsim import analysis_api
    from heatsim.api import app
    monkeypatch.setattr(analysis_api, 'ROOT', tmp_path)
    runs = []
    monkeypatch.setattr(analysis_api, '_launch', lambda jid, aid, q, user=None: runs.append(q))
    f = tmp_path / 'site-1'
    f.mkdir()
    (f / 'analysis.json').write_text(json.dumps({'id': 'site-1', 'name': 'Site', 'date': DAY}))
    (f / 'boundary.geojson').write_text('{}')
    c = TestClient(app)
    sail = {'lat': 46.55, 'lng': 6.57, 'sizeM': 10, 'heightM': 4}
    assert c.post('/analyses/site-1/shades', json=sail).status_code == 200
    assert c.post('/analyses/site-1/shades', json={**sail, 'lat': 46.550005}).status_code == 400  # same spot twice
    assert c.post('/analyses/site-1/shades', json={**sail, 'lat': 46.5503}).status_code == 200
    assert c.delete('/analyses/site-1/shades/0').status_code == 200
    left = json.loads((f / 'analysis.json').read_text())['shades']
    assert [s['lat'] for s in left] == [46.5503] and len(runs) == 3   # each change re-runs
    assert c.delete('/analyses/site-1/shades/5').status_code == 404


def test_added_sail_replaces_the_shade_suggestion(site):
    folder, boundary = site
    r0 = risk.analyse(folder, HOURS, boundary)
    s = next(c for c in r0['controls'] if c['kind'] == 'shade')
    sail = {'lat': s['where']['lat'], 'lng': s['where']['lng'], 'sizeM': 10, 'heightM': 4}
    # what SOLWEIG gives with the sail: shade and a cooler ground under it (it drops out of the hot zone)
    with rasterio.open(folder / 'model' / 'dsm.tif') as d:
        r0_, c0_ = rasterio.transform.rowcol(d.transform, *Transformer.from_crs('EPSG:4326', d.crs, always_xy=True).transform(sail['lng'], sail['lat']))
    for f in (folder / 'solweig').glob('*.tif'):
        with rasterio.open(f, 'r+') as d:
            a = d.read(1)
            a[max(r0_ - 5, 0):r0_ + 5, max(c0_ - 5, 0):c0_ + 5] = 40.0 if f.name.startswith('Tmrt') else 0.0
            d.write(a, 1)
    r = risk.analyse(folder, HOURS, boundary, shades=[sail])
    shades = [c for c in r['controls'] if c['kind'] == 'shade']
    assert len(shades) == 1 and shades[0]['added'] and shades[0]['shadeIndex'] == 0   # no new sail in that zone
    assert r['summary']['actions'] == r0['summary']['actions'] - 1                      # done, not recommended
    assert shades[0]['zoneId'] == s['zoneId'] and 'under it' in shades[0]['effect']   # measured effect of the sail


def test_workers_need_consent_and_hide_measurements(tmp_path, monkeypatch):
    from heatsim import analysis_api
    from heatsim.api import app
    from worker.monitor import ectemp
    monkeypatch.setattr(analysis_api, 'ROOT', tmp_path)
    (tmp_path / 'site-1').mkdir()
    (tmp_path / 'site-1' / 'analysis.json').write_text(json.dumps({'id': 'site-1', 'name': 'Site', 'date': DAY}))
    rows = ['worker,time,hr'] + [f'W1,{DAY}T{8 + m // 60:02d}:{m % 60:02d},{150 + m // 6 % 3}' for m in range(0, 180, 5)] \
        + [f'W2,{DAY}T{8 + m // 60:02d}:{m % 60:02d},{72 + m // 6 % 3}' for m in range(0, 180, 5)]
    csv = '\n'.join(rows).encode()
    c = TestClient(app)
    assert c.post('/analyses/site-1/workers', files={'file': ('w.csv', csv)}).status_code == 400   # no consent
    r = c.post('/analyses/site-1/workers', files={'file': ('w.csv', csv)}, data={'consent': 'true'}).json()
    w = {x['id']: x for x in r['workers']}
    assert w['W1']['level'] >= 2 and 'shade' in w['W1']['action'] and w['W2']['level'] == 0  # 3 h at 150 bpm: heat strain
    assert 'measurements' not in w['W1']                                                       # supervisors: no vitals
    full = c.get('/analyses/site-1/workers', params={'detail': 'true'}).json()
    assert full['workers'][0]['measurements']['coreC'] > 38.5
    assert c.delete('/analyses/site-1/workers').status_code == 200
    assert c.get('/analyses/site-1/workers').status_code == 404
    assert ectemp(np.full(3, 72.0), np.array([0, 5, 10.0]))[-1] < 37.2
    assert 'poor_signal' in _stuck_sensor_reasons()                                            # stuck sensor: check the band


@pytest.mark.skipif(not __import__('worker.monitor', fromlist=['HEAT_MODEL']).HEAT_MODEL.exists(), reason='heat model not trained')
def test_heat_forecast_raises_level_before_the_limit():
    from worker.monitor import analyse
    rows = ['worker,time,hr,temp'] + [f'HOT,{DAY}T{13 + m // 60:02d}:{m % 60:02d},{150 + m // 6 % 3},35.5' for m in range(0, 120, 6)] \
        + [f'EASY,{DAY}T{13 + m // 60:02d}:{m % 60:02d},{80 + m // 6 % 3},34.5' for m in range(0, 120, 6)]
    r = analyse('\n'.join(rows), None, {'wbgt_hour': lambda t: 30.0, 'sun_hour': lambda t: True, 'impermeable': False})
    w = {x['id']: x for x in r['workers']}
    assert r['forecastModel'] == ['XGBoost (wristband+site)']
    assert w['HOT']['measurements']['core15C'] >= 38.0 and w['HOT']['level'] >= 1 and w['EASY']['level'] == 0
    assert w['HOT']['measurements']['psi'] >= 5        # resting HR capped at 75 even if never seen at rest
    r2 = analyse('\n'.join(rows))                       # no site data: the wristband-only version
    assert r2['forecastModel'] == ['XGBoost (wristband)']


def test_worker_without_signal_is_never_ok():
    from worker.monitor import analyse
    rows = ['worker,time,hr'] + [f'A,{DAY}T{8 + m // 60:02d}:{m % 60:02d},{72 + m // 6 % 3}' for m in range(0, 180, 6)] \
        + [f'B,{DAY}T{8 + m // 60:02d}:{m % 60:02d},{72 + m // 6 % 3}' for m in range(0, 150, 6)] + [f'C,{DAY}T08:{m:02d},{72 + m // 6 % 3}' for m in range(0, 60, 6)]
    r = analyse('\n'.join(rows))
    w = {x['id']: x for x in r['workers']}
    assert w['A']['signal'] == 'ok' and w['A']['level'] == 0
    assert w['B']['signal'] == 'lost' and w['B']['level'] >= 1 and 'heat rules' in w['B']['action']   # silent 36 min
    assert w['C']['signal'] == 'off' and w['C']['level'] == 0 and sum(r['crew']['now']) == 2          # shift over: not counted


def test_measures_report_counts_alerts_and_events(tmp_path, monkeypatch):
    from heatsim import analysis_api
    from heatsim.api import app
    monkeypatch.setattr(analysis_api, 'ROOT', tmp_path)
    (tmp_path / 'site-1').mkdir()
    (tmp_path / 'site-1' / 'analysis.json').write_text(json.dumps({'id': 'site-1', 'name': 'Site', 'date': DAY}))
    rows = ['worker,time,hr,lang'] + [f'W1,{DAY}T{8 + m // 60:02d}:{m % 60:02d},{150 + m // 6 % 3},ar' for m in range(0, 180, 5)]
    c = TestClient(app)
    w = c.post('/analyses/site-1/workers', files={'file': ('w.csv', '\n'.join(rows).encode())}, data={'consent': 'true'}).json()['workers'][0]
    assert w['lang'] == 'ar' and w['actionKey'].startswith('heat.') and w['reasonKeys'] and w['alerts'][1] >= 1
    assert c.post('/analyses/site-1/workers/events', json={'worker': 'W9', 'kind': 'done'}).status_code == 404
    assert c.post('/analyses/site-1/workers/events', json={'worker': 'W1', 'kind': 'lost'}).status_code == 400  # needs minutes
    c.post('/analyses/site-1/workers/events', json={'worker': 'W1', 'kind': 'done'})
    m = c.post('/analyses/site-1/workers/events', json={'worker': 'W1', 'kind': 'lost', 'minutes': 20}).json()
    assert m['alertsIssued']['act'] >= 1 and m['adherencePct'] == 100 and m['lostWorkMin'] == 20 and m['events'] == 2
    c.delete('/analyses/site-1/workers')
    assert not (tmp_path / 'site-1' / 'worker_events.json').exists()   # deleted with the worker data


def test_live_readings_need_key_and_update_the_crew(tmp_path, monkeypatch):
    import time as _t
    from heatsim import analysis_api
    from heatsim.api import app
    monkeypatch.setattr(analysis_api, 'ROOT', tmp_path)
    monkeypatch.setattr(analysis_api, 'LIVE_RECOMPUTE_S', 0)
    (tmp_path / 'site-1').mkdir()
    (tmp_path / 'site-1' / 'analysis.json').write_text(json.dumps({'id': 'site-1', 'name': 'Site', 'date': DAY}))
    c = TestClient(app)
    assert c.post('/analyses/site-1/live/key').status_code == 400                       # consent first
    key = c.post('/analyses/site-1/live/key', data={'consent': 'true'}).json()['key']
    assert key not in (tmp_path / 'site-1' / 'live_key.json').read_text()                # only the hash is stored
    now = pd.Timestamp.now().floor('min')
    batch = {'readings': [{'worker': 'W1', 'time': (now - pd.Timedelta(minutes=m)).isoformat(), 'hr': 80, 'temp': 34.5, 'battery': 12}
                          for m in range(30, -1, -5)]
             + [{'worker': 'W2', 'time': (now - pd.Timedelta(minutes=m)).isoformat(), 'hr': 75} for m in range(50, 19, -5)]}
    assert c.post('/analyses/site-1/live/readings', json=batch).status_code == 401       # no key
    assert c.post('/analyses/site-1/live/readings', json=batch, headers={'X-Device-Key': 'wrong'}).status_code == 401
    assert c.post('/analyses/site-1/live/readings', json=batch, headers={'X-Device-Key': key}).json() == {'accepted': 14, 'kept': 14}
    for _ in range(50):
        if (tmp_path / 'site-1' / 'workers.json').exists():
            break
        _t.sleep(0.1)
    w = {x['id']: x for x in c.get('/analyses/site-1/workers').json()['workers']}
    assert w['W1']['signal'] == 'ok' and w['W1']['battery'] == 12
    assert w['W2']['signal'] == 'lost' and w['W2']['level'] >= 1                         # silent 20 min by the clock
    assert c.get('/analyses/site-1/live').json()['active']
    c.delete('/analyses/site-1/live')
    assert not any((tmp_path / 'site-1' / n).exists() for n in ('live_key.json', 'live_readings.csv', 'workers.json'))


def test_crew_register_names_wristbands_and_shows_positions(tmp_path, monkeypatch):
    from heatsim import analysis_api
    from heatsim.api import app
    monkeypatch.setattr(analysis_api, 'ROOT', tmp_path)
    f = tmp_path / 'site-1'
    f.mkdir()
    (f / 'analysis.json').write_text(json.dumps({'id': 'site-1', 'name': 'Site', 'date': DAY}))
    c = TestClient(app)
    reg = 'id,name,trade,crew,device\nW01,Ana Ruiz,formwork,A,PWB-1079\nW02,Sami Haddad,steel,B,PWB-1080\n'
    assert c.post('/analyses/site-1/crew/import', files={'file': ('crew.csv', reg)}).status_code == 400   # consent first
    assert len(c.post('/analyses/site-1/crew/import', data={'consent': 'true'}, files={'file': ('crew.csv', reg)}).json()) == 2
    bad = c.put('/analyses/site-1/crew', json={'id': 'W03', 'name': 'Lea', 'device': 'PWB-1079', 'consent': True})
    assert bad.status_code == 400                                       # one wristband, one worker
    assert c.put('/analyses/site-1/crew', json={'id': 'W03', 'name': 'Lea Martin'}).status_code == 400   # no consent
    assert len(c.put('/analyses/site-1/crew', json={'id': 'W03', 'name': 'Lea Martin', 'consent': True}).json()) == 3
    rows = [f'PWB-1079,2025-07-01T10:{m:02d}:00,{95 + m % 5},46.5521,6.5720' for m in range(0, 30, 3)]
    csv = 'worker,time,hr,lat,lon\n' + '\n'.join(rows) + '\n'
    r = c.post('/analyses/site-1/workers', data={'consent': 'true'}, files={'file': ('w.csv', csv)}).json()
    w = r['workers'][0]
    assert w['id'] == 'W01' and w['name'] == 'Ana Ruiz' and w['trade'] == 'formwork'   # device ID mapped to the worker
    assert w['position'] == {'lat': 46.5521, 'lon': 6.572, 'at': '2025-07-01T10:27'}
    assert 'measurements' not in w                                      # supervisors: no health values
    assert {m['id'] for m in r['notConnected']} == {'W02', 'W03'}
    full = c.get('/analyses/site-1/workers?detail=true').json()['workers'][0]
    assert len(full['measurements']['trend']) == 10 and {'hr', 'core'} <= set(full['measurements']['trend'][0])
    assert len(c.delete('/analyses/site-1/crew/W03').json()) == 2


def test_register_profile_photo_and_personal_limits(tmp_path, monkeypatch):
    import io
    from PIL import Image
    from heatsim import analysis_api
    from heatsim.api import app
    monkeypatch.setattr(analysis_api, 'ROOT', tmp_path)
    f = tmp_path / 'site-1'
    f.mkdir()
    (f / 'analysis.json').write_text(json.dumps({'id': 'site-1', 'name': 'Site', 'date': DAY}))
    c = TestClient(app)
    who = {'id': 'W01', 'name': 'Ana Ruiz', 'sex': 'F', 'birthYear': 1990, 'heightCm': 165, 'weightKg': 60,
           'intensity': 'heavy', 'hrRest': 62, 'hrHigh': 100, 'consent': True}
    assert c.put('/analyses/site-1/crew', json={**who, 'hrLow': 120}).status_code == 400   # low limit above high
    assert c.put('/analyses/site-1/crew', json=who).status_code == 200
    buf = io.BytesIO()
    Image.new('RGB', (1200, 900), (200, 120, 40)).save(buf, format='JPEG')
    assert c.put('/analyses/site-1/crew/W01/photo', files={'file': ('a.jpg', buf.getvalue())}).status_code == 400  # consent
    assert c.put('/analyses/site-1/crew/W01/photo', data={'consent': 'true'}, files={'file': ('a.jpg', buf.getvalue())}).json()['photo']
    small = Image.open(io.BytesIO(c.get('/analyses/site-1/crew/W01/photo').content))
    assert max(small.size) == 320
    rows = [f'W01,2025-07-01T10:{m:02d}:00,{(90 if m < 24 else 112) + m % 2}' for m in range(0, 30, 3)]
    r = c.post('/analyses/site-1/workers', data={'consent': 'true'}, files={'file': ('w.csv', 'worker,time,hr\n' + '\n'.join(rows))}).json()
    w = r['workers'][0]
    assert w['level'] >= 1 and 'personal_limit' in w['reasonKeys']       # above the worker's own 100 bpm limit
    assert w['photo'] and w['intensity'] == 'heavy' and 'birthYear' not in w and 'hrRest' not in w   # supervisors: no health data
    assert c.get('/analyses/site-1/crew').json()[0]['hrRest'] == 62    # register page: everything


def test_morning_run_at_the_chosen_time(tmp_path, monkeypatch):
    import datetime as dt
    from heatsim import analysis_api
    from heatsim.api import app
    monkeypatch.setattr(analysis_api, 'ROOT', tmp_path)
    runs = []
    monkeypatch.setattr(analysis_api, '_launch', lambda jid, aid, q, user=None: runs.append(q))
    f = tmp_path / 'site-1'
    (f / 'risk').mkdir(parents=True)
    (f / 'risk' / 'result.json').write_text('{}')
    (f / 'boundary.geojson').write_text('{}')
    (f / 'analysis.json').write_text(json.dumps({'id': 'site-1', 'name': 'Site', 'date': DAY, 'heatSeconds': 200}))
    c = TestClient(app)
    assert c.put('/analyses/site-1/daily', json={'at': '25:00'}).status_code == 422
    r = c.put('/analyses/site-1/daily', json={'at': '05:30'}).json()
    assert r == {'dailyAt': '05:30', 'seconds': 200, 'basis': 'this site'}
    m = analysis_api._meta(f)
    assert not analysis_api._due(m, dt.datetime(2026, 11, 2, 5, 29))
    assert analysis_api._due(m, dt.datetime(2026, 11, 2, 5, 30))
    assert not analysis_api._due({**m, 'dailyDone': '2026-11-02'}, dt.datetime(2026, 11, 2, 9, 0))   # once a day
    assert c.get('/run-estimate').json()['basis'] == 'other sites'
    analysis_api._morning_run(f, {**analysis_api._meta(f), 'shades': [{'lat': 1, 'lng': 2, 'sizeM': 6, 'heightM': 4}]}, '2026-11-02')
    q = runs[-1]
    assert q.analysisId == 'site-1-forecast' and q.fromSite == 'site-1' and q.date == '2026-11-02'   # companion entry
    assert analysis_api._meta(tmp_path / 'site-1-forecast')['shades'][0]['sizeM'] == 6                # same shade sails
    assert analysis_api._meta(f)['date'] == DAY and analysis_api._meta(f)['dailyDone'] == '2026-11-02'  # site untouched
    assert c.put('/analyses/site-1/daily', json={'at': None}).json()['dailyAt'] is None
    assert not analysis_api._due(analysis_api._meta(f), dt.datetime(2026, 11, 3, 6, 0))


def test_stations_stream_combine_and_feed_the_morning_run(tmp_path, monkeypatch):
    import datetime as dt
    from heatsim import analysis_api, met
    from heatsim.api import app
    monkeypatch.setattr(analysis_api, 'ROOT', tmp_path)
    runs = []
    monkeypatch.setattr(analysis_api, '_launch', lambda jid, aid, q, user=None: runs.append(q))
    f = tmp_path / 'site-1'
    (f / 'risk').mkdir(parents=True)
    (f / 'risk' / 'result.json').write_text('{}')
    (f / 'boundary.geojson').write_text('{}')
    (f / 'analysis.json').write_text(json.dumps({'id': 'site-1', 'name': 'Site', 'date': DAY, 'dailyAt': '05:00'}))
    c = TestClient(app)
    assert c.get('/analyses/site-1/stations').json()['stations'] == []
    north = c.post('/analyses/site-1/stations', json={'name': 'North gate'}).json()
    south = c.post('/analyses/site-1/stations', json={'name': 'South yard'}).json()
    assert (north['id'], south['id']) == ('s1', 's2') and north['link'] == f"/s/{north['key']}" and len(north['key']) == 10
    today = dt.date.today().isoformat()
    with c.websocket_connect('/analyses/site-1/stations/live') as feed:
        with c.websocket_connect('/analyses/site-1/stations/s1/stream') as ws:       # the north station streams
            ws.send_json({'key': 'wrong'})
            assert 'error' in ws.receive_json()
        with c.websocket_connect('/analyses/site-1/stations/s1/stream') as ws:
            ws.send_json({'key': north['key']})
            assert ws.receive_json() == {'ok': True, 'station': 'North gate'}
            for m in range(0, 60, 10):
                ws.send_json({'time': f'{today}T06:{m:02d}:00', 'ta': 24, 'rh': 50})
                assert ws.receive_json() == {'accepted': 1}
            ws.send_json({'time': 'not a time', 'ta': 24, 'rh': 50})
            assert 'error' in ws.receive_json()
        live = feed.receive_json()
        assert live['type'] == 'readings' and live['station'] == 's1' and live['via'] == 'websocket' and live['rows'][0]['ta'] == 24
    rows = [{'time': f'{today}T06:{m:02d}:00', 'ta': 27, 'rh': 40, 'ghi': 600} for m in range(0, 60, 10)]   # south: HTTP, in the sun
    assert c.post('/analyses/site-1/stations/s2/readings', json={'readings': rows}, headers={'X-Device-Key': north['key']}).status_code == 401
    assert c.post('/analyses/site-1/stations/s2/readings', json={'readings': rows}, headers={'X-Device-Key': south['key']}).json() == {'accepted': 6}
    st = c.get('/analyses/site-1/stations').json()
    assert [x['readings'] for x in st['stations']] == [6, 6]
    assert st['warningHours'] == 2 and st['warnings'][0]['warmer'] == 'South yard' and st['warnings'][0]['spreadC'] == 3.0
    hours = met.parse_station_csv(analysis_api._station_csv(f, today, pd.Timestamp(f'{today}T09:00')), today)
    assert hours[-1]['ta'] == 25.5 and hours[-1]['ghi'] == 600                     # average of the two; sun from the one that measures it
    st = c.put('/analyses/site-1/stations/s2', json={'use': False}).json()       # the sunny one is left out
    assert not st['warnings']
    hours = met.parse_station_csv(analysis_api._station_csv(f, today, pd.Timestamp(f'{today}T09:00')), today)
    assert hours[-1]['ta'] == 24 and hours[-1]['ghi'] is None
    assert not analysis_api._station_csv(f, today, pd.Timestamp(f'{today}T06:30'))  # the hour in progress is not used
    analysis_api._morning_run(f, analysis_api._meta(f), today, now=pd.Timestamp(f'{today}T08:02'))
    assert runs[-1].analysisId == 'site-1-forecast' and runs[-1].stationCsv
    m = analysis_api._meta(f)
    later = dt.datetime.now().replace(hour=10, minute=6)
    meta_fc = analysis_api._meta(tmp_path / 'site-1-forecast')
    (tmp_path / 'site-1-forecast' / 'analysis.json').write_text(json.dumps({**meta_fc, 'updatedAt': f'{today}T09:05'}))
    assert analysis_api._update_due(f, m, later)
    assert not analysis_api._update_due(f, m, later.replace(hour=9))
    assert not analysis_api._update_due(f, m, later.replace(hour=20))
    c.put('/analyses/site-1/stations', json={'hourly': False})
    assert not analysis_api._update_due(f, m, later)
    # the short link: what station platforms send (JSON with other names, Weather Underground / Ecowitt query, WebSocket)
    code = north['key']
    assert c.get(f'/s/{code}').json()['ok'] and c.get('/s/NOTACODE00').status_code == 404
    assert c.post(f'/s/{code}', json={'temperature': 25, 'humidity': 48, 'time': f'{today}T11:00:00'}).json() == {'accepted': 1}
    assert c.get(f'/s/{code}', params={'tempf': 86, 'humidity': 40, 'windspeedmph': 10, 'dateutc': 'now'}).json() == {'accepted': 1}
    wu = pd.read_csv(f / 'station_live.csv').query("station == 's1' and rh == 40").iloc[-1]
    assert round(wu.ta, 1) == 30.0 and round(wu.ws, 2) == 4.47                    # °F and mph converted
    with c.websocket_connect(f'/s/{code}') as ws:
        assert ws.receive_json() == {'ok': True}
        ws.send_json({'ta': 26, 'rh': 45})
        assert ws.receive_json() == {'accepted': 1}
    assert c.post(f'/s/{code}', json={'humidity': 40}).status_code == 400            # no temperature
    log = c.get('/analyses/site-1/stations/log?limit=5').json()
    assert len(log) == 5 and log[0]['time'] >= log[-1]['time'] and {x['via'] for x in log} <= {'link', 'websocket', 'http'}
    assert all(x['received'] and x['name'] in ('North gate', 'South yard') for x in log)
    st = c.delete('/analyses/site-1/stations/s1').json()
    assert [x['id'] for x in st['stations']] == ['s2'] and set(pd.read_csv(f / 'station_live.csv').station) == {'s2'}


def test_gateway_only_passes_station_links(tmp_path, monkeypatch):
    from heatsim import analysis_api, station_gateway
    from heatsim.api import app
    gw = TestClient(station_gateway.app)
    for path in ('/analyses', '/analyses/site-1/workers?detail=true', '/docs', '/openapi.json', '/analyses/site-1/stations'):
        assert gw.get(path).status_code == 404                       # the dashboard and workers' data stay private
    assert gw.get('/s/../analyses').status_code == 404
    monkeypatch.setattr(analysis_api, 'ROOT', tmp_path)
    monkeypatch.setenv('HEATSIM_PUBLIC_URL', 'https://abc.trycloudflare.com/')
    f = tmp_path / 'site-1'
    f.mkdir()
    (f / 'analysis.json').write_text(json.dumps({'id': 'site-1', 'name': 'Site', 'date': DAY}))
    a = TestClient(app).post('/analyses/site-1/stations', json={'name': 'North'}).json()
    assert a['url'] == f"https://abc.trycloudflare.com/s/{a['key']}"


def test_public_station_readings_are_pulled_once(tmp_path, monkeypatch):
    import datetime as dt
    import httpx
    from heatsim import analysis_api
    monkeypatch.setattr(analysis_api, 'ROOT', tmp_path)
    f = tmp_path / 'site-1'
    f.mkdir()
    day = (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=1)).strftime('%d.%m.%Y')  # recent: older readings are not kept
    csv = ('station_abbr;reference_timestamp;tre200s0;ure200s0;gre000z0;fu3010z0\n'
           f'PUY;{day} 20:20;6.5;67;1;13.7\nPUY;{day} 20:30;6.6;67.3;;15.1\n')
    monkeypatch.setattr(httpx, 'get', lambda url, timeout=0: httpx.Response(200, text=csv, request=httpx.Request('GET', url)))
    s = {'id': 's1', 'source': 'meteoswiss', 'ref': 'PUY', 'name': 'Pully'}
    analysis_api._save_stations(f, {'hourly': True, 'stations': [{**s, 'hash': None, 'created': '2026-11-01T00:00:00', 'use': True}]})
    assert analysis_api._pull_public(f, s) == 2
    assert analysis_api._pull_public(f, s) == 0                                  # only new readings
    d = pd.read_csv(f / 'station_live.csv')
    utc = pd.to_datetime(f'{day} 20:30', format='%d.%m.%Y %H:%M', utc=True).tz_convert(dt.datetime.now().astimezone().tzinfo).tz_localize(None)
    assert pd.Timestamp(d.time.iloc[-1]) == utc and round(d.ws.iloc[-1], 2) == 4.19 and pd.isna(d.ghi.iloc[-1])  # UTC -> local, km/h -> m/s


def test_live_zones_and_alerts_follow_the_live_map():
    from rasterio.transform import from_origin
    from pipeline import nowcast
    w = np.full((60, 60), 22.0, np.float32)
    w[:25, :25] = 28.5                                    # a hot corner now: NIOSH category 2
    open_ = np.ones_like(w, bool)
    zones, alerts = nowcast.live_zones(w, open_, from_origin(500000, 4500000, 1, 1), 'EPSG:32617', '14:20')
    assert len(zones) == 1 and zones[0]['category'] == 2 and 500 <= zones[0]['areaM2'] <= 700 and zones[0]['peakTime'] == '14:20'
    assert alerts == [{'time': '14:20', 'category': 2, 'zones': ['Zone A'], 'zoneIds': [0], 'wbgt': 28.5,
                       'action': alerts[0]['action']}] and alerts[0]['action'].startswith('Moderate work: ')
    assert nowcast.live_zones(np.full((60, 60), 22.0, np.float32), open_, from_origin(500000, 4500000, 1, 1), 'EPSG:32617', '14:20') == ([], [])


def _stuck_sensor_reasons():
    from worker.monitor import analyse
    rows = ['worker,time,hr'] + [f'S,{DAY}T{8 + m // 60:02d}:{m % 60:02d},150' for m in range(0, 120, 6)]  # 150 for 2 h: stuck
    return analyse('\n'.join(rows))['workers'][0]['reasonKeys']


def test_wbgt_uses_the_wind_at_globe_height_not_10_m():
    from heatsim import wbgt
    assert wbgt.stability(900, 1.5) == 'A' and wbgt.stability(0, 1.0) == 'F' and wbgt.stability(None, 3) == 'D'
    assert float(wbgt.wind_at(4.0, 800)) == pytest.approx(4.0 * (1.1 / 10) ** 0.15)     # sunny, 4 m/s: class B
    calm_10m = float(wbgt.wbgt_paper(np.array([65.0]), 30, 50, 3.0, 800)[0][0])
    as_given = 0.7 * float(wbgt.stull_tw(30, 50)) + 0.2 * float(wbgt.globe_from_tmrt(65.0, 30, 3.0)) + 0.1 * 30
    assert calm_10m > as_given                                                           # weaker wind at 1.1 m: hotter globe


def test_twl_map_only_under_abu_dhabi_rules(site):
    folder, boundary = site
    r = risk.analyse(folder, HOURS, boundary)
    assert not list((folder / 'risk').glob('TWL_*.tif')) and 'twlMap' not in r          # no TWL rules: no TWL map
    (folder / 'heat_rules.json').write_text(json.dumps({'country': 'abu_dhabi'}))
    r = risk.analyse(folder, HOURS, boundary)
    tifs = sorted((folder / 'risk').glob('TWL_*.tif'))
    assert len(tifs) == 3 and r['twlMap']['clothing'] == 'work_clothes' and r['hours'][0]['twlMin'] is not None
    with rasterio.open(tifs[0]) as s:
        a = s.read(1)
    assert np.isfinite(a).any() and 50 < np.nanmin(a) < np.nanmax(a) < 400


def test_new_worker_code_and_wristband_must_be_unique(tmp_path, monkeypatch):
    """A new registration never replaces a worker; a code or wristband ID names one worker only (capitals ignored)."""
    from fastapi.testclient import TestClient
    import heatsim.analysis_api as A
    from heatsim.api import app
    monkeypatch.setattr(A, 'ROOT', tmp_path)
    (tmp_path / 'site-1').mkdir()
    (tmp_path / 'site-1' / 'analysis.json').write_text(json.dumps({'id': 'site-1', 'name': 'Site', 'date': DAY}))
    c = TestClient(app)
    assert c.put('/analyses/site-1/crew?new=true', json={'id': 'W01', 'name': 'Ana', 'device': 'SG-1', 'consent': True}).status_code == 200
    assert c.put('/analyses/site-1/crew?new=true', json={'id': 'w01', 'name': 'Luis', 'consent': True}).status_code == 400
    assert c.put('/analyses/site-1/crew?new=true', json={'id': 'W02', 'name': 'Luis', 'device': 'sg-1', 'consent': True}).status_code == 400
    assert c.put('/analyses/site-1/crew?new=true', json={'id': 'SG-1', 'name': 'Luis', 'consent': True}).status_code == 400
    assert c.put('/analyses/site-1/crew', json={'id': 'W01', 'name': 'Ana M.', 'device': 'SG-1', 'consent': True}).status_code == 200   # editing is fine
