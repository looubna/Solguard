"""Automatic digital-twin quality check (engine/twinval/quality.py) on small SYNTHETIC sites built here with known
problems: holes, a wrong ground model, unknown materials, field checks. Checks the three outcomes, that missing
evidence is never reported as a failure, that only critical problems block, and that test/synthetic runs never count."""
import json

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin

from heatsim import analysis_api
from heatsim.api import app
from twinval import quality

E0, N0, RES, N = 331000.0, 2777000.0, 0.5, 200          # 100 m x 100 m site, UTM 40N


def _tif(path, a, dtype='float32', nodata=-9999.0):
    with rasterio.open(path, 'w', driver='GTiff', width=N, height=N, count=1, dtype=dtype, crs='EPSG:32640',
                       transform=from_origin(E0, N0 + N * RES, RES, RES), nodata=nodata) as d:
        d.write(np.where(np.isfinite(a), a, nodata).astype(dtype)[None] if dtype == 'float32' else a[None])


def site(tmp_path, holes=0.0, hole_at='ne', dtm=True, dtm_above=0.0, unknown=0.0, name='s'):
    f = tmp_path / name
    f.mkdir()
    yy, xx = np.mgrid[0:N, 0:N]
    ground = 20 + 0.01 * xx
    dsm = ground + np.where((abs(xx - 100) < 20) & (abs(yy - 100) < 20), 6.0, 0.0)
    if holes:
        k = int(N * np.sqrt(holes))
        r0, c0 = {'ne': (0, N - k), 'sw': (N - k, 0)}[hole_at]
        dsm[r0:r0 + k, c0:c0 + k] = np.nan
    _tif(f / 'dsm.tif', dsm)
    if dtm:
        d = ground.copy()
        if dtm_above:
            k = int(N * np.sqrt(dtm_above))
            d[N - k:, N - k:] += 3.0                                    # ground model above the surface in the south-east
        _tif(f / 'dtm.tif', d)
    m = np.full((N, N), 1, np.uint8)                                  # concrete
    if unknown:
        k = int(N * np.sqrt(unknown))
        m[:k, :k] = 10                                                 # unknown, north-west
    _tif(f / 'materials.tif', m, 'uint8', 0)
    from pyproj import Transformer
    t = Transformer.from_crs('EPSG:32640', 'EPSG:4326', always_xy=True)
    ring = [t.transform(E0 + x, N0 + y) for x, y in ((1, 1), (99, 1), (99, 99), (1, 99), (1, 1))]
    (f / 'boundary.geojson').write_text(json.dumps({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]}}))
    return f


def items(q, state=None):
    return {i['area']: i for i in q['items'] if state is None or i['state'] == state}


def test_good_twin_is_ready_and_unconfirmed_position_does_not_block(tmp_path):
    q = quality.assess(site(tmp_path))
    assert q['status'] == 'READY' and not q['blocking']
    assert items(q)['position']['state'] == 'unverified'               # missing evidence: shown, never a failure
    assert items(q)['position']['code'] == 'q.position_unconfirmed'


def test_holes_need_action_with_place_and_only_large_ones_block(tmp_path):
    q = quality.assess(site(tmp_path, holes=0.10, hole_at='ne'))
    s = items(q)['surface']
    assert q['status'] == 'ACTION_REQUIRED' and not q['blocking']
    assert s['code'] == 'q.holes' and s['where']['dir'] == 'ne' and 'north-east' in s['text']
    q = quality.assess(site(tmp_path, holes=0.40, hole_at='sw', name='big'))
    assert q['blocking'] and items(q)['surface']['code'] == 'q.holes_critical' and items(q)['surface']['where']['dir'] == 'sw'
    q = quality.assess(site(tmp_path, holes=0.02, name='tiny'))     # under 5 %: fine
    assert items(q)['surface']['state'] == 'ok'


def test_wrong_ground_model(tmp_path):
    q = quality.assess(site(tmp_path, dtm_above=0.05))
    g = items(q)['ground']
    assert g['state'] == 'action' and not g['critical'] and g['where']['dir'] == 'se'
    assert quality.assess(site(tmp_path, dtm_above=0.2, name='b'))['blocking']


def test_missing_ground_model_is_unable_to_verify_not_a_failure(tmp_path):
    q = quality.assess(site(tmp_path, dtm=False))
    assert q['status'] == 'UNABLE_TO_VERIFY' and not q['blocking']
    assert items(q)['ground']['state'] == 'unverified'


def test_unknown_materials(tmp_path):
    q = quality.assess(site(tmp_path, unknown=0.30))
    m = items(q)['materials']
    assert m['state'] == 'action' and m['where']['dir'] == 'nw' and not q['blocking']


def _run(f, test, verdict, vtype='real-world', **extra):
    d = f / 'validation' / test
    d.mkdir(parents=True, exist_ok=True)
    r = {'test': test.upper(), 'at': '2026-11-18T10:00:00+00:00', 'validationType': vtype, 'verdict': verdict,
         'dataset': {'validation_type': vtype, **extra}, 'metrics': {'horizontal_verdict': verdict}, 'rules': [],
         'measurements': [], 'config': {'tolerance_m': 0.5}}
    (d / f'{test}-{verdict}-{vtype}.json').write_text(json.dumps(r))


def test_field_checks_count_only_when_real_world(tmp_path):
    f = site(tmp_path)
    _run(f, 'b1', 'FAIL', 'synthetic')                                 # a test-site / synthetic run: ignored
    assert items(quality.assess(f))['position']['state'] == 'unverified'
    _run(f, 'b1', 'FAIL')
    q = quality.assess(f)
    assert items(q)['position']['code'] == 'q.position_failed' and q['status'] == 'ACTION_REQUIRED' and not q['blocking']


def test_cache_follows_inputs(tmp_path):
    f = site(tmp_path)
    a = quality.cached(f)
    assert quality.cached(f)['checkedAt'] == a['checkedAt']          # unchanged twin: same result, not recomputed
    import os
    import time
    time.sleep(1.1)
    os.utime(f / 'dsm.tif')
    assert quality.cached(f)['inputs'] != a['inputs']


def test_route(tmp_path, monkeypatch):
    root = tmp_path / 'analyses'
    root.mkdir()
    monkeypatch.setattr(analysis_api, 'ROOT', root)
    site(root, holes=0.1, name='site-q')
    r = TestClient(app).get('/analyses/site-q/twin-quality')
    assert r.status_code == 200 and r.json()['status'] == 'ACTION_REQUIRED'


def test_survey_area_is_the_boundary_widened(tmp_path, monkeypatch):
    from shapely.geometry import shape
    root = tmp_path / 'analyses'
    root.mkdir()
    monkeypatch.setattr(analysis_api, 'ROOT', root)
    site(root, name='site-w')
    c = TestClient(app)
    a = c.get('/analyses/site-w/survey-area', params={'margin': 0}).json()
    b = c.get('/analyses/site-w/survey-area', params={'margin': 56}).json()
    assert shape(b['geometry']).area > shape(a['geometry']).area and b['properties']['marginM'] == 56
    assert c.get('/analyses/site-w/survey-area', params={'margin': 900}).status_code == 400


def test_twin_layers_for_the_map(tmp_path, monkeypatch):
    root = tmp_path / 'analyses'
    root.mkdir()
    monkeypatch.setattr(analysis_api, 'ROOT', root)
    site(root, name='site-l')
    c = TestClient(app)
    for name in ('dsm', 'dtm', 'ndsm'):
        r = c.get(f'/analyses/site-l/twin-layer/{name}')
        assert r.status_code == 200 and r.headers['content-type'] == 'image/png'
        assert len(json.loads(r.headers['x-bounds'])) == 2 and json.loads(r.headers['x-range'])
    assert c.get('/analyses/site-l/twin-layer/ortho').status_code == 404       # this test site has no orthophoto
    assert c.get('/analyses/site-l/twin-layer/heat').status_code == 404
