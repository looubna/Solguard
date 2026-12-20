"""Digital Twin validation routes (engine/twinval/api.py): a site runs B1-B4 on uploaded field data (here: SYNTHETIC
files from tools/twinval, stored as a test site), results and evidence come back labelled with their data type."""
import json
import shutil
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'twinval'))
import synth_b1, synth_b2, synth_b4  # noqa: E402

from heatsim import analysis_api  # noqa: E402
from heatsim.api import app  # noqa: E402
from twinval import api as tv, b4_materials, common as C  # noqa: E402

client = TestClient(app)


@pytest.fixture
def sites(tmp_path, monkeypatch):
    root = tmp_path / 'analyses'
    root.mkdir()
    monkeypatch.setattr(analysis_api, 'ROOT', root)
    monkeypatch.setattr(tv, '_b4_session', lambda aid: tmp_path / 'b4' / aid)
    return root, tmp_path


def test_overview_lists_tests_rules_and_synthetic_suite(sites):
    root, _ = sites
    (root / 'site-x').mkdir()
    r = client.get('/analyses/site-x/twin-validation')
    assert r.status_code == 200
    o = r.json()
    assert [t['id'] for t in o['tests']] == ['b1', 'b2', 'b3', 'b4']
    assert o['tests'][2]['config']['reprojection_rule'] is True and 'B3-R' in o['tests'][2]['rules']
    assert o['approved']['date'] == '2026-11-19'
    if o['synthetic']:                                     # evidence produced by tools/twinval/run_phase3.py
        assert 'SYNTHETIC' in o['synthetic']['label'] and all(c['match'] for c in o['synthetic']['cases'])
        c = o['synthetic']['cases'][0]
        s = client.get(f"/analyses/site-x/twin-validation/synthetic/{c['test'].lower()}/{c['case']}").json()
        assert s['run']['validationType'] == 'synthetic' and s['truth'] is not None
        assert client.get(f"/analyses/site-x/twin-validation/synthetic/{c['test'].lower()}/{c['case']}/file/truth.json").status_code == 200


def test_b1_real_world_run_from_upload(sites):
    root, tmp = sites
    g = tmp / 'g1'
    synth_b1.generate(g, 'recommended_5_5')
    site = root / 'site-b1'
    site.mkdir()
    for n in ('ortho.tif', 'dsm.tif'):
        shutil.copy(g / 'product' / n, site / n)
    used = ','.join(json.loads((g / 'product' / 'product.json').read_text())['gcp_used'])
    with open(g / 'reference' / 'survey.csv', 'rb') as fh:
        r = client.post('/analyses/site-b1/twin-validation/b1', files={'survey': ('survey.csv', fh, 'text/csv')},
                        data={'vertical_datum': 'EGM96', 'gcp_used': used})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b['validationType'] == 'real-world' and b['verdict'] == 'INCONCLUSIVE'   # vertical threshold not set
    full = client.get(f"/analyses/site-b1/twin-validation/runs/b1/{b['id']}").json()
    assert full['run']['metrics']['horizontal_verdict'] == 'PASS'
    assert full['run']['dataset']['by'] == {'id': 'test', 'name': 'Test'}                 # provenance: who ran it
    names = {f['name'] for f in full['files']}
    assert {'survey.csv', 'product.json', f"{b['id']}.json", 'ortho.tif.source.txt'} <= names   # inputs kept as evidence
    assert client.get(f"/analyses/site-b1/twin-validation/runs/b1/{b['id']}/file/survey.csv").status_code == 200
    assert client.get(f"/analyses/site-b1/twin-validation/runs/b1/{b['id']}/file/..%2Fx").status_code == 404
    assert [x['id'] for x in client.get('/analyses/site-b1/twin-validation').json()['tests'][0]['runs']] == [b['id']]


def test_b2_bad_file_is_refused_and_leaves_nothing(sites):
    root, tmp = sites
    g = tmp / 'g2'
    synth_b2.generate(g, 'good')
    site = root / 'site-b2'
    site.mkdir()
    for n in ('dsm.tif', 'dtm.tif'):
        shutil.copy(g / 'product' / n, site / n)
    r = client.post('/analyses/site-b2/twin-validation/b2', files={'objects': ('objects.geojson', b'not json', 'application/json')})
    assert r.status_code == 400
    assert not (site / 'validation').exists()
    with open(g / 'reference' / 'objects.geojson', 'rb') as fh:
        r = client.post('/analyses/site-b2/twin-validation/b2', files={'objects': ('objects.geojson', fh, 'application/json')})
    assert r.status_code == 200 and r.json()['verdict'] == 'PASS'


def test_b3_needs_a_full_calibration(sites):
    root, _ = sites
    (root / 'site-b3').mkdir()
    r = client.post('/analyses/site-b3/twin-validation/b3', data={'camera': 'cam1'}, files={'marks': ('m.csv', b'id,E,N,z\n', 'text/csv')})
    assert r.status_code == 400 and 'automatic' in r.json()['detail']


def test_b4_refuses_simulated_annotations_for_a_site(sites):
    root, tmp = sites
    (root / 'site-b4').mkdir()
    assert client.post('/analyses/site-b4/twin-validation/b4').status_code == 400       # no session yet
    s = tmp / 'b4' / 'site-b4'
    synth_b4.generate(s, 'good')
    pts = b4_materials.sample_points(s / 'product', 100, C.DEFAULTS['b4']['seed'])
    (s / 'points.json').write_text(json.dumps(pts))
    synth_b4.simulate_annotators(s, 'good', pts)
    o = client.get('/analyses/site-b4/twin-validation').json()['b4']
    assert o['prepared'] and all(a['simulated'] for a in o['annotators'])
    r = client.post('/analyses/site-b4/twin-validation/b4')
    assert r.status_code == 400 and 'simulated annotators' in r.json()['detail']   # never count for a real site
    assert not (root / 'site-b4' / 'validation').exists()           # nothing kept


def test_refused_inputs_keep_nothing(sites):
    root, tmp = sites
    g = tmp / 'g6'
    synth_b1.generate(g, 'check_used')                  # a check point also given to WebODM
    site = root / 'site-r'
    site.mkdir()
    for n in ('ortho.tif', 'dsm.tif'):
        shutil.copy(g / 'product' / n, site / n)
    used = ','.join(json.loads((g / 'product' / 'product.json').read_text())['gcp_used'])
    with open(g / 'reference' / 'survey.csv', 'rb') as fh:
        r = client.post('/analyses/site-r/twin-validation/b1', files={'survey': ('survey.csv', fh, 'text/csv')}, data={'gcp_used': used})
    assert r.status_code == 400 and r.json()['detail'].startswith('inputs refused: check points used by the reconstruction')
    assert not (site / 'validation').exists()                 # not even an empty folder


def test_unknown_test_or_run_is_404(sites):
    root, _ = sites
    (root / 'site-z').mkdir()
    assert client.get('/analyses/site-z/twin-validation/runs/b9/x').status_code == 404
    assert client.get('/analyses/site-z/twin-validation/runs/b1/nope').status_code == 404
    assert client.get('/analyses/site-z/twin-validation/synthetic/b1/nope').status_code == 404


def test_test_site_runs_are_never_real_world(sites):
    root, tmp = sites
    g = tmp / 'g5'
    synth_b2.generate(g, 'good')
    site = root / 'site-t'
    (site / 'validation').mkdir(parents=True)
    (site / 'validation' / 'TEST_SITE.json').write_text(json.dumps({'purpose': 'browser upload test'}))
    for n in ('dsm.tif', 'dtm.tif'):
        shutil.copy(g / 'product' / n, site / n)
    with open(g / 'reference' / 'objects.geojson', 'rb') as fh:
        r = client.post('/analyses/site-t/twin-validation/b2', files={'objects': ('objects.geojson', fh, 'application/json')})
    assert r.status_code == 200 and r.json()['validationType'] == 'synthetic'
    assert client.get('/analyses/site-t/twin-validation').json()['testSite'] is True
