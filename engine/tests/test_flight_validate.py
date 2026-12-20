"""Test A1: the independent mission check (flight/validate.py) on real recorded ArduCopter SITL flights.

Fixtures (engine/tests/fixtures/a1/, made by tools/a1/fixtures.py, values unchanged, fewer message types):
  fix_a    the A1 mission flown with the candidate exporter fix A (camera spacing = real photo-point spacing)
  current  the A1 mission flown with SOLGUARD's current exporter
Negative tests corrupt a copy of fix_a in one way each; the check must fail that one way and name the cause.
These are recorded simulator data, not mocks of a successful flight. The live run itself is tools/a1/run_a1.py.
"""
import copy
import json
import shutil
from pathlib import Path

import pytest

from flight import flightlog, validate

FIX = Path(__file__).parent / 'fixtures' / 'a1'


def load(name: str) -> dict:
    d = FIX / name
    return {'mission': json.loads((d / 'approved_mission.json').read_text())['mission'],
            'sent': json.loads((d / 'sent.json').read_text()), 'readback': json.loads((d / 'readback.json').read_text()),
            'tlog': flightlog.read_tlog(d / 'telemetry.tlog'), 'bin_': flightlog.read_bin(d / 'onboard.BIN')}


@pytest.fixture(scope='module')
def base():
    return load('fix_a')


def run(f: dict) -> dict:
    return validate.validate(f['mission'], 0, sent=f['sent'], readback=f['readback'], tlog=f['tlog'], bin_=f['bin_'])


def status(v: dict) -> dict:
    return {c['id']: c['status'] for c in v['checks']}


def cause(v: dict, cid: str) -> str:
    return next(c['cause'] or '' for c in v['checks'] if c['id'] == cid)


def only_fails(v: dict) -> set:
    return {c['id'] for c in v['checks'] if c['acceptance'] and c['status'] != 'PASS'}


# ---------------------------------------------------------------- positive

def test_recorded_flight_with_fix_a_passes_every_acceptance_check(base):
    v = run(base)
    assert v['overall'] == 'PASS', [c for c in v['checks'] if c['status'] != 'PASS']
    assert v['counts']['reachedWaypoints'] == v['counts']['plannedWaypoints'] == 40
    assert v['counts']['matchedTriggers'] == 40 and v['counts']['extraTriggers'] == 0
    assert v['deviation']['triggers']['max'] <= 2.0
    assert base['tlog']['ok'] and base['bin_']['ok'] and len(base['bin_']['triggers']) == len(base['tlog']['triggers']) == 40


def test_recorded_flight_with_the_current_exporter_fails_for_the_known_causes():
    v = run(load('current'))
    assert v['overall'] == 'FAIL'
    assert only_fails(v) == {'upload.matches', 'cam.match', 'cam.unexpected', 'cam.position'}
    assert 'camera every 22.8 m but the approved photo points are 21.77 m apart' in cause(v, 'upload.matches')
    assert v['deviation']['triggers']['max'] > 10


# ---------------------------------------------------------------- negative: one fault each

def test_missing_waypoint_on_the_drone(base):
    f = copy.deepcopy(base)
    wp = [i for i, it in enumerate(f['readback']) if it['command'] == 16 and it['seq'] > 0]
    del f['readback'][wp[5]]
    v = run(f)
    assert status(v)['upload.matches'] == 'FAIL' and '39 waypoints on the drone, 40 approved' in cause(v, 'upload.matches')
    assert v['overall'] == 'FAIL'


def test_waypoint_not_reached(base):
    f = copy.deepcopy(base)
    target = next(it['seq'] for it in f['readback'] if it['command'] == 16 and it['seq'] > 0)   # waypoint 1
    f['tlog']['reached'] = [r for r in f['tlog']['reached'] if r['seq'] != target]
    v = run(f)
    assert status(v)['wp.complete'] == 'FAIL' and 'waypoint 1' in cause(v, 'wp.complete')
    assert only_fails(v) == {'wp.complete'}


def test_missing_camera_trigger(base):
    f = copy.deepcopy(base)
    del f['bin_']['triggers'][7]
    v = run(f)
    assert status(v)['cam.match'] == 'FAIL' and 'photo 8' in cause(v, 'cam.match')
    assert only_fails(v) == {'cam.match'}


def test_unexpected_camera_trigger(base):
    f = copy.deepcopy(base)
    t = dict(f['bin_']['triggers'][3])
    t['lat'] += 0.0002                     # about 22 m north, between two lines: no photo was planned there
    f['bin_']['triggers'].insert(4, t)
    v = run(f)
    assert status(v)['cam.unexpected'] == 'FAIL' and 'trigger 5' in cause(v, 'cam.unexpected')
    assert only_fails(v) == {'cam.unexpected'}


def test_mission_interrupted_before_completion(base):
    f = copy.deepcopy(base)
    cut_t = f['tlog']['reached'][len(f['tlog']['reached']) // 2]['t']   # telemetry stops half way, still armed
    tl = f['tlog']
    tl['reached'] = [r for r in tl['reached'] if r['t'] <= cut_t]
    tl['track'] = [p for p in tl['track'] if p[0] <= cut_t]
    tl['armed'] = [a for a in tl['armed'] if a['t'] <= cut_t]
    tl['modes'] = [m for m in tl['modes'] if m['t'] <= cut_t]
    tl['commands'] = [c for c in tl['commands'] if c['t'] <= cut_t]
    tl['landed'] = False
    b = f['bin_']
    cut_b = b['triggers'][len(b['triggers']) // 2]['t']
    for k in ('triggers', 'track', 'armed', 'modes', 'commands'):
        b[k] = [x for x in b[k] if (x[0] if isinstance(x, list) else x['t']) <= cut_b]
    b['landed'] = False
    v = run(f)
    s = status(v)
    assert s['mission.complete'] == 'FAIL' and 'no landing recorded' in cause(v, 'mission.complete')
    assert s['wp.complete'] == 'FAIL' and s['cam.match'] == 'FAIL'


def test_uploaded_mission_differs_from_the_approved_one(base):
    f = copy.deepcopy(base)
    it = next(it for it in f['readback'] if it['command'] == 16 and it['seq'] > 3)
    it['x'] += 450                          # 4.5e-5 degrees north, about 5 m
    v = run(f)
    assert status(v)['upload.matches'] == 'FAIL' and f"item {it['seq']}" in cause(v, 'upload.matches')
    assert status(v)['upload.unchanged'] == 'FAIL' and 'position changed' in cause(v, 'upload.unchanged')


def test_camera_spacing_changed_on_the_drone(base):
    f = copy.deepcopy(base)
    it = next(it for it in f['readback'] if it['command'] == 206 and it['params'][0] > 0)
    it['params'][0] = 30.0
    v = run(f)
    assert status(v)['upload.matches'] == 'FAIL' and 'camera every 30.0 m' in cause(v, 'upload.matches')
    assert status(v)['upload.unchanged'] == 'FAIL'


def test_upload_refused():
    f = load('fix_a')
    v = validate.validate(f['mission'], 0, sent=None, readback=None, tlog=None, bin_=None, upload_error='The drone refused the mission (code 13).')
    assert status(v)['upload.accepted'] == 'FAIL' and 'code 13' in cause(v, 'upload.accepted')
    assert v['overall'] == 'FAIL' and v['counts']['unverified'] >= 5   # nothing about the flight can be claimed


@pytest.mark.parametrize('bad', ['empty', 'garbage', 'truncated'])
def test_invalid_or_incomplete_flight_log(base, tmp_path, bad):
    tl = tmp_path / 'telemetry.tlog'
    bn = tmp_path / 'onboard.BIN'
    src_t, src_b = FIX / 'fix_a' / 'telemetry.tlog', FIX / 'fix_a' / 'onboard.BIN'
    if bad == 'empty':
        tl.write_bytes(b'')
        bn.write_bytes(b'')
    elif bad == 'garbage':
        tl.write_bytes(bytes(range(256)) * 50)
        bn.write_bytes(b'not a flight log' * 100)
    else:   # the first 30 % of each file: the flight stops being recorded part way
        tl.write_bytes(src_t.read_bytes()[: src_t.stat().st_size * 30 // 100])
        shutil.copy(src_b, bn)
        bn.write_bytes(bn.read_bytes()[: bn.stat().st_size * 30 // 100])
    f = {**base, 'tlog': flightlog.read_tlog(tl), 'bin_': flightlog.read_bin(bn)}
    v = run(f)
    s = status(v)
    assert v['overall'] == 'FAIL'
    if bad in ('empty', 'garbage'):
        assert s['log.valid'] == 'FAIL' and 'log' in cause(v, 'log.valid')
        assert s['cam.match'] == 'UNVERIFIED' and s['wp.complete'] == 'UNVERIFIED'   # never a pass without evidence
    else:   # cut short: what is there is read, the log is called incomplete and the flight is not complete
        assert s['log.valid'] == 'FAIL' and 'cut short' in cause(v, 'log.valid')
        assert s['mission.complete'] == 'FAIL' and s['cam.match'] == 'FAIL' and s['wp.complete'] in ('FAIL', 'UNVERIFIED')


def test_independence_the_validator_does_not_use_the_planner_or_the_exporter():
    src = (Path(validate.__file__)).read_text()
    for mod in ('planner', 'export', 'link', 'missions'):
        assert f'import {mod}' not in src and f'from .{mod}' not in src and f'from flight.{mod}' not in src


def test_a_log_cut_inside_a_format_record_does_not_stop_the_engine(tmp_path):
    """pymavlink's C indexer calls exit() on such a file; the reader trims it and parses in a child process."""
    src = FIX / 'fix_a' / 'onboard.BIN'
    bn = tmp_path / 'onboard.BIN'
    bn.write_bytes(src.read_bytes()[:9497])          # cut inside a format (FMT) record
    assert flightlog.complete_length(bn.read_bytes()) == 9434
    b = flightlog.read_bin(bn)                       # this process is still alive to check the answer
    assert b['ok'] is False and b['truncated'] is True and 'no record' in b['error']


def test_routes_list_check_and_read_a_landed_simulator_flight(tmp_path, monkeypatch):
    """Dashboard path: the recorded flight sits where the live link writes it; the supervisor asks for the check."""
    from fastapi.testclient import TestClient

    from flight import link, missions
    from heatsim.api import app
    rec = json.loads((FIX / 'fix_a' / 'approved_mission.json').read_text())
    rec['createdBy'] = {'id': 'test', 'name': 'Test'}
    monkeypatch.setattr(missions, 'DIR', tmp_path / 'missions')
    monkeypatch.setattr(link, 'FLIGHTS', tmp_path / 'missions' / 'flights')
    from flight import api as fapi, sitl
    monkeypatch.setattr(fapi.db, 'DATA', tmp_path)          # no simulator logs of this computer
    monkeypatch.setattr(sitl, 'RUN', tmp_path / 'sitl-run')
    (tmp_path / 'missions').mkdir()
    (tmp_path / 'missions' / f"{rec['id']}.json").write_text(json.dumps(rec))
    info = json.loads((FIX / 'fix_a' / 'flight.json').read_text())
    d = tmp_path / 'missions' / 'flights' / rec['id'] / info['id']
    shutil.copytree(FIX / 'fix_a', d)
    c = TestClient(app)
    fl = c.get(f"/flight/missions/{rec['id']}/flights").json()
    assert [f['id'] for f in fl] == [info['id']] and fl[0]['state'] == 'uploaded' and fl[0]['check'] is None
    r = c.post(f"/flight/missions/{rec['id']}/flights/{info['id']}/validate").json()
    assert r['state'] == 'validated' and r['result']['overall'] == 'PASS' and r['result']['simulated'] is True
    assert len(r['result']['track']) > 50 and r['result']['triggers'][0]['devM'] is not None
    got = c.get(f"/flight/missions/{rec['id']}/flights/{info['id']}").json()
    assert got['check']['counts']['matchedTriggers'] == 40
    assert c.get(f"/flight/missions/{rec['id']}/flights/../../etc").status_code == 404
    assert c.post(f"/flight/missions/{rec['id']}/flights/20990101T000000-b1/validate").status_code == 404
