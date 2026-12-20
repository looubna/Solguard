"""Simulated wristbands: plausible readings, inside the site, heart rate up at work and with 'strain', battery drains."""
import json

from heatsim import wristsim


def _site(tmp_path):
    f = tmp_path / 'site'
    f.mkdir()
    ring = [[-77.0, -12.0], [-76.999, -12.0], [-76.999, -11.999], [-77.0, -11.999], [-77.0, -12.0]]
    (f / 'boundary.geojson').write_text(json.dumps({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]}}))
    return f, ring


def test_simulated_readings_are_plausible_and_on_site(tmp_path):
    f, ring = _site(tmp_path)
    wristsim.set_worker(f, 'W01', True)
    wristsim.set_worker(f, 'W02', True, 'strain')
    crew = {'W01': {'id': 'W01', 'intensity': 'heavy', 'device': 'SG-1'}, 'W02': {'id': 'W02', 'intensity': 'heavy'}, 'W03': {'id': 'W03'}}
    t0 = 1_800_000_000.0
    out = []
    for k in range(60):   # 10 min of readings
        ta = 30.0
        out += [wristsim.reading(f, w, crew[w], s, t0 + k * wristsim.STEP_S, '2026-11-20T10:00:00', ta) for w, s in (('W01', 'normal'), ('W02', 'strain'))]
    w1 = [r for r in out if r['worker'] == 'SG-1']          # a registered wristband ID is what the reading carries
    w2 = [r for r in out if r['worker'] == 'W02']
    assert len(w1) == len(w2) == 60
    assert all(40 <= r['hr'] <= 210 and 30 < r['temp'] < 40 for r in out)
    assert w1[-1]['hr'] > w1[0]['hr'] + 20                   # heavy work in 30 degC raises the heart rate
    assert w2[-1]['hr'] > w1[-1]['hr'] + 10                  # the strain scenario is clearly higher
    assert w1[-1]['battery'] < w1[0]['battery']
    assert all(wristsim._inside(r['lon'], r['lat'], ring) or abs(r['lat'] + 11.9995) < 0.001 for r in out)
    assert set(wristsim.load(f)['workers']) == {'W01', 'W02'}
    assert [r['worker'] for r in wristsim.step(f, crew, '2026-11-20T10:00:10')] == ['SG-1', 'W02']   # only simulated, registered workers
    wristsim.set_worker(f, 'W01', False)
    wristsim.set_worker(f, 'W02', False)
    assert not wristsim.path(f).exists()


def test_air_temperature_from_the_live_weather(tmp_path):
    f, _ = _site(tmp_path)
    assert wristsim.air_temp(f) == 28.0
    (f / 'met_now.txt').write_text('%iy id it imin Wind RH Td press\n2026 324 8 0 6.7 83.5 25.0 98.7\n2026 324 9 0 6.7 80.0 26.5 98.7\n')
    assert wristsim.air_temp(f) == 26.5


def test_test_choices_change_only_what_the_band_sends(tmp_path):
    """Each test choice changes the readings (never a level): motion comes from real WEEE windows, emergency is the
    highest, 'unwell' presses the symptom button once, 'lost' goes silent after 2 min."""
    f, _ = _site(tmp_path)
    crew = {w: {'id': w, 'intensity': 'heavy'} for w in ('N', 'S', 'E', 'U', 'L')}
    sc = {'N': 'normal', 'S': 'strain', 'E': 'emergency', 'U': 'unwell', 'L': 'lost'}
    t0 = 1_800_000_000.0
    out = {w: [wristsim.reading(f, w, crew[w], sc[w], t0 + k * 10, 't', 30.0) for k in range(90)] for w in crew}
    assert all(r is None for r in out['L'][13:]) and all(r for r in out['L'][:12])
    assert sum(1 for r in out['U'] if r['symptom'] == 'dizzy') == 1
    last = {w: out[w][-1]['hr'] for w in ('N', 'S', 'E')}
    assert last['E'] > last['S'] > last['N']
    assert all(set(wristsim.MOVE) <= set(r) and r['acc_enmo'] is not None for r in out['N'])
    assert all('assessment' not in r and 'level' not in r for rs in out.values() for r in rs if r)   # the band sends signals only


def test_final_level_history_follows_the_risk_engine(tmp_path):
    """The level series shown on the board follows the final decision: a level raised by the risk engine (e.g. a
    symptom) appears in the history even when the heat-strain model's level stayed lower."""
    import pandas as pd
    from heatsim import analysis_api as A
    f = tmp_path / 's'
    f.mkdir()
    now = pd.Timestamp('2026-11-20T10:05:00')
    rows = [{'id': 'W1', 'signal': 'ok', 'level': 2, 'series': [{'t': '2026-11-20T10:00:00', 'level': 1}, {'t': '2026-11-20T10:05:00', 'level': 1}]}]
    A._final_history(f, rows, now)
    assert [s['level'] for s in rows[0]['series']] == [1, 2]          # 10:05: the engine's Stop and rest
    later = [{'id': 'W1', 'signal': 'ok', 'level': 0, 'series': [{'t': '2026-11-20T10:05:00', 'level': 1}, {'t': '2026-11-20T10:09:00', 'level': 0}]}]
    A._final_history(f, later, pd.Timestamp('2026-11-20T10:10:00'))
    assert [s['level'] for s in later[0]['series']] == [2, 2]        # remembered: 10:05 was level 2
