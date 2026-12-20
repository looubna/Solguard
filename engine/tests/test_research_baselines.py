"""Published methods used as baselines (bench/research_baselines.py) and the supervisor's alert load (Measures tab)."""
import pandas as pd

from bench import research_baselines as R


def _w(act, place, minutes=60):
    return {'segments': [(minutes, place, act)], 'register': {}}


HOT = dict(sun_wbgt=34.0, shade_wbgt=30.0, ta=40.2, rh=45.0)
MILD = dict(sun_wbgt=22.0, shade_wbgt=18.0, ta=24.6, rh=40.0)


def test_hong_kong_warning_follows_the_labour_department_table():
    assert R.hkhi(HOT) >= 30 and R.hkhi(MILD) < 30
    assert R.hong_kong(MILD, _w('dig_shovel', 'sun'), 'acclimatized') == 0           # no warning
    assert R.hong_kong(HOT, _w('dig_shovel', 'sun'), 'acclimatized') == 2            # heavy work outdoors: hourly rest
    assert R.hong_kong(HOT, _w('carry', 'cooled'), 'new') == 0                       # air-conditioned work


def test_hong_kong_light_work_needs_rest_only_when_not_used_to_the_heat():
    amber = dict(sun_wbgt=33.0, shade_wbgt=29.0, ta=34.5, rh=65.0)  # Amber, air below 35 C
    assert 30 <= R.hkhi(amber) < 32
    assert R.hong_kong(amber, _w('hand_tool', 'sun'), 'acclimatized') == 0          # Amber, light: no hourly rest
    assert R.hong_kong(amber, _w('hand_tool', 'sun'), 'new') == 2                   # +15 min for a worker not used to heat


def test_heat_index_uses_the_weather_service_categories():
    assert R.heat_index_nws(dict(ta=25.0, rh=40.0)) == 0
    assert R.heat_index_nws(dict(ta=35.0, rh=40.0)) == 1     # extreme caution
    assert R.heat_index_nws(dict(ta=40.0, rh=50.0)) == 2     # danger


def _row(hr, core):
    return {'measurements': {'trend': [{'hr': h, 'core': c} for h, c in zip(hr, core)]}}


def test_acgih_heart_rate_must_be_sustained_and_core_limit_depends_on_acclimatization():
    lim = 180 - R.AGE
    assert R.acgih_body(_row([lim + 5] * 4 + [100] * 10, [37.2] * 14), None, 'acclimatized') == 0   # 4 min only
    assert R.acgih_body(_row([lim + 5] * 5, [37.2] * 5), None, 'acclimatized') == 2
    assert R.acgih_body(_row([100] * 5, [38.2] * 5), None, 'acclimatized') == 0
    assert R.acgih_body(_row([100] * 5, [38.2] * 5), None, 'new') == 2


def test_psi_follows_moran_categories():
    assert R.psi_moran(_row([70, 75], [37.0, 37.1])) == 0
    assert R.psi_moran(_row([70, 150], [37.0, 37.8])) == 1   # PSI 5.2: moderate
    assert R.psi_moran(_row([70, 170], [37.0, 38.5])) == 2   # PSI 7.5: high


def test_supervisor_load_counts_alerts_per_hour_and_floods():
    from heatsim.analysis_api import _supervisor_load
    assert _supervisor_load([])['supervisorAlertsPerHour'] is None
    t0 = pd.Timestamp('2026-07-01T10:00')
    calm = [(t0 + pd.Timedelta(minutes=20 * i)).isoformat() for i in range(7)]   # 7 alerts over 2 h
    r = _supervisor_load(calm)
    assert r['supervisorAlertsPerHour'] == 3.5 and r['alertFloods'] == 0
    flood = [(t0 + pd.Timedelta(seconds=40 * i)).isoformat() for i in range(11)]  # 11 alerts in under 10 min
    assert _supervisor_load(flood)['alertFloods'] == 1
