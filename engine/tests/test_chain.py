"""Agents 1-4 together through the real dashboard path (chain/eval_chain.py): one heat hazard, the effort pair and
the supervisor's view. The full set runs with `python -m chain.lifecycle evaluate`."""
import pytest

from chain import cases as C, eval_chain as E


@pytest.fixture
def env():
    with E.Env() as e:
        yield e


def _case(name):
    return next(c for c in C.cases() if c['name'].startswith(name))


def test_new_worker_in_the_sun_is_stopped_with_the_strict_limit(env):
    out = E.run_case(env, _case('new worker digging 3 h'), 'chain-t1')
    s = E.summary(out['medical']['W01'])
    assert s['level'] >= 2 and s['limit'] == 'RAL' and 'over_acclimatization_step' in s['factors'] and s['what'] != 'normal'
    assert E.privacy(out['supervisor']['W01']) == []


def test_heavier_effort_needs_more_rest(env):
    out = E.run_case(env, _case('heavy digging vs light'), 'chain-t2')
    heavy, light = E.summary(out['medical']['W01']), E.summary(out['medical']['W02'])
    assert heavy['watts'] > light['watts'] and heavy['rest_required'] >= light['rest_required']


def test_camera_gives_the_position_when_the_gps_is_lost(env):
    out = E.run_case(env, _case('GPS lost beside steel'), 'chain-t3')
    s = E.summary(out['medical']['W01'])
    assert s['position_source'] == 'camera' and s['wbgt'] == 31.0 and s['what'] != 'normal'


def test_no_position_on_a_hot_site_means_find_the_worker(env):
    out = E.run_case(env, _case('inside the building, GPS lost, nothing sees'), 'chain-t4')
    s = E.summary(out['medical']['W01'])
    assert s['level'] == 1 and s['what'] == 'find_worker' and 'position_unknown_in_heat' in s['factors']
    cool = E.summary(E.run_case(env, _case('inside, GPS lost, cool day'), 'chain-t5')['medical']['W01'])
    assert cool['level'] == 0 and cool['what'] == 'normal'


def test_generated_site_weather_is_the_same_every_hour(tmp_path):
    """A case's answer must not depend on the clock time the test runs at (the days are built around 'now')."""
    import json
    from chain import site as S
    S.build(tmp_path, '2026-07-10', sun_wbgt=31.0, shade_wbgt=27.0, ta=36.0, rh=40.0)
    hours = json.loads((tmp_path / 'risk' / 'result.json').read_text())['hours']
    assert len({(h['ta'], h['rh'], h['ghi'], h['ws']) for h in hours}) == 1


def test_unseen_work_never_takes_the_effort_of_rest():
    from heatsim.analysis_api import _working_m
    rest = [{'time': 't', 'w': 150, 'activity': 'idle'}]
    seen_resting = {'metabolicW': 184, 'activity': 'idle', 'class': 'light'}
    assert _working_m(seen_resting, rest, {'intensity': 'heavy'}) == 415     # the trade's typical rate
    assert _working_m(seen_resting, rest, {}) == 520                          # else very heavy (effort unknown)
    assert _working_m({'metabolicW': 300, 'activity': 'walk'}, [{'w': 300, 'activity': 'walk'}], {}) == 300
