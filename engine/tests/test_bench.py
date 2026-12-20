"""SOLGUARD-Bench: margins of error, the task format and its quality checks, the report card."""
import json

import pytest

from bench import card, stats as S, tasks as T


def test_zero_failures_upper_bound_is_the_rule_of_three():
    assert S.zero_upper(48) == pytest.approx(0.0605, abs=1e-3)   # 0 of 48: below about 6 %
    assert S.upper(0, 48) == pytest.approx(S.zero_upper(48), abs=1e-6)
    assert S.zero_upper(300) == pytest.approx(3 / 300, rel=0.01)
    assert S.n_for_zero(0.01) == 299                             # cases needed to claim below 1 %


def test_rate_interval_is_exact_and_contains_the_rate():
    lo, hi = S.rate_interval(24, 31)
    assert lo == pytest.approx(0.589, abs=2e-3) and hi == pytest.approx(0.904, abs=2e-3)
    assert S.rate_interval(0, 10)[0] == 0.0 and S.rate_interval(10, 10)[1] == 1.0
    lo, hi = S.wilson(0.0109, 143)
    assert lo < 0.0109 < hi


def test_poisson_rate_per_hour():
    lo, hi = S.count_interval(32, 130)
    assert lo < 32 / 130 < hi
    assert S.count_interval(0, 100)[0] == 0.0


def test_bootstrap_brackets_the_mean():
    lo, hi = S.bootstrap(list(range(100)), lambda xs: sum(xs) / len(xs))
    assert lo < 49.5 < hi


def test_split_is_fixed_per_person_and_field_data_stays_field():
    assert T.assign_split('W07', 'synthetic') == T.assign_split('W07', 'synthetic')
    assert T.assign_split('W07', 'field') == 'field'
    groups = [T.assign_split(f'p{i}', 'public') for i in range(1000)]
    assert 0.25 < groups.count('test') / 1000 < 0.35


def _task(tmp_path, name='t1', group='g1', split='dev', oracle=28.1, must_fail=('empty',), m=180, kind='RAL'):
    d = tmp_path / 'niosh_limits' / name
    d.mkdir(parents=True)
    (d / 'instruction.md').write_text('What is the limit?\n')
    (d / 'input.json').write_text(json.dumps({'m_watts': m, 'kind': kind}))
    (d / 'oracle.json').write_text(json.dumps({'limit_c': oracle, 'tolerance_c': 0.1}))
    mf = ', '.join(f'"{x}"' for x in must_fail)
    (d / 'task.toml').write_text(f'id = "{name}"\nsuite = "niosh_limits"\nversion = "1.0.0"\nkind = "regression"\n'
                                 f'split = "{split}"\nsource = "synthetic"\ngroup = "{group}"\noracle_source = "NIOSH 2016"\n'
                                 f'must_fail = [{mf}]\n')
    return d


def test_good_task_has_no_problems_and_the_system_passes(tmp_path):
    _task(tmp_path, must_fail=('empty', 'fixed_300w'))
    ts = T.all_tasks(tmp_path)
    assert [r['problems'] for r in T.check(ts)] == [[]]
    assert T.run(ts, 'dev')['passed'] == 1
    assert T.run(ts, 'dev', 'empty')['passed'] == 0


def test_a_simple_system_that_passes_makes_the_task_too_weak(tmp_path):
    _task(tmp_path, m=300, oracle=24.97, must_fail=('fixed_300w',))  # at 300 W "assume 300 W" is right by luck
    probs = T.check(T.all_tasks(tmp_path))[0]['problems']
    assert any('too weak' in p for p in probs)


def test_wrong_reference_and_leaks_between_groups_are_caught(tmp_path):
    _task(tmp_path, 'a', group='W01', split='dev')
    _task(tmp_path, 'b', group='W01', split='test')
    out = T.check(T.all_tasks(tmp_path))
    assert any('both dev and test' in p for r in out for p in r['problems'])
    bad = tmp_path / 'niosh_limits' / 'a' / 'task.toml'
    bad.write_text(bad.read_text().replace('split = "dev"', 'split = "later"'))
    assert any('split must be' in p for p in T.load(bad.parent).problems)


def test_the_shipped_tasks_are_valid():
    ts = T.all_tasks()
    assert ts, 'no tasks shipped'
    assert all(not r['problems'] for r in T.check(ts))
    assert T.run(ts)['passed'] == len(ts)


def test_report_card_gives_every_safety_number_its_cases(tmp_path):
    c = card.build()
    assert c['rows'], 'no rows'
    for r in c['rows']:
        assert r['margin']['claim'], r['name']
        if r['safety'] and r['margin']['kind'] == 'zero':
            assert r['margin']['n'] > 0 and 0 < r['margin']['upper'] < 1, r['name']
    paths = card.write(c, tmp_path)
    assert all(p.exists() for p in paths)
    assert '<title>SOLGUARD report card</title>' in paths[2].read_text()


def test_engine_rules_match_the_documents():
    from bench import oracle
    r = oracle.compare()
    assert r['differences']['limits'] == 0 and r['differences']['clothing'] == 0 and r['differences']['qatar_stop'] == 0
    assert r['less_strict_than_document'] == 0  # differences may only ever be stricter (known: rest place hotter than work)


def test_always_true_rules_hold():
    from bench import properties
    r = properties.run(n=300)['properties']  # fixed 12 Nov 2026: unknown effort is now assumed very heavy, not moderate
    assert {k: v['broken'] for k, v in r.items()} == {k: 0 for k in r}


def test_full_shift_has_three_workers_of_eight_hours_and_cuts_by_the_hour():
    from bench import chain_hard as K
    d = K.draw_shift(0)
    assert len(d['workers']) == 3
    assert all(sum(m for m, _, _ in w['segments']) == K.SHIFT_MIN for w in d['workers'])
    assert all(sum(m for m, _, _ in K._cut(w['segments'], 90)) == 90 for w in d['workers'])
    assert K.draw_shift(0) == d  # same number -> same shift


def test_iso7933_referee_gets_hotter_with_heat_and_effort():
    from bench import chain_hard as K
    from chain import cases as C
    site = lambda sun: dict(sun_wbgt=sun, shade_wbgt=sun - 4, ta=22 + (sun - 20) * 1.3, rh=40.0)
    w = lambda act: C.worker(segments=[C.shift(120, 'sun', act)])
    assert K.phs_core(site(24), w('dig_shovel'), 'new') < K.phs_core(site(32), w('dig_shovel'), 'new')
    assert K.phs_core(site(30), w('hand_tool'), 'new') < K.phs_core(site(30), w('dig_shovel'), 'new')
    assert K.phs_label(38.2) == 'dangerous' and K.phs_label(37.2) == 'safe' and K.phs_label(37.8) == 'borderline'


def test_measured_heart_rate_is_replayed_and_a_gap_sends_no_reading():
    import numpy as np
    import pandas as pd
    from chain import cases as C, site as S
    w = C.worker(segments=[C.shift(5, 'sun', 'walk')])
    w['hr_real'] = np.array([101, 140, np.nan, 150, 99.6])
    r, mins = C.readings(w, pd.Timestamp('2026-11-13 12:00'), S.PLACES, np.random.default_rng(0))
    assert list(r.hr) == [101, 140, 150, 100] and len(mins) == 5

