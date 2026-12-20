"""Working time only: the site's shift and the midday break the supervisor confirms (nothing read, kept or shown
outside it, except the worker's own "I feel unwell")."""
import datetime as dt

import pandas as pd
import pytest

from chain import cases as C, eval_chain as E
from heatsim import clock, workrest


def test_full_day_is_the_shift_less_the_midday_break():
    r = workrest.site_rules({'country': 'uae', 'shift': {'start': '06:00', 'end': '17:00'}})
    assert workrest.full_day_min(r, dt.date(2026, 7, 10)) == 11 * 60 - 150     # ban 12:30-15:00 in July
    assert workrest.full_day_min(r, dt.date(2026, 11, 10)) == 11 * 60          # no ban in November
    assert workrest.full_day_min(workrest.site_rules({}), dt.date(2026, 7, 10)) == 480


@pytest.fixture
def env():
    with E.Env() as e:
        yield e


def _case(name):
    return next(c for c in C.cases() if c['name'].startswith(name))


def test_confirmed_break_stops_everything(env):
    out = E.run_case(env, _case('midday break confirmed'), 'brk-1')
    w = out['medical']['W01']
    assert w['level'] == 0 and w['offTime'] == 'ban_break' and w['plan']['instruction']['what'] == 'ban_break'
    assert pd.Timestamp(w['last']) < clock.now() - pd.Timedelta(minutes=29)   # readings in the break not kept
    assert out['supervisor']['W01']['offTime'] == 'ban_break'


def test_unwell_during_the_break_still_reaches_the_first_aider(env):
    out = E.run_case(env, _case('"I feel unwell" pressed'), 'brk-2')
    w = E.summary(out['medical']['W01'])
    assert w['level'] >= 2 and 'symptoms' in w['factors']
    ev = env.client.get('/analyses/brk-2/workers/measures').status_code
    assert ev == 200


def test_unconfirmed_break_keeps_the_system_running(env):
    c = _case('midday break confirmed')
    out = E.run_case(env, {**c, 'rules': {}}, 'brk-3')
    assert out['medical']['W01'].get('offTime') is None and out['medical']['W01']['level'] >= 1


def test_rows_on_break_keep_the_day_but_not_where_or_the_body(env):
    """The Workers screen needs each row's history (alert log); position and body values are not shown on a break."""
    out = E.run_case(env, _case('midday break confirmed'), 'brk-4')
    for w in (out['medical']['W01'], out['supervisor']['W01']):
        assert isinstance(w['series'], list) and w['position'] is None and w['exposure'] is None and 'measurements' not in w
