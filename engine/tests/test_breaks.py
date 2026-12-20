"""Breaks: the supervisor's zone plans become each worker's timetable; one wristband message when a break starts."""
import json

import pandas as pd

from heatsim import breaks as BR

RING = [[-77.0, -12.0], [-76.99, -12.0], [-76.99, -11.99], [-77.0, -11.99], [-77.0, -12.0]]
RES = {'zones': [{'id': 0, 'label': 'Zone A', 'ring': RING, 'advice': {'hard': {'workRest': '45/15'}}}],
       'alerts': [{'time': '11:00', 'zoneIds': [0], 'category': 1}, {'time': '12:00', 'zoneIds': [0], 'category': 2}]}


def test_niosh_and_zone_lookup():
    assert BR.niosh(RES['zones'][0]) == {'work': 45, 'rest': 15}
    assert BR.niosh({'advice': {'hard': {'workRest': 'Unlimited'}}}) is None
    assert BR.zone_at(RES, -11.995, -76.995)['id'] == 0 and BR.zone_at(RES, -11.5, -76.5) is None
    assert BR.zone_hours(RES, 0) == ['11:00', '12:00']


def test_rest_at_the_end_of_each_risk_hour_together_or_staggered():
    plan = {'zones': {'0': {'work': 45, 'rest': 15, 'stagger': 'together', 'span': 'risk'}}, 'lunch': None}
    bl = BR.blocks(RES, {}, plan, 'W1', RES['zones'][0], '2026-11-20', None)
    assert [(b['start'], b['end']) for b in bl] == [('10:45', '11:00'), ('11:45', '12:00')]
    plan['zones']['0'].update(stagger='staggered', groups=2)
    starts = {BR.group_of(w, 2): BR.blocks(RES, {}, plan, w, RES['zones'][0], '2026-11-20', None)[0]['start'] for w in ('W1', 'W2', 'W3', 'W4', 'W5')}
    assert starts == {0: '10:45', 1: '10:30'}          # one group rests while the other works
    assert BR.blocks(RES, {}, plan, 'W1', None, '2026-11-20', None) == []   # outside every zone: no zone plan


def test_lunch_and_ban_absorb_rest_and_state_now():
    plan = {'zones': {'0': {'work': 45, 'rest': 15, 'stagger': 'together', 'span': 'risk'}}, 'lunch': {'start': '11:30', 'end': '12:30'}}
    bl = BR.blocks(RES, {}, plan, 'W1', RES['zones'][0], '2026-11-20', None)
    assert [(b['kind'], b['start']) for b in bl] == [('rest', '10:45'), ('lunch', '11:30')]   # 11:45 rest is inside lunch
    assert BR.state_now(bl, '10:50') == {'state': 'rest', 'until': '11:00', 'm': 15}
    assert BR.state_now(bl, '11:05') == {'state': 'working', 'until': '11:30', 'next': 'lunch'}


def test_one_message_when_a_break_starts(tmp_path, monkeypatch):
    from heatsim import analysis_api as A
    f = tmp_path / 's'
    (f / 'risk').mkdir(parents=True)
    (f / 'risk' / 'result.json').write_text(json.dumps(RES))
    (f / 'crew.json').write_text(json.dumps([{'id': 'W1', 'name': 'A', 'device': 'SG-1'}]))
    (f / 'workers.json').write_text(json.dumps({'workers': [{'id': 'W1', 'position': {'lat': -11.995, 'lon': -76.995}}]}))
    BR.save(f, {'zones': {'0': {'work': 45, 'rest': 15, 'stagger': 'together', 'span': 'risk'}}, 'lunch': None})
    monkeypatch.setattr(A, '_ban_breaks', lambda f: {})
    assert A.breaks_notify(f, pd.Timestamp('2026-11-20T10:44:30')) == 0
    assert A.breaks_notify(f, pd.Timestamp('2026-11-20T10:45:10')) == 1
    assert A.breaks_notify(f, pd.Timestamp('2026-11-20T10:45:40')) == 0          # once per break
    m = [json.loads(x) for x in (f / 'wrist_outbox.jsonl').read_text().splitlines()]
    assert m[0]['device'] == 'SG-1' and m[0]['key'] == 'pl.iw.rest_owed' and m[0]['params']['m'] == 15
