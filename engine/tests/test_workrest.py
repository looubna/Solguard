"""Work/rest by the hour (heatsim/workrest.py), the site's Gulf heat rules, and their use by the central engine and Agent 6."""
import datetime as dt

import numpy as np

from central import engine as CE
from heatsim import niosh, workrest as W
from intervention import agent as A6

ACGIH_W = {'light': 180, 'moderate': 300, 'heavy': 415, 'very_heavy': 520}
FRAC = {'continuous': 1, '75/25': .75, '50/50': .5, '25/75': .25}
# ACGIH TLV screening table (work/rest per hour; °C WBGT), as reproduced by Joubert & Bates 2008, Table 1
TLV = {'continuous': [29.5, 27.5, 26, None], '75/25': [30.5, 28.5, 27.5, None], '50/50': [31.5, 29.5, 28.5, 27.5],
       '25/75': [32.5, 31, 30, 29.5]}
ACTION = {'continuous': [27.5, 25, 22.5, None], '75/25': [29, 26.5, 24.5, None], '50/50': [30, 28, 26.5, 25],
          '25/75': [31, 29, 28, 26.5]}


def test_niosh_hour_average_reproduces_the_acgih_work_rest_table_within_1_3C():
    for kind, tab in (('REL', TLV), ('RAL', ACTION)):
        d = [niosh.limit(FRAC[r] * m + (1 - FRAC[r]) * W.M_REST_70KG, kind) - v
             for r, vals in tab.items() for m, v in zip(ACGIH_W.values(), vals) if v]
        assert np.abs(d).max() < 1.3 and abs(np.mean(d)) < 0.6


def test_allowed_work_and_regime():
    assert W.allowed_work(300, 115, 25, 25, 'REL')['regime'] == 'continuous'
    a = W.allowed_work(400, 115, 30, 30, 'REL')
    assert a['regime'] == '15/45' and 15 <= a['workMin'] < 30 and a['workMin'] + a['restMin'] == 60
    shade = W.allowed_work(400, 115, 30, 26, 'REL')  # resting in the shade allows more work
    assert shade['workMin'] > a['workMin']
    assert W.allowed_work(400, 115, 34, 34, 'RAL')['regime'] == 'stop'
    # Holmér 2010 example (ISO 7243:1989 chart): 210 W/m² (378 W), 30 °C -> 30/30; the NIOSH REL equations are stricter
    assert W.allowed_work(378, 115, 30, 30, 'REL')['workMin'] < 30


def test_hour_twa_counts_rest_and_fills_unknown_minutes_from_the_plan():
    mins = [{'time': f'2026-07-01T10:{i:02d}', 'state': 'work', 'wbgt': 31.0} for i in range(40)]
    mins += [{'time': f'2026-07-01T10:{i:02d}', 'state': 'recovery', 'wbgt': 27.0} for i in range(40, 60)]
    ms = [{'time': f'2026-07-01T10:{i:02d}', 'w': 400, 'activity': 'carry'} for i in range(40)]
    h = W.hour_twa(mins, ms, {'mass': 70}, None)
    assert h['minutes'] == {'work': 40, 'rest': 20, 'unknown': 0}
    assert h['mTwa'] == round((40 * 400 + 20 * 115) / 60) and abs(h['wbgtTwa'] - (40 * 31 + 20 * 27) / 60) < 0.06
    assert h['wbgtRest'] == 27.0 and h['mWork'] == 400
    unk = [{**m, 'state': 'unknown'} for m in mins]
    cont = W.hour_twa(unk, ms, {'mass': 70}, None)
    plan = W.hour_twa(unk, ms, {'mass': 70}, '30/30')
    assert cont['mTwa'] == 400 and plan['mTwa'] == round(0.5 * 400 + 0.5 * 115)


def test_gulf_presets_and_ban():
    q = W.site_rules({'country': 'qatar'})
    assert q['wbgtStop'] == 32.1 and q['ban']['start'] == '10:00'
    assert W.ban_active(q, dt.datetime(2026, 7, 10, 11, 0)) and not W.ban_active(q, dt.datetime(2026, 7, 10, 16, 0))
    assert not W.ban_active(q, dt.datetime(2026, 10, 1, 11, 0))
    uae = W.site_rules({'country': 'uae'})
    assert W.ban_active(uae, dt.datetime(2026, 6, 15, 12, 30)) and not W.ban_active(uae, dt.datetime(2026, 6, 14, 13, 0))
    own = W.site_rules({'country': 'saudi', 'ban': None})
    assert own['ban'] is None  # the site can switch a preset's ban off
    assert W.site_rules({'country': 'abu_dhabi'})['twl']


def _hour(work=50, rest=10, m=420, wbgt=31.0):
    return {'minutes': {'work': work, 'rest': rest, 'unknown': 0}, 'mTwa': round((work * m + rest * 115) / 60),
            'wbgtTwa': wbgt, 'mWork': m, 'mRest': 115, 'wbgtWork': wbgt, 'wbgtRest': 27.0, 'unknownAs': 'continuous'}


def test_engine_and_agent6_use_the_hour_and_the_site_rules():
    ex = {'wbgt': 32.5, 'wbgt60': 31.0, 'state': 'work'}
    acc = {'acclimatized': True, 'status': 'acclimatized'}
    a = CE.assess('W1', workload={'metabolicW': 420, 'mMethod': 'pose_speed_model', 'source': 'camera'}, exposure=ex,
                  acclim=acc, hour=_hour(),
                  site={'country': 'qatar', 'banActive': True, 'banEnd': '15:30', 'wbgtStop': 32.1, 'twl': None})
    codes = {f['code'] for f in a['factors']}
    assert {'midday_ban_work', 'wbgt_stop', 'work_rest_exceeded'} <= codes and a['level'] >= 2
    assert a['niosh']['m_twa_w'] == _hour()['mTwa'] and a['niosh']['wbgt_basis'] == 'hour TWA (work + rest)'
    assert a['workRest']['workedMin'] == 50 and a['workRest']['workMin'] < 50
    assert a['limit']['wbgt'] == a['niosh']['limit_c']  # the reasons and the NIOSH line use the same (hour) limit
    p = A6.plan(a, ex, acc)
    keys = [x['key'] for x in p['supervisor']]
    assert 's.stop_work_wbgt' in keys and 's.midday_ban' in keys and 's.work_rest' in keys
    assert p['worker_message']['key'] == 'iw.stop_zone'   # the WBGT stop is the one instruction (the ban is in the list)
    # Abu Dhabi: TWL buffer zone, worker not acclimatized -> not allowed to work there
    a2 = CE.assess('W2', workload={'metabolicW': 300, 'source': 'camera'}, exposure={'wbgt': 28, 'state': 'work'},
                   acclim={'acclimatized': False, 'status': 'new'},
                   site={'country': 'abu_dhabi', 'banActive': False, 'twl': {'twl': 130, 'zone': 'medium', 'workRest': '45/15',
                                                                             'waterLPerH': '>1.2'}})
    assert 'twl_unacclimatized' in {f['code'] for f in a2['factors']}
    a3 = CE.assess('W3', workload={'metabolicW': 300, 'source': 'camera'}, exposure={'wbgt': 28, 'state': 'work'}, acclim=acc,
                   site={'country': 'abu_dhabi', 'twl': {'twl': 100, 'zone': 'high', 'workRest': '20/40', 'waterLPerH': '>1.2'}})
    assert 'twl_zone' in {f['code'] for f in a3['factors']}
    assert 's.twl_zone' in [x['key'] for x in A6.plan(a3, {'wbgt': 28}, acc)['supervisor']]


def test_close_to_limit_uses_the_methods_own_error():
    """The same margin is 'close' for a wristband M (±38 %) but not for a camera pose + speed M (±10 %)."""
    m = 300.0
    lim = niosh.limit(m, 'REL')
    wbgt = round(lim - 1.0, 1)  # 1 °C below the limit
    kw = dict(exposure={'wbgt': wbgt, 'wbgt60': wbgt, 'state': 'work'}, acclim={'acclimatized': True, 'status': 'acclimatized'})
    cam = CE.assess('w', workload={'metabolicW': m, 'sdW': 30, 'mMethod': 'pose_speed_model', 'source': 'camera'}, **kw)['niosh']
    wri = CE.assess('w', workload={'metabolicW': m, 'sdW': 114, 'mMethod': 'wrist_model', 'source': 'wristband'}, **kw)['niosh']
    assert cam['m_rel_err'] == 0.1 and not cam['close_to_limit']
    assert wri['m_rel_err'] == 0.38 and wri['close_to_limit']
    unknown = CE.assess('w', workload=None, **kw)['niosh']
    assert unknown['m_rel_err'] == 0.3


def test_resting_somewhere_hotter_than_the_work_never_means_stop_work():
    # bench 12 Nov 2026: work in the shade, rest in the sun -> the old loop stopped at the first minute and said 0 work
    r = W.allowed_work(180, 180, 23.5, 25.5, 'RAL', 3.0)
    assert r['workMin'] == 60 and r['regime'] == 'continuous'
