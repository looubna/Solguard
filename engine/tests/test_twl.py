"""TWL (bench/twl.py) against Brake & Bates 2002, Appl Occup Environ Hyg 17:176, Table I (all 62 printed values)."""
import pytest

from bench import twl as T

WB = [24, 26, 28, 30, 32]
TABLE_I = [  # MRT - DB, wind, pressure kPa, clo, permeation, {DB: TWL per WB (None: "n/p", too extreme even for light work)}
    (2, 0.2, 101, 0.45, 0.45, {34: [175, 157, 136, 114, None], 36: [170, 151, 131, 109, None], 38: [164, 145, 125, 103, None],
                                40: [158, 140, 120, None, None], 42: [152, 134, 114, None, None]}),
    (0, 0.5, 115, 0.69, 0.40, {34: [181, 161, 140, 118, None], 36: [176, 156, 136, 113, None], 38: [171, 152, 131, 109, None],
                                40: [166, 147, 126, 104, None], 42: [161, 142, 122, None, None]}),
    (3, 1.5, 80, 0.35, 0.45, {34: [288, 260, 229, 193, 154], 36: [282, 254, 222, 187, 148], 38: [276, 248, 216, 181, 141],
                               40: [270, 242, 210, 174, 135], 42: [264, 235, 203, 167, 128]}),
]
CASES = [(d, v, p, c, i, db, wb, ref) for d, v, p, c, i, tab in TABLE_I for db, row in tab.items() for wb, ref in zip(WB, row)]


@pytest.mark.parametrize('dmrt,v,p,clo,perm,db,wb,ref', CASES)
def test_twl_matches_the_published_table(dmrt, v, p, clo, perm, db, wb, ref):
    got = T.twl(db, db + dmrt, v, T.pa_from_wb(db, wb, p), p, clo, perm)
    if ref is None:
        assert got is None or got < 103  # the table's lowest printed value
    else:
        assert got == pytest.approx(ref, abs=10)


def test_twl_zones_follow_the_protocol():
    assert T.zone(100, 35, 28) == 'withdrawal' and T.zone(200, 45, 25) == 'withdrawal' and T.zone(200, 35, 33) == 'withdrawal'
    assert T.zone(120, 35, 28) == 'buffer' and T.zone(180, 35, 28) == 'acclimatization' and T.zone(250, 35, 28) == 'unrestricted'


def test_site_map_matches_the_point_model_and_only_for_twl_rules(tmp_path):
    import json
    import numpy as np
    from heatsim import twl, wbgt
    tm = np.array([[40.0, 55.0], [np.nan, 70.0]])
    m = twl.site_map(tm, 36.0, 40.0, 3.0, 800.0, 101.0)
    one = float(twl.twl_for_clothing(36.0, float(wbgt.stull_tw(36.0, 40.0)), 55.0, float(wbgt.wind_at(3.0, 800.0)), 101.0, 'work_clothes'))
    assert abs(m[0, 1] - one) < 1.0 and np.isnan(m[1, 0]) and m[0, 0] > m[0, 1] > m[1, 1]   # hotter surroundings: lower TWL
    assert not twl.site_map_on(tmp_path)                                                       # no rules: no TWL map
    (tmp_path / 'heat_rules.json').write_text(json.dumps({'country': 'abu_dhabi'}))
    assert twl.site_map_on(tmp_path)
    (tmp_path / 'heat_rules.json').write_text(json.dumps({'country': 'uae'}))
    assert not twl.site_map_on(tmp_path)                                                       # UAE federal ban only: no TWL
