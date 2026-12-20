"""Kim & Ham (2023/2024) heat formulas: WBGT, globe, Heat Index, UTCI, Table 2 classes, NIOSH advice, Canny walls."""
import numpy as np
import pytest

from heatsim import indices, niosh, wbgt
from heatsim.walls import wall_mask


def test_stull_reference_value():
    assert wbgt.stull_tw(20, 50) == pytest.approx(13.7, abs=0.05)  # Stull (2011)


def test_globe_inversion_satisfies_iso7726():
    tg = wbgt.globe_from_tmrt(np.array([60.0, 40.0]), 35.0, 2.0)
    res = (tg + 273.15) ** 4 - (np.array([60.0, 40.0]) + 273.15) ** 4 + 1.1e8 * 2 ** 0.6 / (0.95 * 0.15 ** 0.4) * (tg - 35)
    assert np.abs(res).max() < 1e-3 * (300 ** 4)
    assert 35 < tg[1] < tg[0] < 60


def test_reproduces_paper_appendix_minimum_wbgt():
    # Kim & Ham (2023) Appendix, 14:00: Ta 39.2, RH 22.5, Va 4.1, Tmrt_min 37.9 -> WBGT_min 27.8
    w, _, _ = wbgt.wbgt_paper(np.array([37.9]), 39.2, 22.5, 4.1)
    assert w[0] == pytest.approx(27.8, abs=0.05)


def test_black_globe_method_inverts_globe_from_tmrt():
    tmrt = np.array([30.0, 55.0, 70.0])
    tg = wbgt.globe_from_tmrt(tmrt, 33.0, 4.0)
    assert indices.tmrt_from_globe(tg, 33.0, 4.0) == pytest.approx(tmrt, abs=1e-3)


def test_heat_index_matches_nws_reference():
    from pythermalcomfort.models import heat_index_rothfusz
    assert indices.heat_index(32, 60) == pytest.approx(37.1, abs=0.1)  # NWS chart: 90 °F, 60 % -> 100 °F
    for ta, rh in ((28, 40), (30, 70), (35, 45), (38, 30)):
        assert indices.heat_index(ta, rh) == pytest.approx(heat_index_rothfusz(tdb=ta, rh=rh, round_output=False).hi, abs=0.3)
    assert indices.heat_index(20, 50) < 21  # simple formula below 80 °F


def test_utci_matches_reference_implementation():
    from pythermalcomfort.models import utci
    for ta, tmrt, ws, rh in ((30, 50, 1, 50), (35, 70, 4, 40), (25, 30, 2, 80)):
        assert float(indices.utci(np.array([[tmrt]]), ta, rh, ws)[0, 0]) == pytest.approx(utci(tdb=ta, tr=tmrt, v=ws, rh=rh, round_output=False).utci, abs=0.2)


def test_paper_table2_classes_and_niosh_limits():
    assert list(indices.level('wbgt', [25.0, 29.45, 29.5, 33.0])) == [0, 2, 3, 5]
    assert indices.label('hi', int(indices.level('hi', 35))) == 'Extreme caution'
    assert indices.label('utci', int(indices.level('utci', 40))) == 'Very strong heat stress'
    assert indices.ral_rel(100) == {'ral': 31.7, 'rel': 33.7}  # CRC 2024 worked example


def test_niosh_categories_and_advice():
    assert list(niosh.category([25.0, 25.6, 28.0, 31.5, 33.0])) == [0, 1, 2, 4, 5]
    assert niosh.advice(2, 'moderate') == {'workRest': '50/10', 'waterQtPerH': 0.75}
    assert niosh.advice(5, 'hard') == {'workRest': '10/50', 'waterQtPerH': 1.0}


def test_canny_walls_trace_a_building_outline():
    d = np.zeros((40, 40), np.float32)
    d[10:25, 10:25] = 10
    wall, drop = wall_mask(d, 1.0)
    assert wall.sum() == 56 and drop[wall].min() == pytest.approx(10)
    assert wall[10:25, 10:25].sum() == 56  # on the roof edge (high side), as SOLWEIG expects
