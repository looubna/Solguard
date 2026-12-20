"""Test A2 (software validation): ground-target GSD check (flight/gsdcheck.py) on rendered photos.

Oracle: tools/a2/render.py, a pinhole camera written independently of the planner and of the measurement. Each photo's
true GSD is analytic (pixel pitch x distance / focal length); expected errors follow from the chosen heights
(photo taken at 1.05 x the planned height -> exactly 5 % larger GSD). These are synthetic images, not drone photos.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'a2'))
import render  # noqa: E402

from flight import gsdcheck  # noqa: E402

CAM = {'width_px': 2400, 'height_px': 1600, 'sensor_w_mm': 13.2, 'focal_mm': 8.8 * 2400 / 5472}   # 1-inch 20 MP field of view
C = {'widthPx': 2400, 'heightPx': 1600, 'sensorWidthMm': 13.2, 'focalMm': CAM['focal_mm']}
T = {'widthM': 1.0, 'heightM': 1.0, 'squares': [4, 4]}
H0 = 15.0
_cache: dict = {}


def photo(tmp_path_factory, name, H=H0, **kw):
    if name not in _cache:
        img, truth = render.render(CAM, H, **kw)
        p = tmp_path_factory.mktemp('a2') / f'{name}.jpg'
        render.save(p, img, truth)
        _cache[name] = (p, truth)
    return _cache[name]


def planned(truth_or_H):
    """The plan at H0 for this camera, computed from the renderer's camera (oracle), not from gsdcheck."""
    pitch = CAM['sensor_w_mm'] / 1000 / CAM['width_px']
    return {'gsdCm': pitch * H0 / (CAM['focal_mm'] / 1000) * 100, 'heightM': H0}


@pytest.mark.parametrize('name,factor,expect_err,expect', [
    ('zero', 1.00, 0.0, 'PASS'),
    ('five', 1.05, 5.0, 'PASS'),
    ('twenty', 1.20, 20.0, 'FAIL'),
])
def test_achieved_gsd_against_the_plan(tmp_path_factory, name, factor, expect_err, expect):
    p, truth = photo(tmp_path_factory, name, H0 * factor)
    r = gsdcheck.run(p, T, C, planned(H0))
    assert r['status'] == expect, r['reasons']
    assert r['errorPct'] == pytest.approx(expect_err, abs=0.5)                     # measurement within 0.5 % of the oracle
    assert r['achievedGsdCm'] == pytest.approx(truth['gsdAtTargetM'] * 100, rel=0.005)
    assert r['measured']['widthPx'] == pytest.approx(1.0 / truth['gsdAtTargetM'], rel=0.005)


def test_exactly_ten_percent_passes():
    err, st = gsdcheck.decide(2.75, 2.5)                                            # 10.000 % (floating point 10.0000000000001)
    assert err == pytest.approx(10.0) and st == 'PASS'
    assert gsdcheck.decide(2.7501, 2.5)[1] == 'FAIL' and gsdcheck.decide(2.25, 2.5)[1] == 'PASS'


def test_ten_percent_photo_lands_on_the_limit(tmp_path_factory):
    p, _ = photo(tmp_path_factory, 'ten', H0 * 1.10)
    r = gsdcheck.run(p, T, C, planned(H0))
    assert r['errorPct'] == pytest.approx(10.0, abs=0.5)
    assert r['status'] == ('PASS' if r['errorPct'] <= 10 else 'FAIL')             # the rule decides, not the test


def test_target_too_small_or_unclear_is_inconclusive(tmp_path_factory):
    p, truth = photo(tmp_path_factory, 'small', 90.0)                               # board ~ 27 px: squares ~ 7 px
    r = gsdcheck.run(p, T, C, {'gsdCm': truth['gsdNadirM'] * 100, 'heightM': 90.0})
    assert r['status'] == 'INCONCLUSIVE' and r['reasons'][0] in ('target.too_small', 'target.not_found')
    p, truth = photo(tmp_path_factory, 'blurred', H0, blur_px=6, noise=12)
    r = gsdcheck.run(p, T, C, planned(H0))
    assert r['status'] == 'INCONCLUSIVE' and r['reasons'][0] in ('target.not_found', 'target.unclear', 'target.edges_not_straight')


def test_missing_or_invalid_camera_parameters_are_refused(tmp_path_factory):
    p, _ = photo(tmp_path_factory, 'zero', H0)
    with pytest.raises(gsdcheck.GsdInputError, match='sensor width and focal length, or its diagonal'):
        gsdcheck.run(p, T, {'widthPx': 2400, 'heightPx': 1600}, planned(H0))
    with pytest.raises(gsdcheck.GsdInputError, match='both the sensor width and the focal length'):
        gsdcheck.run(p, T, {**C, 'focalMm': None}, planned(H0))
    with pytest.raises(gsdcheck.GsdInputError, match='image size'):
        gsdcheck.run(p, T, {**C, 'widthPx': 0}, planned(H0))
    with pytest.raises(gsdcheck.GsdInputError, match='not plausible'):
        gsdcheck.run(p, T, {**C, 'focalMm': 900}, planned(H0))
    with pytest.raises(gsdcheck.GsdInputError, match='planned GSD'):
        gsdcheck.run(p, T, C, {'heightM': H0})


def test_inconsistent_units_are_refused(tmp_path_factory):
    p, _ = photo(tmp_path_factory, 'zero', H0)
    with pytest.raises(gsdcheck.GsdInputError, match='looks like metres'):              # sensor 0.0132 m typed as mm
        gsdcheck.run(p, T, {**C, 'sensorWidthMm': 0.0132, 'focalMm': 0.00386}, planned(H0))
    with pytest.raises(gsdcheck.GsdInputError, match='looks like centimetres'):        # board 100 cm typed as metres
        gsdcheck.run(p, {**T, 'widthM': 100, 'heightM': 100}, C, planned(H0))
    with pytest.raises(gsdcheck.GsdInputError, match='looks like millimetres'):        # 2.5 cm typed as 25 mm
        gsdcheck.run(p, T, C, {'gsdCm': 55.0, 'heightM': H0})


def test_incorrect_target_dimensions(tmp_path_factory):
    p, truth = photo(tmp_path_factory, 'zero', H0)
    r = gsdcheck.run(p, {**T, 'squares': [6, 6]}, C, planned(H0))                 # declared pattern is not the board
    assert r['status'] == 'INCONCLUSIVE' and r['reasons'] == ['target.not_found']
    with pytest.raises(gsdcheck.GsdInputError, match='not plausible'):
        gsdcheck.run(p, {**T, 'widthM': 0.05, 'heightM': 0.05}, C, planned(H0))
    # a wrong but plausible size cannot be told apart from a GSD error: 0.8 m declared for the 1 m board gives
    # exactly a 20 % smaller achieved GSD -> FAIL. Documented limit of the method, not hidden.
    r = gsdcheck.run(p, {**T, 'widthM': 0.8, 'heightM': 0.8}, C, planned(H0))
    assert r['status'] == 'FAIL' and r['errorPct'] == pytest.approx(20.0, abs=0.5)


def test_tilted_view_and_lens_distortion_are_flagged(tmp_path_factory):
    p, truth = photo(tmp_path_factory, 'tilt20', H0, tilt_deg=20)
    r = gsdcheck.run(p, T, C, planned(H0))
    assert r['status'] == 'INCONCLUSIVE' and 'view.tilted' in r['reasons']
    assert r['measured']['tiltDeg'] == pytest.approx(20, abs=3)
    p, _ = photo(tmp_path_factory, 'zero', H0)
    r = gsdcheck.run(p, T, C, planned(H0), photo_meta={'pitch': -75.0})             # metadata says the gimbal was not down
    assert r['status'] == 'INCONCLUSIVE' and r['reasons'] == ['camera.not_straight_down']
    p, truth = photo(tmp_path_factory, 'corner', 10.0, k1=-0.08, image_offset_px=(1000, 650))   # lower: board big enough
    r = gsdcheck.run(p, T, C, {'gsdCm': truth['gsdNadirM'] * 100, 'heightM': 10.0})
    # barrel distortion squeezes the board along the radius: seen as foreshortening, and/or the board is near the edge
    assert r['status'] == 'INCONCLUSIVE' and set(r['reasons']) & {'target.near_image_edge', 'view.perspective', 'view.tilted'}
    p, truth = photo(tmp_path_factory, 'edge', 10.0, image_offset_px=(1060, 700))   # no distortion, board far off-centre
    r = gsdcheck.run(p, T, C, {'gsdCm': truth['gsdNadirM'] * 100, 'heightM': 10.0})
    assert r['status'] == 'INCONCLUSIVE' and r['reasons'] == ['target.near_image_edge']


def test_small_tilt_passes_with_a_measured_angle(tmp_path_factory):
    p, truth = photo(tmp_path_factory, 'tilt3', H0, tilt_deg=3)
    r = gsdcheck.run(p, T, C, planned(H0))
    assert r['status'] == 'PASS' and r['measured']['tiltDeg'] < 10


def test_manual_corners_give_the_same_answer(tmp_path_factory):
    p, truth = photo(tmp_path_factory, 'zero', H0)
    fpx = truth['focalPx']
    cx, cy = (CAM['width_px'] - 1) / 2, (CAM['height_px'] - 1) / 2
    k = fpx / H0
    pts = [[cx - 0.5 * k, cy - 0.5 * k], [cx + 0.5 * k, cy - 0.5 * k], [cx + 0.5 * k, cy + 0.5 * k], [cx - 0.5 * k, cy + 0.5 * k]]
    pts = [[x + np.random.default_rng(i).normal(0, 0.7), y + np.random.default_rng(i + 9).normal(0, 0.7)] for i, (x, y) in enumerate(pts)]
    r = gsdcheck.run(p, T, C, planned(H0), corners=pts)                              # clicked to within ~1 px; edges refine them
    assert r['detection'] == 'manual' and r['status'] == 'PASS' and r['errorPct'] < 0.5


def test_photo_height_separates_flying_height_from_camera_model(tmp_path_factory):
    p, truth = photo(tmp_path_factory, 'five', H0 * 1.05)
    r = gsdcheck.run(p, T, C, planned(H0), photo_meta={'relAlt': H0 * 1.05})
    assert r['expectedAtPhotoHeight']['gsdCm'] == pytest.approx(r['achievedGsdCm'], rel=0.005)   # the camera model is right


def test_resolution_mode_mismatch_is_named(tmp_path_factory):
    """Planned for a 2400 px camera, photo taken at 1200 px (like a 48 MP / 12 MP mode switch): GSD doubles."""
    import cv2
    p, truth = photo(tmp_path_factory, 'low8', 8.0)                                 # board ~ 88 px, ~ 44 px after halving
    small = cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (1200, 800), interpolation=cv2.INTER_AREA)
    q = p.with_name('half.jpg')
    cv2.imwrite(str(q), small)
    r = gsdcheck.run(q, T, C, {'gsdCm': truth['gsdNadirM'] * 100, 'heightM': 8.0})
    assert 'photo.resolution_differs' in r['warnings'] and r['status'] == 'FAIL' and r['errorPct'] == pytest.approx(100, abs=1)


def test_route_reads_the_plan_stores_the_check_and_draws_the_target(tmp_path, tmp_path_factory, monkeypatch):
    from fastapi.testclient import TestClient
    from flight import api as fapi, missions
    from heatsim.api import app
    monkeypatch.setattr(missions, 'DIR', tmp_path / 'missions')
    monkeypatch.setattr(fapi, 'GSD_DIR', tmp_path / 'missions' / 'gsd')
    c = TestClient(app)
    custom = {'name': 'render camera', 'width_px': 2400, 'height_px': 1600, 'sensor_w_mm': 13.2, 'focal_mm': CAM['focal_mm'], 'apps': ['mavlink']}
    lat0, lon0 = 25.09, 55.16
    sq = [[lon0, lat0], [lon0 + 0.001, lat0], [lon0 + 0.001, lat0 + 0.001], [lon0, lat0 + 0.001], [lon0, lat0]]
    body = {'boundary': {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [sq]}}, 'objective': 'mapping',
            'drone': 'custom', 'custom': custom, 'gsdCm': 2.0, 'name': 'A2'}
    saved = c.post('/flight/missions', json=body).json()
    mid, st = saved['record']['id'], saved['mission']['settings']
    img, truth = render.render(CAM, st['heightM'])
    p = tmp_path / 'target.jpg'
    render.save(p, img, truth)
    with open(p, 'rb') as f:
        r = c.post(f'/flight/missions/{mid}/gsd-checks', files={'file': ('target.jpg', f, 'image/jpeg')}, data={'widthM': '1.0', 'squaresX': '4', 'squaresY': '4'})
    assert r.status_code == 200, r.text
    res = r.json()
    assert res['status'] == 'PASS' and res['plannedGsdCm'] == st['gsdCm'] and res['errorPct'] < 1
    assert c.get(f'/flight/missions/{mid}/gsd-checks').json()[0]['id'] == res['id']
    assert c.get(f"/flight/missions/{mid}/gsd-checks/{res['id']}/image/zoom").headers['content-type'] == 'image/jpeg'
    with open(p, 'rb') as f:
        bad = c.post(f'/flight/missions/{mid}/gsd-checks', files={'file': ('target.jpg', f, 'image/jpeg')}, data={'widthM': '100'})
    assert bad.status_code == 400 and 'centimetres' in bad.json()['detail']
    assert c.get(f'/flight/missions/{mid}/gsd-checks/../../x').status_code == 404
