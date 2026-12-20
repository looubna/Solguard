"""Camera Coverage Optimization (engine/coverage): the specification's test scenarios on small synthetic sites, where
the right answer is known by construction. Simulated geometry only; nothing here is a field result."""
import numpy as np
import pytest
from scipy import sparse

from camcoverage import config, optimize
from camcoverage import visibility as V


def flat(n=60, res=1.0, z=0.0) -> V.Space:
    """A flat empty site n x n m, ground at z, obstacles up to 30 m."""
    return V.Space(0.0, 0.0, z, res, np.zeros((n, n, 30), bool), np.full((n, n), z))


def worker(x, y, ground=0.0, cfg=config.DEFAULTS):
    return np.array([[x, y, ground + h] for h in cfg['person_heights_m']])


def see(space, cam, pan, tilt, targets, lens=None, cfg=None):
    cfg = cfg or config.merged()
    lens = lens or config.lens(cfg)
    seen = V.line_of_sight(space, cam, targets.reshape(-1, 3)).reshape(-1, 3)
    return V.levels(V.axes(pan, tilt), cam, targets, seen, lens, cfg)


def test_one_camera_one_target_in_full_view():
    sp = flat()
    g, d, r = see(sp, [5, 5, 6], 45, 15, worker(25, 25)[None])
    assert g[0] and d[0] and r[0]


def test_target_outside_the_field_of_view():
    sp = flat()
    g, d, r = see(sp, [5, 5, 6], 225, 15, worker(25, 25)[None])   # looking the other way
    assert not g[0] and not d[0]


def test_target_beyond_detection_range():
    cfg = config.merged()
    lens = config.lens(cfg)
    far = V.range_for(lens, cfg['detect_ppm']) + 5                  # beyond the detection pixel density
    n = int(far) + 20
    sp = flat(n)
    g, d, r = see(sp, [2, 2, 6], 45, 2, worker(2 + far / np.sqrt(2), 2 + far / np.sqrt(2))[None], lens, cfg)
    assert not d[0] and not r[0]


def test_complete_occlusion_by_a_wall():
    sp = flat()
    sp.occ[14:16, 0:60, 0:12] = True                                # 12 m wall between camera and worker
    g, d, r = see(sp, [5, 30, 4], 90, 5, worker(30, 30)[None])
    assert not g[0] and not d[0]


def test_partial_occlusion_low_wall_hides_the_feet():
    sp = flat()
    sp.occ[20:21, 0:60, 0:1] = True                                 # 1 m wall just in front of the worker
    g, d, r = see(sp, [5, 30, 3], 90, 5, worker(22, 30)[None])
    assert g[0] and d[0] and not r[0]                               # torso + head seen, whole body not


def test_terrain_blocks_the_view():
    sp = flat()
    sp.ground[25:28, :] = 8.0                                       # a mound
    g, d, r = see(sp, [5, 30, 3], 90, 0, worker(45, 30)[None])
    assert not g[0]


def test_obstacle_boxes_added_for_what_the_drone_misses():
    sp = flat().with_boxes([{'x': 20, 'y': 30, 'w': 2, 'l': 2, 'h': 25}])   # crane mast
    g, _, _ = see(sp, [5, 30, 6], 90, 5, worker(35, 30)[None])
    assert not g[0]


def _problem(cov_rows, w, high=None, spots=None, cost=None, **cfgover):
    C, n = len(cov_rows), len(w)
    M = sparse.csr_matrix(np.array(cov_rows, np.int8))
    cfg = config.merged(cfgover)
    return optimize.Problem(M, np.asarray(w, float), np.zeros(n, bool) if high is None else np.asarray(high),
                            np.arange(C) if spots is None else np.asarray(spots), np.full(C, 500.0) if cost is None else np.asarray(cost, float),
                            np.zeros(C, int), np.zeros(C, int), 1, 1, cfg)


def test_overlap_counts_cells_seen_twice():
    P = _problem([[1, 1, 0, 0], [0, 1, 1, 0]], [1, 1, 1, 1])
    m = P.metrics([0, 1])
    assert m['weightedCoverage'] == 0.75 and m['overlap'] == 0.25


def test_critical_zone_left_uncovered_is_penalized():
    P = _problem([[1, 1, 0, 0], [0, 0, 1, 1]], [1, 1, 5, 5], high=[0, 0, 1, 1])
    assert P.metrics([0])['criticalCoverage'] == 0.0 and P.metrics([1])['criticalCoverage'] == 1.0
    assert P.J([1]) > P.J([0])


def test_one_camera_per_spot_and_budget():
    P = _problem([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [1, 1, 1], spots=[0, 0, 1], cost=[500, 500, 500], budget=900)
    assert not P.metrics([0, 1])['feasible']                        # two cameras on one spot
    assert not P.metrics([0, 2])['feasible']                        # over budget
    g = optimize.greedy(P)
    assert g['feasible'] and g['cameras'] == 1


def test_greedy_picks_fewest_cameras_for_full_coverage():
    rows = [[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1], [1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0]]
    P = _problem(rows, [1] * 6)
    g = optimize.greedy(P)
    assert sorted(g['selection']) == [0, 1] and g['weightedCoverage'] == 1.0


def test_genetic_is_reproducible_and_matches_greedy_on_a_small_problem():
    rng = np.random.default_rng(0)
    rows = (rng.random((40, 120)) < 0.08).astype(int)
    P = _problem(rows, rng.random(120) + 0.5, max_cameras=5)
    a, b = optimize.genetic(P, 4, seed=7), optimize.genetic(P, 4, seed=7)
    assert a['selection'] == b['selection']                         # same seed, same answer
    best = max(optimize.genetic(P, 4, seed=s)['weightedCoverage'] for s in (1, 2, 3))
    greedy4 = optimize.greedy(P, max_n=4)
    assert best >= greedy4['weightedCoverage'] - 0.05


def test_changing_site_geometry_changes_coverage():
    sp = flat()
    t = worker(30, 30)[None]
    before = see(sp, [5, 30, 4], 90, 5, t)[0][0]
    sp2 = sp.with_boxes([{'x': 15, 'y': 30, 'w': 2, 'l': 6, 'h': 10}])  # a new structure goes up
    after = see(sp2, [5, 30, 4], 90, 5, t)[0][0]
    assert before and not after


def test_pan_tilt_round_trip():
    ax = V.axes(123.0, 20.0)
    p, t = V.pan_tilt(ax[0])
    assert p == pytest.approx(123.0) and t == pytest.approx(20.0)


def _synthetic_site(tmp_path):
    """60 x 60 m flat plot (UTM 32N) with one 10 m building in the middle; boundary 50 x 50 m."""
    import json
    import rasterio
    from pyproj import Transformer
    f = tmp_path / 'site'
    (f / 'model').mkdir(parents=True)
    x0, y0 = 313800.0, 5158100.0
    tr = rasterio.transform.from_origin(x0, y0 + 60, 1, 1)
    dem = np.full((60, 60), 400.0, np.float32)
    dsm = dem.copy()
    dsm[25:35, 25:35] = 410.0
    for name, a in (('dsm.tif', dsm), ('dem.tif', dem)):
        with rasterio.open(f / 'model' / name, 'w', driver='GTiff', width=60, height=60, count=1, dtype='float32', crs='EPSG:32632', transform=tr) as w:
            w.write(a, 1)
    ll = Transformer.from_crs('EPSG:32632', 'EPSG:4326', always_xy=True)
    ring = [list(ll.transform(x0 + dx, y0 + dy)) for dx, dy in ((5, 5), (55, 5), (55, 55), (5, 55), (5, 5))]
    (f / 'boundary.geojson').write_text(json.dumps({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]}}))
    (f / 'analysis.json').write_text('{}')
    return f, ll, (x0, y0)


def test_end_to_end_on_a_synthetic_site(tmp_path):
    import json
    from camcoverage import run as R
    f, ll, (x0, y0) = _synthetic_site(tmp_path)
    lon, lat = ll.transform(x0 + 10, y0 + 10)
    k0 = [list(ll.transform(x0 + dx, y0 + dy)) for dx, dy in ((40, 40), (60, 40), (60, 60), (40, 60), (40, 40))]
    (f / 'coverage').mkdir()
    (f / 'coverage' / 'settings.json').write_text(json.dumps({
        'mounts': [{'id': 'm1', 'name': 'site cabin', 'lat': lat, 'lon': lon, 'heightM': 5, 'kind': 'user', 'power': 'yes', 'network': 'yes', 'access': 'yes'}],
        'zones': [{'geometry': {'type': 'Polygon', 'coordinates': [k0]}, 'class': 'keepout'},
                  {'geometry': {'type': 'Polygon', 'coordinates': [[list(ll.transform(x0 + dx, y0 + dy)) for dx, dy in ((5, 5), (20, 5), (20, 20), (5, 20), (5, 5))]]}, 'class': 'high'}],
        'points': [], 'obstacles': [], 'config': {'max_cameras': 3, 'pan_step_deg': 30, 'ga': {'population': 20, 'generations': 15, 'stall': 10, 'seeds': [1]}}}))
    r = R.run(f)
    spots = r['spots']
    assert any(s['kind'] == 'user' and s['feasibility']['status'] == 'verified' for s in spots)       # power + network confirmed
    assert all(s['feasibility']['status'] == 'unverified' for s in spots if s['kind'] == 'pole')     # new poles never verified
    to = __import__('pyproj').Transformer.from_crs('EPSG:4326', 'EPSG:32632', always_xy=True)
    for s in spots:                                                                                    # nothing in the keep-out zone (+5 m)
        x, y = to.transform(s['lon'], s['lat'])
        assert not (x > x0 + 35 and y > y0 + 35)
    sm = r['recommended']['summary']
    assert 1 <= sm['cameras'] <= 3 and 0 < sm['weightedCoverage']['detect'] <= 1 and sm['criticalCoverage']['detect'] is not None
    assert r['priority']['counts']['high'] > 0 and (f / 'coverage' / 'layer_coverage.png').exists()
    assert any(x['input'].startswith('point cloud') and not x['available'] for x in r['inputs'])     # 2.5D fallback reported
    again = R.run(f)                                                                                   # reproducible
    assert again['recommended']['summary']['weightedCoverage'] == sm['weightedCoverage']
