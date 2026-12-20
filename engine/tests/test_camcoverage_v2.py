"""Camera Coverage v2: existing-camera inventory, detection in drone photos, exact (MILP) plan. Synthetic cases whose
answer is known by construction (geometry, brute force); nothing here is a field result."""
import io
import itertools
import json
import math

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from scipy import sparse

from camcoverage import config, detect, inventory, optimize
from camcoverage import run as R
from camcoverage import visibility as V
from test_coverage import _synthetic_site, flat, see, worker

CRS = 'EPSG:32632'


# ------------------------------------------------------------------ field of view, pixel density, activity angle

def test_pinhole_fov_edges():
    ax = V.axes(0, 0)                                     # looking north, level
    h = math.tan(math.radians(40))                        # 80° horizontal FOV: edge at 40°
    pts = np.array([[0.99 * h * 10, 10, 0], [1.01 * h * 10, 10, 0], [0, -10, 0]])
    _, inside = V.frustum(ax, [0, 0, 0], pts, 80, 45)
    assert inside.tolist() == [True, False, False]


def test_panoramic_180_sees_sideways_but_not_behind():
    ax = V.axes(0, 0)
    pts = np.array([[10 * math.sin(math.radians(a)), 10 * math.cos(math.radians(a)), 0] for a in (0, 85, -85, 95, 180)])
    _, inside = V.frustum(ax, [0, 0, 0], pts, 180, 50, cylindrical=True)
    assert inside.tolist() == [True, True, True, False, False]


def test_zoom_narrows_the_view_exactly():
    z = config.zoomed({'key': 'p', 'name': 'p', 'hfov': 60.0, 'vfov': 34.0}, 4)
    assert math.tan(math.radians(z['hfov'] / 2)) == pytest.approx(math.tan(math.radians(30)) / 4, rel=1e-3)


@pytest.mark.parametrize('key', ['mid-8mp', 'pano-180-16mp'])
def test_pixel_density_threshold_is_the_detection_range(key):
    ln = config.lens(config.merged(), key)
    cyl = ln.get('projection') == 'cylindrical'
    r = V.range_for(ln, 25.0)
    assert V.pixels_per_m(r, ln['width_px'], ln['hfov'], cyl) == pytest.approx(25.0)
    space, cfg = flat(300), config.merged()
    near, far = worker(150, 150 + r * 0.97), worker(150, 150 + r * 1.03)
    for t, expect in ((near, True), (far, False)):
        _, d, _ = see(space, np.array([150, 150, 1.0]), 0, 0, t[None], lens=ln, cfg=cfg)
        assert bool(d[0]) is expect


def test_geometric_view_is_not_enough_for_detection():
    """Seen inside the frustum but too far for 25 px/m: geometric yes, detect no (visibility != image quality)."""
    ln = config.lens(config.merged(), 'wide-4mp')
    space = flat(200)
    g, d, r = see(space, np.array([100, 0.5, 6.0]), 0, 2, worker(100, 0.5 + V.range_for(ln, 25) * 1.5)[None], lens=ln)
    assert g[0] and not d[0] and not r[0]


def test_activity_needs_a_view_not_too_steep():
    """A worker 2 m in front of a camera 10 m up is seen from ~75° above: detectable, but not recognizable for Agent 1."""
    space, cfg = flat(60), config.merged()
    cam = np.array([30, 30, 10.0])
    g, d, r = see(space, cam, 0, 80, worker(30, 32)[None], lens=config.lens(cfg, 'wide-4mp'), cfg={**cfg, 'max_range_m': 120})
    assert d[0] and not r[0]
    _, d2, r2 = see(space, cam, 0, 35, worker(30, 42)[None], lens=config.lens(cfg, 'wide-4mp'), cfg=cfg)
    assert d2[0] and r2[0]                                                  # ~37° below the horizon: fine


def test_occlusion_blocks_activity_and_detection():
    space = flat(60)
    space.occ[29:31, 35, 0:8] = True                                        # an 8 m wall between camera and worker
    _, d, r = see(space, np.array([30, 25, 5.0]), 0, 10, worker(30, 45)[None])
    assert not d[0] and not r[0]


# ------------------------------------------------------------------ MILP

def _brute(A, R_, w, cls, cost, group, is_new, max_new, shares):
    best = None
    for bits in itertools.product([0, 1], repeat=len(cost)):
        s = np.flatnonzero(bits)
        if any((group[s] == g).sum() > 1 for g in np.unique(group)) or (max_new is not None and is_new[s].sum() > max_new):
            continue
        cov = lambda M, m: float((w * m * (M[s].any(0) if len(s) else 0)).sum())
        h = min(cov(R_, cls == 2), shares[0] * w[cls == 2].sum())
        md = min(cov(A, cls == 1), shares[1] * w[cls == 1].sum())
        key = (round(h, 6), round(md, 6), -round(float(cost[s].sum() + is_new[s].sum()), 6))
        if best is None or key > best:
            best = key
    return best


@pytest.mark.parametrize('seed', range(12))
def test_milp_is_the_lexicographic_optimum(seed):
    """Against brute force over every subset: high-zone activity first, then medium detection, then cost."""
    rng = np.random.default_rng(seed)
    nc, n = 12, 40
    A = rng.random((nc, n)) < 0.25
    Rm = A & (rng.random((nc, n)) < 0.6)
    cost = rng.integers(100, 900, nc).astype(float)
    group = np.repeat(np.arange(6), 2)
    is_new = np.ones(nc, bool)
    is_new[:2], cost[:2] = False, 0
    cls, w = rng.integers(0, 3, n), rng.random(n) + 0.5
    max_new = [None, 2, 3][seed % 3]
    cfg = config.merged({'max_cameras': max_new, 'solver': {'coverage_slack': 0.0}})  # strict order
    lv = {'detect': sparse.csr_matrix(A.astype(np.int8)), 'recognize': sparse.csr_matrix(Rm.astype(np.int8))}
    r = optimize.solve(lv, w, cls, cost, group, is_new, cfg)
    s = r['selection']
    shares = (cfg['requirements']['high']['share'], cfg['requirements']['medium']['share'])
    got = (round(min(float((w * (cls == 2) * Rm[s].any(0)).sum()) if s else 0, shares[0] * w[cls == 2].sum()), 6),
           round(min(float((w * (cls == 1) * A[s].any(0)).sum()) if s else 0, shares[1] * w[cls == 1].sum()), 6),
           -round(float(cost[s].sum() + is_new[s].sum()), 6))
    assert np.allclose(got, _brute(A, Rm, w, cls, cost, group, is_new, max_new, shares), atol=1e-4)
    assert all(np.sum(group[s] == g) <= 1 for g in np.unique(group))
    if max_new is not None:
        assert is_new[s].sum() <= max_new


def test_pruning_never_changes_the_optimum():
    rng = np.random.default_rng(7)
    for _ in range(6):
        nc, n = 30, 60
        A = rng.random((nc, n)) < 0.2
        A[5] = A[4] & (rng.random(n) < 0.5)                                  # 5 inside 4, same spot, same cost
        Rm = A & (rng.random((nc, n)) < 0.6)
        cost = np.full(nc, 500.0)
        group = np.repeat(np.arange(10), 3)
        is_new = np.ones(nc, bool)
        cls, w = rng.integers(0, 3, n), np.ones(n)
        lv = {'detect': sparse.csr_matrix(A.astype(np.int8)), 'recognize': sparse.csr_matrix(Rm.astype(np.int8))}
        cfg = config.merged({'max_cameras': 3})
        full = optimize.solve(lv, w, cls, cost, group, is_new, cfg)
        keep = optimize.prune(lv, cost, group)
        sub = optimize.solve({k: v[keep] for k, v in lv.items()}, w, cls, cost[keep], group[keep], is_new[keep], cfg)
        assert [p['objective'] for p in full['phases'][:3]] == pytest.approx([p['objective'] for p in sub['phases'][:3]], abs=1e-6)


def test_no_maximum_meets_targets_and_a_maximum_reports_what_is_missing():
    """Four separate high-priority cells, each covered by one spot only: no maximum -> 4 cameras, all targets met;
    at most 2 -> 2 cameras and the high-zone target reported as not met."""
    n = 4
    A = np.eye(n, dtype=np.int8)
    lv = {'detect': sparse.csr_matrix(A), 'recognize': sparse.csr_matrix(A)}
    w, cls, cost = np.ones(n), np.full(n, 2), np.full(n, 500.0)
    group, is_new = np.arange(n), np.ones(n, bool)
    free = optimize.solve(lv, w, cls, cost, group, is_new, config.merged())
    assert free['newCameras'] == 4 and all(q['met'] for q in free['requirements'])
    capped = optimize.solve(lv, w, cls, cost, group, is_new, config.merged({'max_cameras': 2}))
    assert capped['newCameras'] == 2
    q = capped['requirements'][0]
    assert not q['met'] and q['achievedShare'] == pytest.approx(0.5)
    budget = optimize.solve(lv, w, cls, cost, group, is_new, config.merged({'budget': 1200}))
    assert budget['cost'] <= 1200 and budget['newCameras'] == 2


def test_tolerance_only_when_a_target_cannot_be_reached():
    """100 high cells: one cheap camera sees 60, a second costly one adds only 1 more (61 % is the best possible,
    target 95 %). Strict: both are bought; with the 1 % tolerance the 1-cell camera is dropped. A reachable target is
    never relaxed."""
    A = np.zeros((2, 100), np.int8)
    A[0, :60] = 1
    A[1, 60] = 1
    lv = {'detect': sparse.csr_matrix(A), 'recognize': sparse.csr_matrix(A)}
    args = (np.ones(100), np.full(100, 2), np.array([500.0, 900.0]), np.array([0, 1]), np.array([True, True]))
    strict = optimize.solve(lv, *args, config.merged({'solver': {'coverage_slack': 0.0}}))
    loose = optimize.solve(lv, *args, config.merged({'solver': {'coverage_slack': 0.01}}))
    assert strict['selection'] == [0, 1] and loose['selection'] == [0]
    ok = optimize.solve(lv, *args, config.merged({'requirements': {'high': {'level': 'recognize', 'share': 0.61}}, 'solver': {'coverage_slack': 0.05}}))
    assert ok['selection'] == [0, 1] and ok['requirements'][0]['met']


def test_existing_cameras_are_reused_before_buying():
    """An existing camera (cost 0) and a new one see the same cells: the existing one is kept, nothing is bought."""
    A = np.array([[1, 1, 1, 0], [1, 1, 1, 0], [0, 0, 0, 1]], np.int8)
    lv = {'detect': sparse.csr_matrix(A), 'recognize': sparse.csr_matrix(A)}
    r = optimize.solve(lv, np.ones(4), np.array([2, 2, 2, 1]), np.array([0.0, 600.0, 600.0]), np.array([0, 1, 2]),
                       np.array([False, True, True]), config.merged())
    assert 0 in r['selection'] and 1 not in r['selection'] and 2 in r['selection']


# ------------------------------------------------------------------ inventory

def _site_with_model(tmp_path):
    f, ll, origin = _synthetic_site(tmp_path)
    return f, ll, origin


def test_incomplete_camera_is_flagged_and_not_simulated(tmp_path):
    f, ll, (x0, y0) = _site_with_model(tmp_path)
    lon, lat = ll.transform(x0 + 10, y0 + 10)
    c = inventory.upsert(f, {'lat': lat, 'lon': lon, 'type': 'fixed', 'heightM': 6})
    assert c['verification'] == 'needs verification' and not c['simulated']
    assert 'resolution and field of view' in c['blocking'] and 'orientation (pan and tilt)' in c['blocking']
    c = inventory.upsert(f, {**c, 'widthPx': 1920, 'heightPx': 1080, 'hfov': 90, 'pan': 45, 'tilt': 20})
    assert c['simulated'] and c['blocking'] == []
    ln = inventory.lens_of(c)                                           # vertical FOV derived from the image aspect
    assert ln['vfov'] == pytest.approx(math.degrees(2 * math.atan(math.tan(math.radians(45)) * 1080 / 1920)), abs=0.01)
    with pytest.raises(ValueError):
        inventory.upsert(f, {**c, 'hfov': 500})


def test_detection_candidates_confirm_reject_and_manual_correction(tmp_path):
    """A stub detector (one box) on a synthetic DJI photo above the site: a candidate is created at the projected
    spot, confirmed with corrected data, another rejected; a second detection 2 m away merges into the same record."""
    f, ll, (x0, y0) = _site_with_model(tmp_path)
    surf = detect.Surface(f)
    lon, lat = ll.transform(x0 + 30, y0 + 15)
    photo = _dji_photo(lat, lon, rel_alt=40.0, yaw=0.0, pitch=-90.0)

    class Stub:
        name = 'stub'

        def __call__(self, im):
            return [{'box': [1990, 1490, 2010, 1510], 'score': 0.4, 'query': 'a security camera'}]
    rep = detect.run(f, [('a.jpg', photo)], detector=Stub(), surf=surf)
    assert rep['detections'] == 1 and rep['candidates'] == 1 and rep['unplaced'] == 0
    cands = [c for c in inventory.load(f) if c['status'] == 'candidate']
    assert len(cands) == 1 and cands[0]['source'] == 'detected'
    assert (f / 'coverage' / 'detections' / cands[0]['detection']['views'][0]['crop']).exists()
    rep2 = detect.run(f, [('b.jpg', photo)], detector=Stub(), surf=surf)        # same spot again -> merged
    assert rep2['candidates'] == 1 and len([c for c in inventory.load(f) if c['status'] == 'candidate']) == 1
    c = inventory.upsert(f, {**cands[0], 'status': 'confirmed', 'lat': lat, 'lon': lon, 'heightM': 7, 'widthPx': 2560, 'heightPx': 1440,
                             'hfov': 84, 'vfov': 45, 'pan': 90, 'tilt': 20, 'type': 'fixed', 'adjustable': 'no'})
    assert c['status'] == 'confirmed' and c['simulated'] and c['heightM'] == 7
    nothing = detect.run(f, [('c.jpg', photo)], detector=lambda im: [], surf=surf)
    assert nothing['detections'] == 0 and any('does not mean' in n for n in nothing['notes'])  # no hit != no camera


# ------------------------------------------------------------------ coordinate projection

def _dji_photo(lat, lon, rel_alt, yaw, pitch, w=4000, h=3000, f35=24):
    from PIL import Image
    im = Image.new('RGB', (w, h), (120, 120, 120))
    ex = Image.Exif()
    dms = lambda v: (int(abs(v)), int(abs(v) * 60 % 60), round(abs(v) * 3600 % 60, 4))
    ex[0x8825] = {1: 'N' if lat >= 0 else 'S', 2: dms(lat), 3: 'E' if lon >= 0 else 'W', 4: dms(lon)}
    sub = ex.get_ifd(0x8769)
    sub[0xA405] = f35
    xmp = (f'<x:xmpmeta><rdf:Description drone-dji:RelativeAltitude="+{rel_alt}" drone-dji:GimbalYawDegree="{yaw}" '
           f'drone-dji:GimbalPitchDegree="{pitch}" drone-dji:GimbalRollDegree="0"/></x:xmpmeta>')
    buf = io.BytesIO()
    im.save(buf, 'JPEG', exif=ex, comment=xmp.encode(), quality=70)
    return buf.getvalue()


def test_photo_metadata_and_nadir_projection(tmp_path):
    f, ll, (x0, y0) = _site_with_model(tmp_path)
    surf = detect.Surface(f)
    lon, lat = ll.transform(x0 + 15, y0 + 45)
    meta = detect.read_meta(_dji_photo(lat, lon, 40.0, 0.0, -90.0))
    assert meta['relAlt'] == 40.0 and meta['pitch'] == -90.0 and meta['f35'] == 24 and meta['lat'] == pytest.approx(lat, abs=1e-6)
    to = Transformer.from_crs('EPSG:4326', CRS, always_xy=True)
    gx, gy = to.transform(lon, lat)
    (o, d), why = detect.photo_ray(meta, 2000, 1500, surf)              # image centre -> straight below
    hit = detect.march(o, d, surf)
    assert why is None and hit[0] == pytest.approx(gx, abs=0.3) and hit[1] == pytest.approx(gy, abs=0.3)
    fx = detect.fx_px(meta)                                             # 200 px to the right (east, yaw 0) at 40 m
    (o, d), _ = detect.photo_ray(meta, 2200, 1500, surf)
    hit = detect.march(o, d, surf)
    assert hit[0] - gx == pytest.approx(40 * 200 / fx, abs=0.3) and hit[1] == pytest.approx(gy, abs=0.3)
    (o, d), _ = detect.photo_ray(meta, 2000, 1300, surf)               # 200 px up in the image = north
    assert detect.march(o, d, surf)[1] - gy == pytest.approx(40 * 200 / fx, abs=0.3)


def test_two_photos_triangulate_a_camera_with_its_height():
    p = np.array([10.0, 20.0, 6.0])                                      # a camera 6 m up
    rays = []
    for o in (np.array([0.0, 0.0, 40.0]), np.array([30.0, 5.0, 45.0]), np.array([5.0, 40.0, 38.0])):
        d = (p - o) / np.linalg.norm(p - o)
        rays.append((o, d))
    x, err = detect.triangulate(rays)
    assert np.allclose(x, p, atol=1e-6) and err < 1e-6


def test_missing_metadata_is_reported_not_guessed(tmp_path):
    f, ll, (x0, y0) = _site_with_model(tmp_path)
    surf = detect.Surface(f)
    from PIL import Image
    buf = io.BytesIO()
    Image.new('RGB', (800, 600)).save(buf, 'JPEG')
    ray, why = detect.photo_ray(detect.read_meta(buf.getvalue()), 400, 300, surf)
    assert ray is None and 'GPS' in why


# ------------------------------------------------------------------ end to end: reuse, re-aim, improvement

def _settings(f, ll, x0, y0, config_over):
    hz = [list(ll.transform(x0 + dx, y0 + dy)) for dx, dy in ((5, 5), (22, 5), (22, 22), (5, 22), (5, 5))]
    (f / 'coverage').mkdir(exist_ok=True)
    (f / 'coverage' / 'settings.json').write_text(json.dumps({'mounts': [], 'points': [], 'obstacles': [], 'zones': [
        {'geometry': {'type': 'Polygon', 'coordinates': [hz]}, 'class': 'high'}],
        'config': {'pan_step_deg': 30, 'tilts_deg': [20.0, 35.0], 'lenses': ['wide-4mp', 'mid-8mp'],
                   'ga': {'population': 10, 'generations': 5, 'stall': 3, 'seeds': [1]}, **config_over}}))


def test_plan_reuses_reaims_and_improves_on_the_existing_cameras(tmp_path):
    """An existing camera on a bracket points away from the high zone. The plan must re-aim it (within its limits)
    rather than buy a camera, and the plan's high-zone coverage must beat the cameras as installed."""
    f, ll, (x0, y0) = _site_with_model(tmp_path)
    _settings(f, ll, x0, y0, {})
    lon, lat = ll.transform(x0 + 6, y0 + 30)
    inventory.upsert(f, {'lat': lat, 'lon': lon, 'heightM': 7, 'type': 'fixed', 'widthPx': 3840, 'heightPx': 2160, 'hfov': 86, 'vfov': 46,
                         'pan': 0, 'tilt': 20, 'adjustable': 'bracket', 'panMin': 90, 'panMax': 180, 'tiltMin': 15, 'tiltMax': 40, 'power': 'yes', 'network': 'yes'})
    r = R.run(f)
    plan = r['plan']
    ex = plan['existing'][0]
    assert ex['action'] == 'reorient' and 90 <= ex['why']['pan'] <= 180 and 15 <= ex['why']['tilt'] <= 40
    rows = {m['method']: m for m in r['comparison']['methods']}
    assert rows['MILP (HiGHS)']['high'] > rows['Existing cameras only (as installed)']['high']
    assert plan['totals']['reorientCost'] == config.DEFAULTS['reorient_cost']
    assert all(q['met'] for q in plan['requirements']) or plan['totals']['newCameras'] > 0
    hi = r['recommended']['summary']['byClass']['high']
    assert hi['recognize'] == pytest.approx(rows['MILP (HiGHS)']['high'], abs=0.02)


def test_fixed_existing_camera_is_never_turned(tmp_path):
    f, ll, (x0, y0) = _site_with_model(tmp_path)
    _settings(f, ll, x0, y0, {'max_cameras': 0})
    lon, lat = ll.transform(x0 + 6, y0 + 30)
    inventory.upsert(f, {'lat': lat, 'lon': lon, 'heightM': 7, 'widthPx': 3840, 'heightPx': 2160, 'hfov': 86, 'pan': 0, 'tilt': 20, 'adjustable': 'no'})
    r = R.run(f)
    assert r['plan']['totals']['newCameras'] == 0
    assert r['plan']['existing'][0]['action'] in ('retain', 'not needed')
    assert not r['plan']['requirements'][0]['met']                     # reported, not hidden


def test_nothing_to_monitor_is_an_explicit_error(tmp_path):
    f, ll, (x0, y0) = _site_with_model(tmp_path)
    with pytest.raises(ValueError, match='Nothing to monitor'):
        R.run(f)


def test_site_photos_are_reused_from_site_and_drone(tmp_path, monkeypatch):
    """The photos given on Site & Drone are found without a new upload: the upload copy whose photo list matches the
    site's WebODM task, else the WebODM originals; nothing when neither is left."""
    from heatsim import analysis_api as A
    up, gps, site = tmp_path / 'uploads', tmp_path / 'gps', tmp_path / 'site'
    for d in (up / 'other', up / 'mine', gps, site):
        d.mkdir(parents=True)
    names = [f'DJI_{i:04d}.JPG' for i in range(10)]
    (gps / 'task-1.json').write_text(json.dumps({n: [0, 0] for n in names}))
    (up / 'other' / 'X.JPG').write_bytes(b'x')
    for n in names:
        (up / 'mine' / n).write_bytes(b'jpg')
    (site / 'analysis.json').write_text(json.dumps({'source': {'webodm': {'project': 4, 'task': 'task-1'}}}))
    monkeypatch.setattr(A, 'UPLOADS', up)
    monkeypatch.setattr(A, 'PHOTO_GPS', gps)
    sp = A._site_photos(site)
    assert sp['source'] == 'upload' and sp['names'] == names and sp['dir'].endswith('mine')
    assert A._photo_loader(sp, names[0])() == b'jpg'
    import shutil
    shutil.rmtree(up / 'mine')
    sp = A._site_photos(site)
    assert sp['source'] == 'webodm' and sp['webodm'] == {'project': 4, 'task': 'task-1'} and len(sp['names']) == 10
    (gps / 'task-1.json').unlink()
    assert A._site_photos(site)['names'] == []


def test_detection_reads_site_photos_one_at_a_time(tmp_path):
    f, ll, (x0, y0) = _site_with_model(tmp_path)
    lon, lat = ll.transform(x0 + 30, y0 + 15)
    reads = []

    def loader(n):
        def go():
            reads.append(n)
            return _dji_photo(lat, lon, 40.0, 0.0, -90.0)
        return go
    rep = detect.run(f, [(n, loader(n)) for n in ('a.jpg', 'b.jpg')], detector=lambda im: [], surf=detect.Surface(f))
    assert rep['photos'] == 2 and reads == ['a.jpg', 'b.jpg']


def test_paused_camera_search_resumes_where_it_stopped(tmp_path):
    """A search paused after photo 2 of 3 and resumed gives the same cameras as one run straight through, without
    looking at photos 1-2 again."""
    import json as _json
    f, ll, (x0, y0) = _site_with_model(tmp_path)
    surf = detect.Surface(f)
    lon, lat = ll.transform(x0 + 30, y0 + 15)
    photo = _dji_photo(lat, lon, rel_alt=40.0, yaw=0.0, pitch=-90.0)
    seen = []

    def stub(im):
        seen.append(1)
        return [{'box': [1990, 1490, 2010, 1510], 'score': 0.4, 'query': 'a security camera'}]
    photos = [(n, photo) for n in ('a.jpg', 'b.jpg', 'c.jpg')]
    saved = {}

    class Paused(Exception):
        pass

    def progress(m):
        if m.startswith('looking for cameras in photo 3'):
            raise Paused()
    with pytest.raises(Paused):
        detect.run(f, photos, detector=stub, surf=surf, progress=progress,
                   checkpoint=lambda k, views: saved.update(next=k, views=_json.loads(_json.dumps(views))))
    assert saved['next'] == 2 and len(saved['views']) == 2 and len(seen) == 2
    rep = detect.run(f, photos, detector=stub, surf=surf, start=saved['next'], views=saved['views'])
    assert len(seen) == 3 and rep['detections'] == 3 and rep['candidates'] == 1
    cand = [c for c in inventory.load(f) if c['status'] == 'candidate'][0]
    assert {v['photo'] for v in cand['detection']['views']} == {'a.jpg', 'b.jpg', 'c.jpg'}


def test_confirmed_work_areas_set_the_priority(tmp_path):
    """A confirmed excavation becomes high priority, a confirmed road medium (defaults); a candidate counts for nothing
    until the supervisor confirms it; a kind set to 'normal' adds nothing."""
    from camcoverage import areas
    f, ll, (x0, y0) = _site_with_model(tmp_path)
    sq = lambda a, b: {'type': 'Polygon', 'coordinates': [[list(ll.transform(x0 + dx, y0 + dy)) for dx, dy in ((a, a), (b, a), (b, b), (a, b), (a, a))]]}
    pit = areas.upsert(f, {'type': 'excavation', 'status': 'candidate', 'geometry': sq(8, 18)})
    _, _, site, prio = R.prepare(f)
    assert (prio['class'] == 2).sum() == 0                               # a candidate is not used
    areas.upsert(f, {**pit, 'status': 'confirmed'})
    areas.upsert(f, {'type': 'road', 'geometry': sq(38, 48)})
    _, _, site, prio = R.prepare(f)
    x, y = site.cells[:, 0] - x0, site.cells[:, 1] - y0
    inside = lambda a, b: (x > a + 1) & (x < b - 1) & (y > a + 1) & (y < b - 1)
    assert (prio['class'][inside(8, 18)] == 2).all() and (prio['class'][inside(38, 48)] == 1).all()
    assert any(r['layer'] == 'siteAreas' and r['available'] for r in prio['report'])
    (f / 'coverage' / 'settings.json').write_text(json.dumps({'mounts': [], 'zones': [], 'points': [], 'obstacles': [],
                                                              'config': {'area_priority': {'road': 'normal'}}}))
    _, _, site, prio = R.prepare(f)
    assert (prio['class'][inside(38, 48)] == 0).all() and (prio['class'][inside(8, 18)] == 2).all()
    with pytest.raises(ValueError):
        areas.upsert(f, {'type': 'parking', 'geometry': sq(1, 2)})
