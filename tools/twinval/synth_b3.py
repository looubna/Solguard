"""Synthetic B3 data: a site camera with a known pose and lens, surveyed ground marks, and a calibration to test.

Independent of engine/twinval and of workload/camreg: own pinhole + Brown radial lens model (k1, k2, same convention as
OpenCV), own ray / terrain intersection on the analytic terrain. Writes
  product/    calibration.json (the calibration under test, in SOLGUARD's stored format: K, dist [k1, k2], R, t relative
              to 'origin', size), dem.tif (0.25 m terrain), product.json
  reference/  marks.csv (surveyed mark id, E, N, z; image pixel u, v clicked by a person, '' if not visible),
              camera_survey.json (surveyed camera position, if the case has one)
  truth/      truth.json (true camera, per-mark true pixel, the ground error the calibration under test really makes)
  generation.json
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

CRS = 'EPSG:32640'
E0, N0 = 332000.0, 2778000.0
SIZE_M, DEM_RES = 120.0, 0.25
W, H = 1920, 1080
ORIGIN = np.array([E0 + 60.0, N0 + 20.0, 20.0])         # local frame origin (as SOLGUARD's scene origin)

CASES = {
    # true camera: pitch (deg, negative = down), height (m), fov (deg), lens k1/k2; marks layout; calibration errors.
    # 'expect' is the outcome derived from the truth numbers (true error per mark, true pose error) and the rules.
    'good':               {'expect': 'PASS'},
    'nadir_like':         {'pitch': -65, 'height': 25, 'expect': 'PASS'},                 # steep view
    'shallow_yaw':        {'pitch': -14, 'height': 8, 'cal_yaw': 0.25, 'expect': 'PASS'},  # sideways error: grows only linearly
    'shallow_pitch_0p25': {'pitch': -14, 'height': 8, 'cal_pitch': 0.25, 'expect': 'PASS'},  # range error grows ~ d^2 / h: max 0.75 m
    'shallow_pitch_0p5':  {'pitch': -14, 'height': 8, 'cal_pitch': 0.5, 'expect': 'FAIL'},
    'wide_lens_ok':       {'fov': 110, 'k1': -0.28, 'k2': 0.07, 'layout': 'spread_wide', 'expect': 'PASS'},
    'wide_lens_low_cov':  {'fov': 110, 'k1': -0.28, 'k2': 0.07, 'expect': 'INCONCLUSIVE'},  # marks cover 26 % < 30 %
    'distortion_ignored': {'fov': 110, 'k1': -0.28, 'k2': 0.07, 'layout': 'spread_wide', 'cal_dist': [0.0, 0.0], 'expect': 'FAIL'},
    'focal_3pct':         {'cal_focal': 1.03, 'expect': 'PASS'},                          # under the ground limits here
    'focal_8pct':         {'cal_focal': 1.08, 'expect': 'FAIL'},
    'pose_shift_0p6':     {'cal_shift': (0.6, 0.0, 0.0), 'cal_refit': True, 'expect': 'FAIL'},  # refit turns it 1.3 deg > 1 deg
    'pose_shift_1p5':     {'cal_shift': (1.5, 0.0, 0.0), 'cal_refit': True, 'expect': 'FAIL'},
    'height_0p8':         {'cal_shift': (0.0, 0.0, 0.8), 'expect': 'FAIL'},               # lens 0.8 m too high: ground errors
    'yaw_1p5':            {'cal_yaw': 1.5, 'expect': 'FAIL'},
    'clustered':          {'layout': 'cluster', 'expect': 'INCONCLUSIVE'},                # all marks in one corner of the image
    'line':               {'layout': 'line', 'expect': 'INCONCLUSIVE'},                   # marks along one line: no area
    'occluded':           {'occluder': True, 'expect': 'INCONCLUSIVE'},                   # 4 marks hidden behind containers
    'no_camera_survey':   {'camera_survey': False, 'expect': 'INCONCLUSIVE'},
    'clicks_swapped':     {'swap_clicks': ('M03', 'M09'), 'expect': 'FAIL'},             # two marks clicked in each other's place
    'mark_typo':          {'mark_typo': {'M05': (2.0, 0.0)}, 'expect': 'FAIL'},          # one surveyed coordinate 2 m off
}



def terrain(e, n):
    x, y = np.asarray(e) - E0, np.asarray(n) - N0
    return 20.0 + 0.015 * x + 0.03 * y + 0.25 * np.sin(x / 15.0) * np.cos(y / 19.0)


def rot(yaw, pitch, roll=0.0):
    """World -> camera rotation, OpenCV axes (x right, y down, z forward); yaw 0 = north, clockwise; pitch < 0 down."""
    yw, pt, rl = map(math.radians, (yaw, pitch, roll))
    f = np.array([math.sin(yw) * math.cos(pt), math.cos(yw) * math.cos(pt), math.sin(pt)])
    r = np.array([math.cos(yw), -math.sin(yw), 0.0])
    d = np.cross(f, r)
    Rr = np.array([[math.cos(rl), math.sin(rl), 0], [-math.sin(rl), math.cos(rl), 0], [0, 0, 1]])
    return Rr @ np.stack([r, d, f])


def project(P, K, R, C, k1, k2):
    """World points (local) -> pixels; None where behind the camera."""
    pc = (np.asarray(P) - C) @ R.T
    z = pc[:, 2]
    x, y = pc[:, 0] / z, pc[:, 1] / z
    r2 = x * x + y * y
    s = 1 + k1 * r2 + k2 * r2 * r2
    uv = np.c_[K[0, 0] * x * s + K[0, 2], K[1, 1] * y * s + K[1, 2]]
    uv[z <= 0] = np.nan
    return uv


def pixel_to_ground(uv, K, R, C, k1, k2):
    """Own inverse: undistort by fixed-point iteration, then march the ray to the analytic terrain (bisection, 1 mm)."""
    out = []
    for u, v in uv:
        xd, yd = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
        x, y = xd, yd
        for _ in range(50):
            r2 = x * x + y * y
            s = 1 + k1 * r2 + k2 * r2 * r2
            x, y = xd / s, yd / s
        d = R.T @ np.array([x, y, 1.0])
        d /= np.linalg.norm(d)
        lo, hi, hit = 0.0, None, None
        for s_ in np.arange(0.25, 600, 0.25):
            p = C + d * s_
            if p[2] + ORIGIN[2] <= terrain(p[0] + ORIGIN[0], p[1] + ORIGIN[1]):
                hi = s_
                break
            lo = s_
        if hi is None:
            out.append((np.nan, np.nan))
            continue
        for _ in range(40):
            mid = (lo + hi) / 2
            p = C + d * mid
            if p[2] + ORIGIN[2] <= terrain(p[0] + ORIGIN[0], p[1] + ORIGIN[1]):
                hi = mid
            else:
                lo = mid
        p = C + d * hi
        out.append((p[0] + ORIGIN[0], p[1] + ORIGIN[1]))
    return np.array(out)


def _marks(layout, rng, K, R, C, k1, k2):
    """12 marks on the ground, inside the view, by layout."""
    pts, tries = [], 0
    while len(pts) < 12 and tries < 20000:
        tries += 1
        if layout == 'cluster':
            u, v = rng.uniform(80, 520), rng.uniform(700, 1020)
        elif layout == 'spread_wide':
            u, v = rng.uniform(60, W - 60), rng.uniform(H * 0.22, H - 40)
        elif layout == 'line':
            u, v = rng.uniform(100, 1820), 760 + rng.normal(0, 4)
        else:
            u, v = rng.uniform(80, W - 80), rng.uniform(H * 0.35, H - 60)
        g = pixel_to_ground([(u, v)], K, R, C, k1, k2)[0]
        if np.isfinite(g).all() and np.hypot(g[0] - C[0] - ORIGIN[0], g[1] - C[1] - ORIGIN[1]) < 90:
            if all(np.hypot(g[0] - q[0], g[1] - q[1]) > 3 for q in pts):
                pts.append(g)
    return np.array(pts)


def generate(out: Path, case: str, seed: int = 3) -> dict:
    p = CASES[case]
    rng = np.random.default_rng(seed)
    fov, k1, k2 = p.get('fov', 80), p.get('k1', -0.08), p.get('k2', 0.01)
    f = (W / 2) / math.tan(math.radians(fov) / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    yaw, pitch = 10.0, p.get('pitch', -32)
    C = np.array([0.0, 0.0, terrain(ORIGIN[0], ORIGIN[1]) - ORIGIN[2] + p.get('height', 12.0)])
    R = rot(yaw, pitch, 0.4)
    marks = _marks(p.get('layout', 'spread'), rng, K, R, C, k1, k2)
    ids = [f'M{i + 1:02d}' for i in range(len(marks))]
    z = terrain(marks[:, 0], marks[:, 1])
    P = np.c_[marks[:, 0] - ORIGIN[0], marks[:, 1] - ORIGIN[1], z - ORIGIN[2]]
    uv_true = project(P, K, R, C, k1, k2)
    hidden = set(ids[2:6]) if p.get('occluder') else set()            # behind containers: not visible, not clicked
    clicks = uv_true + rng.normal(0, 0.5, uv_true.shape)               # a person clicking (0.5 px)
    if 'swap_clicks' in p:
        a, b = (ids.index(k) for k in p['swap_clicks'])
        clicks[[a, b]] = clicks[[b, a]]
    surv = np.c_[marks, z] + np.c_[rng.normal(0, 0.015, (len(marks), 2)), rng.normal(0, 0.02, len(marks))]
    for k, d in p.get('mark_typo', {}).items():
        surv[ids.index(k), :2] += d

    # the calibration under test
    Kc = K.copy()
    Kc[0, 0] *= p.get('cal_focal', 1.0)
    Kc[1, 1] *= p.get('cal_focal', 1.0)
    dc = p.get('cal_dist', [k1, k2])
    Rc = rot(yaw + p.get('cal_yaw', 0.0) + rng.normal(0, 0.02), pitch + p.get('cal_pitch', 0.0) + rng.normal(0, 0.02), 0.4)
    Cc = C + np.asarray(p.get('cal_shift', (0, 0, 0))) + rng.normal(0, 0.05, 3)
    if p.get('cal_refit'):   # a position error that the orientation partly compensates (as a fit does): aim at the same centre point
        tgt = C + R.T @ np.array([0, 0, 30.0])
        fwd = (tgt - Cc) / np.linalg.norm(tgt - Cc)
        yw, pt = math.degrees(math.atan2(fwd[0], fwd[1])), math.degrees(math.asin(fwd[2]))
        Rc = rot(yw, pt, 0.4)
    cal = {'K': Kc.tolist(), 'dist': [float(dc[0]), float(dc[1])], 'R': Rc.tolist(), 't': (-Rc @ Cc).tolist(), 'size': [W, H],
           'origin': ORIGIN.tolist(), 'crs': CRS, 'source': 'synthetic calibration (tools/twinval/synth_b3.py)'}

    out = Path(out)
    for sub in ('product', 'reference', 'truth'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / 'product' / 'calibration.json').write_text(json.dumps(cal, indent=1))
    import rasterio
    from rasterio.transform import from_origin
    m = int(SIZE_M / DEM_RES)
    gy, gx = np.mgrid[0:m, 0:m]
    dem = terrain(E0 + (gx + 0.5) * DEM_RES, N0 + SIZE_M - (gy + 0.5) * DEM_RES).astype(np.float32)
    with rasterio.open(out / 'product' / 'dem.tif', 'w', driver='GTiff', width=m, height=m, count=1, dtype='float32', crs=CRS,
                       transform=from_origin(E0, N0 + SIZE_M, DEM_RES, DEM_RES), nodata=-9999.0) as d:
        d.write(dem[None])
    (out / 'product' / 'product.json').write_text(json.dumps({'crs': CRS, 'calibration': 'calibration.json', 'dem': 'dem.tif',
                                                              'camera': 'CAM-A (synthetic)', 'source': 'synthetic'}, indent=1))
    with open(out / 'reference' / 'marks.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'E', 'N', 'z', 'crs', 'u', 'v', 'method'])
        for i, k in enumerate(ids):
            vis = k not in hidden
            w.writerow([k, f'{surv[i, 0]:.4f}', f'{surv[i, 1]:.4f}', f'{surv[i, 2]:.4f}', CRS,
                        f'{clicks[i, 0]:.2f}' if vis else '', f'{clicks[i, 1]:.2f}' if vis else '', 'RTK GNSS + click (synthetic)'])
    if p.get('camera_survey', True):
        cs = C + ORIGIN + rng.normal(0, 0.02, 3)
        (out / 'reference' / 'camera_survey.json').write_text(json.dumps({'E': cs[0], 'N': cs[1], 'z': cs[2], 'crs': CRS,
                                                                          'method': 'RTK GNSS at the lens (synthetic)'}))
    # truth: what the calibration under test really does with every (true) mark pixel
    g_cal = pixel_to_ground(clicks, Kc, Rc, Cc, dc[0], dc[1])
    truth = {'case': case, 'expect': p['expect'],
             'camera': {'K': K.tolist(), 'k1': k1, 'k2': k2, 'R': R.tolist(), 'C_local': C.tolist(), 'C_crs': (C + ORIGIN).tolist(),
                        'yaw': yaw, 'pitch': pitch, 'fov': fov},
             'lens_error': bool('cal_dist' in p or 'cal_focal' in p),
             'reference_error': bool('swap_clicks' in p or 'mark_typo' in p),   # wrong survey / clicks, not a wrong camera
             'calibration_error': {'position_m': float(np.linalg.norm(Cc - C)),
                                   'angle_deg': float(np.degrees(np.arccos(np.clip((np.trace(Rc @ R.T) - 1) / 2, -1, 1))))},
             'marks': {k: {'true_E': float(marks[i, 0]), 'true_N': float(marks[i, 1]), 'survey_E': float(surv[i, 0]),
                           'survey_N': float(surv[i, 1]), 'visible': k not in hidden, 'true_u': float(uv_true[i, 0]), 'true_v': float(uv_true[i, 1]),
                           'expected_ground_error_m': float(np.hypot(g_cal[i, 0] - surv[i, 0], g_cal[i, 1] - surv[i, 1]))}
                       for i, k in enumerate(ids)}}
    (out / 'truth' / 'truth.json').write_text(json.dumps(truth, indent=1))
    gen = {'generator': 'tools/twinval/synth_b3.py', 'case': case, 'seed': seed, 'parameters': p,
           'world': {'crs': CRS, 'image': [W, H], 'click_noise_px': 0.5, 'rtk_noise_m': {'h': 0.015, 'v': 0.02}, 'dem_res_m': DEM_RES}}
    (out / 'generation.json').write_text(json.dumps(gen, indent=1))
    return gen
