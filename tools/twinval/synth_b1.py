"""Synthetic B1 data: an orthophoto and a DSM with ground-control targets, and their 'RTK survey'.

Independent of engine/twinval (no import from it): its own target rendering and error model. Writes
  product/    ortho.tif (RGB, 0.10 m), dsm.tif (0.20 m), product.json (CRS, vertical datum, GCPs used)
  reference/  survey.csv  (what a field survey would deliver, in the CRS / units / datum the case declares)
  truth/      truth.json  (the true reconstruction error of every target: what the validator should find)
  generation.json (case, seed, parameters)
The 'true' world: flat-ish ground in UTM 40N (EPSG:32640), 8 targets (2 x 2 black/white squares, 1.0 m wide, random
rotation). The reconstruction error (shift, rotation, per-target distortion, vertical bias) moves where the targets
appear in the product; the survey adds RTK noise (1.5 cm horizontal, 2 cm vertical).
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

CRS = 'EPSG:32640'
E0, N0 = 330000.0, 2776000.0            # south-west corner of the site
SIZE_M = 120.0
ORTHO_RES, DSM_RES = 0.10, 0.20
TARGET_M = 1.0

CASES = {
    # name: reconstruction error + survey options + expected rule outcome (truth)
    'good':                 {'shift': (0.04, -0.03), 'rot_deg': 0.01, 'noise_m': 0.02, 'vbias': 0.06, 'expect_h': 'PASS'},
    'shift_0p26':           {'shift': (0.26, 0.0), 'noise_m': 0.0, 'expect_h': 'PASS'},     # just under 3 x 0.10 m
    'shift_0p34':           {'shift': (0.34, 0.0), 'noise_m': 0.0, 'expect_h': 'FAIL'},     # just over
    'shift_0p5':            {'shift': (0.35, 0.36), 'noise_m': 0.02, 'expect_h': 'FAIL'},
    'rotated_0p4':          {'rot_deg': 0.4, 'noise_m': 0.0, 'expect_h': 'PASS'},           # ~0.29 m at the ring: just under
    'rotated_0p5':          {'rot_deg': 0.5, 'noise_m': 0.0, 'expect_h': 'FAIL'},           # ~0.37 m: over
    'vbias_0p8':            {'shift': (0.02, 0.02), 'vbias': 0.8, 'expect_h': 'PASS'},
    'few_checks':           {'roles': ['control'] * 5 + ['check'] * 3, 'expect_h': 'INCONCLUSIVE'},
    'occluded':             {'hidden': ['GCP6', 'GCP7'], 'expect_h': 'INCONCLUSIVE'},       # 2 of 4 check targets not visible
    'typo_1m':              {'typo': {'GCP8': (1.0, 0.0)}, 'expect_h': 'FAIL'},             # one check point surveyed 1 m off
    'en_swapped':           {'en_swap': True, 'expect_h': 'REFUSED'},                       # easting / northing columns exchanged
    'id_swap_checks':       {'swap': ('GCP7', 'GCP8'), 'expect_h': 'PASS'},                 # labels of 2 check points exchanged: geometry unchanged, not detectable (documented limit)
    'wgs84':                {'survey_crs': 'EPSG:4326', 'expect_h': 'PASS'},                # lon/lat survey, converted
    'feet':                 {'survey_units': 'ft', 'expect_h': 'PASS'},                     # survey in feet, declared
    'feet_undeclared':      {'survey_units': 'ft', 'declare_units': 'm', 'expect_h': 'REFUSED'},  # feet typed as metres
    'check_used':           {'used_extra': ['GCP8'], 'expect_h': 'REFUSED'},                # a check point given to WebODM
    'datum_mismatch':       {'survey_datum': 'WGS84-ellipsoid', 'expect_h': 'PASS', 'expect_v': 'INCONCLUSIVE'},
    # layouts for the advisory spread warnings (verdict unaffected); 'recommended' = approved 5 control + 5 check
    'recommended_5_5':      {'layout': 'recommended', 'expect_h': 'PASS', 'expect_warn': []},
    'small_layout':         {'layout': 'small', 'expect_h': 'PASS', 'expect_warn': ['small layout']},
    'bunched_checks':       {'layout': 'bunched', 'expect_h': 'PASS', 'expect_warn': ['bunched', 'quarters']},
    'datum_with_separation': {'survey_datum': 'WGS84-ellipsoid', 'separation': -31.4, 'vbias': 0.05, 'expect_h': 'PASS'},
}
IDS = [f'GCP{i}' for i in range(1, 9)]
ROLES = ['control'] * 4 + ['check'] * 4


def _layout(p, c, rng, roles):
    """Target ids, true positions and roles. 'ring' (default, the original 8 targets on a 42 m ring, controls on one
    half), 'recommended' (5 control: 4 corners + centre; 5 check spread inside), 'small' (all within ~8 m),
    'bunched' (controls at the corners, 5 checks in one corner)."""
    kind = p.get('layout', 'ring')
    if kind == 'ring':
        ang = np.linspace(0, 2 * np.pi, len(IDS), endpoint=False) + 0.3
        return IDS, {i: c + 42 * np.array([math.cos(a), math.sin(a)]) + rng.normal(0, 3, 2) for i, a in zip(IDS, ang)}, roles
    ids = [f'GCP{i}' for i in range(1, 11)]
    ctl = [(-48, -48), (48, -48), (48, 48), (-48, 48), (0, 0)]
    chk = {'recommended': [(-25, -2), (25, 3), (2, 27), (-3, -27), (30, -30)],
           'small': [(-6, 1), (6, -1), (0, 6), (1, -6), (4, 4)],
           'bunched': [(30, 30), (36, 33), (33, 38), (40, 40), (37, 30)]}[kind]
    if kind == 'small':
        ctl = [(-8, -8), (8, -8), (8, 8), (-8, 8), (0, 0.5)]
    pos = [c + np.array(q, float) + rng.normal(0, 0.5, 2) for q in ctl + chk]
    return ids, dict(zip(ids, pos)), ['control'] * 5 + ['check'] * 5


def surface(e, n):
    """True ground height (EGM96 metres)."""
    x, y = e - E0, n - N0
    return 12.0 + 0.02 * x + 0.01 * y + 0.15 * np.sin(x / 9.0) * np.cos(y / 13.0)


def _distort(p, c, shift, rot_deg, scale):
    a = math.radians(rot_deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (R @ (np.asarray(p) - c)) * scale + c + np.asarray(shift)


def _undistort(q, c, shift, rot_deg, scale):
    a = math.radians(rot_deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return R.T @ ((np.asarray(q) - c - np.asarray(shift)) / scale) + c


def _write(path, arr, res, count, dtype, nodata=None):
    import rasterio
    from rasterio.transform import from_origin
    prof = {'driver': 'GTiff', 'width': arr.shape[-1], 'height': arr.shape[-2], 'count': count, 'dtype': dtype, 'crs': CRS,
            'transform': from_origin(E0, N0 + SIZE_M, res, res), 'compress': 'deflate'}
    if nodata is not None:
        prof['nodata'] = nodata
    with rasterio.open(path, 'w', **prof) as d:
        d.write(arr if count > 1 else arr[None])


def generate(out: Path, case: str, seed: int = 1) -> dict:
    p = CASES[case]
    rng = np.random.default_rng(seed)
    c = np.array([E0 + SIZE_M / 2, N0 + SIZE_M / 2])
    shift, rot, scale = p.get('shift', (0.0, 0.0)), p.get('rot_deg', 0.0), p.get('scale', 1.0)
    vbias, noise = p.get('vbias', 0.0), p.get('noise_m', 0.0)
    roles = p.get('roles', ROLES)
    # targets on a ring (spread over the site) with random rotation
    IDS, true, roles = _layout(p, c, rng, roles)
    rot_t = {i: rng.uniform(0, 90) for i in IDS}
    prod = {i: _distort(true[i], c, shift, rot, scale) + rng.normal(0, noise, 2) for i in IDS}

    # orthophoto: textured sand + targets at their product positions (4 x 4 supersampling)
    n = int(SIZE_M / ORTHO_RES)
    yy, xx = np.mgrid[0:n, 0:n]
    base = 165 + 18 * np.sin(xx / 37.0) * np.cos(yy / 23.0) + rng.normal(0, 6, (n, n))
    img = np.stack([base + 12, base, base - 25]).clip(0, 255)
    sub = (np.arange(4) + 0.5) / 4                                    # 4 x 4 samples per pixel
    for i in IDS:
        if i in p.get('hidden', []):
            continue
        q = prod[i]
        col0, row0 = (q[0] - E0) / ORTHO_RES, (N0 + SIZE_M - q[1]) / ORTHO_RES
        r = int(TARGET_M / ORTHO_RES) + 3
        a = math.radians(rot_t[i])
        rows_, cols_ = np.arange(int(row0) - r, int(row0) + r + 1), np.arange(int(col0) - r, int(col0) + r + 1)
        R_, C_, SY, SX = np.meshgrid(rows_, cols_, sub, sub, indexing='ij')
        dx, dy = (C_ + SX - col0) * ORTHO_RES, -(R_ + SY - row0) * ORTHO_RES   # metres east / north of the target centre
        u = dx * math.cos(a) + dy * math.sin(a)
        v = -dx * math.sin(a) + dy * math.cos(a)
        on = (np.abs(u) <= TARGET_M / 2) & (np.abs(v) <= TARGET_M / 2)
        val = np.where((u >= 0) == (v >= 0), 20.0, 240.0)                     # dark / light quadrants
        share = on.mean(axis=(2, 3))                                          # part of each pixel covered by the target
        mean = np.where(share > 0, (val * on).sum(axis=(2, 3)) / np.maximum(on.sum(axis=(2, 3)), 1), 0)
        ok_r = (rows_ >= 0) & (rows_ < n)
        ok_c = (cols_ >= 0) & (cols_ < n)
        rr, cc = rows_[ok_r], cols_[ok_c]
        sh, mn = share[np.ix_(ok_r, ok_c)], mean[np.ix_(ok_r, ok_c)]
        for ch in range(3):
            blk = img[ch][np.ix_(rr, cc)]
            img[ch][np.ix_(rr, cc)] = blk * (1 - sh) + mn * sh
    img = (img + rng.normal(0, 2, img.shape)).clip(0, 255).astype(np.uint8)

    # DSM: the true surface seen through the same reconstruction error (no per-target distortion), + vertical bias
    m = int(SIZE_M / DSM_RES)
    gy, gx = np.mgrid[0:m, 0:m]
    qe, qn = E0 + (gx + 0.5) * DSM_RES, N0 + SIZE_M - (gy + 0.5) * DSM_RES
    src = np.stack([qe.ravel(), qn.ravel()], 1)
    a = math.radians(rot)
    Ri = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    back = ((src - c - np.asarray(shift)) / scale) @ Ri.T + c
    dsm = surface(back[:, 0], back[:, 1]).reshape(m, m) + vbias + rng.normal(0, 0.02, (m, m))

    out = Path(out)
    for sub in ('product', 'reference', 'truth'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    _write(out / 'product' / 'ortho.tif', img, ORTHO_RES, 3, 'uint8')
    _write(out / 'product' / 'dsm.tif', dsm.astype(np.float32), DSM_RES, 1, 'float32', nodata=-9999.0)
    used = [i for i, r in zip(IDS, roles) if r == 'control'] + p.get('used_extra', [])
    (out / 'product' / 'product.json').write_text(json.dumps({'crs': CRS, 'vertical_datum': 'EGM96', 'ortho': 'ortho.tif', 'dsm': 'dsm.tif',
                                                              'gcp_used': used, 'source': 'synthetic (tools/twinval/synth_b1.py)'}, indent=1))

    # survey: true + RTK noise, written in the case's CRS / units / datum
    hn, vn = 0.015, 0.02
    surv = {i: (true[i] + rng.normal(0, hn, 2), float(surface(*true[i])) + rng.normal(0, vn)) for i in IDS}
    for i, d in p.get('typo', {}).items():                                    # a wrong survey value
        surv[i] = (surv[i][0] + np.asarray(d), surv[i][1])
    sep = p.get('separation')
    datum = p.get('survey_datum', 'EGM96')
    crs_s, unit = p.get('survey_crs', CRS), p.get('survey_units', 'm')
    rows = []
    for i, role in zip(IDS, roles):
        (e, nn), z = surv[i]
        # ellipsoidal height h = orthometric height H + geoid separation N (N = -31.4 m here, EGM96 in the Gulf)
        zz = z + (sep if sep is not None else -31.4) if datum == 'WGS84-ellipsoid' else z
        if crs_s == 'EPSG:4326':
            from pyproj import Transformer
            x, y = Transformer.from_crs(CRS, 'EPSG:4326', always_xy=True).transform(e, nn)
        else:
            k = {'m': 1.0, 'ft': 1 / 0.3048}[unit]
            x, y, zz = e * k, nn * k, zz * k
        rows.append({'id': i, 'role': role, 'x': f'{x:.9f}' if crs_s == 'EPSG:4326' else f'{x:.4f}', 'y': f'{y:.9f}' if crs_s == 'EPSG:4326' else f'{y:.4f}',
                     'z': f'{zz:.4f}', 'crs': crs_s, 'units': p.get('declare_units', unit), 'vertical_datum': datum,
                     'geoid_separation_m': '' if sep is None else sep, 'accuracy_h_m': hn, 'accuracy_v_m': vn,
                     'method': 'RTK GNSS (synthetic)', 'date': '2026-11-18'})
    if p.get('en_swap'):
        for r_ in rows:
            r_['x'], r_['y'] = r_['y'], r_['x']
    if 'swap' in p:
        a_, b_ = (next(r for r in rows if r['id'] == k) for k in p['swap'])
        for k in ('x', 'y', 'z'):
            a_[k], b_[k] = b_[k], a_[k]
    with open(out / 'reference' / 'survey.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # truth: where each target really is in the product, and the error the validator should measure
    truth = {'case': case, 'crs': CRS, 'ortho_res_m': ORTHO_RES, 'points': {}, 'expect_h': p.get('expect_h'), 'expect_v': p.get('expect_v'),
             'expect_warn': p.get('expect_warn')}
    for i, role in zip(IDS, roles):
        sw = dict(zip(p['swap'], p['swap'][::-1])) if 'swap' in p else {}
        j = sw.get(i, i)                     # the survey row labelled i describes the target j
        q = prod[j]                          # the target a correct measurement finds near that surveyed position
        zq = float(surface(*_undistort(q, c, shift, rot, scale))) + vbias
        (es, ns), zs = surv[j]
        truth['points'][i] = {'role': role, 'visible': i not in p.get('hidden', []), 'product_E': float(q[0]), 'product_N': float(q[1]),
                              'product_z': zq, 'survey_E': float(es), 'survey_N': float(ns), 'survey_z_egm96': float(zs),
                              'expected_dE': float(q[0] - es), 'expected_dN': float(q[1] - ns), 'expected_dZ': float(zq - zs)}
    (out / 'truth' / 'truth.json').write_text(json.dumps(truth, indent=1))
    gen = {'generator': 'tools/twinval/synth_b1.py', 'case': case, 'seed': seed, 'parameters': p,
           'world': {'crs': CRS, 'origin': [E0, N0], 'size_m': SIZE_M, 'ortho_res_m': ORTHO_RES, 'dsm_res_m': DSM_RES,
                     'target_m': TARGET_M, 'rtk_noise_m': {'h': hn, 'v': vn}}}
    (out / 'generation.json').write_text(json.dumps(gen, indent=1))
    return gen
