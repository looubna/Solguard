"""Synthetic B2 data: a DSM and DTM of a construction site with objects of known height, and a 'field measurement' list.

Independent of engine/twinval. Writes
  product/    dsm.tif, dtm.tif (0.20 m, EPSG:32640, EGM96), product.json
  reference/  objects.geojson (footprints in the product CRS + measured height, method, date)
  truth/      truth.json (true heights, the effects injected per object, expected outcome)
  generation.json
World: gently sloping ground; 16 objects in 4 categories (building, container, tree, temporary). Photogrammetry-like
effects, per case: DSM noise, edge smoothing (interpolation), tree crowns not fully reconstructed, DTM offset, DSM shift,
ground misclassified under an object (the DTM follows the roof), holes (no data), measured heights in wrong units.
"""
import json
import math
from pathlib import Path

import numpy as np

CRS = 'EPSG:32640'
E0, N0 = 331000.0, 2777000.0
SIZE_M, RES = 140.0, 0.20

# id, category, centre (m from SW corner), size (m), true height (m), shape
OBJECTS = [
    ('BLD1', 'building', (25, 30), (18, 12), 9.50, 'box'),
    ('BLD2', 'building', (70, 25), (14, 10), 6.20, 'box'),
    ('BLD3', 'building', (110, 35), (10, 8), 3.30, 'box'),
    ('CON1', 'container', (30, 70), (6.06, 2.44), 2.59, 'box'),
    ('CON2', 'container', (40, 70), (6.06, 2.44), 2.59, 'box'),
    ('CON3', 'container', (50, 70), (12.19, 2.44), 5.18, 'box'),        # two stacked 40 ft high-cubes
    ('CON4', 'container', (60, 78), (6.06, 2.44), 2.90, 'box'),          # 9 ft 6 high-cube
    ('TRE1', 'tree', (90, 70), (7, 7), 6.5, 'crown'),
    ('TRE2', 'tree', (100, 82), (5, 5), 4.2, 'crown'),
    ('TRE3', 'tree', (118, 70), (9, 9), 8.0, 'crown'),
    ('TRE4', 'tree', (80, 100), (4, 4), 3.1, 'crown'),
    ('TMP1', 'temporary', (25, 105), (10, 6), 3.00, 'tent'),             # site tent (ridge)
    ('TMP2', 'temporary', (45, 110), (6, 3), 2.80, 'box'),               # site cabin
    ('TMP3', 'temporary', (60, 115), (3, 3), 8.00, 'box'),               # scaffold tower (narrow, tall)
    ('TMP4', 'temporary', (100, 115), (8, 8), 4.50, 'tent'),             # shade structure
    ('TMP5', 'temporary', (120, 110), (4, 2.5), 2.50, 'box'),            # toilet / storage block
]

CASES = {
    'good':            {'expect': 'PASS'},
    'dtm_offset_0p4':  {'dtm_offset': 0.4, 'expect': 'FAIL'},                   # DTM 0.4 m above the DSM ground
    'dtm_offset_0p1':  {'dtm_offset': 0.1, 'expect': 'FAIL', 'expect_rules': {'B2-A': 'PASS'}},  # alignment within 0.15 m, but
                                                                                # 0.1 m pushes 2 short tree crowns past 0.5 m
    'dsm_shift_1m':    {'dsm_shift': (1.0, 0.6), 'expect': 'FAIL', 'expect_rules': {'B2-H': 'FAIL'}},
    'dsm_shift_0p4':   {'dsm_shift': (0.4, 0.0), 'expect': 'PASS', 'expect_rules': {'B2-H': 'PASS'}},  # boundary: under 0.5 m            # DSM moved 1.2 m against footprints / DTM
    'ground_misclass': {'misclass': ['BLD1', 'BLD2'], 'expect': 'FAIL'},       # DTM rises under two buildings
    'veg_loss':        {'tree_loss': 0.20, 'expect': 'FAIL'},                   # crowns 20 % low: all 4 trees > 0.5 m off, 12/16 < 0.9
    'smoothing':       {'smooth_px': 4.0, 'expect': 'FAIL'},                    # heavy interpolation: narrow objects lose height
    'holes':           {'holes': ['TRE3', 'TMP3', 'CON1', 'CON2', 'BLD3', 'TMP5', 'TRE4'], 'expect': 'INCONCLUSIVE'},  # 9 valid < 10
    'feet':            {'feet': True, 'expect': 'FAIL'},                        # measured heights typed in feet, labelled m
    'height_swap':     {'swap': ('BLD1', 'BLD3'), 'expect': 'FAIL'},           # two measured heights exchanged
    'few':             {'only': 8, 'expect': 'INCONCLUSIVE'},
}


def ground(x, y):
    return 15.0 + 0.012 * x - 0.008 * y + 0.2 * np.sin(x / 17.0) * np.cos(y / 11.0)


def _shape(xx, yy, cx, cy, sx, sy, h, kind):
    """Height above ground of one object on the grid (metres)."""
    if kind == 'box':
        m = (np.abs(xx - cx) <= sx / 2) & (np.abs(yy - cy) <= sy / 2)
        return np.where(m, h, 0.0)
    if kind == 'tent':  # ridge along x: full height on the ridge, eaves at 60 %
        m = (np.abs(xx - cx) <= sx / 2) & (np.abs(yy - cy) <= sy / 2)
        f = 1 - 0.4 * np.abs(yy - cy) / (sy / 2)
        return np.where(m, h * f, 0.0)
    r = np.hypot(xx - cx, yy - cy) / (sx / 2)  # crown: dome, trunk not seen from above
    return np.where(r <= 1, h * np.sqrt(np.clip(1 - r ** 2, 0, 1)) * 0.35 + h * 0.65 * (r <= 1), 0.0) * (r <= 1)


def _write(path, a, nodata=-9999.0):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, 'w', driver='GTiff', width=a.shape[1], height=a.shape[0], count=1, dtype='float32', crs=CRS,
                       transform=from_origin(E0, N0 + SIZE_M, RES, RES), nodata=nodata, compress='deflate') as d:
        d.write(np.where(np.isfinite(a), a, nodata).astype(np.float32)[None])


def generate(out: Path, case: str, seed: int = 2) -> dict:
    from scipy.ndimage import gaussian_filter, shift as nd_shift
    p = CASES[case]
    rng = np.random.default_rng(seed)
    n = int(SIZE_M / RES)
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    xx = (xx + 0.5) * RES
    yy = SIZE_M - (yy + 0.5) * RES
    g = ground(xx, yy)
    objs = OBJECTS[:p['only']] if 'only' in p else OBJECTS
    above = np.zeros_like(g)
    effects = {}
    for oid, cat, (cx, cy), (sx, sy), h, kind in objs:
        hh = h * (1 - p.get('tree_loss', 0.05)) if cat == 'tree' else h      # crowns: tops partly missed (5 % normally)
        above = np.maximum(above, _shape(xx, yy, cx, cy, sx, sy, hh, kind))
        effects[oid] = []
        if cat == 'tree':
            effects[oid].append(f"crown top reconstructed {100 * (1 - hh / h):.0f} % low")
    dsm = g + gaussian_filter(above, p.get('smooth_px', 0.8))                # interpolation softens edges
    dsm += rng.normal(0, 0.03, dsm.shape)
    if 'dsm_shift' in p:
        dx, dy = p['dsm_shift']
        dsm = nd_shift(dsm, (dy / RES, -dx / RES), order=1, mode='nearest')  # (rows down = south)
    dtm = g + rng.normal(0, 0.02, g.shape) + p.get('dtm_offset', 0.0)
    for oid in p.get('misclass', []):                                         # DTM follows the roof in the middle
        o = next(o for o in objs if o[0] == oid)
        (cx, cy), (sx, sy), h = o[2], o[3], o[4]
        m = (np.abs(xx - cx) <= sx / 2 + 0.4) & (np.abs(yy - cy) <= sy / 2 + 0.4)   # whole roof taken as ground
        dtm = np.where(m, gaussian_filter(np.where(m, dsm, dtm), 1.5), dtm)
        effects[oid].append('ground classified on the roof: the DTM rises under the object')
    for oid in p.get('holes', []):                                            # no reconstruction (occluded / textureless)
        o = next(o for o in objs if o[0] == oid)
        (cx, cy), (sx, sy) = o[2], o[3]
        m = (np.abs(xx - cx) <= sx / 2 + 0.5) & (np.abs(yy - cy) <= sy / 2 + 0.5)
        dsm[m] = np.nan
        effects[oid].append('no DSM data on the object (hole)')

    out = Path(out)
    for sub in ('product', 'reference', 'truth'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    _write(out / 'product' / 'dsm.tif', dsm)
    _write(out / 'product' / 'dtm.tif', dtm)
    (out / 'product' / 'product.json').write_text(json.dumps({'crs': CRS, 'vertical_datum': 'EGM96', 'dsm': 'dsm.tif', 'dtm': 'dtm.tif',
                                                              'source': 'synthetic (tools/twinval/synth_b2.py)'}, indent=1))
    meas = {}
    feats = []
    for oid, cat, (cx, cy), (sx, sy), h, kind in objs:
        method = 'laser distance meter' if h > 4 else 'tape'
        m = h + rng.normal(0, 0.05 if method.startswith('laser') else 0.02)
        meas[oid] = m
    if 'swap' in p:
        a, b = p['swap']
        meas[a], meas[b] = meas[b], meas[a]
    for oid, cat, (cx, cy), (sx, sy), h, kind in objs:
        val = meas[oid] / 0.3048 if p.get('feet') else meas[oid]
        if kind == 'crown':
            ring = [(E0 + cx + sx / 2 * math.cos(t), N0 + cy + sx / 2 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 25)]
        else:
            ring = [(E0 + cx + dx * sx / 2, N0 + cy + dy * sy / 2) for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
        feats.append({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [[list(map(float, q)) for q in ring]]},
                      'properties': {'id': oid, 'category': cat, 'measured_height': round(float(val), 3), 'units': 'm',
                                     'method': ('laser distance meter' if h > 4 else 'tape') + ' (synthetic)', 'date': '2026-11-18',
                                     'height_reference': 'top of object above the surrounding ground'}})
    (out / 'reference' / 'objects.geojson').write_text(json.dumps({'type': 'FeatureCollection', 'crs': {'type': 'name', 'properties': {'name': CRS}},
                                                                   'features': feats}, indent=1))
    truth = {'case': case, 'expect': p['expect'], 'expect_rules': p.get('expect_rules', {}), 'objects': {o[0]: {'category': o[1], 'true_height': o[4], 'measured_height': float(meas[o[0]]),
                                                                       'effects': effects[o[0]]} for o in objs}}
    (out / 'truth' / 'truth.json').write_text(json.dumps(truth, indent=1))
    gen = {'generator': 'tools/twinval/synth_b2.py', 'case': case, 'seed': seed, 'parameters': p,
           'world': {'crs': CRS, 'res_m': RES, 'size_m': SIZE_M, 'dsm_noise_m': 0.03, 'dtm_noise_m': 0.02, 'edge_smoothing_px': p.get('smooth_px', 0.8)}}
    (out / 'generation.json').write_text(json.dumps(gen, indent=1))
    return gen
