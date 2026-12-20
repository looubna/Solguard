"""B2 — Object heights of the digital twin (DSM - DTM) against field-measured heights, and DSM/DTM alignment.

Input
  product/product.json   CRS, vertical datum, dsm, dtm file names
  reference/objects.geojson  one polygon per object (footprint, any CRS declared in the file or the product CRS) with
                         id, category (building | container | tree | temporary | other), measured_height, units, method
Method (geometry, no AI)
  1 checks: DSM and DTM share a CRS and overlap; footprints inside the product; units known
  2 per object: twin height = top_percentile of (DSM - DTM) inside the footprint: the height the heat model uses
    (not the single highest pixel, which is noise); error = twin height - measured height.
    For the explanation also: ground = median DTM in a ring 1-3 m outside the footprint (bare ground next to the object)
  3 explanation per object (numbers, not guesses): occluded / no data (valid DSM share < min_valid_share);
    ground misclassified (DTM inside vs ring differs by > dtm_step_m); vegetation (tree, twin lower than measured);
    interpolation (edge width = height / steepest slope at the footprint edge > max_edge_m: walls smeared); footprint offset (the DSM fits the
    footprints better when moved); measured heights in feet (twin / measured ~ 0.3048); otherwise 'unexplained'
  4 alignment: median DSM - DTM on the bare-ground rings (should be ~0); best DSM shift against all footprints
Verdict rules B2-N, B2-A, B2-T: see common.RULES.
"""
import json
import math
from pathlib import Path

import numpy as np

from . import common as C
from .messages import msg


def _load(path: Path):
    import rasterio
    with rasterio.open(path) as s:
        return s.read(1, masked=True).astype(float).filled(np.nan), s.transform, str(s.crs), s.bounds


def _mask(poly, tr, shape, buffer_m: float = 0.0):
    from rasterio.features import geometry_mask
    from shapely.geometry import shape as shp, mapping
    g = shp(poly)
    if buffer_m:
        g = g.buffer(buffer_m)
    return ~geometry_mask([mapping(g)], out_shape=shape, transform=tr)


def best_shift(dsm, dtm, masks, res, max_m=2.0):
    """DSM shift (east, north metres) that puts most object height inside the footprints. (0, 0) for a well-aligned DSM."""
    above = np.nan_to_num(dsm - dtm)
    union = np.zeros(above.shape, bool)
    for m in masks:
        union |= m
    k = int(round(max_m / res))
    best, arg = -np.inf, (0, 0)
    step = max(1, k // 10)
    for dr in range(-k, k + 1, step):
        for dc in range(-k, k + 1, step):
            s = np.roll(np.roll(above, -dr, 0), -dc, 1)[union].mean()
            if s > best:
                best, arg = s, (dr, dc)
    dr, dc = arg
    return dc * res, -dr * res


def edge_width(nd, poly, tr, res, height) -> float | None:
    """Height / steepest slope within 1 m of the footprint edge (metres): ~0.3 m for a sharp wall, more when smoothed."""
    band = _mask(poly, tr, nd.shape, 1.0) & ~_mask(poly, tr, nd.shape, -1.0) if height > 0 else None
    if band is None or not band.any():
        return None
    gy, gx = np.gradient(np.nan_to_num(nd), res)
    g = np.hypot(gx, gy)[band]
    return float(height / g.max()) if g.max() > 0 else None


def explain(m: dict, cfg: dict, res: float) -> list[str]:
    why = []
    if m['valid_share'] < cfg['min_valid_share']:
        why.append(msg('b2.occluded', p=f"{100 * m['valid_share']:.0f}"))
    if m.get('dtm_step') is not None and abs(m['dtm_step']) > cfg['dtm_step_m']:
        why.append(msg('b2.ground_misclass', d=f"{m['dtm_step']:+.2f}"))
    if m['category'] == 'tree' and m.get('error') is not None and m['error'] < -cfg['tolerance_m']:
        why.append(msg('b2.vegetation'))
    if (m['category'] != 'tree' and m.get('edge_m') is not None and m['edge_m'] > cfg['max_edge_m'] and m.get('error') is not None
            and m['error'] < -cfg['tolerance_m']):
        why.append(msg('b2.interpolation', e=f"{m['edge_m']:.1f}", w=f"{m['min_width_m']:.1f}"))
    return why


def run(product: Path, reference: Path, dataset: dict, overrides: dict | None = None) -> dict:
    cfg = C.config('b2', overrides)
    product, reference = Path(product), Path(reference)
    pj = json.loads((product / 'product.json').read_text())
    dsm, tr, crs_s, b = _load(product / pj['dsm'])
    dtm, tr2, crs_t, _ = _load(product / pj['dtm'])
    errors, warnings = [], []
    if crs_s != crs_t or dsm.shape != dtm.shape or any(abs(a - c) > 1e-6 for a, c in zip(tr, tr2)):
        errors.append(msg('b2.grids', a=crs_s, b=crs_t, sa='x'.join(map(str, dsm.shape)), sb='x'.join(map(str, dtm.shape))))
    res = abs(tr.a)
    fc = json.loads((reference / 'objects.geojson').read_text())
    ref_crs = (fc.get('crs') or {}).get('properties', {}).get('name') or pj['crs']
    feats = fc['features']
    if ref_crs != pj['crs'] and not errors:
        from shapely.geometry import shape as shp, mapping
        from shapely.ops import transform as stransform
        t = C.transformer(ref_crs, pj['crs'])
        for f in feats:
            f['geometry'] = mapping(stransform(lambda x, y, z=None: t.transform(x, y), shp(f['geometry'])))
    ids = [f['properties']['id'] for f in feats]
    if len(set(ids)) != len(ids):
        errors.append(msg('b2.dup_id'))
    for f in feats:
        try:
            f['properties']['h_m'] = C.to_metres(float(f['properties']['measured_height']), f['properties'].get('units', 'm'))
        except Exception as ex:
            errors.append(msg('row', id=f['properties'].get('id'), detail=ex))
    if errors:
        return C.run_record('B2', dataset, cfg, [C.rule('B2-N', 'INCONCLUSIVE', msg('inputs_refused', detail='; '.join(errors)))], {}, [], warnings, errors)

    from shapely.geometry import shape as shp
    masks, rings, meas = [], [], []
    allfoot = np.zeros(dsm.shape, bool)
    for f in feats:
        m = _mask(f['geometry'], tr, dsm.shape)
        masks.append(m)
        allfoot |= _mask(f['geometry'], tr, dsm.shape, 0.8)
    for f, m in zip(feats, masks):
        p = f['properties']
        g = shp(f['geometry'])
        if not (b.left <= g.bounds[0] and g.bounds[2] <= b.right and b.bottom <= g.bounds[1] and g.bounds[3] <= b.top):
            meas.append({'id': p['id'], 'category': p.get('category'), 'measured': p['h_m'], 'valid_share': 0.0, 'min_width_m': 0,
                         'usable': False, 'why': [msg('b2.outside_product')]})
            continue
        ring = _mask(f['geometry'], tr, dsm.shape, 3.0) & ~_mask(f['geometry'], tr, dsm.shape, 1.0) & ~allfoot
        rings.append(ring)
        inside = dsm[m]
        valid = np.isfinite(inside)
        share = float(valid.mean()) if m.any() else 0.0
        mr = g.minimum_rotated_rectangle
        xs, ys = mr.exterior.coords.xy
        sides = [math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(4)]
        rec = {'id': p['id'], 'category': p.get('category'), 'measured': p['h_m'], 'method': p.get('method'),
               'valid_share': round(share, 3), 'min_width_m': round(min(sides), 2), 'footprint_px': int(m.sum())}
        gr = dtm[ring]
        gr = gr[np.isfinite(gr)]
        if share < cfg['min_valid_share'] or not len(gr):
            rec.update(usable=False)
        else:
            nd = (dsm - dtm)[m]
            nd = nd[np.isfinite(nd)]
            twin = float(np.percentile(nd, cfg['top_percentile']))
            top = float(np.percentile(inside[valid], cfg['top_percentile']))
            g0 = float(np.median(gr))
            din = dtm[m]
            din = din[np.isfinite(din)]
            rec.update(usable=True, dsm_top=round(top, 3), ground_ring=round(g0, 3), twin_height=round(twin, 3),
                       height_from_ring=round(top - g0, 3), error=round(twin - p['h_m'], 3),
                       edge_m=round(edge_width(dsm - dtm, f['geometry'], tr, res, twin), 2),
                       dtm_step=round(float(np.median(din)) - g0, 3) if len(din) else None)
        rec['why'] = explain(rec, cfg, res)
        meas.append(rec)

    use = [m for m in meas if m.get('usable')]
    allring = np.zeros(dsm.shape, bool)
    for r in rings:
        allring |= r
    diff = (dsm - dtm)[allring]
    diff = diff[np.isfinite(diff)]
    bias = float(np.median(diff)) if len(diff) else None
    sx, sy = best_shift(dsm, dtm, masks, res)
    if math.hypot(sx, sy) >= 2 * res:
        warnings.append(msg('b2.offset_warning', dx=f'{sx:+.1f}', dy=f'{sy:+.1f}'))
        for m in use:
            m['why'].append(msg('b2.offset', d=f'{math.hypot(sx, sy):.1f}'))
    ratio = [m['twin_height'] / m['measured'] for m in use if m['measured'] > 0]
    feet = bool(ratio) and abs(float(np.median(ratio)) - 0.3048) < 0.03
    if feet:
        warnings.append(msg('b2.feet_warning', r=f'{np.median(ratio):.3f}'))
    for m in use:
        if abs(m['error']) > cfg['tolerance_m'] and feet:
            m['why'].append(msg('b2.feet'))
        elif abs(m['error']) > cfg['tolerance_m'] and not m['why']:
            m['why'].append(msg('b2.unexplained'))
    errs = [m['error'] for m in use]
    within = [abs(e) <= cfg['tolerance_m'] + 1e-9 for e in errs]
    by_cat = {}
    for m in use:
        by_cat.setdefault(m['category'], []).append(m['error'])
    metrics = {'objects': len(meas), 'usable': len(use), 'excluded': [m['id'] for m in meas if not m.get('usable')],
               'errors': C.stats(errs), 'bias_m': C.stats(errs).get('mean'), 'rmse_m': C.stats(errs).get('rmse'),
               'within_tolerance': int(sum(within)), 'share_within': round(sum(within) / len(within), 3) if within else None,
               'by_category': {k: C.stats(v) for k, v in by_cat.items()},
               'alignment': {'ground_median_dsm_minus_dtm_m': None if bias is None else round(bias, 3), 'ground_pixels': int(len(diff)),
                             'best_dsm_shift_m': [round(sx, 2), round(sy, 2)]}}
    rules = []
    if len(use) < cfg['min_objects']:
        rules.append(C.rule('B2-N', 'INCONCLUSIVE', f'{len(use)} objects with valid data, {cfg["min_objects"]} needed', n=len(use)))
    else:
        rules.append(C.rule('B2-N', 'PASS', f'{len(use)} objects with valid data', n=len(use)))
    if bias is None:
        rules.append(C.rule('B2-A', 'INCONCLUSIVE', 'no bare ground around the objects to compare DSM and DTM'))
    else:
        ok = abs(bias) <= cfg['alignment_bias_m']
        rules.append(C.rule('B2-A', 'PASS' if ok else 'FAIL', f'DSM - DTM on bare ground: median {bias:+.3f} m '
                            f'({"within" if ok else "outside"} ±{cfg["alignment_bias_m"]} m)', median_m=bias))
    shift = math.hypot(sx, sy)
    ok = shift <= cfg['max_shift_m'] + 1e-9
    rules.append(C.rule('B2-H', 'PASS' if ok else 'FAIL', f'best DSM fit to the footprints {shift:.2f} m away '
                        f'({"within" if ok else "over"} {cfg["max_shift_m"]} m)', shift_m=shift))
    if len(use) >= cfg['min_objects']:
        sh = sum(within) / len(within)
        ok = sh >= cfg['min_share_within']
        rules.append(C.rule('B2-T', 'PASS' if ok else 'FAIL', f'{sum(within)} of {len(within)} objects within ±{cfg["tolerance_m"]} m '
                            f'({100 * sh:.0f} %, {100 * cfg["min_share_within"]:.0f} % needed)', share=sh))
    return C.run_record('B2', dataset, cfg, rules, metrics, meas, warnings)
