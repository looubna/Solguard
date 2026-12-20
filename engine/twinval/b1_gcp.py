"""B1 — Ground control / check point accuracy of the orthophoto (horizontal) and the DSM (vertical).

Input
  product/product.json   CRS, vertical datum, file names, ids of the ground control points given to the reconstruction
  product/ortho.tif, dsm.tif
  reference/survey.csv   id, role (control | check), x, y, z, crs, units, vertical_datum, geoid_separation_m,
                         accuracy_h_m, accuracy_v_m, method, date
Method (image processing and geometry, no AI)
  1 inputs: roles, duplicates, check points never used by the reconstruction, CRS and units known (rule B1-I1)
  2 survey -> product CRS (pyproj), units -> metres; heights -> the DSM's datum (equal, or with the given geoid separation)
  3 each target is searched within search_radius_m of its surveyed position: the centre of a 2 x 2 black/white target is
    a saddle of the image brightness (Hessian determinant < 0), refined to a fraction of a pixel (OpenCV cornerSubPix);
    a centre is accepted only with four alternating dark/light arcs around it (else 'not found': listed, not dropped)
  4 the DSM height at the found centre (median of 3 x 3 pixels)
  5 errors = product - survey; horizontal and vertical statistics for the check points only (control points: reported,
    not judged, because the reconstruction was fitted to them)
Verdict rules B1-I1, B1-H1, B1-H2 (horizontal) and B1-V0, B1-V1, B1-V2 (vertical): see common.RULES.

Survey layout (survey_plan): a verdict needs >= min_check_points (4) check points, and WebODM needs control points
(at least 3, 5 recommended). With the 5-8 targets of an initial field test only 8 = 4 control + 4 check gives a verdict;
recommended (approved 19 Nov 2026): 10 targets = 5 control (4 corners + centre) + 5 check points spread inside, away from
the controls; survey_plan warns about small or poorly spread layouts relative to the site size (no fixed distance).
KNOWN LIMIT: exchanging the labels of two check points is not detectable (both positions hold a real target, so the
geometry is unchanged). Field procedure: each target carries a painted number, photographed next to the RTK pole.

"""
import csv
import json
import math
from pathlib import Path

import numpy as np

from . import common as C
from .messages import msg


def _read_survey(f: Path) -> list[dict]:
    with open(f, newline='') as fh:
        return list(csv.DictReader(fh))


def _to_product(rows: list[dict], prod_crs: str) -> tuple[list[dict], list[str]]:
    """Survey rows -> product CRS metres. Errors for unknown CRS / units, geographic coordinates given with units."""
    out, errors = [], []
    for r in rows:
        try:
            crs, unit = r['crs'], r.get('units') or 'm'
            x, y, z = float(r['x']), float(r['y']), float(r['z'])
            if C.is_geographic(crs):
                if unit not in ('deg', 'degree', 'm'):            # 'm' here refers to the height only
                    raise ValueError(msg('b1.geo_units', crs=crs, unit=unit))
                if not (-180 <= x <= 180 and -90 <= y <= 90):
                    raise ValueError(msg('b1.geo_range', crs=crs, x=x, y=y))
                e, n = C.transformer(crs, prod_crs).transform(x, y)
            else:
                x, y = C.to_metres(x, unit), C.to_metres(y, unit)
                e, n = C.transformer(crs, prod_crs).transform(x, y) if crs != prod_crs else (x, y)
                z = C.to_metres(z, unit)
            out.append({**r, 'E': float(e), 'N': float(n), 'z_m': float(z)})
        except Exception as ex:
            errors.append(msg('row', id=r.get('id'), detail=ex))
    return out, errors


def survey_plan(rows: list[dict], cfg: dict, bounds=None) -> list[str]:
    """Advisory warnings about the survey layout. They never change the verdict (the numbered rules do). Distances are
    relative to the site: the ideal spacing s = sqrt(mapped area / number of targets), so a 0.3 ha and a 30 ha site are
    judged on the same footing (no fixed 10 m rule)."""
    from shapely.geometry import MultiPoint, Point, box
    ctl = [r for r in rows if r.get('role') == 'control']
    chk = [r for r in rows if r.get('role') == 'check']
    out = []
    if len(ctl) < 3:
        out.append(msg('b1.ctl_min', n=len(ctl)))
    elif len(ctl) < 5:
        out.append(msg('b1.ctl_few', n=len(ctl)))
    if len(chk) < cfg['min_check_points']:
        out.append(msg('b1.chk_min', n=len(chk), need=cfg['min_check_points']))
    elif len(chk) < 5:
        out.append(msg('b1.chk_few', n=len(chk)))
    try:
        P = {r['id']: (float(r['E']), float(r['N'])) for r in rows}
    except (KeyError, ValueError):
        return out
    site = box(*bounds) if bounds is not None else MultiPoint(list(P.values())).envelope
    if site.area <= 0 or len(P) < 3:
        return out + [msg('b1.too_few_targets')]
    spacing = (site.area / len(P)) ** 0.5
    allh = MultiPoint(list(P.values())).convex_hull
    share = allh.area / site.area
    if share < 0.25:
        out.append(msg('b1.small_layout', p=f'{100 * share:.0f}'))
    if len(ctl) >= 3:
        ch = MultiPoint([P[r['id']] for r in ctl]).convex_hull.buffer(1e-6)
        outside = [r['id'] for r in chk if not ch.contains(Point(P[r['id']]))]
        if outside:
            out.append(msg('b1.extrapolation', ids=', '.join(outside)))
    if ctl:
        pc = np.array([P[r['id']] for r in ctl])
        for r in chk:
            dmin = float(np.min(np.hypot(*(pc - P[r['id']]).T)))
            if dmin < 0.3 * spacing:
                out.append(msg('b1.near_control', id=r['id'], d=f'{dmin:.1f}', s=f'{spacing:.0f}'))
    if len(chk) >= 3:
        kh = MultiPoint([P[r['id']] for r in chk]).convex_hull
        if allh.area > 0 and kh.area / allh.area < 0.2:
            out.append(msg('b1.bunched', p=f'{100 * kh.area / allh.area:.0f}'))
    if len(chk) >= 4:
        x0, y0, x1, y1 = site.bounds
        quads = {(P[r['id']][0] > (x0 + x1) / 2, P[r['id']][1] > (y0 + y1) / 2) for r in chk}
        if len(quads) < 3:
            out.append(msg('b1.quarters', n=len(quads)))
    return out


def find_target(ortho: Path, e: float, n: float, radius_m: float) -> dict:
    """Centre of a 2 x 2 checker target near (e, n), in CRS metres, or a reason it was not found."""
    import cv2
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(ortho) as s:
        res = abs(s.transform.a)
        col, row = ~s.transform * (e, n)
        r = int(math.ceil(radius_m / res)) + 6
        c0, r0 = int(col) - r, int(row) - r
        win = Window(c0, r0, 2 * r + 1, 2 * r + 1)
        a = s.read(window=win, boundless=True, fill_value=0).astype(np.float32)
        tr = s.window_transform(win)
    if a.size == 0 or a.max() == 0:
        return {'found': False, 'why': msg('b1.outside_ortho')}
    g = a[:3].mean(0) if a.shape[0] >= 3 else a[0]
    gs = cv2.GaussianBlur(g, (0, 0), 1.0)
    ixx = cv2.Sobel(gs, cv2.CV_32F, 2, 0, ksize=3)
    iyy = cv2.Sobel(gs, cv2.CV_32F, 0, 2, ksize=3)
    ixy = cv2.Sobel(gs, cv2.CV_32F, 1, 1, ksize=3)
    saddle = -(ixx * iyy - ixy * ixy)
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    inside = np.hypot(xx - (col - c0), yy - (row - r0)) <= radius_m / res
    saddle[~inside] = -np.inf
    py, px = np.unravel_index(int(np.argmax(saddle)), saddle.shape)
    half = max(2, int(round(0.35 / res)))                       # refine within ~0.35 m of the saddle
    pt = np.array([[[float(px), float(py)]]], np.float32)
    g8 = np.clip(g, 0, 255).astype(np.uint8)
    cv2.cornerSubPix(g8, pt, (half, half), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001))
    x, y = float(pt[0, 0, 0]), float(pt[0, 0, 1])
    # check: four alternating arcs on a circle of ~0.3 m around the centre
    rad = 0.3 / res
    th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    prof = cv2.remap(g, (x + rad * np.cos(th)).astype(np.float32)[None], (y + rad * np.sin(th)).astype(np.float32)[None], cv2.INTER_LINEAR)[0]
    contrast = float(prof.max() - prof.min())
    sign = np.sign(prof - (prof.max() + prof.min()) / 2)
    changes = int(np.sum(sign != np.roll(sign, 1)))
    if contrast < 60 or changes != 4:
        return {'found': False, 'why': msg('b1.no_target', c=f'{contrast:.0f}', k=changes)}
    E, N = tr * (x + 0.5, y + 0.5)                              # pixel centres at integer coordinates (OpenCV)
    return {'found': True, 'E': float(E), 'N': float(N), 'contrast': round(contrast)}


def decide_horizontal(rmse: float | None, n_check: int, gsd: float, cfg: dict) -> list[dict]:
    if n_check < cfg['min_check_points'] or rmse is None:
        return [C.rule('B1-H1', 'INCONCLUSIVE', f'{n_check} check points found, {cfg["min_check_points"]} needed', n=n_check)]
    limit = cfg['h_rmse_gsd_factor'] * gsd
    ok = round(rmse, 9) <= round(limit, 9)
    return [C.rule('B1-H1', 'PASS', f'{n_check} check points', n=n_check),
            C.rule('B1-H2', 'PASS' if ok else 'FAIL', f'horizontal RMSE {rmse:.3f} m {"<=" if ok else ">"} {limit:.3f} m '
                   f'({cfg["h_rmse_gsd_factor"]:g} x GSD {gsd:.3f} m)', rmse_m=rmse, limit_m=limit)]


def decide_vertical(rmse: float | None, n_check: int, datum_ok: bool, datum_why: str, cfg: dict) -> list[dict]:
    if not datum_ok:
        return [C.rule('B1-V0', 'INCONCLUSIVE', datum_why)]
    out = [C.rule('B1-V0', 'PASS', datum_why)]
    if cfg['v_rmse_m'] is None:
        return out + [C.rule('B1-V1', 'INCONCLUSIVE', 'no vertical threshold set yet: pending field requirements',
                             rmse_m=rmse)]
    if n_check < cfg['min_check_points'] or rmse is None:
        return out + [C.rule('B1-V2', 'INCONCLUSIVE', f'{n_check} check points with a DSM height', n=n_check)]
    ok = round(rmse, 9) <= round(cfg['v_rmse_m'], 9)
    return out + [C.rule('B1-V1', 'PASS', f'threshold {cfg["v_rmse_m"]} m set'),
                  C.rule('B1-V2', 'PASS' if ok else 'FAIL', f'vertical RMSE {rmse:.3f} m {"<=" if ok else ">"} {cfg["v_rmse_m"]} m',
                         rmse_m=rmse, limit_m=cfg['v_rmse_m'])]


def run(product: Path, reference: Path, dataset: dict, overrides: dict | None = None) -> dict:
    cfg = C.config('b1', overrides)
    product, reference = Path(product), Path(reference)
    pj = json.loads((product / 'product.json').read_text())
    prod_crs, prod_datum = pj['crs'], pj.get('vertical_datum')
    ortho, dsm = product / pj['ortho'], product / pj['dsm']
    import rasterio
    with rasterio.open(ortho) as s:
        gsd = cfg['gsd_m'] or abs(s.transform.a)
        bounds = s.bounds
    rows = _read_survey(reference / 'survey.csv')
    errors, warnings = [], []
    # --- B1-I1 inputs
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids):
        errors.append(msg('b1.dup_id'))
    if any(r['role'] not in ('control', 'check') for r in rows):
        errors.append(msg('b1.bad_role'))
    used = set(pj.get('gcp_used') or [])
    leaked = sorted(r['id'] for r in rows if r['role'] == 'check' and r['id'] in used)
    if leaked:
        errors.append(msg('b1.leaked', ids=', '.join(leaked)))
    pts, conv_err = _to_product(rows, prod_crs)
    errors += conv_err
    outside = [p['id'] for p in pts if not (bounds.left <= p['E'] <= bounds.right and bounds.bottom <= p['N'] <= bounds.top)]
    if outside:
        errors.append(msg('b1.outside_product', ids=', '.join(outside)))
    if errors:
        r = C.rule('B1-H1', 'INCONCLUSIVE', msg('inputs_refused', detail='; '.join(errors)))
        return C.run_record('B1', dataset, cfg, [r], {}, [], warnings, errors)

    # --- vertical datum handling
    datums = {p.get('vertical_datum') for p in pts}
    seps = {p.get('geoid_separation_m') for p in pts}
    if prod_datum is None or None in datums or '' in datums:
        datum_ok, datum_why = False, 'vertical datum of the survey or of the DSM not declared'
    elif datums == {prod_datum}:
        datum_ok, datum_why = True, f'survey and DSM both {prod_datum}'
    elif all(s not in (None, '') for s in seps) and prod_datum == 'EGM96' and datums == {'WGS84-ellipsoid'}:
        for p in pts:
            p['z_m'] = p['z_m'] - float(p['geoid_separation_m'])   # H = h - N
        datum_ok, datum_why = True, 'survey ellipsoidal heights converted to EGM96 with the given geoid separation'
    else:
        datum_ok, datum_why = False, (f'survey datum {sorted(map(str, datums))} differs from the DSM datum {prod_datum} and no geoid '
                                      'separation is given: heights cannot be compared')

    # --- measure every point
    meas = []
    for p in pts:
        t = find_target(ortho, p['E'], p['N'], cfg['search_radius_m'])
        m = {'id': p['id'], 'role': p['role'], 'survey_E': p['E'], 'survey_N': p['N'], 'survey_z': p['z_m'], 'found': t['found']}
        if not t['found']:
            m['why'] = t['why']
        else:
            z = float(C.sample(dsm, [t['E']], [t['N']], window=1)[0])
            m.update(product_E=t['E'], product_N=t['N'], product_z=z, dE=t['E'] - p['E'], dN=t['N'] - p['N'],
                     dH=math.hypot(t['E'] - p['E'], t['N'] - p['N']), dZ=(z - p['z_m']) if datum_ok and math.isfinite(z) else None)
        meas.append(m)
    warnings += survey_plan(pts, cfg, tuple(bounds))
    warnings.append(msg('b1.swap_limit'))
    chk = [m for m in meas if m['role'] == 'check' and m['found']]
    ctl = [m for m in meas if m['role'] == 'control' and m['found']]
    missing = [m['id'] for m in meas if not m['found']]
    if missing:
        warnings.append(msg('b1.not_found_list', ids=', '.join(missing)))
    hs = C.stats([m['dH'] for m in chk])
    vs = C.stats([m['dZ'] for m in chk if m.get('dZ') is not None])
    metrics = {'gsd_m': gsd, 'check_points': len([m for m in meas if m['role'] == 'check']), 'check_found': len(chk),
               'control_points': len([m for m in meas if m['role'] == 'control']), 'control_found': len(ctl),
               'horizontal': {**hs, 'meanE': C.stats([m['dE'] for m in chk]).get('mean'), 'meanN': C.stats([m['dN'] for m in chk]).get('mean')},
               'vertical': {**vs, 'bias': vs.get('mean')},
               'control_residuals': {'horizontal': C.stats([m['dH'] for m in ctl]), 'vertical': C.stats([m['dZ'] for m in ctl if m.get('dZ') is not None])}}
    rules = decide_horizontal(hs.get('rmse'), len(chk), gsd, cfg)
    rules += decide_vertical(vs.get('rmse'), len([m for m in chk if m.get('dZ') is not None]), datum_ok, datum_why, cfg)
    metrics['horizontal_verdict'] = C.verdict([r for r in rules if r['rule'].startswith('B1-H')])
    metrics['vertical_verdict'] = C.verdict([r for r in rules if r['rule'].startswith('B1-V')])
    return C.run_record('B1', dataset, cfg, rules, metrics, meas, warnings)
