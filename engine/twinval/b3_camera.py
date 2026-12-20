"""B3 — Site camera calibration: do image pixels land on the right ground position, and is the camera pose right?

Input
  product/product.json, calibration.json (SOLGUARD's stored calibration: K, dist [k1, k2], R, t relative to 'origin',
           size), dem.tif (terrain the camera rays are intersected with)
  reference/marks.csv   surveyed marks: id, E, N, z, crs, and the pixel (u, v) where a person clicked the mark in the
           camera image ('' = not visible); camera_survey.json (optional): surveyed lens position E, N, z
Method (geometry, no AI)
  1 ground marks: every clicked pixel -> ground with SOLGUARD's own CameraPose.to_ground (the code that places workers),
    error = horizontal distance to the surveyed position
  2 reprojection: surveyed marks -> pixels with the calibration (OpenCV projectPoints), error in pixels (reported)
  3 pose: calibrated lens position (-R^T t + origin) against the surveyed one; orientation against an independent
    orientation solved from the marks alone (OpenCV solvePnP with the calibration's lens), angle between the two
  4 coverage: convex hull of the clicked marks / image area (marks bunched in one area do not test the lens edges)
Verdict rules B3-N, B3-C, B3-G, B3-P: see common.RULES. The orientation check needs >= 6 marks and enough coverage. Detection / tracking of workers is not part of this test.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

from . import common as C
from .messages import msg


def _scene(dem: Path, origin: np.ndarray, crs: str):
    import rasterio
    from affine import Affine
    from workload.camreg import Scene
    with rasterio.open(dem) as s:
        g = s.read(1, masked=True).filled(np.nan).astype(np.float32) - np.float32(origin[2])
        tr = Affine.translation(-origin[0], -origin[1]) * s.transform
        g = np.where(np.isfinite(g), g, np.nanmedian(g))
    return Scene(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), origin, crs, g, ~tr)


def angle_deg(Ra, Rb) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(Ra) @ np.asarray(Rb).T) - 1) / 2, -1, 1))))


def spread(uv: np.ndarray) -> float:
    """Smallest / largest spread of the clicked pixels (singular values of the centred points): ~0 = marks on a line."""
    if len(uv) < 3:
        return 0.0
    s = np.linalg.svd(uv - uv.mean(0), compute_uv=False)
    return float(s[-1] / s[0]) if s[0] > 0 else 0.0


def reprojection_limit_px(K, pose_angle_deg: float) -> float:
    """Pixels that one approved orientation tolerance moves the image by at the centre: f * tan(angle). Scales with the
    image resolution and the zoom (1920 px wide, 80 deg lens: f = 1144 px, 1 deg -> 20 px)."""
    return float(K[0, 0] * np.tan(np.radians(pose_angle_deg)))


def coverage(uv: np.ndarray, w: int, h: int) -> float:
    import cv2
    if len(uv) < 3:
        return 0.0
    hull = cv2.convexHull(uv.astype(np.float32))
    return float(cv2.contourArea(hull) / (w * h))


def run(product: Path, reference: Path, dataset: dict, overrides: dict | None = None) -> dict:
    import cv2
    from workload.camreg import CameraPose
    cfg = C.config('b3', overrides)
    product, reference = Path(product), Path(reference)
    pj = json.loads((product / 'product.json').read_text())
    cal = json.loads((product / pj['calibration']).read_text())
    origin = np.asarray(cal.get('origin', [0, 0, 0]), float)
    crs = cal.get('crs') or pj['crs']
    w, h = cal['size']
    errors, warnings = [], []
    with open(reference / 'marks.csv', newline='') as fh:
        rows = list(csv.DictReader(fh))
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids):
        errors.append(msg('b3.dup_id'))
    for r in rows:
        if r.get('crs') and r['crs'] != crs:
            try:
                r['E'], r['N'] = C.transformer(r['crs'], crs).transform(float(r['E']), float(r['N']))
            except Exception as ex:
                errors.append(msg('row', id=r['id'], detail=ex))
    if errors:
        return C.run_record('B3', dataset, cfg, [C.rule('B3-N', 'INCONCLUSIVE', msg('inputs_refused', detail='; '.join(errors)))], {}, [], warnings, errors)

    seen = [r for r in rows if r.get('u') not in (None, '') and r.get('v') not in (None, '')]
    unseen = [r['id'] for r in rows if r not in seen]
    if unseen:
        warnings.append(msg('b3.not_visible', ids=', '.join(unseen)))
    uv = np.array([[float(r['u']), float(r['v'])] for r in seen]) if seen else np.zeros((0, 2))
    out_img = [r['id'] for r, q in zip(seen, uv) if not (0 <= q[0] < w and 0 <= q[1] < h)]
    if out_img:
        errors.append(msg('b3.outside_image', w=w, h=h, ids=', '.join(out_img)))
        return C.run_record('B3', dataset, cfg, [C.rule('B3-N', 'INCONCLUSIVE', msg('inputs_refused', detail=errors[0]))], {}, [], warnings, errors)
    S = np.array([[float(r['E']), float(r['N']), float(r['z'])] for r in seen]) if seen else np.zeros((0, 3))

    pose = CameraPose(cal, _scene(product / pj['dem'], origin, crs))
    g = pose.to_ground(uv) if len(uv) else np.zeros((0, 2))
    K, dist = np.asarray(cal['K'], float), np.array(list(cal.get('dist', [0, 0])) + [0, 0, 0], float)[:5]
    Rc, tc = np.asarray(cal['R'], float), np.asarray(cal['t'], float)
    local = S - origin
    rp = cv2.projectPoints(local.reshape(-1, 1, 3), cv2.Rodrigues(Rc)[0], tc, K, dist)[0].reshape(-1, 2) if len(local) else np.zeros((0, 2))
    meas = []
    for r, q, gq, s_, p_ in zip(seen, uv, g, S, rp):
        e = float(np.hypot(gq[0] - s_[0], gq[1] - s_[1])) if np.isfinite(gq).all() else None
        meas.append({'id': r['id'], 'u': q[0], 'v': q[1], 'survey_E': s_[0], 'survey_N': s_[1], 'ground_E': gq[0], 'ground_N': gq[1],
                     'dE': gq[0] - s_[0], 'dN': gq[1] - s_[1], 'ground_error_m': e, 'reprojection_px': float(np.hypot(*(p_ - q))),
                     'distance_from_camera_m': float(np.hypot(*(s_[:2] - pose.C[:2] - origin[:2])))})
    for k in unseen:
        meas.append({'id': k, 'visible': False})
    ge = [m['ground_error_m'] for m in meas if m.get('ground_error_m') is not None]
    no_hit = [m['id'] for m in meas if m.get('visible', True) and m.get('ground_error_m') is None]
    if no_hit:
        warnings.append(msg('b3.no_hit', ids=', '.join(no_hit)))
    cov = coverage(uv, w, h)
    spr = spread(uv)
    # metres on the ground per image pixel at each mark (worst of the two image directions): converts pixel errors to metres
    if len(uv):
        g_u, g_v = pose.to_ground(uv + [1, 0]), pose.to_ground(uv + [0, 1])
        mpp = np.fmax(np.hypot(*(g_u - g).T), np.hypot(*(g_v - g).T))
        k = 0
        for m in meas:
            if 'reprojection_px' in m:
                m['metres_per_px'] = float(mpp[k]) if np.isfinite(mpp[k]) else None
                m['reprojection_ground_m'] = m['reprojection_px'] * m['metres_per_px'] if m['metres_per_px'] is not None else None
                k += 1

    # independent orientation from the marks alone (needs >= 6 for a stable solve)
    pnp = None
    if len(seen) >= 6:
        ok, rv, tv = cv2.solvePnP(local.astype(np.float64), uv.astype(np.float64), K, dist, flags=cv2.SOLVEPNP_EPNP)
        if ok:
            ok, rv, tv = cv2.solvePnP(local.astype(np.float64), uv.astype(np.float64), K, dist, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
        if ok:
            Rp = cv2.Rodrigues(rv)[0]
            pnp = {'angle_deg': angle_deg(Rc, Rp), 'C_crs': (-Rp.T @ tv.ravel() + origin).tolist()}
    cam_s = None
    if (reference / 'camera_survey.json').exists():
        cs = json.loads((reference / 'camera_survey.json').read_text())
        cam_s = np.array([cs['E'], cs['N'], cs['z']], float)
        if cs.get('crs') and cs['crs'] != crs:
            cam_s[:2] = C.transformer(cs['crs'], crs).transform(cam_s[0], cam_s[1])
    Cc = (-Rc.T @ tc) + origin
    pos_err = float(np.linalg.norm(Cc - cam_s)) if cam_s is not None else None
    rp_limit = reprojection_limit_px(K, cfg['pose_angle_deg'])
    rp_med = float(np.median([m['reprojection_px'] for m in meas if 'reprojection_px' in m])) if seen else None
    rp_g = [m['reprojection_ground_m'] for m in meas if m.get('reprojection_ground_m') is not None]
    metrics = {'marks': len(rows), 'visible': len(seen), 'used': len(ge), 'coverage': round(cov, 3), 'spread': round(spr, 3),
               'reprojection_limit_px': round(rp_limit, 1),
               'reprojection_ground_max_m': round(max(rp_g), 3) if rp_g else None,
               'ground_error_m': {**C.stats(ge), 'median': round(float(np.median(ge)), 4) if ge else None,
                                  'max': round(float(max(ge)), 4) if ge else None},
               'reprojection_px': C.stats([m['reprojection_px'] for m in meas if 'reprojection_px' in m]),
               'pose': {'calibrated_C': Cc.tolist(), 'surveyed_C': None if cam_s is None else cam_s.tolist(), 'position_error_m': pos_err,
                        'angle_vs_marks_deg': None if pnp is None else round(pnp['angle_deg'], 3),
                        'marks_solution_C': None if pnp is None else pnp['C_crs']}}

    rules = []
    n_ok = len(ge) >= cfg['min_marks']
    rules.append(C.rule('B3-N', 'PASS' if n_ok else 'INCONCLUSIVE', f'{len(ge)} marks seen and clicked, {cfg["min_marks"]} needed', n=len(ge)))
    c_ok = cov >= cfg['min_image_coverage'] and spr >= cfg['min_spread']
    why = (f'marks cover {100 * cov:.0f} % of the image ({100 * cfg["min_image_coverage"]:.0f} % needed to test the whole lens); '
           f'spread {spr:.2f} ({cfg["min_spread"]} needed; ~0 = marks on one line)')
    rules.append(C.rule('B3-C', 'PASS' if c_ok else 'INCONCLUSIVE', why, coverage=cov, spread=spr))
    if ge:
        med, mx = float(np.median(ge)), float(max(ge))
        ok = med <= cfg['median_m'] + 1e-9 and mx <= cfg['max_m'] + 1e-9
        rules.append(C.rule('B3-G', 'PASS' if ok else 'FAIL', f'ground-mark error median {med:.2f} m (limit {cfg["median_m"]}), '
                            f'max {mx:.2f} m (limit {cfg["max_m"]})', median_m=med, max_m=mx))
    if pnp is None or not c_ok:
        rules.append(C.rule('B3-P', 'INCONCLUSIVE', 'too few marks (< 6) to solve the orientation independently' if pnp is None else
                            'marks too bunched (coverage below the minimum) to solve the orientation independently'))
    else:
        a_ok = pnp['angle_deg'] <= cfg['pose_angle_deg'] + 1e-9
        if pos_err is None:
            st = 'FAIL' if not a_ok else 'INCONCLUSIVE'
            rules.append(C.rule('B3-P', st, f'orientation {pnp["angle_deg"]:.2f} deg from the marks solution; no surveyed camera '
                                'position, so the position cannot be checked', angle_deg=pnp['angle_deg']))
        else:
            p_ok = pos_err <= cfg['pose_position_m'] + 1e-9
            note = '' if a_ok else ('; the marks solution uses the calibration\'s own lens, so a wrong lens (zoom or distortion) '
                                    'also shows up as an orientation difference')
            rules.append(C.rule('B3-P', 'PASS' if (a_ok and p_ok) else 'FAIL', f'camera position {pos_err:.2f} m from the surveyed '
                                f'position (limit {cfg["pose_position_m"]} m); orientation {pnp["angle_deg"]:.2f} deg from the marks '
                                f'solution (limit {cfg["pose_angle_deg"]} deg){note}', position_m=pos_err, angle_deg=pnp['angle_deg']))
    # B3-R (approved 19 Nov 2026; can be switched off per run): the calibration explains the marks in pixels as well as on the ground
    if rp_med is not None and rp_g:
        r_ok = rp_med <= rp_limit + 1e-9 and max(rp_g) <= cfg['max_m'] + 1e-9
        r = C.rule('B3-R', 'PASS' if r_ok else 'FAIL', f'median reprojection {rp_med:.1f} px (limit {rp_limit:.1f} px = f x tan '
                   f'{cfg["pose_angle_deg"]} deg); worst reprojection on the ground {max(rp_g):.2f} m (limit {cfg["max_m"]} m)',
                   median_px=rp_med, limit_px=rp_limit, ground_max_m=max(rp_g))
    else:
        r = C.rule('B3-R', 'INCONCLUSIVE', 'no clicked marks to reproject')
    if cfg['reprojection_rule']:
        rules.append(r)
    else:
        metrics['B3R_not_active'] = {'status': r['status'], 'why': r['why']}
    return C.run_record('B3', dataset, cfg, rules, metrics, meas, warnings)
