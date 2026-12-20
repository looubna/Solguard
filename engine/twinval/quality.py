"""Automatic quality check of a site's digital twin, run after every twin generation (and on demand).

What the user sees: one status — READY, ACTION_REQUIRED or UNABLE_TO_VERIFY — and, when something needs doing, one
instruction per problem (what, where, what to do). Everything else (numbers, the B1-B4 runs) stays in 'developer'.

Checks (geometry only, no AI). Each item is 'ok', 'action' (a real problem) or 'unverified' (evidence missing):
  surface    DSM holes inside the site boundary (where the drone model has no surface)          critical >= 30 %
  ground     terrain model above the surface (DTM > DSM + 0.5 m) inside the site               critical >= 10 %
  coverage   parts of the site far from every drone photo (from the photos' GPS)                 advisory
  position   latest field ground-control check (B1); without one: not confirmed (optional)       advisory
  heights    latest field object-height check (B2)                                                advisory
  cameras    each site camera: automatic calibration quality, latest field camera check (B3)      advisory
  materials  share of the site left 'unknown' in the material map; latest field check (B4)        advisory
Status: ACTION_REQUIRED if any item needs action; else UNABLE_TO_VERIFY if the surface or ground could not be checked;
else READY. 'blocking' is true only for a critical item: the heat run would not be reliable.
Thresholds below are advisory product settings (documented, configurable); the B1-B4 validators keep their own rules.
"""
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np

from .messages import msg

LIMITS = {'holes_action': 0.05, 'holes_critical': 0.30, 'ground_action': 0.02, 'ground_critical': 0.10,
          'ground_tol_m': 0.5, 'unknown_action': 0.25, 'gap_factor': 3.0, 'gap_min_m': 40.0, 'cam_error_m': 1.0}
DIRS = ['n', 'ne', 'e', 'se', 's', 'sw', 'w', 'nw']


def _boundary(f: Path):
    from shapely.geometry import shape
    p = f / 'boundary.geojson'
    if not p.exists():
        return None
    g = json.loads(p.read_text())
    g = g.get('features', [g])[0] if g.get('type') == 'FeatureCollection' else g
    return shape(g.get('geometry', g))


def _site_mask(path: Path, poly):
    """(values, inside-boundary mask, transform, crs) of a raster; the whole raster when there is no boundary."""
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    from shapely.geometry import mapping
    with rasterio.open(path) as s:
        a = s.read(1, masked=True).astype(float).filled(np.nan)
        tr, crs = s.transform, s.crs
    if poly is None:
        return a, np.ones(a.shape, bool), tr, crs
    g = transform_geom('EPSG:4326', crs, mapping(poly))
    return a, ~geometry_mask([g], out_shape=a.shape, transform=tr), tr, crs


def _where(mask, inside, tr, crs) -> dict | None:
    """Compass part of the site where a problem mask is (relative to the site's centre), with a point to show."""
    if not mask.any():
        return None
    from pyproj import Transformer
    rows, cols = np.nonzero(inside)
    pr, pc = np.nonzero(mask)
    cy, cx = rows.mean(), cols.mean()
    my, mx = pr.mean(), pc.mean()
    span = max(np.ptp(rows), np.ptp(cols), 1)
    dx, dy = mx - cx, -(my - cy)
    x, y = tr * (mx + 0.5, my + 0.5)
    lon, lat = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform(x, y)
    d = 'c' if math.hypot(dx, dy) < 0.15 * span else DIRS[int(((math.degrees(math.atan2(dx, dy)) + 360 + 22.5) % 360) // 45)]
    return {'dir': d, 'lat': round(float(lat), 7), 'lon': round(float(lon), 7)}


DIR_EN = {'n': 'north', 'ne': 'north-east', 'e': 'east', 'se': 'south-east', 's': 'south', 'sw': 'south-west', 'w': 'west',
          'nw': 'north-west', 'c': 'central'}


def _item(area, state, code=None, critical=False, where=None, **p):
    """One finding. params keep codes (the dashboard translates them); text is the English sentence for developers."""
    it = {'area': area, 'state': state, 'critical': critical}
    if where:
        it['where'] = where
        p['where'] = where['dir']
    if code:
        it.update(code=code, params={k: str(v) for k, v in p.items()},
                  text=msg(code, **{k: (DIR_EN[v] if k == 'where' else v) for k, v in p.items()}))
    elif p:
        it['params'] = {k: str(v) for k, v in p.items()}
    return it


def _latest(f: Path, test: str, **match) -> dict | None:
    d = f / 'validation' / test
    for p in sorted(d.glob('*.json'), reverse=True) if d.exists() else []:
        try:
            r = json.loads(p.read_text())
        except ValueError:
            continue
        if r.get('validationType') != 'real-world':
            continue                          # synthetic / test-site runs never count for a site's quality
        if all(r.get('dataset', {}).get(k) == v for k, v in match.items()):
            return r
    return None


def assess(f: Path) -> dict:
    f = Path(f)
    poly = _boundary(f)
    items, dev = [], {'limits': LIMITS}
    # --- surface
    dsm_ok = ground_ok = False
    if not (f / 'dsm.tif').exists():
        items.append(_item('surface', 'unverified', 'q.no_dsm'))
    else:
        dsm, inside, tr, crs = _site_mask(f / 'dsm.tif', poly)
        n = int(inside.sum())
        hole = inside & ~np.isfinite(dsm)
        share = hole.sum() / n if n else 1.0
        dev['surface'] = {'site_px': n, 'hole_share': round(float(share), 4)}
        where = _where(hole, inside, tr, crs)
        if share >= LIMITS['holes_critical']:
            items.append(_item('surface', 'action', 'q.holes_critical', True, where or {'dir': 'c'}))
        elif share >= LIMITS['holes_action']:
            items.append(_item('surface', 'action', 'q.holes', False, where or {'dir': 'c'}))
        else:
            items.append(_item('surface', 'ok'))
        dsm_ok = True
        # --- ground
        if not (f / 'dtm.tif').exists():
            items.append(_item('ground', 'unverified', 'q.no_dtm'))
        else:
            dtm, inside2, _, _ = _site_mask(f / 'dtm.tif', poly)
            if dtm.shape != dsm.shape:
                items.append(_item('ground', 'unverified', 'q.grids'))
                dev['ground'] = {'shapes': [list(dsm.shape), list(dtm.shape)]}
            else:
                both = inside & np.isfinite(dsm) & np.isfinite(dtm)
                above = both & (dtm > dsm + LIMITS['ground_tol_m'])
                sh = above.sum() / both.sum() if both.sum() else 0.0
                dev['ground'] = {'dtm_above_share': round(float(sh), 4)}
                where = _where(above, inside, tr, crs)
                if sh >= LIMITS['ground_critical']:
                    items.append(_item('ground', 'action', 'q.ground_critical', True, where or {'dir': 'c'}))
                elif sh >= LIMITS['ground_action']:
                    items.append(_item('ground', 'action', 'q.ground', False, where or {'dir': 'c'}))
                else:
                    items.append(_item('ground', 'ok'))
                ground_ok = True
        # --- photo coverage (drone photo GPS, when the site was built from uploaded photos)
        gaps = _coverage(f, dsm, inside, tr, crs)
        if gaps is not None:
            dev['coverage'] = gaps['dev']
            items.append(_item('coverage', 'action', 'q.coverage', False, gaps['where'])
                         if gaps['where'] else _item('coverage', 'ok'))
    # --- position (B1)
    b1 = _latest(f, 'b1')
    if b1 is None:
        items.append(_item('position', 'unverified', 'q.position_unconfirmed'))
    else:
        h = b1['metrics'].get('horizontal_verdict')
        dev['position'] = {'run': b1['at'], 'horizontal': h, 'rmse': b1['metrics'].get('horizontal', {}).get('rmse')}
        items.append(_item('position', 'action', 'q.position_failed') if h == 'FAIL' else
                     _item('position', 'ok') if h == 'PASS' else _item('position', 'unverified', 'q.position_unconfirmed'))
    # --- heights (B2), only when measured
    b2 = _latest(f, 'b2')
    if b2 is not None:
        dev['heights'] = {'run': b2['at'], 'verdict': b2['verdict']}
        if b2['verdict'] == 'FAIL':
            bad = [m['id'] for m in b2['measurements'] if m.get('error') is not None and abs(m['error']) > b2['config']['tolerance_m']]
            shift = any(r['rule'] == 'B2-H' and r['status'] == 'FAIL' for r in b2['rules'])
            items.append(_item('heights', 'action', 'q.heights_offset' if shift else 'q.heights_failed', ids=', '.join(bad[:5]) or '-'))
        elif b2['verdict'] == 'PASS':
            items.append(_item('heights', 'ok'))
    # --- site cameras
    cams = _cameras(f)
    for cid, c in cams.items():
        b3 = _latest(f, 'b3', camera=cid)
        if b3 is not None and b3['verdict'] == 'FAIL':
            items.append(_item('cameras', 'action', 'q.camera_failed', cam=cid))
        elif c.get('method') == 'auto' and (c.get('status') == 'weak' or (c.get('errorM') or 0) > LIMITS['cam_error_m']):
            items.append(_item('cameras', 'action', 'q.camera_weak', cam=cid))
        elif c.get('method') == 'auto' or (b3 is not None and b3['verdict'] == 'PASS'):
            items.append(_item('cameras', 'ok', cam=cid))
        else:
            items.append(_item('cameras', 'unverified', 'q.camera_unconfirmed', cam=cid))
    # --- materials
    mat = f / 'materials.tif'
    if mat.exists():
        m, inside_m, trm, crsm = _site_mask(mat, poly)
        valid = inside_m & np.isfinite(m) & (m > 0)
        unk = valid & (m == 10)                                            # SOLGUARD class 10 = unknown
        sh = unk.sum() / valid.sum() if valid.sum() else 0.0
        dev['materials'] = {'unknown_share': round(float(sh), 4)}
        b4 = _latest(f, 'b4')
        if b4 is not None and b4['verdict'] == 'FAIL':
            items.append(_item('materials', 'action', 'q.materials_failed'))
        elif sh >= LIMITS['unknown_action']:
            w = _where(unk, inside_m, trm, crsm)
            items.append(_item('materials', 'action', 'q.materials_unknown', False, w or {'dir': 'c'}))
        else:
            items.append(_item('materials', 'ok'))
    states = [i['state'] for i in items]
    status = ('ACTION_REQUIRED' if 'action' in states else 'UNABLE_TO_VERIFY' if not (dsm_ok and ground_ok) else 'READY')
    return {'status': status, 'blocking': any(i['critical'] for i in items), 'items': items,
            'checkedAt': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'), 'inputs': _stamp(f), 'developer': dev}


def _cameras(f: Path) -> dict:
    p = f / 'workload' / 'cameras.json'
    return json.loads(p.read_text()) if p.exists() else {}


def _coverage(f: Path, dsm, inside, tr, crs) -> dict | None:
    """Parts of the site far from every photo position (gap > gap_factor x the usual photo spacing, at least gap_min_m)."""
    from pyproj import Transformer
    try:
        task = json.loads((f / 'analysis.json').read_text())['source']['webodm']['task']
    except (OSError, KeyError, TypeError, ValueError):
        return None
    from heatsim import db
    p = db.DATA / 'webodm_photos' / f'{task}.json'
    if not p.exists():
        return None
    pts = [v for v in json.loads(p.read_text()).values() if v and len(v) == 2]
    if len(pts) < 4:
        return None
    to = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    xy = np.array([to.transform(lon, lat) for lat, lon in pts])
    from scipy.spatial import cKDTree
    tree = cKDTree(xy)
    spacing = float(np.median(tree.query(xy, k=2)[0][:, 1]))
    limit = max(LIMITS['gap_factor'] * spacing, LIMITS['gap_min_m'])
    step = max(1, int(round(5.0 / abs(tr.a))))                           # check every ~5 m
    rr, cc = np.nonzero(inside[::step, ::step])
    rr, cc = rr * step, cc * step
    gx, gy = tr * (cc + 0.5, rr + 0.5)
    d, _ = tree.query(np.c_[gx, gy])
    far = d > limit
    mask = np.zeros(inside.shape, bool)
    mask[rr[far], cc[far]] = True
    share = float(far.mean()) if len(far) else 0.0
    return {'where': _where(mask, inside, tr, crs) if share > 0.02 else None,
            'dev': {'photos': len(pts), 'spacing_m': round(spacing, 1), 'gap_limit_m': round(limit, 1), 'far_share': round(share, 4)}}


def _stamp(f: Path) -> dict:
    out = {}
    for n in ('dsm.tif', 'dtm.tif', 'materials.tif', 'boundary.geojson', 'workload/cameras.json'):
        p = f / n
        out[n] = int(p.stat().st_mtime) if p.exists() else None
    v = f / 'validation'
    out['validation'] = max((int(p.stat().st_mtime) for p in v.rglob('*.json') if p.name != 'quality.json'), default=None) if v.exists() else None
    return out


def cached(f: Path) -> dict:
    """The saved check when its inputs have not changed since, else a new one (saved)."""
    p = Path(f) / 'validation' / 'quality.json'
    if p.exists():
        try:
            q = json.loads(p.read_text())
            if q.get('inputs') == _stamp(Path(f)):
                return q
        except ValueError:
            pass
    q = assess(f)
    save(f, q)
    return q


def save(f: Path, q: dict):
    p = Path(f) / 'validation' / 'quality.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(q, indent=1, default=float))
