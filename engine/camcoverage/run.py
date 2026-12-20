"""Camera Coverage Optimization for one analysis: inputs -> priorities -> existing-camera inventory + new mounting spots
-> visibility table (every camera type x spot x direction) -> exact MILP plan (greedy and genetic algorithm as
baselines) -> results (coverage/result.json) with the reason for each camera, map layers, and the existing cameras
alone for comparison.

Files in <analysis>/coverage/: settings.json (the supervisor's spots, zones, obstacles, overrides), result.json,
cells.npz (per-cell results for the map layers), layer_<name>.png + .json (Web Mercator bounds).
"""
import json
import time
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy import ndimage, sparse

from heatsim.fileio import save_json

from . import candidates, config, inputs, inventory, optimize, priority
from . import visibility as V

LEVELS = ('geometric', 'detect', 'recognize')


def settings(folder: Path) -> dict:
    p = Path(folder) / 'coverage' / 'settings.json'
    return json.loads(p.read_text()) if p.exists() else {'mounts': [], 'zones': [], 'points': [], 'obstacles': [], 'config': {}}


def _space_boxes(site_crs, obstacles):
    """Drawn obstacles (lon/lat centre, size in m) -> boxes in site metres."""
    if not obstacles:
        return []
    to = Transformer.from_crs('EPSG:4326', site_crs, always_xy=True)
    out = []
    for o in obstacles:
        x, y = to.transform(o['lon'], o['lat'])
        out.append({'x': x, 'y': y, 'w': float(o.get('w', 2)), 'l': float(o.get('l', 2)), 'h': float(o['h']), 'base': o.get('base')})
    return out


def prepare(folder: Path, over: dict | None = None):
    st = settings(folder)
    cfg = config.merged({**st.get('config', {}), **(over or {})})
    site = inputs.load(folder, cfg)
    boxes = _space_boxes(site.crs, st.get('obstacles'))
    if boxes:
        site.space = site.space.with_boxes(boxes)
        site.report.append({'input': 'drawn obstacles', 'available': True, 'note': f'{len(boxes)} boxes (cranes, containers, new structures)'})
    from . import areas
    prio = priority.compute(site, cfg, {'zones': st.get('zones'), 'points': st.get('points'), 'areas': areas.masks(site, folder)})
    return st, cfg, site, prio


def cover_camera(site, cfg, cam, ax, lens, seen_cache=None):
    """Levels (geometric, detect, recognize) and 'blocked in view' for one camera; seen_cache: line of sight per spot."""
    near = np.linalg.norm(site.cells - np.asarray(cam[:2]), axis=1) <= cfg['max_range_m']
    idx = np.flatnonzero(near)
    if seen_cache is not None:
        seen = seen_cache
    else:
        seen = V.line_of_sight(site.space, cam, site.targets[idx].reshape(-1, 3)).reshape(-1, 3)
    g, d, r = V.levels(ax, cam, site.targets[idx], seen, lens, cfg)
    z, inside = V.frustum(ax, cam, site.targets[idx, 1], lens['hfov'], lens['vfov'], lens.get('projection') == 'cylindrical')
    blocked = inside & ~seen[:, 1] & (np.linalg.norm(site.targets[idx, 1] - cam, axis=1) <= V.range_for(lens, cfg['detect_ppm']))
    out = {k: np.zeros(len(site.cells), bool) for k in (*LEVELS, 'blocked')}
    for k, v in zip((*LEVELS, 'blocked'), (g, d, r, blocked)):
        out[k][idx] = v
    return out, idx, seen


def build(site, prio, spots, cfg, lens, progress=lambda m: None):
    pans = np.arange(0, 360, cfg['pan_step_deg'])
    tilts = cfg['tilts_deg']
    level = LEVELS.index(cfg['coverage_level'])
    rows, cols, spot_of, pan_of, tilt_of, cost = [], [], [], [], [], []
    group = {}
    sid = []
    seen_by = {}
    for n, sp in enumerate(spots):
        if n % 10 == 0:
            progress(f'line of sight from spot {n + 1} of {len(spots)}')
        cam = np.array([sp['x'], sp['y'], sp['z']])
        idx = np.flatnonzero(np.linalg.norm(site.cells - cam[:2], axis=1) <= cfg['max_range_m'])
        seen = V.line_of_sight(site.space, cam, site.targets[idx].reshape(-1, 3)).reshape(-1, 3)
        seen_by[sp['id']] = (idx, seen)
        g = group.setdefault(sp.get('group') or f"s{sp['id']}", len(group))
        for pi, pan in enumerate(pans):
            for ti, tilt in enumerate(tilts):
                lv = V.levels(V.axes(pan, tilt), cam, site.targets[idx], seen, lens, cfg)[level]
                rows.append(idx[lv])
                spot_of.append(g)
                sid.append(sp['id'])
                pan_of.append(pi)
                tilt_of.append(ti)
                cost.append(lens['price'] + sp['cost'])
    indptr = np.r_[0, np.cumsum([len(r) for r in rows])]
    M = sparse.csr_matrix((np.ones(indptr[-1], np.int8), np.concatenate(rows) if rows else np.zeros(0, int), indptr),
                          shape=(len(rows), len(site.cells)))
    # pan / tilt neighbours are looked up by (group, pan, tilt): two heights on one pole share a group, so keep per spot
    P = optimize.Problem(M, prio['weight'], prio['class'] == 2, np.array(spot_of), np.array(cost, float),
                         np.array(pan_of), np.array(tilt_of), len(pans), len(tilts), cfg)
    P.key = {(int(s), int(p), int(t)): i for i, (s, p, t) in enumerate(zip(sid, pan_of, tilt_of))}
    P.spot_id = np.array(sid)
    return P, pans, seen_by


def describe(site, prio, cfg, cams: list[dict], zones: list | None = None) -> tuple[dict, list[dict]]:
    """Full results for a camera set: per camera and overall, all three levels, overlap, blind spots, coverage by
    priority class and by drawn zone."""
    n = len(site.cells)
    cnt = {k: np.zeros(n, np.int16) for k in (*LEVELS, 'blocked')}
    per = []
    to_ll = Transformer.from_crs(site.crs, 'EPSG:4326', always_xy=True)
    area = site.ground_xy[2] ** 2
    for c in cams:
        lv, _, _ = cover_camera(site, cfg, np.asarray(c['xyz'], float), c['axes'], c['lens'])
        for k in cnt:
            cnt[k] += lv[k]
        dd = np.linalg.norm(site.cells[lv['detect']] - np.asarray(c['xyz'][:2]), axis=1)
        lon, lat = to_ll.transform(c['xyz'][0], c['xyz'][1])
        pan, tilt = V.pan_tilt(c['axes'][0])
        per.append({**{k: c[k] for k in c if k not in ('axes', 'xyz', 'lens')},
                    'lat': round(lat, 7), 'lon': round(lon, 7), 'heightM': c.get('heightM'), 'pan': round(pan, 1), 'tilt': round(tilt, 1),
                    'lens': c['lens'], 'detectRangeM': round(V.range_for(c['lens'], cfg['detect_ppm']), 1),
                    'recognizeRangeM': round(V.range_for(c['lens'], cfg['recognize_ppm']), 1),
                    'areaM2': {k: round(float(lv[k].sum() * area)) for k in (*LEVELS, 'blocked')},
                    'highAreaM2': round(float((lv['detect'] & (prio['class'] == 2)).sum() * area)),
                    'highActivityM2': round(float((lv['recognize'] & (prio['class'] == 2)).sum() * area)),
                    'medianDistanceM': round(float(np.median(dd)), 1) if len(dd) else None})
    w, cls = prio['weight'], prio['class']
    W = w.sum()
    hi = cls == 2
    det, geo, rec = cnt['detect'] > 0, cnt['geometric'] > 0, cnt['recognize'] > 0
    uncovered = ~det
    x0, y0, res, (nx, ny) = site.ground_xy
    grid = np.zeros((nx, ny), bool)
    grid[site.cell_ix[:, 0], site.cell_ix[:, 1]] = uncovered & (cls >= 1)
    lab, k = ndimage.label(grid)
    blind = []
    for i in range(1, k + 1):
        m = lab[site.cell_ix[:, 0], site.cell_ix[:, 1]] == i
        if m.sum() * area < 4:
            continue
        cx, cy = site.cells[m].mean(0)
        lon, lat = to_ll.transform(cx, cy)
        blind.append({'areaM2': round(float(m.sum() * area)), 'highAreaM2': round(float((m & hi).sum() * area)), 'lat': round(lat, 7), 'lon': round(lon, 7)})
    blind.sort(key=lambda b: (-b['highAreaM2'], -b['areaM2']))
    summary = {'cameras': len(cams),
               'weightedCoverage': {lv: round(float((w * (cnt[lv] > 0)).sum() / W), 4) for lv in LEVELS},
               'criticalCoverage': {lv: (round(float((w * hi * (cnt[lv] > 0)).sum() / (w * hi).sum()), 4) if hi.any() else None) for lv in LEVELS},
               'areaM2': {'site': round(n * area), 'detect': round(float(det.sum() * area)), 'geometricOnly': round(float((geo & ~det).sum() * area)),
                          'recognize': round(float(rec.sum() * area)), 'uncovered': round(float(uncovered.sum() * area)),
                          'criticalUncovered': round(float((uncovered & hi).sum() * area)), 'seenTwiceOrMore': round(float((cnt['detect'] >= 2).sum() * area))},
               'overlapShare': round(float((cnt['detect'] >= 2).sum() / max(det.sum(), 1)), 4),
               'blindSpots': blind[:12], 'blindSpotCount': len(blind),
               'byClass': _by_mask(w, cnt, area, {'high': cls == 2, 'medium': cls == 1, 'normal': cls == 0}),
               'byZone': _by_mask(w, cnt, area, _zone_masks(site, zones))}
    return summary, per, cnt


def _by_mask(w, cnt, area, masks: dict) -> dict:
    out = {}
    for name, m in masks.items():
        if not m.any():
            continue
        W = float(w[m].sum()) or float(m.sum())
        ww = w[m] if w[m].sum() > 0 else np.ones(int(m.sum()))
        out[name] = {'areaM2': round(float(m.sum() * area)), **{lv: round(float((ww * (cnt[lv][m] > 0)).sum() / W), 4) for lv in LEVELS},
                     'uncoveredM2': round(float(((cnt['detect'][m] == 0)).sum() * area))}
    return out


def _zone_masks(site, zones) -> dict:
    """Drawn high / medium zones (lon/lat polygons) as cell masks, named Zone 1, Zone 2, ..."""
    if not zones:
        return {}
    from shapely import contains_xy
    from shapely.geometry import shape
    from shapely.ops import transform as stx
    to = Transformer.from_crs('EPSG:4326', site.crs, always_xy=True)
    out = {}
    for k, z in enumerate(zones):
        if z.get('class') not in ('high', 'medium'):
            continue
        g = stx(lambda x, y, zz=None: to.transform(x, y), shape(z['geometry']))
        out[f"Zone {k + 1} ({z['class']})"] = contains_xy(g, site.cells[:, 0], site.cells[:, 1])
    return out


def _cam_from_config(P, spots_by_id, pans, cfg, lens, i):
    sp = spots_by_id[int(P.spot_id[i])]
    pan, tilt = float(pans[P.pan_i[i]]), float(cfg['tilts_deg'][P.tilt_i[i]])
    return {'spotId': sp['id'], 'kind': sp['kind'], 'label': sp['label'], 'feasibility': sp['feasibility'], 'heightM': sp['heightM'],
            'cost': lens['price'] + sp['cost'], 'xyz': [sp['x'], sp['y'], sp['z']], 'axes': V.axes(pan, tilt), 'lens': lens}


def layers(site, prio, cnt, out_dir: Path):
    """Map layers (PNG in Web Mercator + bounds): coverage classes and priority classes."""
    import rasterio
    from rasterio.warp import Resampling
    from heatsim import outputs
    x0, y0, res, (nx, ny) = site.ground_xy
    det, geo, rec = cnt['detect'] > 0, cnt['geometric'] > 0, cnt['recognize'] > 0
    hi = prio['class'] == 2
    # 1 well covered (activity recognizable), 2 partly (worker detectable only), 3 seen but too far / partly hidden,
    # 4 not covered, 5 critical (high priority) not covered
    cov = np.where(rec, 1, np.where(det, 2, np.where(geo, 3, np.where(hi, 5, 4))))
    colours = {'coverage': {1: (34, 197, 94), 2: (132, 204, 22), 3: (250, 204, 21), 4: (148, 163, 184), 5: (239, 68, 68)},
               'priority': {0: (148, 163, 184), 1: (251, 146, 60), 2: (220, 38, 38)}}
    for name, vals in (('coverage', cov), ('priority', prio['class'])):
        g = np.full((nx, ny), 0, np.uint8)
        g[site.cell_ix[:, 0], site.cell_ix[:, 1]] = vals + (1 if name == 'priority' else 0)
        tif = out_dir / f'layer_{name}.tif'
        tr = rasterio.transform.from_origin(x0, y0 + ny * res, res, res)
        with rasterio.open(tif, 'w', driver='GTiff', width=nx, height=ny, count=1, dtype='uint8', crs=site.crs, transform=tr, nodata=0) as w:
            w.write(np.flipud(g.T), 1)
        a, b = outputs._to_mercator(tif, [1], Resampling.nearest)
        v = np.nan_to_num(a[0]).astype(int) - (1 if name == 'priority' else 0)
        rgb = np.zeros(v.shape + (3,), np.uint8)
        for k, c in colours[name].items():
            rgb[v == k] = c
        alpha = np.where(np.nan_to_num(a[0]) > 0, 170, 0)
        outputs._png(rgb, alpha, out_dir / f'layer_{name}.png')
        save_json(out_dir / f'layer_{name}.json', b)
        tif.unlink(missing_ok=True)


def _pans(lo, hi, step):
    """Pan angles from lo to hi (degrees, clockwise, may wrap through north) every `step`, both ends included."""
    span = (hi - lo) % 360 or (360 if hi == lo else 0)
    if span >= 360 - 1e-9:
        return [float(a) for a in np.arange(0, 360, step)]
    n = int(np.floor(span / step))
    return sorted({round((lo + k * step) % 360, 3) for k in range(n + 1)} | {round(hi % 360, 3)})


def existing_models(site, cfg, inv: list[dict]):
    """Confirmed inventory cameras that can be simulated -> models with every orientation they may take.
    Returns (models, not_simulated)."""
    to = Transformer.from_crs('EPSG:4326', site.crs, always_xy=True)
    models, skipped = [], []
    for rec in inv:
        if rec.get('status') != 'confirmed':
            continue
        if not rec['simulated']:
            skipped.append(rec)
            continue
        ln = inventory.lens_of(rec)
        x, y = to.transform(rec['lon'], rec['lat'])
        zg = float(site.space.ground_at(x, y))
        z = float(rec['zAbs']) if rec.get('zAbs') is not None else zg + float(rec['heightM'])
        adj = rec.get('adjustable') or 'no'
        cur = (float(rec['pan']), float(rec['tilt'])) if rec.get('pan') is not None and rec.get('tilt') is not None else None
        opts = []
        if adj in ('bracket', 'motorized'):
            step = cfg['pan_step_deg'] if ln['hfov'] < 100 else 30.0
            tilts = sorted({t for t in cfg['tilts_deg'] if rec['tiltMin'] <= t <= rec['tiltMax']} | ({cur[1]} if cur else set()))
            zooms = [z_ for z_ in (1, 2, 4) if z_ <= (rec.get('zoom') or 1)] if adj == 'motorized' else [1]
            for pan in _pans(rec['panMin'], rec['panMax'], step):
                for tilt in tilts:
                    for zm in zooms:
                        same = cur is not None and abs(((pan - cur[0] + 180) % 360) - 180) < 1e-6 and abs(tilt - cur[1]) < 1e-6 and zm == 1
                        opts.append((pan, tilt, zm, 0.0 if same or adj == 'motorized' else float(cfg['reorient_cost']), same))
        if cur is not None and not any(o[4] for o in opts):
            opts.append((cur[0], cur[1], 1, 0.0, True))
        models.append({'rec': rec, 'xyz': [x, y, z], 'heightM': round(z - zg, 1), 'lens': ln, 'options': opts, 'current': cur})
    return models, skipped


def build_all(site, prio, spots, models, cfg, progress=lambda m: None):
    """Visibility of every configuration: new camera types at every spot / direction / zoom, and every allowed
    orientation of each existing camera. Returns (levels {'detect', 'recognize'}: configs x cells, configs meta)."""
    rows = {'detect': [], 'recognize': []}
    meta = []
    n_cells = len(site.cells)
    lenses = [config.lens(cfg, k) for k in cfg['lenses'] if k in config.LENSES]
    if not lenses:
        raise ValueError('Choose at least one camera type.')

    def add(cam, idx, seen, ln, pan, tilt, m):
        g, d, r = V.levels(V.axes(pan, tilt), cam, site.targets[idx], seen, ln, cfg)
        rows['detect'].append(idx[d])
        rows['recognize'].append(idx[r])
        meta.append({**m, 'pan': float(pan), 'tilt': float(tilt), 'lens': ln})

    def los(cam):
        """Cells a camera here could ever count: within range and with torso and head in line of sight."""
        idx = np.flatnonzero(np.linalg.norm(site.cells - cam[:2], axis=1) <= cfg['max_range_m'])
        seen = V.line_of_sight(site.space, cam, site.targets[idx].reshape(-1, 3)).reshape(-1, 3)
        ok = seen[:, 1] & seen[:, 2]
        return idx[ok], seen[ok], np.linalg.norm(site.targets[idx[ok], 1] - cam, axis=1)

    def reach(ln):
        """Farthest distance at which a worker can still reach the detection density: depth <= range, and the depth
        of a point is at least its distance x cos(half the diagonal field of view) (pinhole), or x cos(vfov / 2)."""
        r = V.range_for(ln, cfg['detect_ppm'])
        if ln.get('projection') == 'cylindrical':
            return r / np.cos(np.radians(ln['vfov']) / 2)
        half = np.arctan(np.hypot(np.tan(np.radians(ln['hfov']) / 2), np.tan(np.radians(ln['vfov']) / 2)))
        return min(r / max(np.cos(half), 1e-3), cfg['max_range_m'])

    for mdl in models:
        cam = np.asarray(mdl['xyz'], float)
        idx, seen, dist = los(cam)
        for pan, tilt, zm, cost, same in mdl['options']:
            ln = config.zoomed(mdl['lens'], zm)
            k = dist <= reach(ln)
            add(cam, idx[k], seen[k], ln, pan, tilt, {'kind': 'existing', 'existing': mdl['rec']['id'], 'group': f"e:{mdl['rec']['id']}",
                                                      'cost': cost, 'current': same, 'zoom': zm})
    for n, sp in enumerate(spots):
        if n % 10 == 0:
            progress(f'line of sight from spot {n + 1} of {len(spots)}')
        cam = np.array([sp['x'], sp['y'], sp['z']])
        idx, seen, dist = los(cam)
        for base in lenses:
            for zm in (base.get('zoom_steps') or [1]):
                ln = config.zoomed(base, zm)
                k = dist <= reach(ln)
                ik, sk = idx[k], seen[k]
                step = cfg['pan_step_deg'] if ln['hfov'] < 100 else 30.0
                for pan in np.arange(0, 360, step):
                    for tilt in cfg['tilts_deg']:
                        add(cam, ik, sk, ln, pan, tilt, {'kind': 'new', 'spot': sp['id'], 'group': f"s:{sp.get('group') or sp['id']}",
                                                         'cost': float(base['price'] + sp['cost']), 'zoom': zm, 'type': base['type'], 'baseLens': base['key']})

    def mat(rr):
        ptr = np.r_[0, np.cumsum([len(r) for r in rr])]
        ind = np.concatenate(rr) if rr else np.zeros(0, int)
        return sparse.csr_matrix((np.ones(len(ind), np.int8), ind, ptr), shape=(len(rr), n_cells))
    return {k: mat(v) for k, v in rows.items()}, meta


def _mix(levels, cls, cfg):
    """One matrix with, for each cell, the level its requirement asks for (high: activity, others: detection)."""
    req = cfg.get('requirements') or {}
    lv = {2: (req.get('high') or {}).get('level', 'detect'), 1: (req.get('medium') or {}).get('level', 'detect'), 0: 'detect'}
    M = sparse.csr_matrix(levels['detect'].shape, dtype=np.int8)
    for c, name in lv.items():
        M = M + levels[name].multiply(sparse.csr_matrix((cls == c).astype(np.int8)))
    return M.tocsr()


def _baselines(levels, prio, meta, cost, cfg, n_new, existing_sel):
    """Greedy and genetic algorithm (the earlier method) for the same new-camera count, filling what the kept existing
    cameras leave uncovered; scored with the same requirements as the MILP."""
    cls = prio['class']
    M = _mix(levels, cls, cfg)
    new = np.flatnonzero([m['kind'] == 'new' for m in meta])
    if not len(new) or not n_new:
        return []
    covered = np.asarray(M[existing_sel].sum(0)).ravel() > 0 if existing_sel else np.zeros(M.shape[1], bool)
    w = np.where(covered, 0.0, prio['weight'])
    groups = {g: i for i, g in enumerate(dict.fromkeys(meta[i]['group'] for i in new))}
    spot = np.array([groups[meta[i]['group']] for i in new])
    pan_i = np.array([int(round(meta[i]['pan'] / 15)) for i in new])
    tilt_i = np.array([cfg['tilts_deg'].index(meta[i]['tilt']) if meta[i]['tilt'] in cfg['tilts_deg'] else 0 for i in new])
    c2 = {**cfg, 'max_cameras': n_new, 'min_critical_coverage': None}
    P = optimize.Problem(M[new], w, cls == 2, spot, cost[new], pan_i, tilt_i, 24, len(cfg['tilts_deg']), c2)
    P.key = {(int(s), int(p), int(t)): i for i, (s, p, t) in enumerate(zip(spot, pan_i, tilt_i))}
    out = []
    gr = optimize.greedy(P, max_n=n_new)
    ga = optimize.genetic(P, max(len(gr['selection']), 1), seed=cfg['ga']['seeds'][0], init=gr['selection']) if gr['selection'] else None
    for name, r in (('Greedy (baseline)', gr), ('Genetic algorithm, started from greedy', ga)):
        if r is None:
            continue
        sel = existing_sel + [int(new[i]) for i in r['selection']]
        out.append({'method': name, 'selection': sel, 'seconds': r['seconds'], 'newCameras': len(r['selection'])})
    return out


def _score(levels, prio, cfg, sel, cost, is_new) -> dict:
    cls, w = prio['class'], prio['weight']
    req = cfg.get('requirements') or {}
    out = {'newCameras': int(is_new[sel].sum()) if sel else 0, 'cost': round(float(cost[sel].sum())) if sel else 0}
    for name, c in (('high', 2), ('medium', 1), ('normal', 0)):
        r = req.get(name)
        m = cls == c
        if not r or not m.any():
            out[name] = None
            continue
        cov = np.asarray(levels[r['level']][sel].sum(0)).ravel() > 0 if sel else np.zeros(len(w), bool)
        out[name] = round(float((w * m * cov).sum() / max(float((w * m).sum()), 1e-9)), 4)
    return out


def _reasons(levels, prio, meta, sel, area, cfg):
    """Unique contribution of each chosen configuration (what would be lost without it)."""
    cls = prio['class']
    M = _mix(levels, cls, cfg)
    cnt = np.asarray(M[sel].sum(0)).ravel() if sel else np.zeros(M.shape[1])
    out = {}
    for i in sel:
        row = M.indices[M.indptr[i]:M.indptr[i + 1]]
        only = row[cnt[row] == 1]
        out[i] = {'uniqueM2': round(float(len(only) * area)), 'uniqueHighM2': round(float((cls[only] == 2).sum() * area)),
                  'requiredM2': round(float(len(row) * area)), 'highActivityM2': round(float((cls[row] == 2).sum() * area))}
    return out


def run(folder: Path, over: dict | None = None, progress=lambda m: None) -> dict:
    t0 = time.perf_counter()
    folder = Path(folder)
    out_dir = folder / 'coverage'
    out_dir.mkdir(exist_ok=True)
    progress('reading the digital twin')
    st, cfg, site, prio = prepare(folder, over)
    area = site.ground_xy[2] ** 2
    req = cfg.get('requirements') or {}
    if not any(req.get(n) and (prio['class'] == c).any() for n, c in (('high', 2), ('medium', 1), ('normal', 0))):
        raise ValueError('Nothing to monitor yet: no high- or medium-priority zone. Draw the work zones (Site setup), or run the heat '
                         'simulation and add wristband data, then optimize again.')
    inv = inventory.load(folder)
    models, skipped = existing_models(site, cfg, inv)
    spots = candidates.generate(site, cfg, st.get('mounts'), {'zones': st.get('zones')})
    if not spots and not models:
        raise ValueError('No mounting spot and no existing camera: add spots (poles, cabins, crane masts) or cameras.')
    progress(f'{len(models)} existing cameras, {len(spots)} mounting spots, {len(site.cells):,} cells')
    t1 = time.perf_counter()
    levels, meta = build_all(site, prio, spots, models, cfg, progress)
    t_vis = time.perf_counter() - t1
    cost = np.array([m['cost'] for m in meta], float)
    group = np.array([m['group'] for m in meta])
    is_new = np.array([m['kind'] == 'new' for m in meta])
    keep = optimize.prune(levels, cost, group, keep=np.array([bool(m.get('current')) for m in meta]))
    progress(f'optimizing: exact MILP on {len(keep):,} useful configurations of {len(meta):,}')
    sub = {k: v[keep] for k, v in levels.items()}
    st_ = int(cfg['solver'].get('phase4_stride', 3))   # phase 4 (tie-break) on a sampled grid: each sample stands for st_ x st_ cells
    p4 = None
    if st_ > 1:
        on = (site.cell_ix[:, 0] % st_ == 0) & (site.cell_ix[:, 1] % st_ == 0)
        p4 = np.where(on, prio['weight'] * st_ * st_, 0.0)
    sol = optimize.solve(sub, prio['weight'], prio['class'], cost[keep], group[keep], is_new[keep], cfg, p4=p4, progress=progress)
    sel = [int(keep[i]) for i in sol['selection']]
    t_opt = time.perf_counter() - t1 - t_vis

    # the plan, camera by camera
    why = _reasons(levels, prio, meta, sel, area, cfg)
    to_ll = Transformer.from_crs(site.crs, 'EPSG:4326', always_xy=True)
    by_spot = {s['id']: s for s in spots}
    chosen_existing = {meta[i]['existing']: i for i in sel if meta[i]['kind'] == 'existing'}
    cams, plan_existing, k_new = [], [], 0
    for mdl in models:
        rec = mdl['rec']
        i = chosen_existing.get(rec['id'])
        base = {'id': rec['id'], 'role': 'existing', 'source': rec.get('source'), 'type': rec.get('type'), 'verification': rec['verification'],
                'missing': rec['missing'], 'adjustable': rec.get('adjustable') or 'no'}
        if i is None:
            plan_existing.append({**base, 'action': 'not needed', 'why': {'code': 'not_needed'}})
            continue
        m = meta[i]
        moved = not m.get('current')
        act = 'reorient' if moved else 'retain'
        w_ = {'code': act, **why[i], 'pan': round(m['pan'], 1), 'tilt': round(m['tilt'], 1), 'zoom': m['zoom'], 'cost': m['cost']}
        if mdl['current']:
            w_.update({'fromPan': mdl['current'][0], 'fromTilt': mdl['current'][1]})
        plan_existing.append({**base, 'action': act, 'why': w_})
        cams.append({'id': rec['id'], 'role': 'existing', 'action': act, 'kind': 'existing', 'label': rec.get('name') or f"existing camera ({rec.get('source')})",
                     'feasibility': {'structure': 'existing camera', 'power': rec.get('power') or 'unknown', 'network': rec.get('network') or 'unknown',
                                     'access': 'unknown', 'status': 'verified' if rec['verification'] == 'complete' else 'unverified', 'protection': ''},
                     'heightM': mdl['heightM'], 'cost': m['cost'], 'xyz': mdl['xyz'], 'axes': V.axes(m['pan'], m['tilt']), 'lens': m['lens'],
                     'type': rec.get('type') or 'fixed', 'why': w_})
    for rec in skipped:
        plan_existing.append({'id': rec['id'], 'role': 'existing', 'source': rec.get('source'), 'type': rec.get('type'), 'verification': rec['verification'],
                              'missing': rec['missing'], 'action': 'not simulated', 'why': {'code': 'excluded', 'blocking': rec['blocking']}})
    for i in sel:
        m = meta[i]
        if m['kind'] != 'new':
            continue
        k_new += 1
        sp = by_spot[m['spot']]
        w_ = {'code': 'install', **why[i], 'cost': m['cost']}
        cams.append({'id': f'N{k_new}', 'role': 'new', 'action': 'install', 'spotId': sp['id'], 'kind': sp['kind'], 'label': sp['label'],
                     'feasibility': sp['feasibility'], 'heightM': sp['heightM'], 'cost': m['cost'], 'xyz': [sp['x'], sp['y'], sp['z']],
                     'axes': V.axes(m['pan'], m['tilt']), 'lens': m['lens'], 'type': m['type'], 'why': w_})
    summary, per, cnt = describe(site, prio, cfg, cams, st.get('zones'))
    for p_, c in zip(per, cams):
        p_.update({k: c[k] for k in ('role', 'action', 'type', 'why')})

    # existing cameras alone, as they point today
    cur_cams = [{'id': mdl['rec']['id'], 'kind': 'existing', 'label': 'existing camera', 'xyz': mdl['xyz'], 'heightM': mdl['heightM'],
                 'axes': V.axes(*mdl['current']), 'lens': mdl['lens']} for mdl in models if mdl['current']]
    ex = None
    if cur_cams:
        ex_sum, ex_per, _ = describe(site, prio, cfg, cur_cams, st.get('zones'))
        ex = {'summary': ex_sum, 'cameras': ex_per}
    cur_sel = [i for i, m in enumerate(meta) if m['kind'] == 'existing' and m.get('current')]
    existing_used = [i for i in sel if meta[i]['kind'] == 'existing']
    methods = [{'method': sol['method'], **_score(levels, prio, cfg, sel, cost, is_new), 'seconds': round(t_opt, 1)}]
    if cfg['solver'].get('baselines'):
        progress('baselines: greedy and genetic algorithm')
        for b in _baselines(levels, prio, meta, cost, cfg, sol['newCameras'], existing_used):
            methods.append({'method': b['method'], **_score(levels, prio, cfg, b['selection'], cost, is_new), 'seconds': b['seconds']})
    if cur_sel:
        methods.append({'method': 'Existing cameras only (as installed)', **_score(levels, prio, cfg, cur_sel, cost, is_new), 'seconds': 0})
    layers(site, prio, cnt, out_dir)

    def ll(x, y):
        lon, lat = to_ll.transform(x, y)
        return round(lat, 7), round(lon, 7)
    new_cams = [c for c in cams if c['role'] == 'new']
    types = {}
    for c in new_cams:
        types[c['lens']['name']] = types.get(c['lens']['name'], 0) + 1
    totals = {'existingInInventory': sum(1 for r in inv if r.get('status') == 'confirmed'),
              'existingCandidates': sum(1 for r in inv if r.get('status') == 'candidate'),
              'existingKept': sum(1 for p_ in plan_existing if p_['action'] == 'retain'),
              'existingReoriented': sum(1 for p_ in plan_existing if p_['action'] == 'reorient'),
              'existingNotNeeded': sum(1 for p_ in plan_existing if p_['action'] == 'not needed'),
              'existingNotSimulated': len(skipped), 'newCameras': len(new_cams), 'newTypes': types,
              'newCost': round(sum(c['cost'] for c in new_cams)), 'reorientCost': round(sum(c['cost'] for c in cams if c['role'] == 'existing')),
              'totalCost': round(sum(c['cost'] for c in cams))}
    res = {
        'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'config': cfg, 'lens': config.lens(cfg), 'lenses': {k: config.LENSES[k] for k in cfg['lenses'] if k in config.LENSES},
        'inputs': site.report, 'priority': {k: prio[k] for k in ('report', 'warnings', 'counts')},
        'spots': [{**{k: s[k] for k in ('id', 'kind', 'label', 'heightM', 'cost', 'feasibility')}, **dict(zip(('lat', 'lon'), ll(s['x'], s['y'])))} for s in spots],
        'recommended': {'method': sol['method'], 'objective': {'J': None, 'feasible': all(r['met'] for r in sol['requirements']), 'cost': totals['totalCost']},
                        'summary': summary, 'cameras': per},
        'plan': {'totals': totals, 'existing': plan_existing, 'requirements': sol['requirements'], 'phases': sol['phases'], 'size': sol['size'],
                 'limits': {'maxNewCameras': cfg.get('max_cameras'), 'budget': cfg.get('budget')}, 'priceNote': config.PRICE_NOTE},
        'comparison': {'methods': methods},
        'existing': ex,
        'runtime': {'visibilitySeconds': round(t_vis, 1), 'optimizationSeconds': round(t_opt, 1), 'totalSeconds': round(time.perf_counter() - t0, 1),
                    'configurations': len(meta), 'useful': int(len(keep)), 'cells': len(site.cells), 'spots': len(spots)},
        'labels': {'simulated': 'Simulated from the drone model: not validated with cameras on site.'},
    }
    save_json(out_dir / 'result.json', res, default=float)
    return res


def evaluate(folder: Path, cams_in: list[dict], over: dict | None = None) -> dict:
    """A camera set placed or adjusted by hand (lat, lon, heightM, pan, tilt, lens) -> the same results, no optimization."""
    st, cfg, site, prio = prepare(Path(folder), over)
    to = Transformer.from_crs('EPSG:4326', site.crs, always_xy=True)
    cams = []
    for k, c in enumerate(cams_in):
        x, y = to.transform(c['lon'], c['lat'])
        zg = float(site.space.ground_at(x, y))
        lens = config.lens(cfg, c.get('lens') if isinstance(c.get('lens'), (str, dict)) else None)
        cams.append({'id': c.get('id') or f'M{k + 1}', 'kind': c.get('kind', 'manual'), 'label': c.get('label', 'placed by hand'),
                     'feasibility': c.get('feasibility'), 'heightM': float(c['heightM']), 'xyz': [x, y, zg + float(c['heightM'])],
                     'axes': V.axes(float(c['pan']), float(c['tilt'])), 'lens': lens})
    summary, per, cnt = describe(site, prio, cfg, cams)
    import base64
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:  # this user's layer only: the saved plan's layers stay as they are
        layers(site, prio, cnt, Path(tmp))
        lay = {'coverage': {'png': base64.b64encode((Path(tmp) / 'layer_coverage.png').read_bytes()).decode(),
                            'bounds': json.loads((Path(tmp) / 'layer_coverage.json').read_text())}}
    return {'summary': summary, 'cameras': per, 'layers': lay}
