"""Monitoring priority of each target cell, from separate layers (never merged into an invented "risk"):
  heat       share of work hours with UTCI at or above the strong-heat-stress bound (SOLWEIG maps of the analysis day)
  presence   where workers were (wristband GPS trails + camera tracks), smoothed
  workload   where heavy work was measured (Agent 1 messages with MET at or above `heavy_met`)
  workAreas  the analysis' drawn work areas
  zones      priority zones and points of interest drawn on this page (Kim et al. 2019: Gaussian weight around points)
  siteAreas  confirmed site work areas (excavation, storage, loading, construction work, access roads; areas.py),
             each kind with the priority the supervisor chose (area_priority)
Classes: high = heat-exposed AND workers there (presence, heavy work, work area, high zone or point of interest);
medium = workers there, or heat-exposed without evidence of workers; normal = the rest. Missing layers are listed.
"""
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from scipy.ndimage import gaussian_filter
from shapely import contains_xy
from shapely.geometry import shape
from shapely.ops import transform as stx


def _grid(site, xs, ys, wts=None):
    x0, y0, res, (nx, ny) = site.ground_xy
    g = np.zeros((nx, ny))
    ix, iy = np.floor((np.asarray(xs) - x0) / res).astype(int), np.floor((np.asarray(ys) - y0) / res).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    np.add.at(g, (ix[ok], iy[ok]), 1.0 if wts is None else np.asarray(wts)[ok])
    return g


def _density(site, xs, ys, wts=None, sigma=3.0):
    g = gaussian_filter(_grid(site, xs, ys, wts), sigma / site.ground_xy[2])
    v = g[site.cell_ix[:, 0], site.cell_ix[:, 1]]
    top = np.percentile(v[v > 0], 99) if (v > 0).any() else 0
    return np.clip(v / top, 0, 1) if top > 0 else None


def heat(site, cfg):
    risk = site.folder / 'risk'
    files = sorted(risk.glob('UTCI_*T*.tif')) if risk.exists() else []
    h0, h1 = cfg['work_hours']
    files = [p for p in files if h0 <= int(p.stem[-2:]) <= h1]
    if not files:
        return None, 'no UTCI maps (run the heat simulation on the Digital Twin)'
    hot = np.zeros(len(site.cells))
    with rasterio.open(files[0]) as s:
        rows, cols = rasterio.transform.rowcol(s.transform, site.cells[:, 0], site.cells[:, 1])
        rows, cols = np.clip(rows, 0, s.height - 1), np.clip(cols, 0, s.width - 1)
    for p in files:
        with rasterio.open(p) as s:
            hot += np.nan_to_num(s.read(1)[rows, cols], nan=-99) >= cfg['heat_utci_c']
    return hot / len(files), f'{len(files)} hourly UTCI maps ({h0}:00-{h1}:00), bound {cfg["heat_utci_c"]:g} °C'


def _trails(folder: Path):
    """[(track, t_seconds_or_None, lat, lon)] from wristband GPS trails and camera-run tracks."""
    out = []
    g = folder / 'workload' / 'gps_trail.csv'
    if g.exists():
        with open(g) as fh:
            for r in csv.DictReader(fh):
                try:
                    out.append((f"gps:{r['worker']}", None, float(r['lat']), float(r['lon'])))
                except (KeyError, ValueError):
                    continue
    runs = {}
    for p in sorted((folder / 'workload' / 'runs').glob('*.json')) if (folder / 'workload' / 'runs').exists() else []:
        try:
            r = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        runs[p.stem] = r
        for tid, pts in (r.get('trailsLonLat') or {}).items():
            out += [(f'{p.stem}:{tid}', t, la, lo) for t, la, lo in pts]
    return out, runs


def presence_and_workload(site, cfg, to_crs):
    trails, runs = _trails(site.folder)
    if not trails:
        return None, None, 'no worker positions (wristband GPS or camera tracks)', 'no measured workload (camera activity runs)'
    xs, ys = to_crs.transform([t[3] for t in trails], [t[2] for t in trails])
    pres = _density(site, xs, ys)
    met = {}
    for rid, r in runs.items():
        for m in r.get('messages') or []:
            tid, w = (m.get('subject') or {}).get('track_id'), (m.get('workload') or {}).get('met')
            if tid and w is not None:
                met.setdefault(f'{rid}:{tid}', []).append(float(w))
    heavy = {k for k, v in met.items() if np.mean(v) >= cfg['heavy_met']}
    work = None
    if met:
        sel = [i for i, t in enumerate(trails) if t[0] in heavy]
        work = _density(site, np.asarray(xs)[sel], np.asarray(ys)[sel]) if sel else np.zeros(len(site.cells))
    return (pres, work, f'{len(trails):,} positions from {len({t[0] for t in trails})} workers / tracks',
            f'{len(met)} tracks with measured workload, {len(heavy)} heavy (MET >= {cfg["heavy_met"]:g})' if met else 'no measured workload (camera activity runs)')


def compute(site, cfg, zones: dict | None = None) -> dict:
    zones = zones or {}
    to_crs = Transformer.from_crs('EPSG:4326', site.crs, always_xy=True)
    proj = lambda g: stx(lambda x, y, z=None: to_crs.transform(x, y), shape(g))
    n = len(site.cells)
    x, y = site.cells[:, 0], site.cells[:, 1]
    layers, notes = {}, {}
    layers['heat'], notes['heat'] = heat(site, cfg)
    layers['presence'], layers['workload'], notes['presence'], notes['workload'] = presence_and_workload(site, cfg, to_crs)
    meta = json.loads((site.folder / 'analysis.json').read_text()) if (site.folder / 'analysis.json').exists() else {}
    wa = np.zeros(n, bool)
    for a in meta.get('workAreas') or []:
        wa |= contains_xy(proj(a['geometry']), x, y)
    layers['workAreas'], notes['workAreas'] = (wa if wa.any() else None), (f"{len(meta.get('workAreas') or [])} drawn work areas" if wa.any() else 'no work areas drawn')
    zh, zm = np.zeros(n, bool), np.zeros(n, bool)
    for z in zones.get('zones') or []:
        if z.get('class') in ('high', 'medium'):
            (zh if z['class'] == 'high' else zm)[:] |= contains_xy(proj(z['geometry']), x, y)
    poi = np.zeros(n)
    pts = zones.get('points') or []
    if pts:
        px, py = to_crs.transform([p['lon'] for p in pts], [p['lat'] for p in pts])
        for (a, b), p in zip(zip(px, py), pts):
            s = float(p.get('sigma') or cfg['poi_sigma_m'])
            poi = np.maximum(poi, np.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * s * s)))
    layers['zones'] = (zh.astype(float) + 0.5 * zm) if (zh.any() or zm.any() or pts) else None
    notes['zones'] = f"{len(zones.get('zones') or [])} zones, {len(pts)} points of interest drawn here"
    ah, am = np.zeros(n, bool), np.zeros(n, bool)
    sa = zones.get('areas') or []
    for kind, mask, _ in sa:
        lvl = (cfg.get('area_priority') or {}).get(kind, 'medium')
        if lvl == 'high':
            ah |= mask
        elif lvl == 'medium':
            am |= mask
    layers['siteAreas'] = (ah.astype(float) + 0.5 * am) if sa else None
    notes['siteAreas'] = f"{len(sa)} confirmed work areas" if sa else 'no confirmed work areas (Camera Coverage, Work areas)'
    zh, zm = zh | ah, zm | am

    people = np.zeros(n, bool)
    for k, thr in (('presence', cfg['presence_min']), ('workload', 0.05)):
        if layers[k] is not None:
            people |= layers[k] >= thr
    people |= wa | zh | zm | (poi >= 0.3)
    hot = layers['heat'] >= cfg['heat_hours_share'] if layers['heat'] is not None else np.zeros(n, bool)
    high = zh | (hot & people) | (poi >= 0.6)
    medium = ~high & (zm | people | hot)
    cls = np.where(high, 2, np.where(medium, 1, 0))
    cw = cfg['class_weight']
    weight = np.choose(cls, [cw['normal'], cw['medium'], cw['high']]).astype(float)
    weight += cw['high'] * poi * (~high)  # Kim et al. 2019: weight decreasing with distance from a point of interest
    warnings = []
    if not people.any():
        warnings.append('No evidence of where workers are (no GPS trails, camera tracks, work areas or drawn zones): high-priority '
                        'zones cannot be found; heat-exposed cells count as medium. Confirm work areas, draw zones or add wristband data.')
    if layers['heat'] is None:
        warnings.append('No heat maps: priorities come from worker presence and drawn zones only.')
    return {'class': cls, 'weight': weight, 'layers': layers,
            'report': [{'layer': k, 'available': layers[k] is not None, 'note': notes[k]} for k in ('heat', 'presence', 'workload', 'workAreas', 'zones', 'siteAreas')],
            'warnings': warnings,
            'counts': {'high': int((cls == 2).sum()), 'medium': int((cls == 1).sum()), 'normal': int((cls == 0).sum())}}
