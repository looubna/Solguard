"""Site geometry from open airborne LiDAR (USGS 3DEP point clouds, COPC on Microsoft Planetary Computer).

Classified points are gridded onto a SiteGrid: ground (class 2) -> terrain, buildings (6) -> DSM heights above
ground, vegetation (3-5) -> CDSM canopy heights. Ground surfaces are grass where the LiDAR saw low vegetation
or the NAIP near-infrared says vegetated, otherwise paved.
"""
import json
import urllib.request

import laspy
import numpy as np
from pyproj import Transformer
from scipy.ndimage import (binary_closing, binary_opening, distance_transform_edt, generic_filter, maximum_filter,
                           uniform_filter)

from heatsim.geo import LC, SiteGrid

STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1/search'
SAS = 'https://planetarycomputer.microsoft.com/api/sas/v1/token/{}'
MULTI_MAX = 0.25  # unclassified clouds: share of multi-return points above which a raised cell is canopy
ROUGH_M = 1.5     # and the local height std (m) above which it is canopy
EDGE_M = 3.0      # rough cells within this height of an adjacent roof are roof edge
NDVI_GREEN = 0.2  # NAIP NDVI above which ground is vegetated (lawn)


def _get(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={'Content-Type': 'application/json'} if body else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def _items(collection, lon, lat, d=0.003):
    js = _get(STAC, {'collections': [collection], 'bbox': [lon - d, lat - d, lon + d, lat + d], 'limit': 20})
    return js['features']


def _sign(href, collection):
    return f"{href}?{_get(SAS.format(collection))['token']}"


def points(g: SiteGrid) -> dict:
    """All 3DEP points inside the grid (x, y in the grid's local CRS), newest collection only."""
    inv = Transformer.from_crs(g.crs, 'EPSG:4326', always_xy=True)
    b = g.transform
    x0, y1 = b.c, b.f
    x1, y0 = x0 + g.cols * g.cell, y1 - g.rows * g.cell
    lon0, lat0 = inv.transform(x0, y0)
    lon1, lat1 = inv.transform(x1, y1)
    items = _items('3dep-lidar-copc', (lon0 + lon1) / 2, (lat0 + lat1) / 2, d=max(lon1 - lon0, lat1 - lat0))
    if not items:
        raise ValueError('No 3DEP LiDAR here.')
    newest = max(i['properties'].get('datetime') or i['properties'].get('start_datetime') for i in items)
    out = {k: [] for k in ('x', 'y', 'z', 'c', 'n', 'r')}
    for it in items:
        if (it['properties'].get('datetime') or it['properties'].get('start_datetime')) != newest:
            continue
        with laspy.CopcReader.open(_sign(it['assets']['data']['href'], '3dep-lidar-copc')) as rd:
            crs = rd.header.parse_crs()
            fwd = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
            xs, ys = fwd.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
            q = rd.query(laspy.copc.Bounds(mins=np.array([min(xs), min(ys)]), maxs=np.array([max(xs), max(ys)])))
            to_local = Transformer.from_crs(crs, g.crs, always_xy=True)
            lx, ly = to_local.transform(np.asarray(q.x), np.asarray(q.y))
            unit = crs.axis_info[0].unit_conversion_factor if crs.axis_info else 1.0
            out['x'].append(lx); out['y'].append(ly); out['z'].append(np.asarray(q.z) * unit)
            out['c'].append(np.asarray(q.classification)); out['n'].append(np.asarray(q.number_of_returns))
            out['r'].append(np.asarray(q.return_number))
    pts = {k: np.concatenate(v) for k, v in out.items()}
    pts['collection'] = newest
    return pts


def apply(g: SiteGrid, pts: dict, ndvi: np.ndarray | None = None) -> dict:
    """Fill g.dsm (buildings, m above ground), g.cdsm (canopy), g.obstacle and g.land_cover from LiDAR points."""
    col = ((pts['x'] - g.transform.c) / g.cell).astype(int)
    row = ((g.transform.f - pts['y']) / g.cell).astype(int)
    ok = (col >= 0) & (col < g.cols) & (row >= 0) & (row < g.rows) & ~np.isin(pts['c'], (7, 18))
    col, row, z, c = col[ok], row[ok], pts['z'][ok], pts['c'][ok]

    def grid_max(mask):
        a = np.full((g.rows, g.cols), -np.inf)
        np.maximum.at(a, (row[mask], col[mask]), z[mask])
        return np.where(np.isfinite(a), a, np.nan)

    ground = c == 2
    dtm = np.full((g.rows, g.cols), np.nan)
    s, n = np.zeros((g.rows, g.cols)), np.zeros((g.rows, g.cols))
    np.add.at(s, (row[ground], col[ground]), z[ground])
    np.add.at(n, (row[ground], col[ground]), 1)
    dtm[n > 0] = s[n > 0] / n[n > 0]
    idx = distance_transform_edt(np.isnan(dtm), return_distances=False, return_indices=True)
    dtm = dtm[tuple(idx)]  # nearest ground under roofs and dense canopy
    above = z - dtm[row, col]
    if (c == 6).any():  # classified: use the classes
        bld = grid_max(c == 6) - dtm
        veg = grid_max(np.isin(c, (4, 5))) - dtm
    else:  # only ground/unclassified: buildings are single-return and smooth, canopy multi-return and rough
        high = (c != 2) & (above >= 1.0)
        tot, multi = np.zeros((g.rows, g.cols)), np.zeros((g.rows, g.cols))
        np.add.at(tot, (row[high], col[high]), 1)
        np.add.at(multi, (row[high], col[high]), (pts['n'][ok][high] > 1).astype(float))
        top = grid_max(high) - dtm
        frac = uniform_filter(multi, 3) / np.maximum(uniform_filter(tot, 3), 1e-9)
        rough = generic_filter(np.nan_to_num(top), np.std, size=3)
        is_bld = np.isfinite(top) & (frac < MULTI_MAX) & (rough < ROUGH_M)
        is_bld = binary_opening(binary_closing(is_bld, iterations=2), iterations=1)
        bld = np.where(is_bld, top, np.nan)
        veg = np.where(~is_bld, top, np.nan)
    low = grid_max((c == 3) | ((c != 2) & (above > 0.2) & (above < 1.0))) - dtm
    bld = np.where(np.isfinite(bld) & (bld >= 1.0), bld, 0)
    bld = np.where(binary_closing(bld > 0, iterations=1) & (bld == 0), maximum_filter(bld, 3), bld)  # fill 1-cell gaps in roofs
    veg = np.where(np.isfinite(veg) & (veg >= 1.0) & (bld == 0), veg, 0)
    # roof edges look rough (half the cell is wall): rough cells next to a roof of similar height are roof
    near = maximum_filter(bld, 5)
    edge = (veg > 0) & (near > 0) & (np.abs(veg - near) < EDGE_M)
    bld, veg = np.where(edge, veg, bld), np.where(edge, 0, veg)
    g.dsm = bld.astype(np.float32)
    g.cdsm = veg.astype(np.float32)
    g.obstacle = (g.dsm >= 1.0).astype(np.uint8)
    green = np.isfinite(low) | (veg > 0)
    if ndvi is not None:
        green |= ndvi > NDVI_GREEN
    g.land_cover = np.where(green, LC['grass'], LC['concrete']).astype(np.int32)
    g.land_cover[g.obstacle == 1] = LC['building']
    g.sources['geometry'] = [f"USGS 3DEP LiDAR {pts['collection'][:4]}"]
    return {'points': int(ok.sum()), 'buildingCells': int((g.dsm > 0).sum()), 'canopyCells': int((g.cdsm > 0).sum()),
            'maxBuildingM': round(float(g.dsm.max()), 1), 'maxCanopyM': round(float(g.cdsm.max()), 1)}


def naip_ndvi(g: SiteGrid, before: str | None = None) -> tuple[np.ndarray, str]:
    """NDVI from the newest NAIP aerial image (0.6 m, red + near-infrared), averaged onto the grid."""
    import rasterio
    from rasterio.warp import Resampling, reproject
    inv = Transformer.from_crs(g.crs, 'EPSG:4326', always_xy=True)
    lon, lat = inv.transform(g.transform.c + g.cols * g.cell / 2, g.transform.f - g.rows * g.cell / 2)
    items = [i for i in _items('naip', lon, lat, 0.001) if not before or i['properties']['datetime'] < before]
    it = max(items, key=lambda i: i['properties']['datetime'])
    bands = {}
    with rasterio.open(_sign(it['assets']['image']['href'], 'naip')) as src:
        for k, b in (('red', 1), ('nir', 4)):
            a = np.full((g.rows, g.cols), np.nan, np.float32)
            reproject(rasterio.band(src, b), a, dst_transform=g.transform, dst_crs=g.crs, dst_nodata=np.nan, resampling=Resampling.average)
            bands[k] = a
    ndvi = (bands['nir'] - bands['red']) / np.maximum(bands['nir'] + bands['red'], 1e-6)
    return ndvi, it['properties']['datetime'][:10]
