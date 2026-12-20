"""3D heat scene of a site, from the SOLWEIG site model and results (the dashboard's "Heat in 3D").

As in a GIS 3D heat map: the ground (UMEP DEM) coloured by its surface temperature, buildings as footprints extruded to
their height (from the DSM above the DEM) with their roof temperature, and bars on a regular grid of open ground
coloured by the heat value people feel there (Tmrt, WBGT or UTCI) or the sun on them, in classes.

Surface temperature is SOLWEIG's upwelling longwave radiation turned back into a temperature (Stefan-Boltzmann with the
ground emissivity used in the run). Local coordinates are metres: x east, z south, origin at the centre of the scene.
"""
import functools
import json
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask, shapes
from scipy import ndimage
from shapely.geometry import Polygon, shape
from shapely.ops import transform as stx

EMIS = 0.95                 # ground emissivity of the SOLWEIG run (pipeline/qgis_site.py EMIS_GROUND)
SIGMA = 5.670374e-8
MARGIN_M = 15               # ground shown around the site boundary
MIN_BUILDING_M = 2.5        # DSM above the DEM that counts as a building
MIN_FOOTPRINT_M2 = 25
MIN_PART_M2 = 12            # smallest part of a building drawn at its own height
STEP_M = 3.0                # height steps of a building block (about a storey)
HEAP_M = 6.0                # irregular objects lower than this are heaps (part of the ground), not buildings
BARS = 600                  # about this many bars over the site


def surface_temp(lup: np.ndarray) -> np.ndarray:
    return (np.clip(lup, 1, None) / (EMIS * SIGMA)) ** 0.25 - 273.15


def _read(p: Path):
    with rasterio.open(p) as s:
        a = s.read(1).astype(np.float64)
        if s.nodata is not None and np.isfinite(s.nodata):
            a[a == s.nodata] = np.nan
        return a, s.transform, s.crs


@functools.lru_cache(maxsize=8)
def _model(folder: str, stamp: float) -> dict:
    """Everything that depends only on the site model (cached per model file version)."""
    f = Path(folder)
    m = f / 'model'
    dsm, tr, crs = _read(m / 'dsm.tif')
    dem = _read(m / 'dem.tif')[0]
    cdsm = _read(m / 'cdsm.tif')[0] if (m / 'cdsm.tif').exists() else np.zeros_like(dsm)
    cell = abs(tr.a)
    boundary = json.loads((f / 'boundary.geojson').read_text())
    to_utm = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    site = stx(lambda x, y, z=None: to_utm.transform(x, y), shape(boundary.get('geometry', boundary)))
    inside = geometry_mask([site], dsm.shape, tr, invert=True)
    shown = geometry_mask([site.buffer(MARGIN_M)], dsm.shape, tr, invert=True)
    rr, cc = np.nonzero(shown)
    r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    win = (slice(r0, r1), slice(c0, c1))
    rows, cols = r1 - r0, c1 - c0
    W, H = cols * cell, rows * cell
    ndsm = np.nan_to_num(dsm - dem)[win]
    dem_w, inside_w, shown_w = dem[win], inside[win], shown[win]

    # buildings: connected DSM above the DEM, cleaned of cars, fences and edges; flat-topped ones are extruded footprints,
    # irregular ones (material heaps, scaffolds) become part of the ground surface; tree canopy is left to the trees
    veg = np.nan_to_num(cdsm[win])
    veg = np.where(veg > dem_w, veg - dem_w, veg)  # UMEP CDSM: height above ground (some are absolute heights)
    mask = ndimage.binary_opening(ndsm >= MIN_BUILDING_M, iterations=1) & shown_w & (veg < 1.0)
    lab, n = ndimage.label(mask)
    ground = dem_w.copy()
    buildings, owner = [], np.full(lab.shape, -1, np.int32)
    xz = lambda c, r: (round(c * cell - W / 2, 2), round(r * cell - H / 2, 2))
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        reg = lab[sl] == i
        if reg.sum() * cell * cell < MIN_FOOTPRINT_M2:
            continue
        h = ndsm[sl][reg]
        top = float(np.percentile(h, 85))
        if top < HEAP_M and np.percentile(h, 25) < 0.55 * top:  # low and not flat: a heap, smoothed into the ground
            heap = ndimage.gaussian_filter(np.where(reg, ndsm[sl], 0.0), 1.5)
            ground[sl] = np.where(reg, dem_w[sl] + np.minimum(heap, ndsm[sl]), ground[sl])
            continue
        # a block of buildings: one prism per connected part at the same height step (LoD1, as a city model)
        steps = np.where(reg, np.maximum(1, np.round(ndimage.median_filter(ndsm[sl], 3) / STEP_M)), 0).astype(np.int32)
        oy, ox = sl[0].start, sl[1].start
        for sv in np.unique(steps[steps > 0]):
            part_lab, k = ndimage.label(steps == sv)
            for j in range(1, k + 1):
                part = part_lab == j
                if part.sum() * cell * cell < MIN_PART_M2:
                    continue
                poly = max((shape(g) for g, v in shapes(part.astype(np.uint8), mask=part) if v), key=lambda p: p.area)
                poly = Polygon(poly.exterior).simplify(1.0, preserve_topology=True)
                if poly.is_empty or poly.geom_type != 'Polygon' or len(poly.exterior.coords) < 4:
                    continue
                owner[sl][part] = len(buildings)
                buildings.append({'ring': [xz(ox + x, oy + y) for x, y in poly.exterior.coords[:-1]],
                                  'base': float(np.nanmin(dem_w[sl][part])), 'height': round(float(np.median(ndsm[sl][part])), 1)})
    base = float(np.nanmin(ground[shown_w]))
    ground = np.where(shown_w, ground - base, np.nan)
    for b in buildings:
        b['base'] = round(b['base'] - base, 2)

    # trees: one crown per tree top of the vegetation canopy model (highest point within about 6 m)
    tops = (veg >= 2) & (veg == ndimage.maximum_filter(veg, size=max(3, int(6 / cell)))) & shown_w & (owner < 0)
    trees = [[*xz(c + 0.5, r + 0.5), round(float(ground[r, c]), 1), round(float(veg[r, c]), 1)] for r, c in zip(*np.nonzero(tops))]

    # bars: a regular grid over the open ground of the site
    step = max(2, int(round(np.sqrt(inside_w.sum() * cell * cell / BARS) / cell)))
    open_ = inside_w & (owner < 0) & (ndsm < 1.0)
    pts = [(r, c) for r in range(step // 2, rows, step) for c in range(step // 2, cols, step) if open_[r, c]]

    to_ll = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    rc = [(r, c) for r in (0, rows / 2, rows) for c in (0, cols / 2, cols)]
    ll = [to_ll.transform(*(tr * (c0 + c, r0 + r))) for r, c in rc]
    geo = np.linalg.lstsq(np.array([[lon, lat, 1.0] for lon, lat in ll]), np.array(rc)[:, ::-1], rcond=None)[0].T
    centre = to_ll.transform(*site.centroid.coords[0])
    ring = lambda g: [xz((x - tr.c) / tr.a - c0, (y - tr.f) / tr.e - r0) for x, y in g.exterior.coords]
    return {'win': win, 'inside': inside_w, 'owner': owner, 'nb': len(buildings), 'pts': pts,
            'scene': {'cols': int(cols), 'rows': int(rows), 'cell': cell, 'geo': geo.tolist(), 'centre': [round(centre[1], 4), round(centre[0], 4)],
                      'ground': ground.astype(np.float32), 'buildings': buildings, 'trees': trees,
                      'bars': [[*xz(c + 0.5, r + 0.5), round(float(ground[r, c]), 2)] for r, c in pts],
                      'outline': [ring(p) for p in getattr(site, 'geoms', [site])], 'barStep': step * cell}}


def model(folder: Path) -> dict:
    return _model(str(folder), (folder / 'model' / 'dsm.tif').stat().st_mtime)


def natural_breaks(v: np.ndarray, k: int = 4) -> list[float]:
    """Class breaks where the values group naturally (1D k-means, like Jenks): sun and shade fall in different classes."""
    v = v[np.isfinite(v)]
    if v.size < k * 4 or np.ptp(v) < 0.5:
        return []
    v = np.sort(v)[:: max(1, v.size // 20000)]
    c = np.percentile(v, np.linspace(10, 90, k))
    for _ in range(50):
        g = np.argmin(np.abs(v[:, None] - c[None]), axis=1)
        new = np.array([v[g == j].mean() if (g == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    c = np.sort(c)
    return [round(float((a + b) / 2), 1) for a, b in zip(c[:-1], c[1:])]


def values(folder: Path, field: str, src: Path, lup: Path | None) -> dict:
    """One moment on the scene: surface temperature of the ground and roofs, and the field's value at each bar."""
    md = model(folder)
    win, inside, owner = md['win'], md['inside'], md['owner']
    v = _read(src)[0][win]
    out: dict = {}
    if field == 'shade':
        out['surface'] = v.astype(np.float32)
        return out
    ts = surface_temp(_read(lup)[0][win]) if lup else None
    if ts is not None:
        ok = inside & np.isfinite(ts)
        lo, hi = np.percentile(ts[ok], [2, 98]) if ok.any() else (np.nan, np.nan)
        out['surface'] = ts.astype(np.float32)
        out['surfaceRange'] = [round(float(lo), 1), round(float(hi), 1)]
        idx = owner[owner >= 0]
        sums = np.bincount(idx, weights=np.nan_to_num(ts[owner >= 0]), minlength=md['nb'])
        cnt = np.bincount(idx, minlength=md['nb'])
        out['roofs'] = [round(float(s / c), 1) if c else None for s, c in zip(sums, cnt)]
    out['field'] = np.where(owner < 0, v, np.nan).astype(np.float32)  # the value under the pointer
    bars = [float(v[r, c]) for r, c in md['pts']]
    out['bars'] = [round(x, 1) if np.isfinite(x) else None for x in bars]
    if field in ('tmrt', 'sun'):
        out['breaks'] = natural_breaks(v[inside & (owner < 0)])
    return out
