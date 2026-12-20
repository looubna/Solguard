"""What Agent 5 knows about a site before choosing SOLWEIG settings: read from the analysis folder (WebODM outputs,
material map, boundary, weather, worker register). Measurements only; no choices are made here."""
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom
from heatsim.fileio import save_json

TREE = 7          # heatsim/materials.py class id for trees
RAISED_M = 1.0    # height above ground that counts as an object


READ_M = 0.5  # rasters are read at this cell size: heights and shares need no 5 cm drone detail (100x less data)


def _read(p: Path, shape=None, how='average'):
    """Band 1 as float with NaN for no data, at READ_M cells (or onto `shape`); returns array, transform, crs, the
    file's own pixel size. Heights are averaged per cell (rasterio reads allow no maximum): a building 20 m tall reads
    about 20 m, a 5 cm pole disappears, which is what the margin and wall rules need."""
    from rasterio.enums import Resampling
    with rasterio.open(p) as s:
        px = abs(s.transform.a)
        if shape is None:
            k = max(1, int(READ_M / px)) if px < READ_M else 1
            shape = (max(1, s.height // k), max(1, s.width // k))
        rs = {'average': Resampling.average, 'mode': Resampling.mode}[how]
        a = s.read(1, masked=True, out_shape=shape, resampling=rs)
        tr = s.transform * s.transform.scale(s.width / shape[1], s.height / shape[0])
        return a.astype('float32').filled(np.nan), tr, s.crs, px


SOURCES = ('analysis.json', 'boundary.geojson', 'dsm.tif', 'dtm.tif', 'materials.tif', 'weather.json', 'crew.json', 'risk/result.json',
           'station_live.csv')


def site_facts(folder: Path) -> dict:
    """The facts, cached in simsettings_facts.json until one of the files they come from changes."""
    folder = Path(folder)
    stamp = [round((folder / n).stat().st_mtime, 1) if (folder / n).exists() else 0 for n in SOURCES]
    cache = folder / 'simsettings_facts.json'
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get('stamp') == stamp:
            return c['facts']
    f = _facts(folder)
    save_json(cache, {'stamp': stamp, 'facts': f})
    return f


def _facts(folder: Path) -> dict:
    meta = json.loads((folder / 'analysis.json').read_text()) if (folder / 'analysis.json').exists() else {}
    boundary = json.loads((folder / 'boundary.geojson').read_text())
    geom = boundary.get('geometry', boundary)
    if geom.get('type') == 'FeatureCollection':
        geom = geom['features'][0]['geometry']
    from shapely.geometry import shape
    shp = shape(geom)
    c = shp.centroid
    f: dict = {'lat': round(c.y, 5), 'lon': round(c.x, 5), 'date': meta.get('date')}
    if f['date']:
        d = dt.date.fromisoformat(f['date'])
        f['doy'] = d.timetuple().tm_yday

    # heights from the drone surface model (dsm - dtm), inside the site and in a ring around it
    if (folder / 'dsm.tif').exists() and (folder / 'dtm.tif').exists():
        dsm, tr, crs, px = _read(folder / 'dsm.tif')
        dtm, _, _, _ = _read(folder / 'dtm.tif', dsm.shape)
        cell = abs(tr.a)
        if dtm.shape == dsm.shape:
            nd = np.clip(dsm - dtm, 0, None)
            g = transform_geom('EPSG:4326', crs, geom)
            inside = ~geometry_mask([g], dsm.shape, tr)
            f['pixelM'] = round(float(px), 3)
            f['areaM2'] = round(float(inside.sum() * cell * cell))
            ok = np.isfinite(nd)
            ring = ok & ~inside
            f['tallestOutsideM'] = round(float(np.nanmax(np.where(ring, nd, 0))), 1) if ring.any() else 0.0
            f['tallestInsideM'] = round(float(np.nanmax(np.where(ok & inside, nd, 0))), 1)
            # how far the drone survey reaches beyond the site (the margin cannot be larger)
            from shapely.geometry import shape as shp_
            sg = shp_(g)
            h, w = dsm.shape
            x0, y0 = tr * (0, h)
            x1, y1 = tr * (w, 0)
            minx, miny, maxx, maxy = sg.bounds
            f['surveyBeyondM'] = round(float(max(0.0, min(minx - x0, miny - y0, x1 - maxx, y1 - maxy))), 1)
            # low objects (stacks, containers, site huts) between 1 and 3 m: walls under UMEP's usual limit
            low = ok & inside & (nd >= RAISED_M) & (nd < 3.0)
            f['lowObjectsPct'] = round(100 * float(low.sum()) / max(int(inside.sum()), 1), 1)
            if (folder / 'materials.tif').exists():
                mat, _, _, _ = _read(folder / 'materials.tif', dsm.shape, 'mode')
                if mat.shape == dsm.shape:
                    near = ok & (mat == TREE) & (nd >= RAISED_M)
                    f['treePct'] = round(100 * float((near & inside).sum()) / max(int(inside.sum()), 1), 1)
                    f['treeCells'] = int(near.sum())
                    f['treeHeightM'] = round(float(np.nanmedian(nd[near])), 1) if near.any() else 0.0
                    vals, counts = np.unique(mat[inside & np.isfinite(mat)], return_counts=True)
                    f['groundMaterials'] = int((counts / max(counts.sum(), 1) > 0.05).sum())

    # weather: time zone, what the station measured
    if (folder / 'weather.json').exists():
        wx = json.loads((folder / 'weather.json').read_text())
        hrs = wx.get('hours', [])
        f['utcOffset'] = wx.get('utcOffset')
        f['weatherSource'] = wx.get('source', '')
        f['station'] = 'station' in f['weatherSource']
        f['measuredSplit'] = bool(hrs) and all(h.get('dif') is not None and h.get('dni') is not None for h in hrs if (h.get('ghi') or 0) > 0)
        f['globeHours'] = sum(1 for h in hrs if h.get('tg') is not None)
        f['peakTa'] = max((h['ta'] for h in hrs if h.get('ta') is not None), default=None)
    # a live station with a black-globe thermometer (readings with tg) counts too: hours of the analysis day with one
    live = folder / 'station_live.csv'
    if live.exists() and f.get('date'):
        import pandas as pd
        d = pd.read_csv(live)
        if 'tg' in d and d['tg'].notna().any():
            ts = pd.to_datetime(d.loc[d['tg'].notna(), 'time'], format='ISO8601', errors='coerce')
            hours = {x.floor('h') for x in ts.dropna() if x.date().isoformat() == f['date']}
            f['globeHours'] = f.get('globeHours', 0) + len(hours)

    # the crew: register averages only (no one's values are shown)
    crew = folder / 'crew.json'
    if crew.exists():
        rows = json.loads(crew.read_text())
        rows = rows if isinstance(rows, list) else list(rows.values())
        year = dt.date.fromisoformat(f['date']).year if f.get('date') else dt.date.today().year
        avg = lambda k, fn=lambda v: v: (round(float(np.mean([fn(r[k]) for r in rows if r.get(k)])), 1) if any(r.get(k) for r in rows) else None)
        f['crew'] = {'n': len(rows), 'age': avg('birthYear', lambda b: year - int(b)), 'weightKg': avg('weightKg'),
                     'heightCm': avg('heightCm'), 'female': sum(1 for r in rows if str(r.get('sex', '')).lower().startswith('f'))}

    # points of interest: rest areas and work areas from the last result, the site centre
    res = folder / 'risk' / 'result.json'
    pois = []
    if res.exists():
        r = json.loads(res.read_text())
        for k, ca in enumerate((r.get('coolAreas') or [])[:3]):
            pois.append({'id': 100 + k, 'name': f'Rest area {k + 1}', 'lat': ca['centroid']['lat'], 'lng': ca['centroid']['lng']})
        for k, z in enumerate((r.get('zones') or [])[:5]):
            pois.append({'id': 200 + k, 'name': z.get('label', f'Zone {k + 1}'), 'lat': z['centroid']['lat'], 'lng': z['centroid']['lng']})
    pois.append({'id': 1, 'name': 'Site centre', 'lat': c.y, 'lng': c.x})
    f['pois'] = pois
    return f


def sun_height_deg(lat: float, doy: int, hour_solar: float) -> float:
    """Sun height above the horizon (degrees) at a solar hour of a day (Cooper's declination)."""
    decl = math.radians(23.45) * math.sin(math.radians(360 * (284 + doy) / 365))
    ha = math.radians(15 * (hour_solar - 12))
    la = math.radians(lat)
    return math.degrees(math.asin(math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)))
