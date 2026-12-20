"""Run a validation site through the same QGIS + UMEP SOLWEIG step the dashboard uses (pipeline/qgis_site.py).

A validation site's geometry (heatsim.geo.SiteGrid filled from LiDAR or flat) is written as the files WebODM would give
(dsm.tif, dtm.tif, materials.tif), the weather as a UMEP met file, then SOLWEIG's hourly Tmrt rasters are sampled.
"""
import datetime as dt
import re
import shutil
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer

from heatsim.geo import LC, SiteGrid
from pipeline import met_umep, qgis_runner

# land cover slot -> material id (heatsim/materials.py) so qgis_site maps it back to the UMEP class
LC_TO_MAT = {LC['concrete']: 1, LC['asphalt']: 2, LC['building']: 5, LC['grass']: 6, LC['soil']: 3, LC['water']: 8}
STAMP = re.compile(r'Tmrt_(\d{4})_(\d{1,3})_(\d{2})(\d{2})')


def write_site(g: SiteGrid, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    prof = {'driver': 'GTiff', 'width': g.cols, 'height': g.rows, 'count': 1, 'crs': g.crs, 'transform': g.transform, 'compress': 'deflate'}
    dem = np.zeros((g.rows, g.cols), np.float32)
    mat = np.vectorize(lambda v: LC_TO_MAT.get(int(v), 1))(g.land_cover).astype(np.uint8)
    mat[g.cdsm > 0] = 7
    with rasterio.open(folder / 'dtm.tif', 'w', **prof, dtype='float32') as d:
        d.write(dem, 1)
    with rasterio.open(folder / 'dsm.tif', 'w', **prof, dtype='float32') as d:
        d.write(dem + np.maximum(g.dsm, g.cdsm), 1)
    with rasterio.open(folder / 'materials.tif', 'w', **prof, dtype='uint8', nodata=0) as d:
        d.write(mat, 1)


def run(g: SiteGrid, folder: Path, hours: list[dict], utc: float, ground: dict | None = None, log=lambda l: None) -> Path:
    """SOLWEIG via QGIS for these hours; returns the folder with solweig/Tmrt_*.tif."""
    if folder.exists():
        shutil.rmtree(folder)
    write_site(g, folder)
    met_umep.write(hours, folder / 'met.txt')
    inv = Transformer.from_crs(g.crs, 'EPSG:4326', always_xy=True)
    x0, y1 = g.transform.c, g.transform.f
    x1, y0 = x0 + g.cols * g.cell, y1 - g.rows * g.cell
    ring = [list(inv.transform(x, y)) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
    boundary = {'type': 'Feature', 'properties': {}, 'geometry': {'type': 'Polygon', 'coordinates': [ring]}}
    qgis_runner.run_site_model({'folder': str(folder.resolve()), 'boundary': boundary, 'met': str((folder / 'met.txt').resolve()),
                                'utc': utc, 'cell': g.cell, 'margin': 0, 'ground': ground or {}}, log=log)
    return folder


def tmrt_at(folder: Path, points: list[tuple[float, float]]) -> dict:
    """{'YYYY-MM-DDTHH:MM': [Tmrt at each (lat, lon)]} from SOLWEIG's rasters."""
    out = {}
    for p in sorted((folder / 'solweig').glob('Tmrt_*.tif')):
        m = STAMP.search(p.name)
        if not m or p.suffix != '.tif':
            continue
        y, doy, hh, mm = (int(v) for v in m.groups())
        t = (dt.datetime(y, 1, 1) + dt.timedelta(days=doy - 1, hours=hh, minutes=mm)).strftime('%Y-%m-%dT%H:%M')
        with rasterio.open(p) as s:
            fwd = Transformer.from_crs('EPSG:4326', s.crs, always_xy=True)
            out[t] = [float(v[0]) for v in s.sample([fwd.transform(lon, lat) for lat, lon in points])]
    return out
