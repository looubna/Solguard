"""A generated site for the whole-chain evaluation: the files the dashboard reads, written the way the real pipeline
writes them, so a site day runs through the real code path (upload -> Agents 1-4 -> central engine -> Agent 6).

Layout (100 x 100 m, 1 m cells, UTM 39N near Doha), the same every hour so results do not depend on the clock:
  sun     the western half: open ground in the sun (WBGT = sun_wbgt)
  shade   a 20 x 20 m shaded rest area in the north-east (WBGT = shade_wbgt; a mapped cool area)
  inside  a 20 x 20 m building in the south-east (the site model has a roof; WBGT = the site air without sun)
  cooled  an air-conditioned rest room marked in Heat rules (rest there always counts as recovery)
Generated data only: no real site, no real worker.
"""
import json
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from heatsim.fileio import save_json

LAT, LON, N = 25.30, 51.50, 100
CRS = 'EPSG:32639'
_fwd = Transformer.from_crs('EPSG:4326', CRS, always_xy=True)
_inv = Transformer.from_crs(CRS, 'EPSG:4326', always_xy=True)
X0, Y0 = (round(v) for v in _fwd.transform(LON, LAT))
TR = from_origin(X0, Y0, 1, 1)
SHADE = (slice(10, 30), slice(70, 90))     # rows, cols
INSIDE = (slice(70, 90), slice(70, 90))


def at_cell(r: float, c: float) -> tuple[float, float]:
    """(lat, lon) of a cell centre."""
    lon, lat = _inv.transform(X0 + c + 0.5, Y0 - r - 0.5)
    return lat, lon


PLACES = {'sun': at_cell(50, 25), 'shade': at_cell(20, 80), 'inside': at_cell(80, 80), 'cooled': at_cell(50, 60)}


def _ring(rs: slice, cs: slice) -> list:
    pts = [(cs.start, rs.start), (cs.stop, rs.start), (cs.stop, rs.stop), (cs.start, rs.stop), (cs.start, rs.start)]
    return [list(_inv.transform(X0 + c, Y0 - r)) for c, r in pts]


def _tif(path: Path, a: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, 'w', driver='GTiff', width=N, height=N, count=1, dtype='float32', crs=CRS, transform=TR) as d:
        d.write(a.astype(np.float32), 1)


def build(folder: Path, day: str, sun_wbgt: float, shade_wbgt: float, ta: float, rh: float, rules: dict | None = None):
    """Write one generated site day into folder (analysis id = folder name)."""
    folder.mkdir(parents=True, exist_ok=True)
    save_json((folder / 'analysis.json'), {'id': folder.name, 'name': f'Chain test {folder.name}', 'date': day})
    dem = np.zeros((N, N))
    dsm = dem.copy()
    dsm[INSIDE] = 6.0
    for name, a in (('dem', dem), ('dsm', dsm), ('landcover', dem + 5)):
        _tif(folder / 'model' / f'{name}.tif', a)
    w = np.full((N, N), sun_wbgt)
    w[SHADE] = shade_wbgt
    tm, sh = np.full((N, N), 65.0), np.ones((N, N))   # Shadow: 1 = in the sun, 0 = shaded
    tm[SHADE], sh[SHADE] = ta, 0.0
    tm[INSIDE], sh[INSIDE] = ta, 0.0
    doy = int(np.datetime64(day, 'D').astype('datetime64[D]').astype(object).timetuple().tm_yday)
    for h in range(24):
        _tif(folder / 'risk' / f'WBGT_{day}T{h:02d}.tif', w)
        _tif(folder / 'solweig' / f'Tmrt_{day[:4]}_{doy}_{h:02d}00D.tif', tm)
        _tif(folder / 'solweig' / f'Shadow_{day[:4]}_{doy}_{h:02d}00D.tif', sh)
    # the same sun every hour, like the maps above: a case's answer must not depend on the clock time it is run at
    # (bench 1.2.0: sunlight only 06-18 h made the body model's level differ between a 16:00 and an 18:45 run)
    res = {'hours': [{'time': f'{day}T{h:02d}:00', 'ta': ta, 'rh': rh, 'ghi': 800.0, 'ws': 1.5,
                      'pressure': 1005.0} for h in range(24)],
           'series': [{'time': f'{h:02d}:00', 'mean': round((sun_wbgt * 3 + shade_wbgt) / 4, 1)} for h in range(24)],
           'coolAreas': [{'ring': _ring(*SHADE)}], 'zones': [], 'alerts': [], 'controls': [], 'date': day,
           'summary': {'peakWbgt': sun_wbgt, 'peakTime': '14:00', 'category': int(np.searchsorted([25.6, 27.8, 29.5, 31.1, 32.2], sun_wbgt, side='right')),
                       'hoursAtRisk': 0, 'workHours': 0, 'riskHours': [], 'workDay': ['06:00', '18:00'], 'areaAtRiskPct': 0.0, 'actions': 0}}
    save_json((folder / 'risk' / 'result.json'), res)
    lat, lon = PLACES['cooled']
    hr = {'country': 'none', 'plannedRegime': None, 'cooledRest': [{'name': 'Site office', 'lat': lat, 'lon': lon, 'radiusM': 6.0}],
          'firstAider': {'name': 'First aider', 'phone': '000'}}
    save_json((folder / 'heat_rules.json'), hr | (rules or {}))
    return folder
