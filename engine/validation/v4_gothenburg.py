"""V4 -- Gothenburg, the SOLWEIG authors' own field data, run through the dashboard pipeline step (QGIS + UMEP SOLWEIG).

Three sites, seven days, measured six-directional Tmrt at one station each (Lindberg, Holmer & Thorsson 2008;
Lindberg & Grimmond 2011), as shipped in the UMEP-dev/solweig repository (tests/validation, GPL-3.0 repository):
  KR   Kronenhuset, enclosed courtyard, 2005-10-07, 1 m
  GA   Gustav Adolfs torg, open square, 2005-10-11, 2006-07-26, 2006-08-01, 2 m
  GVC  Geoscience Centre courtyard with trees, 2010-07-07, 2010-07-10, 2010-07-12, 2 m
Their met files carry measured direct and diffuse sunlight; they are labelled one hour early (the repository's
met_clock.py), so one hour is added here, as the authors do. Times are CET (UTC+1), hour-ending.

Geometry: their DSM (ground + buildings), DEM and CDSM (tree heights above ground), land cover -> the files WebODM would
give (dsm.tif with the trees on top, dtm.tif, materials.tif), so the run goes through exactly the dashboard's step.
Reference RMSE of the authors' own run (VALIDATION.md, 2026): KR 6.5, GA 3.3–4.9, GVC 3.6–6.9 °C.

Download once:  git clone --depth 1 --filter=blob:none --sparse https://github.com/UMEP-dev/solweig.git
                validation/data/gothenburg-src/repo && git -C ... sparse-checkout set --no-cone /tests/validation/
Run:  cd engine && .venv/bin/python -m validation.v4_gothenburg
"""
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.crs import CRS

from pipeline import qgis_runner

from .common import DATA, metrics, save

SRC = DATA / 'gothenburg-src' / 'repo' / 'tests' / 'validation'
UTC = 1
LC_TO_MAT = {1: 1, 2: 5, 3: 7, 4: 7, 5: 6, 6: 3, 7: 8}  # UMEP land cover -> materials.py ids (qgis_site maps back)
SITES = {
    'KR': {'dir': 'kronenhuset', 'crs': 'EPSG:3007', 'dsm': 'DSM_KR.tif', 'dem': 'DEM_KR.tif', 'cdsm': 'CDSM_KR.asc', 'lc': 'landcover_KR.tif',
           'mets': {'20051007': 'MetFile_Prepared.txt'}, 'obs': 'measurements_kr.csv', 'name': 'Kronenhuset courtyard'},
    'GA': {'dir': 'gustav_adolfs', 'crs': 'EPSG:3006', 'dsm': 'DSM_GA.tif', 'dem': 'DEM_GA.tif', 'cdsm': 'CDSM_GA.tif', 'lc': 'LC_GA.tif',
           'mets': {'20051011': 'MetFile_20051011.txt', '20060726': 'MetFile_20060726.txt', '20060801': 'MetFile_20060801.txt'},
           'obs': 'measurements_ga.csv', 'name': 'Gustav Adolfs torg'},
    'GVC': {'dir': 'gvc', 'crs': 'EPSG:3006', 'dsm': 'DSM_GVC_1m.tif', 'dem': 'DEM_GVC_1m.tif', 'cdsm': 'CDSM_GVC_1m.tif', 'lc': 'landcover_1m_GVC.tif',
            'mets': {'20100707': 'MetFile20100707_Prepared.txt', '20100710': 'MetFile20100710_Prepared.txt', '20100712': 'MetFile20100712_Prepared.txt'},
            'obs': 'measurements_gvc.csv', 'name': 'Geoscience Centre courtyard'},
}


def shifted_met(src: Path, dst: Path):
    """The prepared met file with one hour added to every row (met_clock.py in the source repository)."""
    lines = src.read_text().splitlines()
    out = [lines[0]]
    for l in lines[1:]:
        p = l.split()
        if len(p) < 24:
            continue
        t = dt.datetime(int(p[0]), 1, 1) + dt.timedelta(days=int(p[1]) - 1, hours=int(p[2]), minutes=int(float(p[3]))) + dt.timedelta(hours=1)
        p[0], p[1], p[2], p[3] = str(t.year), str(t.timetuple().tm_yday), str(t.hour), str(t.minute)
        out.append(' '.join(p))
    dst.write_text('\n'.join(out) + '\n')


def build(site: str, day: str) -> Path:
    """Folder validation/data/umep/v4-<site>-<day> with dsm/dtm/materials, the shifted met file, boundary and the
    site files Agent 5 reads (analysis.json, boundary.geojson, weather.json)."""
    s = SITES[site]
    d = SRC / s['dir']
    f = DATA / 'umep' / f'v4-{site}-{day}'
    f.mkdir(parents=True, exist_ok=True)
    crs = CRS.from_string(s['crs'])
    with rasterio.open(d / s['dsm']) as r:
        dsm, prof = r.read(1).astype('float32'), r.profile
    with rasterio.open(d / s['dem']) as r:
        dem = r.read(1).astype('float32')
    with rasterio.open(d / s['cdsm']) as r:
        cdsm = r.read(1).astype('float32')
    with rasterio.open(d / s['lc']) as r:
        lc = r.read(1)
    cdsm = np.where(np.isfinite(cdsm) & (cdsm > 0), cdsm, 0)
    trees = (cdsm >= 1.0) & (dsm - dem < 1.0)               # tree crowns over open ground (not on roofs)
    surf = np.where(trees, dem + cdsm, dsm).astype('float32')
    mat = np.vectorize(lambda v: LC_TO_MAT.get(int(v), 1))(lc).astype('uint8')
    mat[trees] = 7
    prof.update(driver='GTiff', crs=crs, count=1, compress='deflate', nodata=None)
    for name, a, dtype in (('dsm.tif', surf, 'float32'), ('dtm.tif', dem, 'float32'), ('materials.tif', mat, 'uint8')):
        with rasterio.open(f / name, 'w', **{**prof, 'dtype': dtype}) as w:
            w.write(a.astype(dtype), 1)
    shifted_met(d / s['mets'][day], f / 'met.txt')
    b = rasterio.open(f / 'dsm.tif').bounds
    inv = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    ring = [list(inv.transform(x, y)) for x, y in ((b.left, b.bottom), (b.right, b.bottom), (b.right, b.top), (b.left, b.top), (b.left, b.bottom))]
    boundary = {'type': 'Feature', 'properties': {}, 'geometry': {'type': 'Polygon', 'coordinates': [ring]}}
    (f / 'boundary.geojson').write_text(json.dumps(boundary))
    date = f'{day[:4]}-{day[4:6]}-{day[6:]}'
    (f / 'analysis.json').write_text(json.dumps({'id': f.name, 'name': f'{s["name"]} {date}', 'date': date}))
    rows = [l.split() for l in (f / 'met.txt').read_text().splitlines()[1:]]
    hours = [{'time': (dt.datetime(int(r[0]), 1, 1) + dt.timedelta(days=int(r[1]) - 1, hours=int(r[2]))).strftime('%Y-%m-%dT%H:00'),
              'ta': float(r[11]), 'rh': float(r[10]), 'ghi': float(r[14]), 'ws': float(r[9]) if float(r[9]) > -900 else None,
              'dif': float(r[21]) if float(r[21]) > -900 else None, 'dni': float(r[22]) if float(r[22]) > -900 else None} for r in rows]
    (f / 'weather.json').write_text(json.dumps({'hours': hours, 'utcOffset': UTC, 'source': 'on-site station (measured direct and diffuse)'}))
    return f


def poi_cell(site: str, folder: Path) -> tuple[int, int]:
    g = json.loads((SRC / SITES[site]['dir'] / 'poi.geojson').read_text())
    x, y = g['geometry']['coordinates'][:2]
    with rasterio.open(folder / 'model' / 'dsm.tif') as r:
        xx, yy = Transformer.from_crs(SITES[site]['crs'], r.crs, always_xy=True).transform(x, y)
        return r.index(xx, yy)


def observations(site: str, day: str) -> dict[str, float]:
    """{'YYYY-MM-DDTHH:00': measured Tmrt} (CET, hour-ending)."""
    s = SITES[site]
    out = {}
    with open(SRC / s['dir'] / s['obs']) as fh:
        for r in csv.DictReader(fh):
            d = r.get('day') or r.get('date') or day
            if d != day or not r.get('Tmrt'):
                continue
            v = float(r['Tmrt'])
            if np.isfinite(v):
                out[f'{d[:4]}-{d[4:6]}-{d[6:]}T{int(float(r["hour"])):02d}:00'] = v
    return out


def cases() -> list[dict]:
    """Folders that have been run, with their (time, row, col, measured) pairs (simsettings/fit.py format)."""
    out = []
    for site, s in SITES.items():
        for day in s['mets']:
            f = DATA / 'umep' / f'v4-{site}-{day}'
            if not (f / 'model' / 'svf' / 'svfs.zip').exists():
                continue
            r, c = poi_cell(site, f)
            # the prepared met files carry imin 1, 7 or 10 on every row instead of minutes (kept, as the authors do), so
            # SOLWEIG labels its hours HH:01 / HH:07 / HH:10: pair by date and hour
            imin = int(float((f / 'met.txt').read_text().splitlines()[1].split()[3]))
            out.append({'dataset': f'V4-{site}', 'folder': f, 'ground': {},
                        'pairs': [(f'{t[:13]}:{imin:02d}', r, c, v) for t, v in sorted(observations(site, day).items())]})
    return out


def main():
    from simsettings.fit import sample
    rows, allsim, allobs = {}, [], []
    for site, s in SITES.items():
        for day in s['mets']:
            f = DATA / 'umep' / f'v4-{site}-{day}'
            if (f / 'solweig' / 'settings_used.json').exists() and '--rerun' not in sys.argv:
                continue  # already run
            f = build(site, day)
            qgis_runner.run_site_model({'folder': str(f.resolve()), 'boundary': json.loads((f / 'boundary.geojson').read_text()),
                                        'met': str((f / 'met.txt').resolve()), 'utc': UTC, 'cell': float(rasterio.open(f / 'dsm.tif').res[0]),
                                        'margin': 0}, log=lambda l: None)
            print(f'  {site} {day}: run', flush=True)
    for cse in cases():
        sim = sample(cse['folder'] / 'solweig', cse['pairs'])
        obs = np.array([p[3] for p in cse['pairs']])
        rows[cse['folder'].name] = metrics(sim, obs)
        allsim += list(sim)
        allobs += list(obs)
    by_site = {}
    for site in SITES:
        sel = [k for k in rows if k.startswith(f'v4-{site}-')]
        by_site[site] = {'days': len(sel), 'rmseRange': [min(rows[k]['rmse'] for k in sel), max(rows[k]['rmse'] for k in sel)] if sel else None}
    save('v4_gothenburg', {
        'title': 'Gothenburg (SOLWEIG authors\' field data): 3 sites, 7 days',
        'reference': 'Six-directional Tmrt measured at one station per site (Lindberg et al. 2008; Lindberg & Grimmond 2011), '
                     'from github.com/UMEP-dev/solweig tests/validation',
        'tool': 'UMEP SOLWEIG (QGIS processing), the dashboard pipeline step, pre-Agent-5 settings',
        'byDay': rows, 'bySite': by_site, 'all': metrics(allsim, allobs),
        'authorsRun': {'KR': [6.5, 6.5], 'GA': [3.3, 4.9], 'GVC': [3.6, 6.9]},
        'assumptions': ['met files shifted +1 h (met_clock.py of the source repository)', 'CET (UTC+1), hour-ending',
                        'tree crowns from CDSM placed on open ground; land cover mapped to the dashboard materials'],
    })


if __name__ == '__main__':
    main()
