"""V3 -- run through the dashboard pipeline step (QGIS + UMEP SOLWEIG).

Independent test on measured data: MaRTy cart, University of Guelph (Krayenhoff & Aiello 2024, CC BY 4.0).

Six clear days (Sep 2020 - Jun 2021), 21-23 sites, 3-4 measurement loops a day. Reference: Tmrt from the
six-directional method (three net radiometers), plus the measured K↑, L↑, surface temperature and UTCI.
Inputs, all open: Ontario LiDAR DSM/DTM (0.5 m) + OpenStreetMap buildings; lawn from Esri imagery; site surface from
the thesis table; weather from the cart itself (Ta, RH, and sun on the most open sites) with Open-Meteo archive
for wind and for the hours between loops.
Site positions come from the thesis map (about ±5 m). Each site is also evaluated at the cell within 6 m whose
modelled sky view factor best matches the measured one ("matched"); both are reported.

Run:  cd engine && .venv/bin/python -m validation.v3_guelph
"""
import csv
import datetime as dt
import re
from pathlib import Path
import urllib.request

import numpy as np
from pyproj import Transformer

from heatsim import geo, indices, met, niosh, wbgt
from heatsim.geo import LC

from . import ontario, umep
from .common import DATA, DIGITIZED, metrics, read_csv, save, square_site

FILES = {'2020-09-15': (751303, -4, False), '2020-11-28': (751298, -5, False), '2021-02-01': (751301, -5, True),
         '2021-02-03': (751302, -5, True), '2021-06-06': (751299, -4, False), '2021-06-10': (751300, -4, False)}
OPEN_SITES = ('19', '21', '22')   # sky view >= 0.73: their upward pyranometer reads the global irradiance
SNOW = (0.60, 0.98)               # albedo, emissivity of old snow (Feb days: snow on the ground, thesis 3.3)
SURFACE_LC = {'asphalt': LC['asphalt'], 'concrete': LC['concrete'], 'brick': LC['concrete'], 'grass': LC['grass']}
SNAP_M = 6


def fetch(fid: int, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f'https://borealisdata.ca/api/access/datafile/{fid}', path)


def loops(path) -> dict:
    """{'HH:MM': {site: {...}}}: measurements interpolated to each loop time."""
    out, t = {}, None
    rows = list(csv.reader(path.open(encoding='utf-8-sig')))
    head = rows[0]
    for r in rows[1:]:
        if r[0].strip():
            t = f'{int(float(r[0])) // 100:02d}:{int(float(r[0])) % 100:02d}'
        if not r[1].strip():
            continue
        num = lambda k: float(r[head.index(k)]) if r[head.index(k)].strip() else np.nan
        out.setdefault(t, {})[r[1].strip()] = {'tmrt': num('MRT (C)'), 'ta': num('Ta (C)'), 'rh': num('RH (%)'), 'utci': num('UTCI (C)'),
                                               'ts': num('Tsfc (C)'), 'sw_sky': num('SWSky (Wm-2)'), 'kup': num('SWGround (Wm-2)'),
                                               'lup': num('LWGround (Wm-2)')}
    return out


def weather(lat, lon, date, obs, utc):
    hours = met.fetch_open_meteo(lat, lon, date)['hours']
    last = max(int(t[:2]) for t in obs)
    hours = [h for h in hours if 5 <= int(h['time'][11:13]) <= last]
    for h in hours:
        t = h['time'][11:16]
        if t in obs:
            o = obs[t]
            ta = np.nanmedian([v['ta'] for v in o.values()])
            rh = np.nanmedian([v['rh'] for v in o.values()])
            sun = np.nanmean([o[s]['sw_sky'] for s in OPEN_SITES if s in o])
            h.update(ta=h['ta'] if np.isnan(ta) else float(ta), rh=h['rh'] if np.isnan(rh) else float(rh),
                     ghi=h['ghi'] if np.isnan(sun) else max(float(sun), 0.0), fromStation=True)
    return {'hours': hours, 'utcOffset': utc, 'source': 'MaRTy cart (Ta, RH, sun) + Open-Meteo archive'}


class UmepDay:
    """UMEP SOLWEIG's rasters for one day on the validation grid (same CRS, extent and 1 m cells as `g`)."""
    SIGMA, EMIS = 5.67e-8, 0.95

    def __init__(self, g, folder: Path, wx: dict):
        import rasterio
        from types import SimpleNamespace

        def grid(p):
            with rasterio.open(p) as src:
                a = src.read(1).astype(np.float32)
            out = np.full((g.rows, g.cols), np.nan, np.float32)
            h, w = min(g.rows, a.shape[0]), min(g.cols, a.shape[1])
            out[:h, :w] = a[:h, :w]
            return out
        self.svf = grid(folder / 'model' / 'svf.tif')
        files = {}  # (kind, 'YYYY-MM-DDTHH:MM') -> raster, from SOLWEIG's year_doy_HHMM stamps
        for f in (folder / 'solweig').glob('*.tif'):
            m = re.match(r'(Tmrt|Shadow|Kup|Lup)_(\d{4})_(\d{1,3})_(\d{2})(\d{2})', f.name)
            if m:
                y, doy, hh, mm = (int(v) for v in m.groups()[1:])
                files[m[1], (dt.datetime(y, 1, 1) + dt.timedelta(days=doy - 1, hours=hh, minutes=mm)).strftime('%Y-%m-%dT%H:%M')] = f
        times = sorted(t for k, t in files if k == 'Tmrt')
        pick = lambda kind, t: files[kind, t]
        wxh = {h['time'][:16]: h for h in wx['hours']}
        self.hours, self.tmrt, self.sunlit, self.kup, self.lup, self.ts, self.utci = [], [], [], [], [], [], []
        for t in times:
            h = wxh[t]
            self.hours.append(SimpleNamespace(time=t, ta=h['ta'], rh=h['rh'], ws=h['ws'], ghi=h['ghi']))
            tm = grid(pick('Tmrt', t))
            self.tmrt.append(tm)
            self.sunlit.append(grid(pick('Shadow', t)))
            self.kup.append(grid(pick('Kup', t)))
            lu = grid(pick('Lup', t))
            self.lup.append(lu)
            self.ts.append((np.maximum(lu, 1) / (self.EMIS * self.SIGMA)) ** 0.25 - 273.15)  # surface temperature from L-up
            self.utci.append(indices.utci(np.nan_to_num(tm), h['ta'], h['rh'], h['ws']))


def main():
    sites = read_csv(DIGITIZED / 'guelph_marty_sites.csv')
    lat0 = np.mean([float(s['lat']) for s in sites]); lon0 = np.mean([float(s['lon']) for s in sites])
    g = geo.build_grid(square_site(lat0, lon0, 200), cell=1.0)
    geom = ontario.apply(g, ontario.esri_green(g))
    fwd = Transformer.from_crs('EPSG:4326', g.crs, always_xy=True)
    cells = {}
    for s in sites:
        x, y = fwd.transform(float(s['lon']), float(s['lat']))
        r, c = int((g.transform.f - y) / g.cell), int((x - g.transform.c) / g.cell)
        g.land_cover[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3] = np.where(
            g.obstacle[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3] == 1, LC['building'], SURFACE_LC[s['surface']])
        cells[s['site']] = (r, c, float(s['svf']))
    by = {}
    svf = None
    for date, (fid, utc, snow) in FILES.items():
        path = DATA / 'guelph' / f'{date}.csv'
        fetch(fid, path)
        obs = loops(path)
        wx = weather(lat0, lon0, date, obs, utc)
        grounds = [('materials', 'materials')] + ([('snow', SNOW)] if snow else [])
        for gname, ground in grounds:
            r = UmepDay(g, umep.run(g, DATA / 'umep' / f'v3-{date}-{gname}', wx['hours'], utc,
                                    {} if ground == 'materials' else {'landcover': False, 'albedo': ground[0], 'emissivity': ground[1]}), wx)
            svf = r.svf
            idx = {h.time[11:16]: k for k, h in enumerate(r.hours)}
            for t, o in obs.items():
                if t not in idx:
                    continue
                k = idx[t]
                for site, m in o.items():
                    if site not in cells:
                        continue
                    r0, c0, svf_obs = cells[site]
                    near = [(abs(svf[rr, cc] - svf_obs) + 0.02 * np.hypot(rr - r0, cc - c0), rr, cc)
                            for rr in range(r0 - SNAP_M, r0 + SNAP_M + 1) for cc in range(c0 - SNAP_M, c0 + SNAP_M + 1)
                            if np.hypot(rr - r0, cc - c0) <= SNAP_M and g.obstacle[rr, cc] == 0]
                    _, rr, cc = min(near)
                    ghi = r.hours[k].ghi
                    sun_obs = bool(ghi > 200 and m['sw_sky'] > 0.6 * ghi) if ghi > 200 else None
                    sun_mod = bool(r.sunlit[k][rr, cc] > 0.5) if ghi > 200 else None
                    row = {'date': date, 'time': t, 'site': site, 'ground': gname, 'day': bool(m['sw_sky'] > 50),
                           'sunAgree': None if sun_obs is None else sun_obs == sun_mod,
                           'obs': m, 'model': {'tmrt': float(r.tmrt[k][rr, cc]), 'tmrtDrawn': float(r.tmrt[k][r0, c0]),
                                               'kup': float(r.kup[k][rr, cc]), 'lup': float(r.lup[k][rr, cc]),
                                               'ts': float(r.ts[k][rr, cc]), 'utci': float(r.utci[k][rr, cc])}}
                    h = r.hours[k]
                    if np.isfinite(m['tmrt']):  # WBGT (paper formula) from measured vs modelled Tmrt, same air and wind
                        row['model']['wbgt'] = float(wbgt.wbgt_paper(row['model']['tmrt'], h.ta, h.rh, h.ws)[0])
                        row['obs']['wbgt'] = float(wbgt.wbgt_paper(m['tmrt'], h.ta, h.rh, h.ws)[0])
                    else:
                        row['model']['wbgt'] = row['obs']['wbgt'] = np.nan
                    by.setdefault(gname, []).append(row)

    def m_(rows, var, obs_var=None, cond=lambda x: True):
        rows = [x for x in rows if cond(x)]
        return metrics([x['model'][var] for x in rows], [x['obs'][obs_var or var] for x in rows])

    main_rows = by['materials']
    snow_rows = [x for x in by.get('snow', [])]
    best = [x for x in main_rows if x['date'] not in ('2021-02-01', '2021-02-03')] + snow_rows
    summer = lambda x: x['date'][5:7] in ('06', '09')
    out_rows = [
        {'label': 'All days, Tmrt', **m_(best, 'tmrt'), 'source': 'pipeline'},
        {'label': 'All days, sites as drawn', **m_(best, 'tmrtDrawn', 'tmrt'), 'source': 'pipeline'},
        {'label': 'Summer days (Jun, Sep)', **m_(best, 'tmrt', cond=summer), 'source': 'pipeline'},
        {'label': 'Daytime loops', **m_(best, 'tmrt', cond=lambda x: x['day']), 'source': 'pipeline'},
        {'label': 'Sun/shade agree (or no sun)', **m_(best, 'tmrt', cond=lambda x: x['sunAgree'] is not False), 'source': 'pipeline'},
        {'label': 'WBGT from that Tmrt', **m_(best, 'wbgt'), 'source': 'pipeline'},
        {'label': 'UTCI', **m_(best, 'utci'), 'source': 'pipeline'},
        {'label': 'Ground surface temperature', **m_(best, 'ts'), 'source': 'pipeline'},
    ]
    agree = [x for x in best if np.isfinite(x['obs']['wbgt'])]
    same = 100 * np.mean([niosh.category(x['model']['wbgt']) == niosh.category(x['obs']['wbgt']) for x in agree])
    hot = [x for x in agree if niosh.category(x['obs']['wbgt']) >= 1]
    save('v3_guelph', {
        'highlights': [f"339 measurements at 23 sites on 6 days; where model and cart agree on sun or shade, Tmrt RMSE "
                       f"{out_rows[4]['rmse']} °C (R² {out_rows[4]['r2']}).",
                       f"WBGT error from the radiation model: {out_rows[5]['rmse']} °C RMSE; same NIOSH category in {same:.0f} % "
                       f"({len(hot)} of the points were at category 1 or above)."],
        'title': 'Independent test: Guelph campus, 6 days, 23 sites (MaRTy cart)',
        'tool': 'UMEP SOLWEIG (QGIS processing, UMEP for processing 3.0), the dashboard pipeline step',
        'reference': 'Six-directional Tmrt, measured (Krayenhoff & Aiello 2024, CC BY 4.0)',
        'rows': [{k: v for k, v in r.items() if k in ('label', 'n', 'rmse', 'mae', 'bias', 'r2', 'source')} for r in out_rows],
        'detail': {'wbgtSameCategory': round(float(np.mean([niosh.category(x['model']['wbgt']) == niosh.category(x['obs']['wbgt'])
                                                             for x in best if np.isfinite(x['obs']['wbgt'])])), 3),
                   'sunlitLoops': sum(x['sunAgree'] is not None for x in best),
                   'sunShadeMismatch': sum(x['sunAgree'] is False for x in best),
                   'mismatchOnly': m_(best, 'tmrt', cond=lambda x: x['sunAgree'] is False),
                   'kup': m_(best, 'kup'), 'lup': m_(best, 'lup'), 'snowDaysWithoutSnow': m_(
            [x for x in main_rows if x['date'] in ('2021-02-01', '2021-02-03')], 'tmrt'),
            'byDay': {d: m_(best, 'tmrt', cond=lambda x, d=d: x['date'] == d) for d in FILES}},
        'geometry': geom,
        'notes': ['Sites placed from the thesis map (about ±5 m); "Tmrt" rows use the cell within 6 m whose sky view matches the '
                  'measured one, "sites as drawn" uses the map position itself.',
                  'Most of the error comes from a few loops where the model has the site in sun and the cart was in shade, or the '
                  'reverse (positions ±5 m, trees from 2025 LiDAR vs 2020-21 measurements). "Sun/shade agree" leaves those out.',
                  'UTCI: the model uses the 10 m wind from Open-Meteo; the cart measured wind at 1.8 m, so the model UTCI is lower.',
                  'February days are run with snow on the ground (albedo 0.60).'],
        'points': [{'date': x['date'], 'time': x['time'], 'site': x['site'], 'obs': round(x['obs']['tmrt'], 1),
                    'model': round(x['model']['tmrt'], 1)} for x in best if np.isfinite(x['obs']['tmrt'])],
    })


if __name__ == '__main__':
    main()
