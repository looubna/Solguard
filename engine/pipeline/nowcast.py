"""Live heat simulation ("now"): as soon as a site's stations send new measurements, UMEP SOLWEIG runs again for the
moment of the latest reading, on the site model, walls and sky view factor saved by the last full run (those depend on
the site, not the weather), so it takes a fraction of a full day.

SOLWEIG's ground and wall temperatures build up over the day, so the run starts WINDOW_H hours earlier: those hours use
the stations' hourly means (or the forecast where no station measured), then the last step is the latest measurement
itself. Everything is in UTC (SOLWEIG UTC=0), so it is right wherever the engine's computer is; times are shown in the
computer's local time like the rest of the dashboard.

Result in <site>/now/: WBGT, UTCI, Tmrt, shade and sun (Kdown) rasters of that moment and now.json (site and zone values).
"""
import datetime as dt
import json
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask, shapes
from scipy import ndimage
from shapely.geometry import Polygon, shape
from shapely.ops import transform as stx

from heatsim import indices, niosh, wbgt

from . import met_umep, qgis_runner
from .risk import MAX_ZONES, MIN_ZONE_M2, SMOOTH_M, STAMP, ZONE_SHARE, _read
from heatsim.fileio import save_json

WINDOW_H = 3        # hours of spin-up before the latest reading (ground and walls warm up during the day)
RECENT_MIN = 15     # the "now" values: mean of each station's readings in the last minutes before its latest one


def _local_tz():
    return dt.datetime.now().astimezone().tzinfo


def forecast_utc(lat: float, lon: float) -> dict:
    """Open-Meteo hours around now, in UTC: {'YYYY-MM-DDTHH:00': {ta, rh, ghi, ws, pressure}} (fills what no station measures)."""
    r = httpx.get('https://api.open-meteo.com/v1/forecast', timeout=30, params={
        'latitude': lat, 'longitude': lon, 'timezone': 'GMT', 'wind_speed_unit': 'ms', 'past_hours': WINDOW_H + 2, 'forecast_hours': 2,
        'hourly': 'temperature_2m,relative_humidity_2m,shortwave_radiation,wind_speed_10m,surface_pressure'})
    r.raise_for_status()
    h = r.json()['hourly']
    return {t[:13] + ':00': {'ta': ta, 'rh': rh, 'ghi': max(g or 0.0, 0.0), 'ws': ws, 'pressure': p}
            for t, ta, rh, g, ws, p in zip(h['time'], h['temperature_2m'], h['relative_humidity_2m'], h['shortwave_radiation'],
                                           h['wind_speed_10m'], h['surface_pressure']) if ta is not None}


def met_rows(readings: pd.DataFrame, fc: dict) -> tuple[list[dict], dict]:
    """SOLWEIG time steps (UTC): the WINDOW_H hours before the latest reading (station hourly means, forecast where none),
    then the latest measurement (each station's recent mean, averaged over the stations). readings: time (UTC, naive),
    station, ta, rh, ghi, ws."""
    d = readings.sort_values('time')
    last = d.time.max()
    recent = d[d.time > last - pd.Timedelta(minutes=RECENT_MIN)]
    cols = [c for c in ('ta', 'rh', 'ghi', 'ws', 'dif', 'dni') if c in d.columns]   # dif/dni: a station measuring the split (SPN1)
    now_vals = recent.groupby('station')[cols].mean().mean()  # NaN where no station measures it
    hourly = d.assign(hour=d.time.dt.ceil('h')).groupby(['hour', 'station'])[cols].mean().groupby('hour').mean()
    fill = lambda label: fc.get(label) or fc.get(min(fc, key=lambda k: abs(pd.Timestamp(k) - pd.Timestamp(label)))) if fc else {}
    rows = []
    for k in range(WINDOW_H, 0, -1):
        hour = last.floor('h') - pd.Timedelta(hours=k - 1)
        if hour >= last:
            hour -= pd.Timedelta(hours=1)
        label = hour.strftime('%Y-%m-%dT%H:00')
        base = dict(fill(label))
        if hour in hourly.index:
            base.update({c: float(v) for c, v in hourly.loc[hour].items() if pd.notna(v)})
        if base.get('ta') is not None:
            rows.append({'time': label, **base})
    now_label = last.strftime('%Y-%m-%dT%H:%M')
    now = {**fill(last.ceil('h').strftime('%Y-%m-%dT%H:00')), **{c: float(v) for c, v in now_vals.items() if pd.notna(v)}}
    rows = [r for r in rows if r['time'] < now_label] + [{'time': now_label, **now}]
    for r in rows:  # UMEP needs every value
        r.setdefault('ghi', 0.0), r.setdefault('ws', 1.0), r.setdefault('pressure', 1013.25)
    return rows, {'time': now_label, **{c: (round(float(now[c]), 1) if now.get(c) is not None else None) for c in ('ta', 'rh', 'ghi', 'ws')}}


def to_local_hhmm(utc_label: str) -> str:
    return pd.Timestamp(utc_label, tz='UTC').tz_convert(_local_tz()).strftime('%H:%M')


def live_zones(w: np.ndarray, open_: np.ndarray, tr, crs, hhmm: str) -> tuple[list[dict], list[dict]]:
    """Risk zones and alerts of this moment, as the day's (pipeline/risk.py) but from one live WBGT map: contiguous
    ground at the same NIOSH category (smoothed, at least MIN_ZONE_M2), hottest first; one alert per category reached,
    with the work/rest and water advice."""
    to_ll = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    cell = abs(tr.a)
    cat = np.where(open_ & np.isfinite(w), niosh.category(np.nan_to_num(w, nan=-99)), -1)
    smooth = np.where(open_, ndimage.median_filter(np.where(open_, cat, 0), size=max(3, int(SMOOTH_M / cell) | 1)), -1)
    regions = []
    for cv in sorted({int(c) for c in np.unique(smooth[open_]) if c >= 1}, reverse=True):
        lab, n = ndimage.label(smooth == cv)
        for i in range(1, n + 1):
            reg = (lab == i) & open_ & np.isfinite(w)
            if reg.sum() * cell * cell >= MIN_ZONE_M2:
                regions.append((cv, int(reg.sum()), reg))
    regions.sort(key=lambda r: (-r[0], -r[1]))
    zones = []
    for _, n_cells, reg in regions[:MAX_ZONES]:
        rr, cc = np.nonzero(reg)
        cv = int(niosh.category(float(np.nanpercentile(w[reg], ZONE_SHARE))))
        if cv < 1:
            continue
        ring = max(shapes(reg.astype(np.uint8), mask=reg, transform=tr), key=lambda g: len(g[0]['coordinates'][0]))[0]
        x, y = rasterio.transform.xy(tr, int(rr.mean()), int(cc.mean()))
        lon, lat = to_ll.transform(x, y)
        zid = len(zones)
        zones.append({'id': zid, 'label': f'Zone {chr(65 + zid)}', 'category': cv, 'areaM2': round(n_cells * cell * cell),
                      'peakWbgt': round(float(np.nanmax(w[reg])), 1), 'peakTime': hhmm, 'hoursAtRisk': 0, 'workers': False,
                      'centroid': {'lat': round(lat, 7), 'lng': round(lon, 7)},
                      'ring': [[round(v, 7) for v in to_ll.transform(px, py)] for px, py in ring['coordinates'][0]],
                      'advice': {wl: niosh.advice(cv, wl) for wl in niosh.WORKLOADS}})
    alerts = []
    for c in sorted({z['category'] for z in zones}, reverse=True):
        zs = [z for z in zones if z['category'] == c]
        a = niosh.advice(c, 'moderate')
        alerts.append({'time': hhmm, 'category': c, 'zones': [z['label'] for z in zs], 'zoneIds': [z['id'] for z in zs],
                       'wbgt': max(z['peakWbgt'] for z in zs), 'action': f"Moderate work: {niosh.plain(a['workRest'], a['waterQtPerH'])}"})
    return zones, alerts


def run_now(folder: Path, boundary: dict, readings_utc: pd.DataFrame, stations: int, progress=lambda line: None) -> dict:
    """One live simulation for the latest station readings; writes <folder>/now/ and returns now.json."""
    t0 = time.monotonic()
    folder = Path(folder)
    c = shape(boundary.get('geometry', boundary)).centroid
    try:
        fc = forecast_utc(c.y, c.x)
    except httpx.HTTPError:
        fc = {}  # stations alone (sun/wind need a station that measures them)
    rows, measured = met_rows(readings_utc, fc)
    met = met_umep.write(rows, folder / 'met_now.txt')
    qgis_runner.run_site_model({'folder': str(folder), 'boundary': boundary, 'met': str(met), 'utc': 0, 'now': True}, log=progress)

    sol = folder / 'solweig_now'
    stamp = lambda p: tuple(int(v) for v in STAMP.search(p.stem).groups())
    tm_p = max((p for p in sol.glob('Tmrt_*.tif') if STAMP.search(p.stem)), key=stamp)
    sh_p = next((p for p in sol.glob('Shadow_*.tif') if STAMP.search(p.stem) and stamp(p) == stamp(tm_p)), None)
    tm, tr, crs = _read(tm_p)
    sh = _read(sh_p)[0] if sh_p else np.ones_like(tm)
    kd_p = next((p for p in sol.glob('Kdown_*.tif') if STAMP.search(p.stem) and stamp(p) == stamp(tm_p)), None)
    kd = _read(kd_p)[0] if kd_p else np.full_like(tm, np.nan)
    dsm, _, _ = _read(folder / 'model' / 'dsm.tif')
    dem, _, _ = _read(folder / 'model' / 'dem.tif')
    to_utm = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    utm = lambda g: stx(lambda x, y, z=None: to_utm.transform(x, y), g)
    inside = geometry_mask([utm(shape(boundary.get('geometry', boundary)))], tm.shape, tr, invert=True)
    open_ = inside & ((dsm - dem) < 1.0)
    h = rows[-1]
    w = wbgt.wbgt_paper(tm, h['ta'], h['rh'], h['ws'], h.get('ghi'))[0].astype(np.float32)
    u = indices.utci(tm, h['ta'], h['rh'], h['ws']).astype(np.float32)
    w[~open_], u[~open_] = np.nan, np.nan
    out = folder / 'now'
    out.mkdir(exist_ok=True)
    with rasterio.open(tm_p) as s:
        prof = s.profile | {'dtype': 'float32', 'nodata': np.nan, 'compress': 'deflate'}
    layers = [('WBGT', w), ('UTCI', u), ('Tmrt', np.where(open_, tm, np.nan).astype(np.float32)), ('Shadow', sh.astype(np.float32)), ('Kdown', kd.astype(np.float32))]
    from heatsim import twl as TWL
    (out / 'TWL.tif').unlink(missing_ok=True)
    if TWL.site_map_on(folder):   # Abu Dhabi rules: the live TWL map too
        tw = TWL.site_map(np.where(open_, tm, np.nan), h['ta'], h['rh'], h['ws'], h.get('ghi'), TWL.site_pressure(dem))
        layers.append(('TWL', tw))
    for name, a in layers:
        with rasterio.open(out / f'{name}.tif', 'w', **prof) as dst:
            dst.write(a, 1)
    ok = np.isfinite(w)
    wmax = float(np.nanmax(w)) if ok.any() else None
    zones_live, alerts = live_zones(w, open_, tr, crs, to_local_hhmm(measured['time']))
    to_local = lambda s: pd.Timestamp(s, tz='UTC').tz_convert(_local_tz()).tz_localize(None).isoformat(timespec='minutes')
    result = {
        'time': to_local(measured['time']), 'measured': {k: v for k, v in measured.items() if k != 'time'}, 'stations': stations,
        'wbgtMax': round(wmax, 1) if wmax is not None else None, 'wbgtMean': round(float(np.nanmean(w)), 1) if ok.any() else None,
        'category': int(niosh.category(wmax)) if wmax is not None else 0,
        'areaAtRiskPct': round(100 * float((w[ok] >= niosh.BOUNDS[0]).mean()), 1) if ok.any() else 0.0,
        'zones': zones_live, 'alerts': alerts, 'steps': len(rows), 'seconds': round(time.monotonic() - t0),
        'ranAt': dt.datetime.now().isoformat(timespec='seconds'),
    }
    save_json((out / 'now.json'), result)
    return result
