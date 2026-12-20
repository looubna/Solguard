"""Risk step: SOLWEIG's hourly rasters -> WBGT and UTCI -> NIOSH risk zones, alerts and engineering controls.

WBGT as in Kim & Ham (2024) Eq. 4-6: 0.7 Tnw + 0.2 Tg + 0.1 Ta, Tnw by the Stull (2011) regression, Tg from Tmrt by the
ISO 7726 globe balance (heatsim/wbgt.py). UTCI from Tmrt (thermofeel). Categories and work/rest advice: NIOSH
(heatsim/niosh.py, paper Table 1-2).
Controls are estimated from SOLWEIG itself: a shade over a sunny hotspot lowers Tmrt there to what SOLWEIG computes in
nearby shade on the same ground; accepting a shade re-runs SOLWEIG with it, which replaces the estimate.
"""
import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask, shapes
from scipy import ndimage
from shapely.geometry import shape

from heatsim import indices, niosh, wbgt
from heatsim.fileio import save_json

WORK_HOURS = (7, 19)
MIN_ZONE_M2 = 200.0   # smaller patches are not managed as separate zones
MAX_ZONES = 8
SMOOTH_M = 7.0        # majority-like smoothing of the category map before outlining zones
REST_SPACING_M = 25.0
ZONE_SHARE = 90       # a zone is at a category when this percentile of its cells is (i.e. 10 % of its area)
SHADE_SIZES_M = (6, 10)
COOL_SHADE = 0.75     # a cool area is in the shade at least this share of the hot hours ...
MIN_COOL_M2 = 10.0    # ... (or below NIOSH category 1 all of them), in patches large enough for a few people to rest
MAX_COOL = 25
STAMP = re.compile(r'_(\d{4})_(\d{1,3})_(\d{2})(\d{2})')  # SOLWEIG: year, day of year (not padded), HHMM


def _hour_files(folder: Path, kind: str) -> dict:
    out = {}
    for p in folder.glob(f'{kind}_*.tif'):  # not the .aux.xml side files
        m = STAMP.search(p.stem)
        if m:
            y, doy, hh, mm = (int(v) for v in m.groups())
            out[(dt.datetime(y, 1, 1) + dt.timedelta(days=doy - 1, hours=hh, minutes=mm)).strftime('%Y-%m-%dT%H:%M')] = p
    return out


def _read(p):
    with rasterio.open(p) as s:
        a = s.read(1).astype(np.float32)
        if s.nodata is not None:
            a[a == s.nodata] = np.nan
        return a, s.transform, s.crs


def analyse(folder: Path, hours: list[dict], boundary: dict, work_areas: list[dict] | None = None, shades: list[dict] | None = None) -> dict:
    """Everything the dashboard shows, as JSON, plus hourly WBGT/UTCI rasters written next to SOLWEIG's."""
    sol, model = folder / 'solweig', folder / 'model'
    tmrt_f, sh_f = _hour_files(sol, 'Tmrt'), _hour_files(sol, 'Shadow')
    wx = {h['time'][:16]: h for h in hours}
    times = [t for t in sorted(tmrt_f) if t in wx]
    if not times:
        raise RuntimeError('No SOLWEIG Tmrt rasters matching the weather hours.')
    dsm, tr, crs = _read(model / 'dsm.tif')
    dem, _, _ = _read(model / 'dem.tif')
    lc, _, _ = _read(model / 'landcover.tif')
    to_utm = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    to_ll = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    bgeom = shape(boundary.get('geometry', boundary))
    from shapely.ops import transform as stx
    inside = geometry_mask([stx(lambda x, y, z=None: to_utm.transform(x, y), bgeom)], dsm.shape, tr, invert=True)
    open_ = inside & ((dsm - dem) < 1.0)  # ground where people work
    work = np.zeros_like(open_)
    for wa in work_areas or []:
        work |= geometry_mask([stx(lambda x, y, z=None: to_utm.transform(x, y), shape(wa['geometry']))], dsm.shape, tr, invert=True)
    weight = open_ & work if work.any() else open_
    cell = abs(tr.a)

    def lonlat(r, c):
        x, y = rasterio.transform.xy(tr, r, c)
        lon, lat = to_ll.transform(x, y)
        return {'lat': round(lat, 7), 'lng': round(lon, 7)}

    # ---- hourly fields
    out_dir = folder / 'risk'
    out_dir.mkdir(exist_ok=True)
    for old in out_dir.glob('*.tif'):
        old.unlink()
    W, U, T, S, hrs = [], [], [], [], []
    prof = None
    from heatsim import twl as TWL
    twl_on = TWL.site_map_on(folder)   # Abu Dhabi rules (ADOSH-SF): a TWL map as well
    p_kpa = TWL.site_pressure(dem) if twl_on else None
    for t in times:
        h = wx[t]
        tm, _, _ = _read(tmrt_f[t])
        sh = _read(sh_f[t])[0] if t in sh_f else np.ones_like(tm)
        w = wbgt.wbgt_paper(tm, h['ta'], h['rh'], h['ws'], h.get('ghi'))[0].astype(np.float32)
        u = indices.utci(tm, h['ta'], h['rh'], h['ws']).astype(np.float32)
        w[~open_], u[~open_], tm = np.nan, np.nan, np.where(open_, tm, np.nan)
        W.append(w), U.append(u), T.append(tm), S.append(sh)
        hrs.append({'time': t, 'ta': h['ta'], 'rh': h['rh'], 'ghi': h['ghi'], 'ws': h['ws'],
                    'hi': round(float(indices.heat_index(h['ta'], h['rh'])), 1), 'fromStation': bool(h.get('fromStation'))})
        if prof is None:
            with rasterio.open(tmrt_f[t]) as s:
                prof = s.profile | {'dtype': 'float32', 'nodata': np.nan, 'compress': 'deflate'}
        layers = [('WBGT', w), ('UTCI', u)]
        if twl_on:
            tw = TWL.site_map(tm, h['ta'], h['rh'], h['ws'], h.get('ghi'), p_kpa)
            tw[~open_] = np.nan
            layers.append(('TWL', tw))
            hrs[-1]['twlMin'] = round(float(np.nanmin(tw)), 0) if np.isfinite(tw).any() else None
            hrs[-1]['twlHighPct'] = round(100 * float((tw[np.isfinite(tw)] < TWL.ZONES[1][0]).mean()), 1) if np.isfinite(tw).any() else None
        for name, a in layers:
            with rasterio.open(out_dir / f'{name}_{t[:13].replace(":", "")}.tif', 'w', **prof) as d:
                d.write(a, 1)
    W, U, T, S = (np.stack(a) for a in (W, U, T, S))
    work_k = [k for k, t in enumerate(times) if WORK_HOURS[0] <= int(t[11:13]) <= WORK_HOURS[1]] or list(range(len(times)))

    # ---- zones: contiguous ground with the same daily peak category (work hours), smoothed so a manager sees a few
    # areas rather than speckle; the largest and hottest MAX_ZONES are kept
    Ww = W[work_k]
    peak = np.nanmax(np.where(np.isfinite(Ww), Ww, -99), axis=0)
    peak_k = np.array(work_k)[np.argmax(np.where(np.isfinite(Ww), Ww, -99), axis=0)]
    cat = np.where(open_, niosh.category(peak), -1)
    smooth = np.where(open_, ndimage.median_filter(np.where(open_, cat, 0), size=max(3, int(SMOOTH_M / cell) | 1)), -1)
    regions = []
    for cv in sorted({int(c) for c in np.unique(smooth[open_]) if c >= 1}, reverse=True):
        lab, n = ndimage.label(smooth == cv)
        for i in range(1, n + 1):
            reg = (lab == i) & open_
            if reg.sum() * cell * cell >= MIN_ZONE_M2:
                regions.append((cv, int(reg.sum()), reg))
    regions.sort(key=lambda r: (-r[0], -r[1]))
    zones, label = [], np.full(cat.shape, -1, np.int32)
    for _, n_cells, reg in regions[:MAX_ZONES]:
        rr, cc = np.nonzero(reg)
        j = int(np.argmax(peak[reg]))
        cv = int(np.max(niosh.category(np.nanpercentile(Ww[:, reg], ZONE_SHARE, axis=1))))  # as in the alerts
        zid = len(zones)
        label[reg] = zid
        at_risk = (Ww[:, reg] >= niosh.BOUNDS[0]).mean(axis=1)
        ring = max(shapes(reg.astype(np.uint8), mask=reg, transform=tr), key=lambda g: len(g[0]['coordinates'][0]))[0]
        ring_ll = [[round(v, 7) for v in to_ll.transform(x, y)] for x, y in ring['coordinates'][0]]
        zones.append({'id': zid, 'label': f'Zone {chr(65 + zid)}', 'category': cv, 'areaM2': round(n_cells * cell * cell),
                      'peakWbgt': round(float(peak[reg][j]), 1), 'peakTime': times[int(peak_k[rr[j], cc[j]])][11:16],
                      'hoursAtRisk': int((at_risk >= 0.5).sum()), 'workers': bool((weight & reg).any() and work.any()),
                      'centroid': lonlat(int(rr.mean()), int(cc.mean())), 'ring': ring_ll,
                      'advice': {wl: niosh.advice(cv, wl) for wl in niosh.WORKLOADS}})

    # ---- alerts: when zones first reach each category; zones reaching the same category at the same hour share one line
    first = {}
    for z in zones:
        zmax = np.nanpercentile(W[:, label == z['id']], ZONE_SHARE, axis=1)  # reached when 10 % of the zone is there
        reached = 0
        for k, v in enumerate(zmax):
            c = int(niosh.category(v))
            if c > reached and c >= 1:
                first.setdefault((times[k][11:16], c), []).append((z, float(v)))
                reached = c
    alerts = []
    for (t, c), zs in sorted(first.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        a = niosh.advice(c, 'moderate')
        alerts.append({'time': t, 'category': c, 'zones': [z['label'] for z, _ in zs], 'zoneIds': [z['id'] for z, _ in zs],
                       'wbgt': round(max(v for _, v in zs), 1),
                       'action': f"Moderate work: {niosh.plain(a['workRest'], a['waterQtPerH'])}"})

    # ---- cool areas: open ground that stays in the shade (or below category 1) through the hot hours of the work day,
    # where people can recover; the hot hours are those at risk, or the 4 hottest work hours on a day without risk
    site_hi = [float(np.nanmax(np.where(weight, W[k], np.nan))) if np.isfinite(W[k][weight]).any() else -99 for k in work_k]
    hot_k = [k for k, v in zip(work_k, site_hi) if v >= niosh.BOUNDS[0]] or [work_k[i] for i in np.argsort(site_hi)[-4:]]
    shade_frac = (S[hot_k] <= 0.5).mean(axis=0)
    w_hot = np.nanmean(W[hot_k], axis=0)
    below = (np.nan_to_num(W[hot_k], nan=99) < niosh.BOUNDS[0]).all(axis=0)
    cool = open_ & ((shade_frac >= COOL_SHADE) | below)
    cool = ndimage.binary_opening(cool, iterations=1)
    sunny_w = float(np.nanmean(np.where(open_ & (shade_frac < 0.25), w_hot, np.nan))) if (open_ & (shade_frac < 0.25)).any() else np.nan
    lab_c, n_c = ndimage.label(cool)
    patches = []
    for i, sl in enumerate(ndimage.find_objects(lab_c), start=1):
        reg = np.zeros(cool.shape, bool)
        reg[sl] = lab_c[sl] == i
        if reg.sum() * cell * cell >= MIN_COOL_M2:
            patches.append(reg)
    patches.sort(key=lambda r: -r.sum())
    cool_areas, cool_mask = [], np.zeros(cool.shape, bool)
    for reg in patches[:MAX_COOL]:
        cool_mask |= reg
        rr, cc = np.nonzero(reg)
        ring = max(shapes(reg.astype(np.uint8), mask=reg, transform=tr), key=lambda g: len(g[0]['coordinates'][0]))[0]
        wv = float(np.nanmean(w_hot[reg]))
        cool_areas.append({'id': len(cool_areas), 'areaM2': round(float(reg.sum() * cell * cell)), 'centroid': lonlat(int(rr.mean()), int(cc.mean())),
                           'ring': [[round(v, 7) for v in to_ll.transform(x, y)] for x, y in ring['coordinates'][0]],
                           'shadePct': round(100 * float(shade_frac[reg].mean())), 'wbgt': round(wv, 1),
                           'coolerC': round(sunny_w - wv, 1) if np.isfinite(sunny_w) else None})
    cool_hours = [times[k][11:16] for k in sorted(hot_k)]

    # ---- engineering controls
    controls = []
    k_peak = int(np.nanargmax([np.nanmax(np.where(weight, w, np.nan)) if np.isfinite(w[weight]).any() else -99 for w in W]))
    sun, shade_now = S[k_peak] > 0.5, S[k_peak] <= 0.5
    # sails the user added: each is the shade action of its zone (measured in this run), so no new sail is suggested there
    with_sail = set()
    for i, s in enumerate(shades or []):
        x, y = to_utm.transform(s['lng'], s['lat'])
        r0, c0 = rasterio.transform.rowcol(tr, x, y)
        inside = 0 <= r0 < label.shape[0] and 0 <= c0 < label.shape[1]
        # the zone around the sail (the shaded ground under it may have dropped out of the zone: it is cooler now)
        h = int(np.ceil((s['sizeM'] / 2 + 5) / cell))
        win = label[max(r0 - h, 0):r0 + h + 1, max(c0 - h, 0):c0 + h + 1] if inside else np.empty(0)
        ids, n = np.unique(win[win >= 0], return_counts=True)
        zid = int(ids[np.argmax(n)]) if len(ids) else None
        z = next((z for z in zones if z['id'] == zid), None)
        effect = 'in the simulation'
        if z is not None:
            sunny = (label == zid) & sun & weight
            under = W[k_peak][r0, c0]
            if sunny.any() and np.isfinite(under):
                effect = f"−{np.nanmean(W[k_peak][sunny]) - under:.1f} °C WBGT under it at {times[k_peak][11:16]} (simulated)"
            with_sail.add(zid)
        controls.append({'kind': 'shade', 'added': True, 'shadeIndex': i, 'zone': z['label'] if z else None, 'zoneId': zid,
                         'where': {'lat': s['lat'], 'lng': s['lng']}, 'sizeM': s['sizeM'],
                         'title': f"Shade sail {s['sizeM']:g}×{s['sizeM']:g} m" + (f" in {z['label']}" if z else ''), 'effect': effect})
    for z in zones:
        reg = (label == z['id']) & sun & weight
        if reg.sum() * cell * cell < 20 or z['id'] in with_sail:
            continue
        # SOLWEIG's own sun -> shade contrast on the same ground class at the peak hour
        same = shade_now & open_ & np.isin(lc, np.unique(lc[reg]))
        if not same.any():
            continue
        d_tmrt = float(np.nanmean(T[k_peak][reg]) - np.nanmean(T[k_peak][same]))
        d_wbgt = float(np.nanmean(W[k_peak][reg]) - np.nanmean(W[k_peak][same]))
        rr, cc = np.nonzero(reg)
        j = int(np.argmax(W[k_peak][reg]))
        size = SHADE_SIZES_M[1] if reg.sum() * cell * cell > 150 else SHADE_SIZES_M[0]
        controls.append({'kind': 'shade', 'zone': z['label'], 'zoneId': z['id'], 'where': lonlat(int(rr[j]), int(cc[j])), 'sizeM': size,
                         'title': f"Shade sail {size}×{size} m in {z['label']}",
                         'effect': f"about −{d_wbgt:.1f} °C WBGT (−{d_tmrt:.0f} °C radiant) under it at {times[k_peak][11:16]}",
                         'gainWbgt': round(d_wbgt, 2), 'estimated': True})
    # rest / cooling points: in the cool area nearest to each zone (inside the zone if one is there); without cool areas,
    # the nearest open ground in the shade at the peak hour
    rest_ok = cool_mask if cool_mask.any() else shade_now & open_
    if rest_ok.any():
        dist, (ir, ic) = ndimage.distance_transform_edt(~rest_ok, return_indices=True)
        placed = []
        for z in zones:
            reg = label == z['id']
            rr, cc = np.nonzero(reg)
            inner = rest_ok & reg
            if inner.any():
                ri, ci = np.nonzero(inner)
                k = int(np.argmin((ri - rr.mean()) ** 2 + (ci - cc.mean()) ** 2))
                r0, c0, d = int(ri[k]), int(ci[k]), 0.0
            else:
                k = int(np.argmin(dist[rr, cc]))
                r0, c0, d = int(ir[rr[k], cc[k]]), int(ic[rr[k], cc[k]]), float(dist[rr, cc].min() * cell)
            if cool_mask.any():
                ca = next(c for c, p in zip(cool_areas, patches) if p[r0, c0])
                where = (f"cool area: shaded {ca['shadePct']} % of the hot hours" + (f", {ca['coolerC']:.1f} °C WBGT cooler than in the sun" if ca['coolerC'] else '')
                         + (f", {d:.0f} m from the zone" if d else ', inside the zone'))
            else:
                where = f'shaded at the peak hour, {d:.0f} m from the zone' if d else 'shaded at the peak hour, inside the zone'
            if any((r0 - a) ** 2 + (c0 - b) ** 2 < (REST_SPACING_M / cell) ** 2 for a, b in placed):
                continue
            placed.append((r0, c0))
            controls.append({'kind': 'rest', 'zone': z['label'], 'zoneId': z['id'], 'where': lonlat(r0, c0),
                             'title': f"Rest / cooling point for {z['label']}", 'effect': where})
    # schedule: hours at or above category 2 -> move heavy work outside them
    hot = [times[k][11:16] for k in work_k if np.nanmax(np.where(weight, W[k], np.nan)) >= niosh.BOUNDS[1]]
    if hot:
        controls.append({'kind': 'schedule', 'title': 'Move heavy work out of the hottest hours',
                         'effect': f"WBGT category 2 or above from {hot[0]} to {hot[-1]}: schedule hard work before {hot[0]}"})
    # sensors: one WBGT meter per zone at its typical spot (cell closest to the zone's median peak)
    for z in zones:
        reg = label == z['id']
        rr, cc = np.nonzero(reg)
        j = int(np.argmin(np.abs(peak[reg] - np.median(peak[reg]))))
        controls.append({'kind': 'sensor', 'zone': z['label'], 'zoneId': z['id'], 'where': lonlat(int(rr[j]), int(cc[j])),
                         'title': f"WBGT sensor in {z['label']}", 'effect': 'typical spot of the zone; mount at 1.1 m, away from walls'})
    controls.sort(key=lambda c: ({'shade': 0, 'schedule': 1, 'rest': 2, 'sensor': 3}[c['kind']], -c.get('gainWbgt', 0)))

    # ---- summary
    site_max = [float(np.nanmax(np.where(weight, w, np.nan))) for w in W]
    kp = int(np.nanargmax(site_max))
    at_peak = W[kp][weight]
    return {
        'times': times, 'hours': hrs, 'zones': zones, 'alerts': alerts, 'controls': controls,
        'coolAreas': cool_areas, 'coolHours': cool_hours,
        'summary': {'peakWbgt': round(site_max[kp], 1), 'peakTime': times[kp][11:16], 'category': int(niosh.category(site_max[kp])),
                    'hoursAtRisk': int(sum(site_max[k] >= niosh.BOUNDS[0] for k in work_k)), 'workHours': len(work_k),
                    'riskHours': [times[k][11:16] for k in work_k if site_max[k] >= niosh.BOUNDS[0]],
                    'workDay': [times[work_k[0]][11:16], times[work_k[-1]][11:16]],
                    'areaAtRiskPct': round(100 * float(np.mean(at_peak >= niosh.BOUNDS[0])), 1) if at_peak.size else 0.0,
                    'actions': sum(c['kind'] in ('shade', 'rest', 'schedule') and not c.get('added') for c in controls)},
        'series': [{'time': t[11:16], 'min': round(float(np.nanmin(np.where(weight, w, np.nan))), 1),
                    'mean': round(float(np.nanmean(np.where(weight, w, np.nan))), 1), 'max': round(site_max[k], 1)}
                   for k, (t, w) in enumerate(zip(times, W))],
        'grid': {'crs': crs.to_string(), 'transform': list(tr)[:6], 'shape': list(dsm.shape)},
        **({'twlMap': {'clothing': TWL.MAP_CLOTHING, 'zones': [{'from': z[0] if np.isfinite(z[0]) else None, 'zone': z[1]} for z in TWL.ZONES],
                       'source': 'Brake & Bates (2002); ADOSH-SF Safety in the Heat v4.0 (2024), Table 1',
                       'lowestTwl': min((h['twlMin'] for h in hrs if h.get('twlMin') is not None), default=None)}} if twl_on else {}),
    }


def save(folder: Path, result: dict):
    save_json((folder / 'risk' / 'result.json'), result)
