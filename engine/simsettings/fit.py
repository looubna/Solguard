"""Agent 5, fitted defaults: which surface settings make SOLWEIG closest to measured radiant temperature (Tmrt) on the
field datasets the dashboard is validated on, without over-fitting.

Data (engine/validation, already run once so their site models exist):
  V1  Stephenville TX parking lot, 31 half-hours, six-directional Tmrt (Kim & Ham 2024)
  V2  Texas A&M lawn between buildings, 35 ten-minute steps (Kim & Ham CRC 2024)
  V3  Guelph campus, 4 snow-free days, about 270 cart stops at 23 sites (Krayenhoff & Aiello 2024)

Method: each variant below is run with UMEP SOLWEIG only (walls and sky view factor kept: none of the variants changes
them) on every dataset folder. A variant is kept only if it lowers the error on the datasets it was NOT chosen on
(leave one dataset out): choose the best variant on two datasets, score it on the third, rotate. If the held-out score
does not improve on the defaults by at least MIN_GAIN, the UMEP default stays. ~400 points are far too few for a
neural network; this is a small, honest search.

Run (about 1.5 h: SOLWEIG runs one at a time, UMEP shares a temp folder between runs):  cd engine && .venv/bin/python -m simsettings.fit
Writes simsettings/fitted.json (read by the agent) and docs/agents/agent5_fit.json (the full table).
"""
import csv
import datetime as dt
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer

from validation.common import DIGITIZED, DATA, metrics, read_csv

from .trial import solweig_only

HERE = Path(__file__).parent
DOCS = HERE.parents[1] / 'docs' / 'agents'
UMEP_RUNS = DATA / 'umep'
MIN_GAIN = 0.2  # °C RMSE on held-out data

VARIANTS = {
    'default': {},
    'walls_albedo_0.3': {'ALBEDO_WALLS': 0.30},
    'walls_albedo_0.4': {'ALBEDO_WALLS': 0.40},
    'walls_emis_0.95': {'EMIS_WALLS': 0.95},
    'walls_0.3_0.95': {'ALBEDO_WALLS': 0.30, 'EMIS_WALLS': 0.95},
    'one_ground_value': {'LANDCOVER': False, 'ALBEDO_GROUND': 0.15, 'EMIS_GROUND': 0.95},
    'measured_sun_split': {'ONLYGLOBAL': False},  # only where direct/diffuse were measured (Gothenburg); elsewhere = default
}
STAMP = re.compile(r'Tmrt_(\d{4})_(\d{1,3})_(\d{2})(\d{2})')


def _cell(folder: Path, lat: float, lon: float):
    with rasterio.open(folder / 'model' / 'dsm.tif') as s:
        x, y = Transformer.from_crs('EPSG:4326', s.crs, always_xy=True).transform(lon, lat)
        r, c = s.index(x, y)
    return int(r), int(c)


def cases() -> list[dict]:
    """[{dataset, folder, pairs: [(time, row, col, measured Tmrt)], ground}]"""
    out = []
    from validation import v1_stephenville as v1, v2_tamu_quad as v2, v3_guelph as v3
    f = UMEP_RUNS / 'v1-paper'
    r, c = _cell(f, v1.LAT, v1.LON)
    out.append({'dataset': 'V1', 'folder': f, 'ground': {'LANDCOVER': False, 'ALBEDO_GROUND': 0.15, 'EMIS_GROUND': 0.95},
                'pairs': [(f'{v1.DATE}T{x["time"]}', r, c, float(x['six_dir'])) for x in read_csv(DIGITIZED / 'kimham2024_fig9a_tmrt.csv')]})
    f = UMEP_RUNS / 'v2-materials'
    r, c = _cell(f, v2.LAT, v2.LON)
    out.append({'dataset': 'V2', 'folder': f, 'ground': {},
                'pairs': [(f'{v2.DATE}T{x["time"]}', r, c, float(x['six_dir'])) for x in read_csv(DIGITIZED / 'kimham_crc2024_fig6_tmrt.csv')]})
    sites = read_csv(DIGITIZED / 'guelph_marty_sites.csv')
    for date, (_, _, snow) in v3.FILES.items():
        if snow:
            continue  # February days need snow on the ground, a different ground altogether
        f = UMEP_RUNS / f'v3-{date}-materials'
        if not f.exists():
            continue
        with rasterio.open(f / 'model' / 'svf.tif') as s:
            svf = s.read(1)
        with rasterio.open(f / 'model' / 'dsm.tif') as s:
            dsm = s.read(1)
        with rasterio.open(f / 'model' / 'dem.tif') as s:
            dem = s.read(1)
        obst = (dsm - dem) >= 1.0
        cells = {}
        for st in sites:
            r0, c0 = _cell(f, float(st['lat']), float(st['lon']))
            near = [(abs(svf[rr, cc] - float(st['svf'])) + 0.02 * np.hypot(rr - r0, cc - c0), rr, cc)
                    for rr in range(r0 - v3.SNAP_M, r0 + v3.SNAP_M + 1) for cc in range(c0 - v3.SNAP_M, c0 + v3.SNAP_M + 1)
                    if 0 <= rr < svf.shape[0] and 0 <= cc < svf.shape[1] and np.hypot(rr - r0, cc - c0) <= v3.SNAP_M and not obst[rr, cc]]
            if near:
                cells[st['site']] = min(near)[1:]
        obs = v3.loops(DATA / 'guelph' / f'{date}.csv')
        pairs = [(f'{date}T{t}', *cells[site], m['tmrt']) for t, o in obs.items() for site, m in o.items()
                 if site in cells and np.isfinite(m['tmrt'])]
        out.append({'dataset': 'V3', 'folder': f, 'ground': {}, 'pairs': pairs})
    from validation import v4_gothenburg  # the SOLWEIG authors' Gothenburg data, once validation.v4_gothenburg has run
    return out + v4_gothenburg.cases()


def sample(sol: Path, pairs) -> np.ndarray:
    files = {}
    for p in sol.glob('Tmrt_*.tif'):
        m = STAMP.search(p.name)
        if m:
            y, doy, hh, mm = (int(v) for v in m.groups())
            files[(dt.datetime(y, 1, 1) + dt.timedelta(days=doy - 1, hours=hh, minutes=mm)).strftime('%Y-%m-%dT%H:%M')] = p
    cache, out = {}, []
    for t, r, c, _ in pairs:
        if t not in files:
            out.append(np.nan)
            continue
        if t not in cache:
            with rasterio.open(files[t]) as s:
                cache[t] = s.read(1)
        out.append(float(cache[t][r, c]))
    return np.array(out)


def main():
    cs = cases()
    jobs = [(k, name, v) for k, cse in enumerate(cs) for name, v in VARIANTS.items()
            if not (cse['dataset'] == 'V1' and name != 'default')  # V1 is open ground: no walls, one ground value already
            and not (name == 'measured_sun_split' and not cse['dataset'].startswith('V4'))]  # needs measured direct/diffuse
    print(f'{len(cs)} folders, {len(jobs)} SOLWEIG runs', flush=True)

    def one(job):
        k, name, v = job
        cse = cs[k]
        want = {**cse['ground'], **v}
        prev = cse['folder'] / f'agent5_{name}' / 'settings_used.json'
        if prev.exists() and all(json.loads(prev.read_text()).get(k) == x for k, x in want.items()) and \
                len(list(prev.parent.glob('Tmrt_*.tif'))) >= len(list((cse['folder'] / 'solweig').glob('Tmrt_*.tif'))):
            out = prev.parent  # this variant already ran on this folder (fit restarted): reuse it
        else:
            out = solweig_only(cse['folder'], want, out=f'agent5_{name}')
        sim = sample(out, cse['pairs'])
        print(f"  {cse['dataset']} {cse['folder'].name} {name}: done", flush=True)
        return k, name, sim

    sims = {}
    with ThreadPoolExecutor(1) as ex:
        for k, name, sim in ex.map(one, jobs):
            sims[k, name] = sim
    for k, cse in enumerate(cs):  # V1: every variant is the default there
        for name in VARIANTS:
            sims.setdefault((k, name), sims[k, 'default'])

    def score(name, datasets):
        s = np.concatenate([sims[k, name] for k, c in enumerate(cs) if c['dataset'] in datasets])
        o = np.concatenate([np.array([p[3] for p in c['pairs']]) for c in cs if c['dataset'] in datasets])
        return metrics(s, o)

    names = list(VARIANTS)
    sets = sorted({c['dataset'] for c in cs})
    table = {n: {d: score(n, {d}) for d in sets} | {'all': score(n, set(sets))} for n in names}
    folds = []
    for held in sets:
        train = set(sets) - {held}
        best = min(names, key=lambda n: score(n, train)['rmse'])
        folds.append({'heldOut': held, 'chosen': best, 'heldOutRmse': score(best, {held})['rmse'], 'defaultRmse': score('default', {held})['rmse']})
    gain = np.mean([f['defaultRmse'] - f['heldOutRmse'] for f in folds])
    winner = min(names, key=lambda n: table[n]['all']['rmse'])
    keep = winner != 'default' and gain >= MIN_GAIN and sum(f['chosen'] == winner for f in folds) > len(folds) / 2
    values = {}
    if keep:
        for k, v in VARIANTS[winner].items():
            values[k] = {'value': v, 'why': f"Closest to measured radiant temperature on the field tests (RMSE {table[winner]['all']['rmse']} °C vs "
                                            f"{table['default']['all']['rmse']} °C with the UMEP default), and it also won on data it was not chosen on."}
    final = winner if keep else 'default'
    res = {'generated': dt.date.today().isoformat(), 'variants': VARIANTS, 'table': table, 'folds': folds,
           'meanHeldOutGain': round(float(gain), 2), 'kept': final, 'values': values,
           'expected': {'tmrtRmse': table[final]['all']['rmse'], 'basis': f"{len(sets)} field datasets ({table[final]['all']['n']} measurements), settings '{final}'"}}
    (HERE / 'fitted.json').write_text(json.dumps(res, indent=1))
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / 'agent5_fit.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('folds', 'meanHeldOutGain', 'kept', 'expected')}, indent=1))
    for n in names:
        print(f"{n:20} " + '  '.join(f"{d} {table[n][d]['rmse']:5.2f}" for d in sets + ['all']))


if __name__ == '__main__':
    main()
