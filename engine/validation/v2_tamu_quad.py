"""V2 -- run through the dashboard pipeline step (QGIS + UMEP SOLWEIG).

 Kim & Ham (CRC 2024) case study: Tmrt on the Architecture Quad lawn, Texas A&M, 29 Sep 2022, 09:40–15:20 every 10 min.

Geometry from open data: USGS 3DEP LiDAR (2018/19) for buildings and trees, NAIP 2020 near-infrared for lawn vs paving
(the 2022 image shows drought-browned grass). Weather from the paper's Fig. 5 (station readings, every 10 min).
Reference: six-directional Tmrt (Fig. 6); also compared with the paper's own SOLWEIG run.
Station position: the coordinates printed in the paper (±~5 m); the spread over nearby lawn cells is reported.

Run:  cd engine && .venv/bin/python -m validation.v2_tamu_quad
"""
import numpy as np

from heatsim import geo

from . import lidar, umep
from .common import DATA, DIGITIZED, metrics, read_csv, save, square_site

LAT, LON = 30 + 37 / 60 + 5.8 / 3600, -(96 + 20 / 60 + 14.3 / 3600)
DATE = '2022-09-29'
UTC = -5  # GHI peak 13:50 fits daylight time (solar noon 13:15 CDT), as for the Stephenville paper
PRESSURE = 1005.0


def weather():
    obs = read_csv(DIGITIZED / 'kimham_crc2024_fig5_weather.csv')
    return [{'time': f'{DATE}T{w["time"]}', 'ta': float(w['ta']), 'rh': float(w['rh']), 'ghi': float(w['ghi']),
             'ws': float(w['va']), 'pressure': PRESSURE} for w in obs]


def main():
    g = geo.build_grid(square_site(LAT, LON, 60), cell=1.0, default_surface='grass')
    ndvi, naip_date = lidar.naip_ndvi(g, before='2021-01-01')
    geom = lidar.apply(g, lidar.points(g), ndvi)
    ref = read_csv(DIGITIZED / 'kimham_crc2024_fig6_tmrt.csv')
    six = np.array([float(x['six_dir']) for x in ref])
    globe = np.array([float(x['black_globe']) for x in ref])
    paper_sim = np.array([float(x['simulation']) for x in ref])
    hours = weather()
    out, series = {}, {'time': [x['time'] for x in ref], 'sixDirectional': six.tolist(), 'blackGlobe': globe.tolist(),
                       'paperSimulation': paper_sim.tolist()}
    # nearby lawn cells (station position ±5 m), as lat/lon
    from pyproj import Transformer
    inv = Transformer.from_crs(g.crs, 'EPSG:4326', always_xy=True)
    r0, c0 = g.rows // 2, g.cols // 2
    near = [(r0 + dr, c0 + dc) for dr in range(-5, 6) for dc in range(-5, 6)
            if dr * dr + dc * dc <= 25 and g.obstacle[r0 + dr, c0 + dc] == 0 and g.cdsm[r0 + dr, c0 + dc] == 0]
    pts = [(LAT, LON)] + [tuple(reversed(inv.transform(*g.transform * (cc + 0.5, rr + 0.5)))) for rr, cc in near]
    for name, ground in (('paper', {'landcover': False, 'albedo': 0.15, 'emissivity': 0.95}), ('materials', {})):
        f = umep.run(g, DATA / 'umep' / f'v2-{name}', hours, UTC, ground)
        got = umep.tmrt_at(f, pts)
        stack = np.array([got.get(f'{DATE}T{x["time"]}', [np.nan] * len(pts)) for x in ref])
        ours = stack[:, 0]
        spread = [metrics(stack[:, k], six)['rmse'] for k in range(1, len(pts))]
        out[name] = {'vsSixDirectional': metrics(ours, six), 'vsPaperSimulation': metrics(ours, paper_sim),
                     'rmseNearbyLawn': {'min': min(spread), 'median': float(np.median(spread)), 'max': max(spread), 'cells': len(spread)}}
        series[f'ours-{name}'] = [round(float(v), 2) for v in ours]
    save('v2_tamu_quad', {
        'title': 'Kim & Ham CRC 2024 lawn station, Texas A&M Architecture Quad, 29 Sep 2022',
        'reference': 'Six-directional Tmrt (3 net radiometers), read from CRC 2024 Fig. 6 (±0.3 °C)',
        'paper': {'simulationVsSixDirectional': metrics(paper_sim, six), 'blackGlobeVsSixDirectional': metrics(globe, six),
                  'printed': {'simulationMeanError': -0.6, 'simulationMaxError': 2.31, 'blackGlobeMeanError': 11.17, 'blackGlobeMaxError': 16.24}},
        'geometry': {**geom, 'naip': naip_date}, 'ours': out, 'series': series,
        'tool': 'UMEP SOLWEIG (QGIS processing), the dashboard pipeline step',
        'assumptions': ['station at the printed coordinates; spread over lawn cells within 5 m reported',
                        "paper ground = one albedo/emissivity (UMEP's 0.15/0.95, no land cover); materials = lawn/paving classes",
                        f'clock UTC{UTC}'],
        'notes': ['The paper text gives a max simulation error of 2.31 °C; its own Fig. 6 shows up to about 4.6 °C.'],
    })


if __name__ == '__main__':
    main()
