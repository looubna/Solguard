"""V1 -- Kim & Ham (2024) case study: Tmrt at the weather station, Stephenville TX, 18 Jun 2023, 06:00–21:00 every 30 min.

Run through the dashboard's own pipeline step: QGIS + UMEP SOLWEIG (pipeline/qgis_site.py), as the paper did.
Inputs as in the paper: the station's Ta, RH, GHI (Table 1 + Fig. 8), one ground albedo / emissivity (UMEP's 0.15 / 0.95,
then the paper's calibrated 0.33 / 0.81), standing person. The station stood "in an open area where there is no shadow
interference" on a parking lot (Fig. 7), so the domain is open flat ground (sky view factor 1).
Reference: Tmrt from the six-directional method (three net radiometers) read off Fig. 9. Also compared with the
paper's own simulation and with its black-globe method.

Run:  cd engine && .venv/bin/python -m validation.v1_stephenville
"""
import numpy as np

from heatsim import geo, niosh, wbgt

from . import umep
from .common import DATA, DIGITIZED, metrics, read_csv, save, square_site

LAT, LON = 32 + 12 / 60 + 47.1 / 3600, -(98 + 13 / 60 + 15.4 / 3600)
DATE = '2023-06-18'
PRESSURE = 970.0  # hPa, ~400 m elevation
UTC = -5  # the paper's clock is CDT although labelled "local standard time": its sunrise 6:26 / sunset 20:42 match UTC-5
GROUNDS = {'paper': {'landcover': False, 'albedo': 0.15, 'emissivity': 0.95},
           'calibrated': {'landcover': False, 'albedo': 0.33, 'emissivity': 0.81}}


def main():
    ref = read_csv(DIGITIZED / 'kimham2024_fig9a_tmrt.csv')
    six = np.array([float(x['six_dir']) for x in ref])
    globe = np.array([float(x['black_globe']) for x in ref])
    paper_sim = np.array([float(x['simulation']) for x in ref])
    wx = read_csv(DIGITIZED / 'kimham2024_fig8_weather_30min.csv')
    hours = [{'time': f'{DATE}T{w["time"]}', 'ta': float(w['ta']), 'rh': float(w['rh']), 'ghi': float(w['ghi']),
              'ws': float(w['va']), 'pressure': PRESSURE} for w in wx]
    g = geo.build_grid(square_site(LAT, LON, 40), cell=1.0, default_surface='asphalt')
    wb = lambda t: np.array([float(wbgt.wbgt_paper(v, float(x['ta']), float(x['rh']), float(x['va']))[0]) for v, x in zip(t, wx)])
    same = lambda t: round(100 * float(np.mean(niosh.category(wb(t)) == niosh.category(wb(six)))))
    series = {'time': [x['time'] for x in ref], 'sixDirectional': six.tolist(), 'blackGlobe': globe.tolist(), 'paperSimulation': paper_sim.tolist()}
    cases = {}
    for name, ground in GROUNDS.items():
        f = umep.run(g, DATA / 'umep' / f'v1-{name}', hours, UTC, ground)
        got = umep.tmrt_at(f, [(LAT, LON)])
        ours = np.array([got.get(f'{DATE}T{x["time"]}', [np.nan])[0] for x in ref])
        cases[name] = {'ground': ground, 'vsSixDirectional': metrics(ours, six), 'vsPaperSimulation': metrics(ours, paper_sim),
                       'wbgtVsSixDirectional': metrics(wb(ours), wb(six)), 'sameCategoryPct': same(ours)}
        series[f'ours-{name}'] = [round(float(v), 2) for v in ours]
    save('v1_stephenville', {
        'title': 'Kim & Ham 2024 station, Stephenville TX, 18 Jun 2023',
        'reference': 'Six-directional Tmrt (3 net radiometers), read from Fig. 9 (±0.5 °C)',
        'highlights': [f"Same NIOSH heat category as the measurement: {cases['paper']['sameCategoryPct']} % of half-hours "
                       f"(paper's own model {same(paper_sim)} %, black globe {same(globe)} %).",
                       f"WBGT error from the radiation model: {cases['paper']['wbgtVsSixDirectional']['rmse']} °C RMSE "
                       '(categories are 1.1–2.2 °C wide).'],
        'paper': {'simulationVsSixDirectional': metrics(paper_sim, six), 'blackGlobeVsSixDirectional': metrics(globe, six),
                  'printed': {'simulation': {'rmse': 4.21, 'r2': 0.93}, 'blackGlobe': {'rmse': 11.80, 'r2': 0.44},
                              'calibrated': {'rmse': 4.12, 'r2': 0.93}}},
        'ours': cases, 'series': series,
        'tool': 'UMEP SOLWEIG (QGIS processing, UMEP for processing 3.0), the dashboard pipeline step',
        'assumptions': ['open flat ground around the station (Fig. 7: parking lot; paper: open area, no shadow interference)',
                        f'pressure {PRESSURE} hPa', 'clock UTC-5 (CDT), from the sunrise/sunset times quoted in the paper',
                        'person standing, absorptivities 0.7 / 0.97 (paper Eq. 2-3)'],
        'notes': ["Run with UMEP's own SOLWEIG in QGIS, the model the paper used, through the same step as the dashboard."],
    })


if __name__ == '__main__':
    main()
