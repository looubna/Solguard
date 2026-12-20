"""One analysis = WebODM outputs (or a model folder) + site boundary + day -> heat-risk result.

  1. weather: on-site station CSV if given, else Open-Meteo archive/forecast (heatsim/met.py) -> UMEP met file
  2. QGIS + UMEP (pipeline/qgis_site.py via qgis_runner): site model, walls, sky view factor, SOLWEIG
  3. risk (pipeline/risk.py): WBGT, UTCI, zones, alerts, engineering controls -> risk/result.json
"""
import json
from pathlib import Path

from heatsim import met

from . import met_umep, qgis_runner, risk
from heatsim.fileio import save_json

FIRST_HOUR, LAST_HOUR = 5, 20  # from before sunrise (SOLWEIG ground heating spin-up) to evening


def weather(lat: float, lon: float, date: str, station_csv: str | None = None) -> dict:
    wx = met.fetch_open_meteo(lat, lon, date)
    hours, source = wx['hours'], wx['source']
    if station_csv:
        hours, source = met.merge(hours, met.parse_station_csv(station_csv, date)), 'on-site station + ' + source
    hours = [h for h in hours if FIRST_HOUR <= int(h['time'][11:13]) <= LAST_HOUR]
    if not hours:
        raise ValueError(f'No weather for {date}.')
    return {'hours': hours, 'utcOffset': wx['utcOffset'], 'source': source}


def prepare(folder: Path, boundary: dict, date: str, station_csv: str | None = None, progress=lambda stage, detail='': None) -> dict:
    """The digital twin's site model for SOLWEIG (walls, sky view factor, land cover, weather for the day) without the
    heat simulation: the supervisor checks the simulation settings (and the AI assistant) and runs it from the Digital Twin."""
    folder = Path(folder).resolve()
    from shapely.geometry import shape
    c = shape(boundary.get('geometry', boundary)).centroid
    progress('weather')
    wx = weather(c.y, c.x, date, station_csv)
    save_json((folder / 'boundary.geojson'), boundary)
    save_json((folder / 'weather.json'), wx)
    met_umep.write(wx['hours'], folder / 'met.txt')
    progress('qgis', 'site model for the simulation (walls, sky view)')
    from simsettings import agent as agent5
    sim = agent5.run_params(folder)
    return qgis_runner.run_site_model({'folder': str(folder), 'boundary': boundary, 'met': str(folder / 'met.txt'), 'utc': wx['utcOffset'],
                                       'prepOnly': True, **sim}, log=lambda line: progress('qgis', line.replace('[qgis] ', '')))


def run(folder: Path, boundary: dict, date: str, station_csv: str | None = None, work_areas: list | None = None,
        progress=lambda stage, detail='': None) -> dict:
    folder = Path(folder).resolve()
    from shapely.geometry import shape
    c = shape(boundary.get('geometry', boundary)).centroid
    progress('weather')
    wx = weather(c.y, c.x, date, station_csv)
    save_json((folder / 'boundary.geojson'), boundary)
    save_json((folder / 'weather.json'), wx)
    met_umep.write(wx['hours'], folder / 'met.txt')
    progress('qgis')
    meta = json.loads((folder / 'analysis.json').read_text()) if (folder / 'analysis.json').exists() else {}
    for old in (folder / 'png').glob('*') if (folder / 'png').exists() else []:
        old.unlink()  # cached map images belong to the previous run
    from simsettings import agent as agent5  # Agent 5: SOLWEIG settings (applied ones, or the rules for a new site)
    sim = agent5.run_params(folder)
    qgis_runner.run_site_model({'folder': str(folder), 'boundary': boundary, 'met': str(folder / 'met.txt'),
                                'utc': wx['utcOffset'], 'shades': meta.get('shades', []), **sim},
                               log=lambda line: progress('qgis', line.replace('[qgis] ', '')))
    save_json((folder / 'simsettings_used.json'), {**agent5.LEGACY, **(sim.get('settings') or {}),
                                                              'CELL': sim['cell'], 'MARGIN': sim['margin'], 'UTC': wx['utcOffset'],
                                                              'POIS': len(sim.get('pois') or []), 'SOURCE': sim.get('source', 'legacy')})
    progress('risk')
    result = risk.analyse(folder, wx['hours'], boundary, work_areas, meta.get('shades', []))
    result.update(date=date, weatherSource=wx['source'], utcOffset=wx['utcOffset'])
    risk.save(folder, result)
    return result
