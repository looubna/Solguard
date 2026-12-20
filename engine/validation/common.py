"""Shared helpers for the accuracy tests: metrics as defined in Kim & Ham (2024) Section 4.2, CSV reading, results."""
import csv
import datetime as dt
import json
import math
import pathlib

import numpy as np

from heatsim import geo

HERE = pathlib.Path(__file__).parent
DIGITIZED = HERE / 'digitized'
DATA = HERE / 'data'          # downloaded datasets (not committed)
RESULTS = HERE.parents[1] / 'docs' / 'validation'


def metrics(sim, obs) -> dict:
    """RMSE, MAE, bias, max |error| and R² = 1 − SSE/SST against the reference (the paper's R² reproduces with this)."""
    s, o = np.asarray(sim, float), np.asarray(obs, float)
    ok = np.isfinite(s) & np.isfinite(o)
    s, o = s[ok], o[ok]
    e = s - o
    return {'n': int(ok.sum()), 'rmse': round(float(np.sqrt(np.mean(e ** 2))), 2), 'mae': round(float(np.mean(np.abs(e))), 2),
            'bias': round(float(np.mean(e)), 2), 'maxAbs': round(float(np.max(np.abs(e))), 2),
            'r2': round(float(1 - np.sum(e ** 2) / np.sum((o - o.mean()) ** 2)), 2)}


def read_csv(path: pathlib.Path) -> list[dict]:
    return list(csv.DictReader(l for l in path.open() if not l.startswith('#')))


def square_site(lat: float, lon: float, half_m: float = 40.0) -> dict:
    """A drawn square boundary centred on (lat, lon)."""
    dlat = half_m / 111320
    dlon = half_m / (111320 * math.cos(math.radians(lat)))
    ring = [[lon - dlon, lat - dlat], [lon + dlon, lat - dlat], [lon + dlon, lat + dlat], [lon - dlon, lat + dlat], [lon - dlon, lat - dlat]]
    return {'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]},
                                                        'properties': {'kind': 'boundary', 'name': 'Validation site'}}]}


def centre_value(grid: geo.SiteGrid, a: np.ndarray) -> float:
    r, c = grid.rows // 2, grid.cols // 2
    return float(a[r, c])


def save(name: str, result: dict):
    RESULTS.mkdir(parents=True, exist_ok=True)
    result = {**result, 'generated': dt.date.today().isoformat()}
    (RESULTS / f'{name}.json').write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ('series',)}, indent=1))
