"""Hourly weather for one day: on-site station data if given, else Open-Meteo.

Open-Meteo hourly radiation is the mean of the preceding hour, which matches
SOLWEIG's "datetime = end of interval" convention. Wind is at 10 m.
"""
import csv
import datetime as dt
import io

import httpx

from . import clock

HOURLY = 'temperature_2m,relative_humidity_2m,shortwave_radiation,wind_speed_10m,surface_pressure'


def fetch_open_meteo(lat: float, lon: float, date: str) -> dict:
    day = dt.date.fromisoformat(date)
    archive = day < clock.today() - dt.timedelta(days=5)
    url = 'https://archive-api.open-meteo.com/v1/archive' if archive else 'https://api.open-meteo.com/v1/forecast'
    params = {'latitude': lat, 'longitude': lon, 'hourly': HOURLY, 'start_date': date, 'end_date': date,
              'timezone': 'auto', 'wind_speed_unit': 'ms'}
    r = httpx.get(url, params=params, timeout=30)
    r.raise_for_status()
    js = r.json()
    h = js['hourly']
    hours = [{'time': t, 'ta': ta, 'rh': rh, 'ghi': max(g or 0.0, 0.0), 'ws': ws, 'pressure': p}
             for t, ta, rh, g, ws, p in zip(h['time'], h['temperature_2m'], h['relative_humidity_2m'],
                                            h['shortwave_radiation'], h['wind_speed_10m'], h['surface_pressure'])]
    return {'source': 'open-meteo-archive' if archive else 'open-meteo-forecast',
            'utcOffset': js['utc_offset_seconds'] / 3600, 'hours': [x for x in hours if x['ta'] is not None]}


def parse_station_csv(text: str, date: str) -> list[dict]:
    """CSV with header: time,ta,rh,ghi,ws[,pressure][,dif,dni][,tg]. time = HH:MM or ISO local time.
    Optional: dif / dni measured diffuse and direct sunlight (W/m²; SOLWEIG then need not estimate them) and tg, a
    black-globe temperature (°C, 150 mm globe), which Agent 5 uses to check the simulated radiant temperature.
    Readings are averaged into hourly values ending at each full hour."""
    rows = list(csv.DictReader(io.StringIO(text.strip())))
    if not rows:
        raise ValueError('Station CSV is empty.')
    need = {'time', 'ta', 'rh', 'ghi', 'ws'}
    if not need <= {k.strip().lower() for k in rows[0]}:
        raise ValueError(f'Station CSV needs columns {sorted(need)} (+ optional pressure).')
    buckets: dict[int, list[dict]] = {}
    days = set()
    for r in rows:
        r = {k.strip().lower(): v.strip() for k, v in r.items() if k}
        t = r['time']
        tt = dt.datetime.fromisoformat(t) if 'T' in t or ' ' in t else dt.datetime.fromisoformat(f'{date}T{t}')
        days.add(tt.date().isoformat())
        if tt.date().isoformat() != date:  # other days in the file
            continue
        end = tt.replace(minute=0, second=0) + (dt.timedelta(hours=1) if (tt.minute or tt.second) else dt.timedelta())
        buckets.setdefault(end.hour if end.date() == tt.date() else 24, []).append(r)
    if not buckets:
        raise ValueError(f"The station file has no readings on {date} (it covers {', '.join(sorted(days)[:3])}). Pick that day.")
    out = []
    for hr in sorted(buckets):
        if hr > 23:
            continue
        b = buckets[hr]
        avg = lambda k, d=None: (sum(float(x[k]) for x in b) / len(b)) if all(x.get(k) for x in b) else d
        ghi = avg('ghi')
        out.append({'time': f'{date}T{hr:02d}:00', 'ta': avg('ta'), 'rh': avg('rh'), 'ghi': None if ghi is None else max(ghi, 0.0),
                    'ws': avg('ws'), 'pressure': avg('pressure', 1013.25),
                    **{k: avg(k) for k in ('dif', 'dni', 'tg') if avg(k) is not None}})
    return out


def merge(base: list[dict], station: list[dict]) -> list[dict]:
    """Station hours replace forecast hours; forecast fills the rest, also a value the station does not measure.
    A replaced hour keeps the forecast it replaced ('forecast'), so the forecast's error on this site can be measured."""
    s = {h['time'][:13]: {k: v for k, v in h.items() if v is not None} for h in station}
    keep = ('ta', 'rh', 'ghi', 'ws')
    return [{**h, **s[h['time'][:13]], 'fromStation': True, 'forecast': {k: h.get(k) for k in keep}}
            if h['time'][:13] in s else h for h in base]
