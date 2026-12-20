"""Mission checks before approval: each says pass / warn / block, why, and what to do (codes the dashboard translates).

Blocks: the mission must change (or the day must) before it is approved. Warnings: the operator decides.
Airspace is never shown as passed by SOLGUARD itself: there is no official airspace feed here, so it stays a warning
until the operator records a permit or approval reference (for example the GCAA / DCAA permit number).
"""
import datetime as dt
import math

import httpx
from shapely.geometry import LineString, Point, shape

from .drones import Drone

WIND_WARN = 0.7     # share of the drone's published wind resistance where we start warning
TEMP_WARN = 3.0     # °C from the battery's operating limit
SUN_LOW = 20.0      # degrees: long shadows and dark photos below this


def _c(code: str, status: str, **params) -> dict:
    return {'code': code, 'status': status, 'params': params}


def sun_elevation(lat: float, lon: float, when_utc: dt.datetime) -> float:
    """Solar elevation (degrees), NOAA solar-position approximation (accurate to about 0.5°)."""
    doy = when_utc.timetuple().tm_yday
    hour = when_utc.hour + when_utc.minute / 60
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    tst = hour * 60 + eqt + 4 * lon
    ha = math.radians(tst / 4 - 180)
    la = math.radians(lat)
    cz = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
    return math.degrees(math.asin(max(-1.0, min(1.0, cz))))


def fetch_weather(lat: float, lon: float, date: str) -> dict:
    """Hourly forecast for flying: wind at 10/80/120 m, gusts, rain, air temperature (Open-Meteo)."""
    r = httpx.get('https://api.open-meteo.com/v1/forecast', timeout=10, params={   # the plan goes on without it
        'latitude': lat, 'longitude': lon, 'start_date': date, 'end_date': date, 'timezone': 'auto', 'wind_speed_unit': 'ms',
        'hourly': 'temperature_2m,precipitation,wind_speed_10m,wind_speed_80m,wind_speed_120m,wind_gusts_10m'})
    r.raise_for_status()
    js = r.json()
    h = js['hourly']
    hours = [{'time': t, 'ta': ta, 'rain': pr, 'ws10': w10, 'ws80': w80, 'ws120': w120, 'gust': gu}
             for t, ta, pr, w10, w80, w120, gu in zip(h['time'], h['temperature_2m'], h['precipitation'], h['wind_speed_10m'],
                                                      h['wind_speed_80m'], h['wind_speed_120m'], h['wind_gusts_10m'])]
    return {'source': 'open-meteo-forecast', 'utcOffset': js['utc_offset_seconds'] / 3600, 'hours': hours}


def wind_at(hour: dict, height_m: float) -> float:
    """Wind at the flight height: the strongest of the levels up to (and the first above) that height; cautious."""
    levels = [(10, hour.get('ws10')), (80, hour.get('ws80')), (120, hour.get('ws120'))]
    above = min((z for z, _ in levels if z >= height_m), default=120)
    vals = [v for z, v in levels if v is not None and z <= above]
    return max(vals) if vals else float('nan')


def check(mission: dict, drone: Drone, *, restricted: list[dict] | None = None, legal_max_m: float = 120.0,
          weather: dict | None = None, start: str | None = None, permit: str | None = None) -> list[dict]:
    """All checks for one mission. `start` = local 'HH:MM' of take-off on the weather's day."""
    out: list[dict] = []
    st = mission['settings']
    photos = mission['photos']
    site = shape(mission['boundary'])

    # flight boundary: every photo within the site plus the planned edge margin
    from .planner import _local
    fwd, _ = _local(site)
    from shapely.ops import transform as T
    site_m = T(fwd, site)
    margin = max(st['photoGap'], st['lineGap']) * 1.5 + st['heightM'] * math.tan(math.radians(30))
    far = [p for p in photos if not site_m.buffer(margin).contains(Point(fwd(p['lon'], p['lat'])))]
    out.append(_c('boundary', 'block' if far else 'pass', outside=len(far), margin=round(margin)))

    # legal height
    top = max((p['agl'] for p in photos), default=0)
    out.append(_c('height.legal', 'block' if top > legal_max_m + 0.05 else 'pass', m=round(top, 1), max=legal_max_m))

    # clearance above the tallest object of the site model
    if mission.get('tallestM') is None:
        out.append(_c('clearance.no_model', 'warn'))
    else:
        need = mission['tallestM'] + 10
        out.append(_c('clearance', 'pass' if st['heightM'] >= need - 0.05 else 'block', m=st['heightM'], tallest=mission['tallestM'], need=round(need, 1)))
    out.append(_c('obstacles.moving', 'warn'))

    # camera
    if drone.custom:
        out.append(_c('camera.typed_in', 'warn'))
    else:
        out.append(_c('camera.known', 'pass', name=drone.name))
    if mission['app'] not in drone.apps and mission['app'] != 'files':
        out.append(_c('app.unsupported', 'block', app=mission['app']))
    if not drone.apps:
        out.append(_c('app.files_only', 'warn'))
    if mission['app'] == 'dji_fly':
        out.append(_c('app.dji_fly_unofficial', 'warn'))

    n = len(mission['sorties'])

    # weather over the flight window
    wind_w, hot_w = None, None
    if weather and start:
        day = weather['hours'][0]['time'][:10] if weather.get('hours') else None
        t0 = dt.datetime.fromisoformat(f'{day}T{start}')
        t1 = t0 + dt.timedelta(seconds=sum(s['seconds'] for s in mission['sorties']) + 600 * max(0, n - 1))   # 10 min per battery change
        hrs = [h for h in weather['hours'] if t0.replace(minute=0) <= dt.datetime.fromisoformat(h['time']) <= t1]
        if not hrs:
            out.append(_c('weather.none', 'warn'))
        else:
            wind = max(wind_at(h, st['heightM']) for h in hrs)
            gust = max((h.get('gust') or 0) for h in hrs)
            wind_w, hot_w = wind, max(h['ta'] for h in hrs)
            worst = max(wind, gust)
            out.append(_c('wind', 'block' if worst >= drone.max_wind else 'warn' if worst >= WIND_WARN * drone.max_wind else 'pass',
                          wind=round(wind, 1), gust=round(gust, 1), max=drone.max_wind))
            rain = sum((h.get('rain') or 0) for h in hrs)
            out.append(_c('rain', 'pass' if rain < 0.1 else 'warn' if drone.water else 'block', mm=round(rain, 1)))
            hot, cold = max(h['ta'] for h in hrs), min(h['ta'] for h in hrs)
            status = ('block' if hot > drone.temp_max or cold < drone.temp_min else
                      'warn' if hot > drone.temp_max - TEMP_WARN or cold < drone.temp_min + TEMP_WARN else 'pass')
            out.append(_c('temperature', status, hot=round(hot, 1), cold=round(cold, 1), min=drone.temp_min, max=drone.temp_max))
            off = dt.timedelta(hours=weather.get('utcOffset', 0))
            c = site.centroid
            el = min(sun_elevation(c.y, c.x, t0 - off), sun_elevation(c.y, c.x, t1 - off))
            out.append(_c('sun', 'warn' if el < SUN_LOW else 'pass', deg=round(el)))
    else:
        out.append(_c('weather.none', 'warn'))

    # batteries: every leg's flight time (calibrated model, forecast wind) against its usable time (70 % of the rated
    # time, less in wind and heat). Blocks when a leg needs more; warns above 90 %. Unknown wind: the usable time is
    # reduced (x 0.85) and approval needs a forecast anyway.
    from .planner import mission_leg_seconds, usable_seconds
    usable = usable_seconds(drone, wind_w, hot_w)
    legs = [mission_leg_seconds(mission, i, wind_w) for i in range(n)]
    worst = max(legs, default=0.0)
    out.append(_c('battery', 'block' if worst > usable else 'warn' if worst > 0.9 * usable else 'pass', batteries=n,
                  longest=round(worst / 60, 1), usable=round(usable / 60, 1), total=round(sum(legs) / 60, 1),
                  over=[i + 1 for i, t in enumerate(legs) if t > usable]))

    # restricted areas the operator marked (no-fly zones, cranes' swing area, neighbours)
    if restricted:
        path = LineString([(p['lon'], p['lat']) for p in photos]) if len(photos) > 1 else Point(photos[0]['lon'], photos[0]['lat'])
        hit = [z.get('properties', {}).get('name') or str(i + 1) for i, z in enumerate(restricted)
               if shape(z.get('geometry', z)).intersects(path)]
        out.append(_c('restricted', 'block' if hit else 'pass', zones=hit))
    else:
        out.append(_c('restricted.none_marked', 'warn'))

    # airspace permission: recorded by the operator, never assumed
    out.append(_c('airspace.permit', 'pass', ref=permit) if permit and permit.strip() else _c('airspace.no_permit', 'warn'))
    return out


def verdict(checks: list[dict]) -> str:
    return 'block' if any(c['status'] == 'block' for c in checks) else 'warn' if any(c['status'] == 'warn' for c in checks) else 'pass'
