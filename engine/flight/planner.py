"""Mission planner: site boundary + objective + drone (+ the site's 3D model, wind) -> photo positions and settings.

Rules used (each value carries the rule that set it, as a code the dashboard translates):
  height    from the target ground pixel size (GSD = 2 H tan(FOV/2) / image width), raised to clear the tallest
            object in the site model by 10 m, capped by the legal height (120 m by default)
  overlap   WebODM image-capture guide: at least 75 % front / 60 % side for mapping, up to 85 % for buildings;
            ODM: more overlap and some oblique photos (10-15 %) for good 3D models
  lines     straight back-and-forth lines along the long side of the site (fewest turns), extended one photo
            past the boundary so the edges are seen from several photos
  speed     stop at each photo (DJI Fly missions) or fly through: the lowest of the drone's speed, the photo spacing
            over the camera's shortest photo interval, and half a pixel of smear during a 1/1000 s exposure
  batteries 70 % of the published flight time, less in wind and heat; the mission is cut into one file per battery
No orbits and no 360° panoramas: no objective here needs them.
"""
import math
from pathlib import Path

import numpy as np
from pyproj import Transformer
from rasterio import features as rfeatures
from rasterio.transform import from_origin
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box, mapping, shape
from shapely.ops import transform as shp_transform, unary_union

from .drones import Drone

OBJECTIVES = {
    # gsd m, front, side, passes; 'oblique' = camera tilted 30° from straight down (gimbal pitch -60°)
    'mapping': {'gsd': 0.025, 'front': 0.75, 'side': 0.65, 'passes': ('nadir',)},
    '3d': {'gsd': 0.02, 'front': 0.80, 'side': 0.70, 'passes': ('nadir', 'oblique')},
    'progress': {'gsd': 0.025, 'front': 0.75, 'side': 0.65, 'passes': ('nadir',)},
    'inspection': {'gsd': 0.01, 'front': 0.80, 'side': 0.70, 'passes': ('oblique', 'oblique-cross')},
    # Heat Exposure Survey (the dashboard's only mission): what the digital twin, shadows and Tmrt need. Straight-down
    # photos always; the tilted cross pass only when the site has vertical structures (or their height is unknown)
    'heat': {'gsd': 0.02, 'front': 0.80, 'side': 0.70, 'passes': ('nadir', 'oblique')},
}
VERTICAL_M = 3.0             # objects taller than this have walls the straight-down photos do not see
OBLIQUE_PITCH = -60          # DJI gimbal pitch: -90 = straight down
CLEARANCE_M = 10             # above the tallest object in the site model
MIN_HEIGHT_M = 20
SHUTTER_S = 1 / 1000         # daylight exposure assumed for the smear limit
STOP_S = 3.0                 # slowing, shooting and speeding up again at each photo (DJI Fly); estimate
CLIMB = 3.0                  # m/s, take-off and landing
TRANSIT = 8.0                # m/s to the first photo and home
# Flight time (Test A1, 18 Nov 2026). The former estimate was 18-40 % shorter than simulated ArduCopter flights (climb and
# descent, landing, accelerations, short legs). Defaults are ArduCopter's (WP_SPD_UP/DN, LAND_SPEED, WP_ACC, WP_JERK) and
# cautious for DJI drones, which climb and descend faster. Two factors measured on the A1 simulator flights:
ASCENT, DESCENT = 2.5, 1.5        # m/s
LAND_LOW_M, LAND_SPD = 10.0, 0.5  # the last 10 m at 0.5 m/s
ACC, JERK = 2.5, 1.0              # m/s^2, m/s^3
LOITER_S, SETTLE_S = 5.0, 4.0     # hover over home before landing; take-off settle and disarm
LEG_K = 1.06                      # a waypoint-to-waypoint leg of L m is flown at <= 1.06 sqrt(L) m/s (22 m legs: ~5 m/s)
WIND_K = 0.9                      # horizontal time x (1 + 0.9 (wind / speed)^2), from flights in 5 and 8 m/s wind
USABLE = 0.70                # share of the published flight time planned per battery
MIN_VIEWS = 3                # a ground point seen in fewer photos is a likely gap in the 3D model


def _r(code: str, field: str, **params) -> dict:
    return {'field': field, 'code': code, 'params': params}


class Terrain:
    """The site's ground (DTM) and surface (DSM, ground + buildings + cranes seen by the drone), read at about 1 m."""

    def __init__(self, folder: Path, area_ll: Polygon, cell: float = 1.0):
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.windows import from_bounds
        self.ok = False
        dtm, dsm = folder / 'dtm.tif', folder / 'dsm.tif'
        if not (dtm.exists() and dsm.exists()):
            return
        with rasterio.open(dtm) as g, rasterio.open(dsm) as s:
            to = Transformer.from_crs('EPSG:4326', g.crs, always_xy=True)
            xs, ys = to.transform(*np.array(area_ll.exterior.coords).T)
            win = from_bounds(min(xs), min(ys), max(xs), max(ys), g.transform).round_offsets().round_lengths()
            factor = max(1, int(round(cell / abs(g.res[0]))))
            shp = (max(1, int(win.height // factor)), max(1, int(win.width // factor)))
            gr = g.read(1, window=win, out_shape=shp, resampling=Resampling.average, masked=True, boundless=True, fill_value=g.nodata)
            sr = s.read(1, window=s.window(*rasterio.windows.bounds(win, g.transform)), out_shape=shp,
                        resampling=Resampling.max, masked=True, boundless=True, fill_value=s.nodata)
            self.tf = rasterio.windows.transform(win, g.transform) * rasterio.Affine.scale(win.width / shp[1], win.height / shp[0])
            self.to = to
        self.ground_a = gr.filled(np.nan).astype(float)
        self.top_a = sr.filled(np.nan).astype(float)
        self.ok = bool(np.isfinite(self.ground_a).any())

    @classmethod
    def for_site(cls, folder: Path, boundary: dict, margin_m: float = 80.0) -> 'Terrain':
        """The site plus a margin (the lines run one photo past the boundary)."""
        site_ll = shape(boundary.get('geometry', boundary))
        fwd, back = _local(site_ll)
        return cls(folder, shp_transform(back, shp_transform(fwd, site_ll).buffer(margin_m)))

    def _rc(self, lon, lat):
        x, y = self.to.transform(lon, lat)
        c, r = ~self.tf * (x, y)
        return int(r), int(c)

    def ground(self, lon: float, lat: float) -> float | None:
        r, c = self._rc(lon, lat)
        if 0 <= r < self.ground_a.shape[0] and 0 <= c < self.ground_a.shape[1] and np.isfinite(self.ground_a[r, c]):
            return float(self.ground_a[r, c])
        v = self.ground_a[np.isfinite(self.ground_a)]
        return float(np.median(v)) if v.size else None

    def tallest(self) -> float:
        """Highest object above its own ground anywhere in the area read (m)."""
        h = self.top_a - self.ground_a
        h = h[np.isfinite(h)]
        return float(max(0.0, h.max())) if h.size else 0.0


def _local(poly_ll: Polygon):
    c = poly_ll.centroid
    crs = f'+proj=aeqd +lat_0={c.y} +lon_0={c.x} +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs'
    fwd = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform
    back = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform
    return fwd, back


def long_side_angle(poly: Polygon) -> float:
    """Direction (degrees from east, counter-clockwise) of the long side of the smallest rectangle around the site."""
    rect = poly.minimum_rotated_rectangle
    pts = list(rect.exterior.coords)[:3]
    sides = [(pts[i], pts[i + 1]) for i in range(2)]
    (x0, y0), (x1, y1) = max(sides, key=lambda s: math.dist(*s))
    return math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180


def _lines(area: Polygon, angle: float, line_gap: float, photo_gap: float) -> list[list[tuple[float, float]]]:
    """Back-and-forth lines over `area` (local metres), photos every `photo_gap`; one photo past each end."""
    c = area.centroid
    rot = affinity.rotate(area, -angle, origin=c)
    x0, y0, x1, y1 = rot.bounds
    n = max(1, math.ceil((y1 - y0) / line_gap) + 1)
    start = (y0 + y1) / 2 - (n - 1) * line_gap / 2
    out = []
    for k in range(n):
        y = start + k * line_gap
        cut = LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(rot.buffer(line_gap / 2))
        if cut.is_empty:
            continue
        xs = [p[0] for g in getattr(cut, 'geoms', [cut]) for p in g.coords]
        a, b = min(xs) - photo_gap, max(xs) + photo_gap
        m = max(1, math.ceil((b - a) / photo_gap))
        pts = [(a + (b - a) * i / m, y) for i in range(m + 1)]
        if len(out) % 2:
            pts.reverse()
        out.append([affinity.rotate(Point(p), angle, origin=c).coords[0] for p in pts])
    return out


def plan(boundary: dict, objective: str, drone: Drone, *, gsd_cm: float | None = None, front: float | None = None,
         side: float | None = None, angle_deg: float | None = None, legal_max_m: float = 120.0,
         terrain: Terrain | None = None, takeoff: tuple[float, float] | None = None, inspect_zones: list[dict] | None = None,
         wind_ms: float | None = None, temp_c: float | None = None, app: str | None = None,
         oblique: str = 'auto', pitch_deg: float | None = None) -> dict:
    """One mission. Operator overrides (gsd_cm, front, side, angle_deg) replace the recommendation and say so."""
    if objective not in OBJECTIVES:
        raise ValueError(f'unknown objective {objective}')
    prof = OBJECTIVES[objective]
    geom = boundary.get('geometry', boundary)
    site_ll = shape(geom)
    if not site_ll.is_valid or site_ll.area == 0:
        raise ValueError('the site boundary is not a valid area')
    fwd, back = _local(site_ll)
    site = shp_transform(fwd, site_ll)
    cam = drone.camera
    reasons: list[dict] = []
    warnings: list[str] = []
    app = app or (drone.apps[0] if drone.apps else 'files')

    # areas each pass covers
    if objective == 'inspection':
        zones = [shp_transform(fwd, shape(z.get('geometry', z))) for z in (inspect_zones or [])]
        if not zones:
            raise ValueError('mark the areas to inspect first')
        target = unary_union(zones).intersection(site.buffer(50))
    else:
        target = site

    # height
    gsd = (gsd_cm / 100) if gsd_cm else prof['gsd']
    reasons.append(_r('gsd.operator' if gsd_cm else f'gsd.{objective}', 'gsd', cm=round(gsd * 100, 2)))
    h = cam.height_for_gsd(gsd)
    reasons.append(_r('height.from_gsd', 'height', m=round(h, 1), cm=round(gsd * 100, 2)))
    tallest = terrain.tallest() if terrain and terrain.ok else None
    floor = max(MIN_HEIGHT_M, (tallest or 0) + CLEARANCE_M)
    if tallest is None:
        warnings.append('terrain.flat')
    if h < floor:
        h = floor
        reasons.append(_r('height.raised_for_clearance', 'height', m=round(h, 1), tallest=round(tallest or 0, 1), margin=CLEARANCE_M)
                       if tallest is not None else _r('height.minimum', 'height', m=round(h, 1)))
    if h > legal_max_m:
        if floor > legal_max_m:
            warnings.append('height.clearance_over_legal')
        h = max(min(h, legal_max_m), min(floor, legal_max_m))
        reasons.append(_r('height.capped_legal', 'height', m=round(h, 1), max=legal_max_m))
    gsd = cam.gsd(h)

    # Heat Exposure Survey: is the tilted pass needed? (deterministic: from the site model's heights)
    pass_names = prof['passes']
    tilt = int(round(pitch_deg)) if pitch_deg is not None else OBLIQUE_PITCH
    if objective == 'heat':
        if oblique == 'on':
            need, why = True, 'pattern.heat_operator_on'
        elif oblique == 'off':
            need, why = False, 'pattern.heat_operator_off'
        elif tallest is None:
            need, why = True, 'pattern.heat_unknown_heights'
        elif tallest > VERTICAL_M:
            need, why = True, 'pattern.heat_vertical'
        else:
            need, why = False, 'pattern.heat_flat'
        pass_names = ('nadir', 'oblique') if need else ('nadir',)
        if not need and tallest is not None and tallest > VERTICAL_M:
            warnings.append('facades.not_captured')
    # overlap and spacing (image width across the line)
    fr = front if front is not None else prof['front']
    sd = side if side is not None else prof['side']
    reasons.append(_r('overlap.operator' if front is not None or side is not None else f'overlap.{objective}', 'overlap',
                      front=round(fr * 100), side=round(sd * 100)))
    fw, fh = cam.footprint(h)
    line_gap, photo_gap = fw * (1 - sd), fh * (1 - fr)

    angle = angle_deg if angle_deg is not None else long_side_angle(site)
    reasons.append(_r('angle.operator' if angle_deg is not None else 'angle.long_side', 'angle', deg=round(angle)))

    # how the drone takes photos and how fast
    stop = app in ('dji_fly', 'litchi')
    if stop:
        speed = min(drone.max_speed, TRANSIT)
        reasons.append(_r('speed.stop_each_photo', 'speed', ms=round(speed, 1), stop=STOP_S))
    else:
        by_interval = photo_gap / (cam.min_interval_s * 1.2)
        by_smear = 0.5 * gsd / SHUTTER_S
        speed = min(drone.max_speed, by_interval, by_smear)
        if not cam.mechanical:
            speed = min(speed, 5.0)
        code = ('speed.drone_max' if speed == drone.max_speed else 'speed.photo_interval' if speed == by_interval
                else 'speed.smear' if speed == by_smear else 'speed.rolling_shutter')
        reasons.append(_r(code, 'speed', ms=round(speed, 1), interval=cam.min_interval_s, gap=round(photo_gap, 1)))

    # passes
    passes = []
    for p in pass_names:
        is_obl = p.startswith('oblique')
        a = angle + (90 if (objective in ('3d', 'heat') and p == 'oblique') or p == 'oblique-cross' else 0)
        area = target.buffer(h * math.tan(math.radians(90 + tilt))) if is_obl else target
        lines = _lines(area, a, line_gap, photo_gap)
        passes.append({'name': p, 'pitch': tilt if is_obl else -90, 'angle': round(a % 360, 1), 'lines': lines})
    if objective == 'heat':
        reasons.append(_r(why, 'pattern', pitch=tilt, tallest=None if tallest is None else round(tallest, 1), limit=VERTICAL_M))
    elif any(p['pitch'] != -90 for p in passes):
        reasons.append(_r(f'pattern.{objective}', 'pattern', pitch=tilt))
    else:
        reasons.append(_r('pattern.grid', 'pattern'))

    # take-off point and heights (terrain following when the site model exists)
    to_xy = fwd(*takeoff) if takeoff else (site.centroid.x, site.centroid.y)
    to_ll = back(*to_xy)
    g0 = terrain.ground(*to_ll) if terrain and terrain.ok else None
    photos = []
    for pi, p in enumerate(passes):
        for li, line in enumerate(p['lines']):
            heading = math.degrees(math.atan2(line[-1][0] - line[0][0], line[-1][1] - line[0][1])) % 360 if len(line) > 1 else 0
            for (x, y) in line:
                lon, lat = back(x, y)
                g = terrain.ground(lon, lat) if g0 is not None else None
                rel = h + (g - g0 if g is not None else 0.0)
                photos.append({'pass': pi, 'line': li, 'x': x, 'y': y, 'lon': round(lon, 7), 'lat': round(lat, 7),
                               'rel': round(rel, 1), 'agl': round(h, 1), 'pitch': p['pitch'], 'heading': round(heading, 1)})

    # batteries: cut into one mission per battery (and under the app's waypoint limit)
    usable = usable_seconds(drone, wind_ms, temp_c)
    reasons.append(_r('battery.usable', 'battery', minutes=round(usable / 60, 1), rated=drone.flight_min,
                      wind=None if wind_ms is None else round(wind_ms, 1), hot=temp_c is not None and temp_c > 35))
    limit = {'dji_fly': drone.max_waypoints, 'litchi': 99}.get(app, 65535)
    sorties = _sorties(photos, to_xy, h, speed, stop, usable, limit, wind_ms)
    total_s = sum(s['seconds'] for s in sorties)
    if len(sorties) > 1:
        reasons.append(_r('battery.split', 'battery', n=len(sorties)))

    cov = coverage(site, photos, cam, back)
    nadir_only = all(p['pitch'] == -90 for p in passes)
    if nadir_only and tallest and tallest > 3 and 'facades.not_captured' not in warnings:
        warnings.append('facades.not_captured')
    if app == 'dji_fly':
        warnings.append('dji_fly.unofficial')
    if 'dji_fly_untested_model' in drone.notes:
        warnings.append('dji_fly.untested_model')
    if 'flight_time_without_payload' in drone.notes:
        warnings.append('battery.flight_time_without_payload')
    if drone.custom:
        warnings.append('drone.custom_limits')
    warnings.append('obstacles.moving')   # cranes and other moving tall things are not in yesterday's 3D model

    return {
        'version': 1, 'objective': objective, 'drone': drone.id, 'droneName': drone.name, 'app': app,
        'settings': {'gsdCm': round(gsd * 100, 2), 'heightM': round(h, 1), 'front': fr, 'side': sd, 'angle': round(angle % 180, 1),
                     'speed': round(speed, 1), 'lineGap': round(line_gap, 1), 'photoGap': round(photo_gap, 1),
                     'footprint': [round(fw, 1), round(fh, 1)], 'stopAtPhotos': stop,
                     'obliquePitch': tilt if any(p['pitch'] != -90 for p in passes) else None},
        'reasons': reasons, 'warnings': warnings,
        'takeoff': [round(to_ll[0], 7), round(to_ll[1], 7)], 'takeoffGround': None if g0 is None else round(g0, 1),
        'terrain': 'model' if g0 is not None else 'flat', 'tallestM': None if tallest is None else round(tallest, 1),
        'boundary': mapping(site_ll), 'inspect': [mapping(shp_transform(back, z)) for z in ([target] if objective == 'inspection' else [])],
        'passes': [{'name': p['name'], 'pitch': p['pitch'], 'angle': p['angle'],
                    'lines': [[list(back(*xy)) for xy in (ln[0], ln[-1])] for ln in p['lines']]} for p in passes],
        'photos': [{k: v for k, v in ph.items() if k not in ('x', 'y')} for ph in photos],
        'sorties': sorties,
        'coverage': cov,
        'stats': {'areaM2': round(site.area), 'photos': len(photos), 'minutes': round(total_s / 60, 1),
                  'distanceM': round(sum(s['distance'] for s in sorties)), 'batteries': len(sorties),
                  'gsdCm': round(gsd * 100, 2),
                  'nadirPhotos': sum(1 for ph in photos if ph['pitch'] == -90), 'obliquePhotos': sum(1 for ph in photos if ph['pitch'] != -90)},
    }


def _ramp(v1: float, v2: float) -> tuple[float, float]:
    """Time and distance to change speed v1 -> v2 within the acceleration and jerk limits (S-curve)."""
    dv = abs(v2 - v1)
    t = dv / ACC + ACC / JERK if dv >= ACC * ACC / JERK else 2 * math.sqrt(dv / JERK)
    return t, (v1 + v2) / 2 * t


def _run(L: float, v: float) -> float:
    """Seconds to fly L m from a stop to a stop, cruising at most v."""
    if L <= 0:
        return 0.0
    lo, hi = 0.0, v
    for _ in range(40):
        vp = (lo + hi) / 2
        if 2 * _ramp(0.0, vp)[1] <= L:
            lo = vp
        else:
            hi = vp
    t, d = _ramp(0.0, lo)
    return 2 * t + max(0.0, L - 2 * d) / max(lo, 0.1)


def leg_seconds(seq: list[dict], home: tuple[float, float], h: float, speed: float, stop: bool, wind_ms: float | None = None) -> tuple[float, float]:
    """Seconds and metres for one battery: take-off, out to the first photo, the photos (stopping at each line end, at
    each photo for stop-and-shoot apps), back home, hover, descend, land. Points need local x, y (m)."""
    if not seq:
        return 0.0, 0.0
    w2 = (wind_ms or 0.0) ** 2
    windf = lambda v: 1 + WIND_K * w2 / max(v, 0.5) ** 2   # noqa: E731
    t = h / ASCENT + SETTLE_S + LOITER_S + max(0.0, h - LAND_LOW_M) / DESCENT + min(h, LAND_LOW_M) / LAND_SPD
    out = math.dist(home, (seq[0]['x'], seq[0]['y']))
    back = math.dist(home, (seq[-1]['x'], seq[-1]['y']))
    t += (_run(out, TRANSIT) + _run(back, TRANSIT)) * windf(TRANSIT)
    dist = out + back
    run_len, run_v = 0.0, speed
    for a, b in zip(seq, seq[1:]):
        L = math.dist((a['x'], a['y']), (b['x'], b['y']))
        dist += L
        same_line = (a['pass'], a['line']) == (b['pass'], b['line'])
        v = min(speed, LEG_K * math.sqrt(L)) if same_line else TRANSIT
        if stop or not same_line:                       # a stop at the end of this leg
            if run_len:
                t += _run(run_len, run_v) * windf(run_v)
                run_len, run_v = 0.0, speed
            t += _run(L, v) * windf(v)
        else:
            run_len += L
            run_v = min(run_v, v)
    if run_len:
        t += _run(run_len, run_v) * windf(run_v)
    if stop:
        t += STOP_S * len(seq)
    return t, dist


def mission_leg_seconds(mission: dict, sortie: int, wind_ms: float | None = None) -> float:
    """leg_seconds for one battery of a stored mission (photos in lon/lat), with the given wind."""
    site = shape(mission['boundary'])
    fwd, _ = _local(site)
    s = mission['sorties'][sortie]
    pts = []
    for p in mission['photos'][s['first']:s['last'] + 1]:
        x, y = fwd(p['lon'], p['lat'])
        pts.append({'x': x, 'y': y, 'pass': p['pass'], 'line': p['line']})
    home = fwd(*mission['takeoff'])
    st = mission['settings']
    return leg_seconds(pts, home, st['heightM'], st['speed'], st.get('stopAtPhotos', False), wind_ms)[0]


def usable_seconds(drone: Drone, wind_ms: float | None, temp_c: float | None) -> float:
    """Planned usable time of one battery: 70 % of the rated time, less in wind and heat (unknown wind: x 0.85)."""
    wf = (1 - 0.4 * min(1.0, wind_ms / drone.max_wind)) if wind_ms is not None else 0.85
    hf = 0.9 if temp_c is not None and temp_c > 35 else 1.0
    return drone.flight_min * 60 * USABLE * wf * hf


def _sorties(photos: list[dict], home: tuple[float, float], h: float, speed: float, stop: bool, usable: float, limit: int,
             wind_ms: float | None = None) -> list[dict]:
    """Greedy cut, preferring line ends: each piece fits one battery (with the trip out and back) and the waypoint limit."""
    def cost(seq):
        return leg_seconds(seq, home, h, speed, stop, wind_ms)

    groups: list[list[int]] = []
    for i, p in enumerate(photos):
        if groups and (photos[groups[-1][0]]['pass'], photos[groups[-1][0]]['line']) == (p['pass'], p['line']):
            groups[-1].append(i)
        else:
            groups.append([i])
    out, cur = [], []
    for g in groups:
        trial = cur + g
        new_pass = cur and photos[cur[0]]['pass'] != photos[g[0]]['pass']   # one camera angle per file
        if cur and (new_pass or cost([photos[i] for i in trial])[0] > usable or len(trial) > limit):
            out.append(cur)
            cur = []
            trial = list(g)
        if cost([photos[i] for i in trial])[0] > usable or len(trial) > limit:   # one line too long for a battery
            piece = []
            for i in g:
                if piece and (cost([photos[j] for j in piece + [i]])[0] > usable or len(piece) + 1 > limit):
                    out.append(piece)
                    piece = []
                piece.append(i)
            cur = piece
        else:
            cur = trial
    if cur:
        out.append(cur)
    res = []
    for k, idx in enumerate(out):
        t, d = cost([photos[i] for i in idx])
        res.append({'index': k, 'first': idx[0], 'last': idx[-1], 'photos': len(idx), 'seconds': round(t), 'distance': round(d)})
    return res


def coverage(site: Polygon, photos: list[dict], cam, back) -> dict:
    """How many straight-down photos see each part of the site; parts seen by fewer than MIN_VIEWS are gaps."""
    nadir = [p for p in photos if p['pitch'] == -90]
    if not nadir:
        return {'minViews': MIN_VIEWS, 'coveredPct': None, 'gaps': None}
    x0, y0, x1, y1 = site.bounds
    cell = max(0.5, math.sqrt(site.area / 200_000))
    cols, rows = max(1, math.ceil((x1 - x0) / cell)), max(1, math.ceil((y1 - y0) / cell))
    tf = from_origin(x0, y1, cell, cell)
    shapes = []
    for p in nadir:
        fw, fh = cam.footprint(p['agl'])
        r = affinity.rotate(box(p['x'] - fw / 2, p['y'] - fh / 2, p['x'] + fw / 2, p['y'] + fh / 2), -p['heading'], origin=(p['x'], p['y']))
        shapes.append((r, 1))
    count = rfeatures.rasterize(shapes, out_shape=(rows, cols), transform=tf, merge_alg=rfeatures.MergeAlg.add, dtype='int32')
    inside = rfeatures.rasterize([(site, 1)], out_shape=(rows, cols), transform=tf, dtype='uint8').astype(bool)
    if not inside.any():
        return {'minViews': MIN_VIEWS, 'coveredPct': None, 'gaps': None}
    low = inside & (count < MIN_VIEWS)
    gaps = [shape(g) for g, v in rfeatures.shapes(low.astype('uint8'), mask=low, transform=tf) if v == 1]
    gap = unary_union(gaps).simplify(cell) if gaps else None
    return {'minViews': MIN_VIEWS, 'coveredPct': round(100 * (1 - low.sum() / inside.sum()), 1),
            'medianViews': int(np.median(count[inside])),
            'gaps': mapping(shp_transform(back, gap)) if gap is not None and not gap.is_empty else None}


def compare(boundary: dict, objective: str, drone: Drone, **kw) -> list[dict]:
    """Three options for the same site: faster (coarser pixels), the recommendation, finer detail."""
    chosen = kw.pop('gsd_cm', None)
    rec = chosen or OBJECTIVES[objective]['gsd'] * 100
    out = []
    for label, f in (('faster', 1.5), ('recommended', 1.0), ('finer', 0.7)):
        p = plan(boundary, objective, drone, gsd_cm=None if f == 1.0 and not chosen else rec * f, **kw)
        out.append({'option': label, 'settings': p['settings'], 'stats': p['stats'], 'coveredPct': p['coverage']['coveredPct'],
                    'warnings': p['warnings']})
    return out


def repeat(previous: dict) -> dict:
    """Repeat survey: the same heights, lines and photo positions as an approved mission, for change detection."""
    keep = {k: previous[k] for k in previous if k not in ('id', 'status', 'approvedBy', 'approvedAt', 'checks', 'permit')}
    keep['objective'] = 'repeat'
    keep['repeatOf'] = previous.get('id')
    keep['reasons'] = [_r('repeat.same_as', 'pattern', id=previous.get('id'))] + previous.get('reasons', [])
    return keep
