"""Photo quality after a flight: each photo's sharpness, exposure, GPS tag, height and camera angle, then the set as a
whole against the approved mission (how many, which planned photos are missing, how much of the site is covered).

Measurements (image processing, no machine learning):
  sharpness  variance of the Laplacian on a 1024-px grey copy (Pech-Pacheco et al. 2000). It depends on the scene,
             so a photo is called blurred when it is far below the set's own median (under 35 %), or under an
             absolute floor when the set is too small to compare.
  exposure   share of nearly white (>= 250) and nearly black (<= 5) pixels: blown or crushed photos lose detail.
  position   EXIF GPS; DJI photos also carry the height above take-off, the camera angle and the heading (XMP).
Photos taken outside SOLGUARD work too: without a mission, the set is checked against the site boundary only.
"""
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image
from shapely.geometry import Point, shape
from shapely.ops import transform as T

from . import planner
from heatsim.fileio import save_json

BLUR_REL, BLUR_ABS = 0.35, 40.0
OVER, UNDER = 0.08, 0.25
SKIP = {'gps.json', 'quality.json', 'kind'}


def _xmp(path: Path) -> dict:
    head = path.read_bytes()[:400_000]
    out = {}
    for k in ('RelativeAltitude', 'GimbalPitchDegree', 'FlightYawDegree', 'GimbalYawDegree'):
        m = re.search(rb'drone-dji:' + k.encode() + rb'(?:="|>)\s*([+-]?[\d.]+)', head)
        if m:
            out[k] = float(m.group(1))
    return out


def measure(path: Path) -> dict:
    """One photo: sharpness, exposure, GPS, height, camera angle, time, lens."""
    import cv2
    im = Image.open(path)
    exif = im.getexif()
    sub = exif.get_ifd(0x8769)
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    w, h = im.size
    im.draft('L', (1024, 1024))
    g = np.asarray(im.convert('L').resize((1024, max(1, round(1024 * h / w)))), dtype=np.uint8)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    over, under = float((g >= 250).mean()), float((g <= 5).mean())
    try:
        dms = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        lat, lon = dms(gps[2]) * (-1 if gps.get(1) == 'S' else 1), dms(gps[4]) * (-1 if gps.get(3) == 'W' else 1)
        ll = [round(lat, 7), round(lon, 7)] if lat or lon else None
    except Exception:
        ll = None
    x = _xmp(path)
    f35 = sub.get(41989)
    return {'name': path.name, 'size': [w, h], 'sharpness': round(sharp, 1), 'over': round(over, 4), 'under': round(under, 4),
            'brightness': round(float(g.mean()), 1), 'gps': ll, 'relAlt': x.get('RelativeAltitude'),
            'pitch': x.get('GimbalPitchDegree'), 'yaw': x.get('GimbalYawDegree', x.get('FlightYawDegree')),
            'time': sub.get(36867), 'f35': float(f35) if f35 else None, 'camera': (exif.get(272) or '').strip() or None}


def photo_files(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.is_file() and p.name not in SKIP and p.suffix.lower() in ('.jpg', '.jpeg', '.tif', '.tiff'))


def assess(d: Path, mission: dict | None = None, boundary: dict | None = None) -> dict:
    """The upload folder `d` (photos left out sit in d/left_out): every photo measured (cached), then the set."""
    cache_f = d / 'quality.json'
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    files = photo_files(d)
    out = []
    for p in files:
        key = f'{p.name}:{p.stat().st_size}'
        if key not in cache:
            try:
                cache[key] = measure(p)
            except Exception as e:   # a damaged file is reported, not a crash
                cache[key] = {'name': p.name, 'error': str(e)[:120]}
        out.append(cache[key])
    save_json(cache_f, cache)
    left_out = sorted(p.name for p in photo_files(d / 'left_out')) if (d / 'left_out').is_dir() else []

    ok = [p for p in out if 'error' not in p]
    med = float(np.median([p['sharpness'] for p in ok])) if ok else 0.0
    rel = len(ok) >= 8
    for p in out:
        flags = []
        if 'error' in p:
            flags.append('unreadable')
        else:
            if (rel and p['sharpness'] < BLUR_REL * med) or (not rel and p['sharpness'] < BLUR_ABS):
                flags.append('blurred')
            if p['over'] > OVER:
                flags.append('overexposed')
            if p['under'] > UNDER:
                flags.append('underexposed')
            if not p['gps']:
                flags.append('no_gps')
        p['flags'] = flags

    site = shape((mission or {}).get('boundary') or (boundary or {}).get('geometry', boundary)) if (mission or boundary) else None
    summary = {'photos': len(out), 'leftOut': len(left_out), 'withGps': sum(1 for p in ok if p['gps']),
               'blurred': sum('blurred' in p['flags'] for p in out), 'exposure': sum(any(f in p['flags'] for f in ('overexposed', 'underexposed')) for p in out),
               'unreadable': sum('unreadable' in p['flags'] for p in out), 'medianSharpness': round(med, 1)}
    if site is not None:
        fwd, back = planner._local(site)
        site_m = T(fwd, site)
        inside = [p for p in ok if p['gps'] and site_m.buffer(60).contains(Point(fwd(p['gps'][1], p['gps'][0])))]
        summary['nearSite'] = len(inside)
    missing, cov = [], None
    if mission:
        gap = max(5.0, 0.6 * mission['settings']['photoGap'])
        got = [fwd(p['gps'][1], p['gps'][0]) for p in ok if p['gps'] and 'blurred' not in p['flags']]
        arr = np.array(got) if got else np.empty((0, 2))
        for i, ph in enumerate(mission['photos']):
            x, y = fwd(ph['lon'], ph['lat'])
            if not len(arr) or float(np.min(np.hypot(arr[:, 0] - x, arr[:, 1] - y))) > gap:
                missing.append({'n': i, 'lon': ph['lon'], 'lat': ph['lat'], 'pitch': ph['pitch']})
        summary['planned'] = len(mission['photos'])
        summary['missing'] = len(missing)
        cov = _coverage(site_m, ok, mission, fwd, back)
    return {'summary': summary, 'photos': out, 'leftOut': left_out, 'missing': missing, 'coverage': cov}


def _coverage(site_m, photos: list[dict], mission: dict, fwd, back) -> dict | None:
    """Site covered by the sharp straight-down photos actually taken, with the mission's camera and height."""
    from .drones import DRONES
    drone = DRONES.get(mission['drone'])
    if drone is None:
        return None
    h = mission['settings']['heightM']
    pts = []
    for p in photos:
        if not p['gps'] or 'blurred' in p['flags'] or (p['pitch'] is not None and p['pitch'] > -75):
            continue
        x, y = fwd(p['gps'][1], p['gps'][0])
        agl = p['relAlt'] if p['relAlt'] and p['relAlt'] > 5 else h
        heading = p['yaw'] if p['yaw'] is not None else None
        pts.append({'x': x, 'y': y, 'agl': agl, 'heading': heading if heading is not None else 0.0, 'pitch': -90, 'round': heading is None})
    if not pts:
        return {'minViews': planner.MIN_VIEWS, 'coveredPct': 0.0, 'gaps': None}
    cam = _Inner(drone.camera) if any(p['round'] for p in pts) else drone.camera
    return planner.coverage(site_m, pts, cam, back)


class _Inner:
    """Heading unknown: only the square inside the circle that every orientation of the photo covers."""
    def __init__(self, cam):
        self.side = min(cam.footprint(1.0)) / math.sqrt(2)

    def footprint(self, agl: float) -> tuple[float, float]:
        return self.side * agl, self.side * agl


def leave_out(d: Path, names: list[str], back: bool = False):
    """Move photos out of (or back into) the set sent to WebODM; the GPS list follows."""
    lo = d / 'left_out'
    lo.mkdir(exist_ok=True)
    gps_f = d / 'gps.json'
    gps = json.loads(gps_f.read_text()) if gps_f.exists() else {}
    held = json.loads((lo / 'gps.json').read_text()) if (lo / 'gps.json').exists() else {}
    for n in names:
        n = Path(n).name
        src, dst = (lo / n, d / n) if back else (d / n, lo / n)
        if src.is_file():
            src.replace(dst)
            if back:
                gps[n] = held.pop(n, None)
            else:
                held[n] = gps.pop(n, None)
    save_json(gps_f, gps)
    save_json((lo / 'gps.json'), held)
