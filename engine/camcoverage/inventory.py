"""Existing-camera inventory of a site: cameras already installed, from three sources
  manual      placed by the supervisor on the map / 3D model ("Add existing camera")
  detected    found in drone photos by the detector (detect.py): a CANDIDATE until the supervisor confirms it
  calibrated  auto-calibrated site cameras of Agent 1 (workload/cameras.json, method 'auto'): position, direction and
              lens come from the calibrated pose
Existing cameras are fixed assets: the optimizer may keep them, leave them out, or re-aim them only inside the
mechanical limits entered here. Unknown values stay unknown (None) and the record is flagged for verification; a
camera whose position, lens or orientation is unknown is NOT simulated (it is listed, with what is missing).

File: <analysis>/coverage/inventory.json  {"cameras": [record, ...]}
"""
import json
import math
import time
from pathlib import Path

import numpy as np

from heatsim.fileio import save_json

TYPES = ('fixed', 'ptz', 'panoramic')
ADJUST = ('no', 'bracket', 'motorized')   # bracket: re-aimed by hand by a technician; motorized: PTZ
YN = ('yes', 'no')
FIELDS = {  # field -> (kind, needed to simulate the camera)
    'lat': ('float', True), 'lon': ('float', True), 'heightM': ('float', True),
    'type': ('enum', False), 'widthPx': ('int', True), 'heightPx': ('int', False), 'hfov': ('float', True), 'vfov': ('float', False),
    'zoom': ('float', False), 'pan': ('float', False), 'tilt': ('float', False), 'adjustable': ('enum', False),
    'panMin': ('float', False), 'panMax': ('float', False), 'tiltMin': ('float', False), 'tiltMax': ('float', False),
    'nightVision': ('enum', False), 'power': ('enum', False), 'network': ('enum', False),
}
LABEL = {'lat': 'position', 'lon': 'position', 'heightM': 'mounting height', 'type': 'camera type', 'widthPx': 'resolution',
         'heightPx': 'resolution', 'hfov': 'horizontal field of view', 'vfov': 'vertical field of view', 'zoom': 'optical zoom',
         'pan': 'orientation (pan)', 'tilt': 'orientation (tilt)', 'adjustable': 'adjustability', 'panMin': 'pan limits',
         'panMax': 'pan limits', 'tiltMin': 'tilt limits', 'tiltMax': 'tilt limits', 'nightVision': 'night vision',
         'power': 'power', 'network': 'network'}


def path(folder: Path) -> Path:
    return Path(folder) / 'coverage' / 'inventory.json'


def _raw(folder: Path) -> list[dict]:
    p = path(folder)
    return json.loads(p.read_text()).get('cameras', []) if p.exists() else []


def _clean(rec: dict) -> dict:
    out = {}
    for k, (kind, _) in FIELDS.items():
        v = rec.get(k)
        if v in ('', 'unknown'):
            v = None
        if v is not None:
            if kind == 'float':
                v = float(v)
                if not math.isfinite(v):
                    raise ValueError(f'{k}: not a number')
            elif kind == 'int':
                v = int(v)
            elif k == 'type' and v not in TYPES or k == 'adjustable' and v not in ADJUST or k in ('nightVision', 'power', 'network') and v not in YN:
                raise ValueError(f'{k}: {v!r} is not one of the allowed values')
        out[k] = v
    for k, lo, hi in (('lat', -90, 90), ('lon', -180, 180), ('heightM', 0.3, 120), ('hfov', 1, 360), ('vfov', 1, 180),
                      ('widthPx', 160, 20000), ('heightPx', 120, 20000), ('zoom', 1, 60), ('tilt', -30, 90), ('tiltMin', -30, 90), ('tiltMax', -30, 90)):
        if out.get(k) is not None and not lo <= out[k] <= hi:
            raise ValueError(f'{LABEL[k]}: {out[k]} is outside {lo}..{hi}')
    for k in ('pan', 'panMin', 'panMax'):
        if out.get(k) is not None:
            out[k] = out[k] % 360
    out['constraints'] = str(rec.get('constraints') or '')[:500]
    out['name'] = str(rec.get('name') or '')[:80]
    return out


def lens_of(c: dict) -> dict | None:
    """The camera as the visibility model needs it, or None when the resolution or field of view is unknown.
    A missing vertical FOV is DERIVED from the horizontal FOV and the image aspect (pinhole), never assumed."""
    if c.get('widthPx') is None or c.get('hfov') is None:
        return None
    vfov = c.get('vfov')
    if vfov is None:
        if c.get('heightPx') is None:
            return None
        if c['hfov'] >= 179:
            return None
        vfov = math.degrees(2 * math.atan(math.tan(math.radians(c['hfov']) / 2) * c['heightPx'] / c['widthPx']))
    pano = c.get('type') == 'panoramic' or c['hfov'] >= 150
    return {'key': f"existing-{c['id']}", 'type': c.get('type') or 'fixed', 'name': f"{c['id']} (existing)", 'width_px': int(c['widthPx']),
            'height_px': int(c.get('heightPx') or round(c['widthPx'] * 9 / 16)), 'hfov': float(c['hfov']), 'vfov': round(float(vfov), 2),
            'price': 0, **({'projection': 'cylindrical'} if pano else {}), **({'zoom': c['zoom']} if c.get('zoom') else {})}


def check(c: dict) -> dict:
    """What is missing: `missing` (all unknown fields, by label) and `blocking` (what stops the simulation)."""
    skip = ('panMin', 'panMax', 'tiltMin', 'tiltMax', 'heightPx', 'vfov', 'zoom') + (('heightM',) if c.get('zAbs') is not None else ())
    miss = sorted({LABEL[k] for k in FIELDS if c.get(k) is None and k not in skip})
    if c.get('vfov') is None and c.get('heightPx') is None:
        miss.append('vertical field of view')
    if c.get('type') == 'ptz' and c.get('zoom') is None:
        miss.append('optical zoom')
    adj = c.get('adjustable')
    if adj in ('bracket', 'motorized') and any(c.get(k) is None for k in ('panMin', 'panMax', 'tiltMin', 'tiltMax')):
        miss.append('pan / tilt limits')
    block = []
    if c.get('lat') is None or c.get('lon') is None:
        block.append('position')
    if c.get('heightM') is None and c.get('zAbs') is None:
        block.append('mounting height')
    if lens_of(c) is None:
        block.append('resolution and field of view')
    fixed_dir = adj in (None, 'no')
    if (c.get('pan') is None or c.get('tilt') is None) and (fixed_dir or 'pan / tilt limits' in miss):
        block.append('orientation (pan and tilt)' if fixed_dir else 'pan / tilt limits')
    if adj in ('bracket', 'motorized') and 'pan / tilt limits' in miss and 'pan / tilt limits' not in block:
        block.append('pan / tilt limits')
    miss = sorted(set(miss) | set(block))
    return {'missing': miss, 'blocking': block, 'verification': 'complete' if not miss else 'needs verification', 'simulated': not block}


def _calibrated(folder: Path) -> list[dict]:
    """Agent 1's auto-calibrated cameras as inventory records (site CRS -> lon/lat)."""
    p = Path(folder) / 'workload' / 'cameras.json'
    cams = json.loads(p.read_text()) if p.exists() else {}
    if not cams:
        return []
    scene = Path(folder) / 'workload' / 'scene_points.npz'
    origin = np.load(scene, allow_pickle=False)['origin'] if scene.exists() else np.zeros(3)
    crs = _site_crs(folder)
    out = []
    for cid, c in cams.items():
        if c.get('method') != 'auto' or 'pose' not in c or crs is None:
            continue
        from pyproj import Transformer
        from .visibility import pan_tilt
        pose = c['pose']
        R, t, K = np.array(pose['R'], float), np.array(pose['t'], float), np.array(pose['K'], float)
        C = -R.T @ t + origin
        w, h = (c.get('size') or pose.get('size') or [1920, 1080])[:2]
        lon, lat = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform(C[0], C[1])
        pan, tilt = pan_tilt(R[2])
        out.append({'id': f'CAL-{cid}', 'source': 'calibrated', 'status': 'confirmed', 'name': f'Agent 1 camera {cid}', 'lat': round(lat, 7), 'lon': round(lon, 7),
                    'heightM': None, 'zAbs': float(C[2]), 'type': 'fixed', 'widthPx': int(w), 'heightPx': int(h),
                    'hfov': round(float(np.degrees(2 * np.arctan(w / (2 * K[0, 0])))), 2), 'vfov': round(float(np.degrees(2 * np.arctan(h / (2 * K[1, 1])))), 2),
                    'zoom': None, 'pan': round(pan, 1), 'tilt': round(tilt, 1), 'adjustable': 'no', 'panMin': None, 'panMax': None, 'tiltMin': None,
                    'tiltMax': None, 'nightVision': None, 'power': 'yes', 'network': 'yes', 'constraints': 'calibrated from its video (Agent 1)'})
    return out


def _site_crs(folder: Path):
    import rasterio
    for p in (Path(folder) / 'model' / 'dsm.tif', Path(folder) / 'dsm.tif'):
        if p.exists():
            with rasterio.open(p) as s:
                return str(s.crs)
    return None


def load(folder: Path) -> list[dict]:
    """All records with their check, calibrated cameras included (they cannot be deleted here, only described)."""
    recs = _raw(folder)
    have = {r['id'] for r in recs}
    for c in _calibrated(folder):
        if c['id'] not in have:
            recs.append(c)
        else:  # the calibration owns position, lens and direction; the supervisor's other fields are kept
            r = next(r for r in recs if r['id'] == c['id'])
            r.update({k: c[k] for k in ('lat', 'lon', 'zAbs', 'widthPx', 'heightPx', 'hfov', 'vfov', 'pan', 'tilt')})
    return [{**r, **check(r)} for r in recs]


def _write(folder: Path, recs: list[dict]):
    path(folder).parent.mkdir(parents=True, exist_ok=True)
    keep = ('missing', 'blocking', 'verification', 'simulated')
    save_json(path(folder), {'cameras': [{k: v for k, v in r.items() if k not in keep} for r in recs]})


def _next_id(recs: list[dict]) -> str:
    n = max([int(r['id'][3:]) for r in recs if r['id'].startswith('EC-') and r['id'][3:].isdigit()] + [0])
    return f'EC-{n + 1:03d}'


def upsert(folder: Path, rec: dict, user: str | None = None) -> dict:
    """Add (no id) or change a record. status: candidate | confirmed | rejected."""
    recs = _raw(folder)
    now = time.strftime('%Y-%m-%dT%H:%M:%S')
    fields = _clean(rec)
    status = rec.get('status') or 'confirmed'
    if status not in ('candidate', 'confirmed', 'rejected'):
        raise ValueError('status: candidate, confirmed or rejected')
    if rec.get('id'):
        cur = next((r for r in recs if r['id'] == rec['id']), None)
        if cur is None:
            if not str(rec['id']).startswith('CAL-'):
                raise KeyError(rec['id'])
            cur = next((c for c in _calibrated(folder) if c['id'] == rec['id']), None)
            if cur is None:
                raise KeyError(rec['id'])
            recs.append(cur)
        if cur.get('source') == 'calibrated':  # position / lens / direction come from the calibration
            for k in ('lat', 'lon', 'widthPx', 'heightPx', 'hfov', 'vfov', 'pan', 'tilt'):
                fields[k] = cur.get(k)
        cur.update(fields)
        cur.update({'status': status, 'updatedAt': now, 'updatedBy': user})
        if status == 'confirmed' and cur.get('source') == 'detected':
            cur['confirmedAt'] = now
        out = cur
    else:
        out = {'id': _next_id(recs), 'source': rec.get('source') or 'manual', 'status': status, **fields,
               'createdAt': now, 'createdBy': user, 'detection': rec.get('detection')}
        recs.append(out)
    _write(folder, recs)
    return {**out, **check(out)}


def remove(folder: Path, cid: str) -> bool:
    recs = _raw(folder)
    left = [r for r in recs if r['id'] != cid]
    if len(left) == len(recs):
        return False
    _write(folder, left)
    return True


def add_candidates(folder: Path, cands: list[dict]) -> list[dict]:
    """Detections from photos -> candidate records (merged with an existing candidate or camera within 3 m)."""
    recs = _raw(folder)
    out = []
    for c in cands:
        near = None
        if c.get('lat') is not None:
            for r in recs:
                if r.get('lat') is None or r.get('status') == 'rejected':
                    continue
                d = math.hypot((r['lat'] - c['lat']) * 111320, (r['lon'] - c['lon']) * 111320 * math.cos(math.radians(c['lat'])))
                if d <= 3.0:
                    near = r
                    break
        if near is not None:
            det = near.get('detection') or {}
            views = det.get('views', []) + c['detection']['views']
            near['detection'] = {**det, 'views': views[:12], 'confidence': max(det.get('confidence', 0), c['detection']['confidence'])}
            out.append(near)
            continue
        rec = {'id': _next_id(recs), 'source': 'detected', 'status': 'candidate', **{k: None for k in FIELDS},
               'lat': c.get('lat'), 'lon': c.get('lon'), 'heightM': c.get('heightM'), 'constraints': '', 'name': '',
               'createdAt': time.strftime('%Y-%m-%dT%H:%M:%S'), 'detection': c['detection']}
        recs.append(rec)
        out.append(rec)
    _write(folder, recs)
    return [{**r, **check(r)} for r in out]
