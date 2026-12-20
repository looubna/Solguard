"""Existing CCTV cameras in drone photos: detection (open-vocabulary detector), then the photo ray of each detection
onto the digital twin. Every result is a CANDIDATE: the supervisor confirms or rejects it on the Camera Coverage page.
No detection never means "no camera": cameras are small (often 5-20 px from 40-100 m), seen from above, and the
detector was not trained on site cameras. Cameras the detector misses are added by hand.

Detector   OWLv2 (google/owlv2-base-patch16-ensemble, Apache-2.0), queried with text ("a security camera", ...),
           run on overlapping 960 px tiles at full resolution so small objects keep their pixels. Score threshold 0.30:
           on 21 public ground-level photos (Wikimedia Commons, 20 Nov 2026) it found the camera in 8 / 8 photos with a
           CCTV camera and, with the look-alike classes below, 0 / 13 false alarms in photos without one. On 5 nadir
           photos of the Lima site (100 m, DJI L1D-20c) it still flagged ~9 objects per photo, mostly air-conditioner
           units seen from above: zero-shot detection is NOT reliable at that height. Real site cameras were not
           available to measure what it misses.
Projection a pinhole ray from the photo position (EXIF GPS; height = terrain under the drone + DJI RelativeAltitude)
           with the gimbal yaw / pitch (DJI XMP) and the 35 mm-equivalent focal length, marched through the surface
           model until it meets it. One view gives an approximate position on the surface behind the camera; two or
           more views of the same camera are intersected (least squares) for a 3D position with its height.
           Roll is taken as 0 (the gimbal keeps the horizon level).
"""
import io
import math
import re
from pathlib import Path

import numpy as np

QUERIES = ['a security camera', 'a CCTV camera', 'a surveillance camera mounted on a wall or pole', 'a dome security camera']
# look-alikes seen from above (checked on the Lima photos: most raw hits were air-conditioner units). They are queried
# too, and a box that matches one of them better than a camera is dropped.
NOT_CAMERAS = ['an air conditioner outdoor unit', 'a ventilation fan', 'a street lamp', 'a person', 'a satellite dish',
               'a water tank', 'a loudspeaker']
MODEL = 'google/owlv2-base-patch16-ensemble'
SENSOR_DIAG_35 = 43.27  # mm, diagonal of a 35 mm film frame (definition of the 35 mm-equivalent focal length)


# ------------------------------------------------------------------ photo metadata

def _ratio(v):
    try:
        return float(v)
    except TypeError:
        return float(v[0]) / float(v[1])


def read_meta(data: bytes) -> dict:
    """GPS, altitude, gimbal angles and focal length of a drone photo. Missing values are None."""
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    W, H = im.size
    ex = im.getexif()
    gps = ex.get_ifd(0x8825) if ex else {}
    sub = ex.get_ifd(0x8769) if ex else {}

    def deg(v, ref):
        if not v:
            return None
        d = _ratio(v[0]) + _ratio(v[1]) / 60 + _ratio(v[2]) / 3600
        return -d if ref in ('S', 'W') else d
    lat, lon = deg(gps.get(2), gps.get(1)), deg(gps.get(4), gps.get(3))
    xmp = {}
    head = data[:min(len(data), 2_000_000)].decode('latin-1')
    for k, v in re.findall(r'drone-dji:(\w+)="([-+0-9.eE]+)"', head) + re.findall(r'<drone-dji:(\w+)>([-+0-9.eE]+)</drone-dji', head):
        xmp[k] = float(v)
    f35 = sub.get(0xA405)
    f = sub.get(0x920A)
    return {'width': W, 'height': H, 'lat': lat, 'lon': lon,
            'gpsAlt': _ratio(gps[6]) if gps.get(6) is not None else None,
            'relAlt': xmp.get('RelativeAltitude'), 'absAlt': xmp.get('AbsoluteAltitude'),
            'yaw': xmp.get('GimbalYawDegree', xmp.get('FlightYawDegree')), 'pitch': xmp.get('GimbalPitchDegree'),
            'roll': xmp.get('GimbalRollDegree'), 'f35': float(f35) if f35 else None, 'focalMm': _ratio(f) if f else None,
            'make': ex.get(0x010F) if ex else None, 'model': ex.get(0x0110) if ex else None}


def fx_px(meta: dict) -> float | None:
    if not meta.get('f35'):
        return None
    return meta['f35'] * math.hypot(meta['width'], meta['height']) / SENSOR_DIAG_35


# ------------------------------------------------------------------ surface model

class Surface:
    """Surface (DSM) and terrain (DTM) heights of the twin in the site CRS."""

    def __init__(self, folder: Path):
        import rasterio
        folder = Path(folder)
        m = folder / 'model'
        dsm = m / 'dsm.tif' if (m / 'dsm.tif').exists() else folder / 'dsm.tif'
        dem = m / 'dem.tif' if (m / 'dem.tif').exists() else folder / 'dtm.tif'
        with rasterio.open(dsm) as s:
            self.crs, self.tr, self.dsm = str(s.crs), s.transform, s.read(1, masked=True).filled(np.nan).astype(np.float32)
        if dem.exists():
            from rasterio.warp import Resampling, reproject
            self.dem = np.full(self.dsm.shape, np.nan, np.float32)
            with rasterio.open(dem) as s:
                reproject(rasterio.band(s, 1), self.dem, dst_transform=self.tr, dst_crs=self.crs, resampling=Resampling.bilinear, dst_nodata=np.nan)
        else:
            self.dem = np.full(self.dsm.shape, np.nanpercentile(self.dsm, 5), np.float32)
        self.dem = np.where(np.isfinite(self.dem), self.dem, np.nanmedian(self.dem))
        self.dsm = np.where(np.isfinite(self.dsm), self.dsm, self.dem)

    @classmethod
    def from_arrays(cls, crs, tr, dsm, dem):
        s = cls.__new__(cls)
        s.crs, s.tr, s.dsm, s.dem = crs, tr, np.asarray(dsm, np.float32), np.asarray(dem, np.float32)
        return s

    def _rc(self, x, y):
        inv = ~self.tr
        c, r = inv * (np.asarray(x, float), np.asarray(y, float))
        r, c = np.floor(r).astype(int), np.floor(c).astype(int)
        ok = (r >= 0) & (r < self.dsm.shape[0]) & (c >= 0) & (c < self.dsm.shape[1])
        return np.clip(r, 0, self.dsm.shape[0] - 1), np.clip(c, 0, self.dsm.shape[1] - 1), ok

    def surface(self, x, y):
        r, c, ok = self._rc(x, y)
        return np.where(ok, self.dsm[r, c], np.nan)

    def ground(self, x, y):
        r, c, ok = self._rc(x, y)
        return np.where(ok, self.dem[r, c], np.nan)


# ------------------------------------------------------------------ rays and projection

def photo_ray(meta: dict, u: float, v: float, surf: Surface):
    """(origin xyz, unit direction) in the site CRS for pixel (u, v), or (None, reason)."""
    from pyproj import Transformer
    from .visibility import axes
    if meta.get('lat') is None or meta.get('lon') is None:
        return None, 'the photo has no GPS position'
    if meta.get('yaw') is None or meta.get('pitch') is None:
        return None, 'the photo has no gimbal angles (DJI XMP)'
    fx = fx_px(meta)
    if fx is None:
        return None, 'the photo has no 35 mm-equivalent focal length'
    x, y = Transformer.from_crs('EPSG:4326', surf.crs, always_xy=True).transform(meta['lon'], meta['lat'])
    g = float(surf.ground(x, y))
    if meta.get('relAlt') is None or not math.isfinite(g):
        return None, 'the drone height above the ground is unknown (no DJI RelativeAltitude, or the photo is outside the model)'
    o = np.array([x, y, g + meta['relAlt']])
    ax = axes(meta['yaw'] % 360, -meta['pitch'])
    d = ax[0] + ((u - meta['width'] / 2) / fx) * ax[1] - ((v - meta['height'] / 2) / fx) * ax[2]
    return (o, d / np.linalg.norm(d)), None


def march(o, d, surf: Surface, step: float = 0.25, max_m: float = 600.0):
    """First point where the ray meets the surface model, or None."""
    s = np.arange(0, max_m, step)
    p = o[None, :] + s[:, None] * d[None, :]
    z = surf.surface(p[:, 0], p[:, 1])
    hit = np.flatnonzero(np.isfinite(z) & (p[:, 2] <= z))
    return p[hit[0]] if len(hit) else None


def triangulate(rays: list) -> tuple[np.ndarray, float]:
    """Least-squares point closest to several 3D lines; returns (point, RMS distance of the lines to it)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in rays:
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    x = np.linalg.solve(A, b)
    res = [np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (x - o)) for o, d in rays]
    return x, float(np.sqrt(np.mean(np.square(res))))


def _view_out(v: dict) -> dict:
    """A detection view as plain JSON (numpy arrays to lists) for the pause checkpoint."""
    r = v['ray']
    return {**v, 'ray': None if r is None else [list(map(float, r[0])), list(map(float, r[1]))],
            'hit': None if v['hit'] is None else list(map(float, v['hit']))}


def _view_in(v: dict) -> dict:
    r = v.get('ray')
    return {**v, 'ray': None if r is None else (np.array(r[0]), np.array(r[1])), 'hit': None if v.get('hit') is None else np.array(v['hit'])}


def _angle(d1, d2):
    return math.degrees(math.acos(float(np.clip(abs(np.dot(d1, d2)), -1, 1))))


# ------------------------------------------------------------------ detector

class OwlDetector:
    """OWLv2 on overlapping tiles. __call__(PIL image) -> [{'box': [x0, y0, x1, y1], 'score', 'query'}]."""

    def __init__(self, threshold: float = 0.30, tile: int = 960, overlap: int = 160, queries=QUERIES, negatives=NOT_CAMERAS):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.dev = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
        self.proc = Owlv2Processor.from_pretrained(MODEL)
        self.model = Owlv2ForObjectDetection.from_pretrained(MODEL).to(self.dev).eval()
        self.threshold, self.tile, self.overlap = threshold, tile, overlap
        self.queries, self.n_cam = list(queries) + list(negatives), len(queries)
        self.name = f'OWLv2 base (open vocabulary), threshold {threshold:g}'

    def __call__(self, im):
        import torchvision
        W, H = im.size
        T, step = self.tile, self.tile - self.overlap
        xs = list(range(0, max(W - T, 0) + 1, step)) or [0]
        ys = list(range(0, max(H - T, 0) + 1, step)) or [0]
        if xs[-1] + T < W:
            xs.append(W - T)
        if ys[-1] + T < H:
            ys.append(H - T)
        boxes, scores, labels = [], [], []
        for y0 in ys:
            for x0 in xs:
                crop = im.crop((x0, y0, min(x0 + T, W), min(y0 + T, H)))
                inp = self.proc(text=[self.queries], images=crop, return_tensors='pt').to(self.dev)
                with self.torch.no_grad():
                    out = self.model(**inp)
                side = max(crop.size)
                r = self.proc.post_process_object_detection(out, threshold=min(self.threshold, 0.15), target_sizes=self.torch.tensor([[side, side]]))[0]
                for b, s, l in zip(r['boxes'].cpu().numpy(), r['scores'].cpu().numpy(), r['labels'].cpu().numpy()):
                    if l < self.n_cam and s < self.threshold:
                        continue                      # weak camera hits are dropped; weaker look-alikes still suppress
                    b = np.clip(b, 0, [crop.size[0], crop.size[1], crop.size[0], crop.size[1]])
                    if (b[2] - b[0]) * (b[3] - b[1]) > 0.25 * T * T:  # a whole roof / building is not a camera
                        continue
                    boxes.append(b + [x0, y0, x0, y0])
                    scores.append(float(s))
                    labels.append(int(l))
        if not boxes:
            return []
        t = self.torch
        # class-agnostic suppression: where a look-alike scores higher than a camera on the same object, it wins
        keep = torchvision.ops.nms(t.tensor(np.array(boxes), dtype=t.float32), t.tensor(scores), 0.3).numpy()
        return [{'box': [round(float(v), 1) for v in boxes[i]], 'score': round(scores[i], 3), 'query': self.queries[labels[i]]}
                for i in keep if labels[i] < self.n_cam]


# ------------------------------------------------------------------ pipeline

def run(folder: Path, photos: list, detector=None, progress=lambda m: None, surf: Surface | None = None,
        start: int = 0, views: list | None = None, checkpoint=None) -> dict:
    """Detect cameras in the photos and add them to the inventory as candidates. photos: [(name, bytes or a function
    returning the bytes)] (the site's own photos are read one at a time). Returns a report.
    start/views/checkpoint: a paused search goes on from photo `start` with the views found so far; checkpoint(k, views)
    is called after each photo so a pause keeps the work done."""
    from PIL import Image
    from pyproj import Transformer
    from . import inventory
    folder = Path(folder)
    out_dir = folder / 'coverage' / 'detections'
    out_dir.mkdir(parents=True, exist_ok=True)
    surf = surf or Surface(folder)
    to_ll = Transformer.from_crs(surf.crs, 'EPSG:4326', always_xy=True)
    detector = detector or OwlDetector()
    views = [_view_in(v) for v in views or []]
    report = {'photos': len(photos), 'detections': len(views), 'unplaced': 0, 'notes': [], 'detector': getattr(detector, 'name', 'custom')}
    stamp = re.sub(r'\D', '', __import__('time').strftime('%Y%m%d%H%M%S'))
    for k, (name, data) in enumerate(photos):
        if k < start:
            continue
        if checkpoint and k > start:
            checkpoint(k, [_view_out(v) for v in views])
        progress(f'looking for cameras in photo {k + 1} of {len(photos)}')
        try:
            data = data() if callable(data) else data
            meta = read_meta(data)
            im = Image.open(io.BytesIO(data)).convert('RGB')
        except Exception as e:  # noqa: BLE001 - a broken file is reported, the others go on
            report['notes'].append(f'{name}: not readable ({e})')
            continue
        for j, det in enumerate(detector(im)):
            x0, y0, x1, y1 = det['box']
            u, v = (x0 + x1) / 2, (y0 + y1) / 2
            pad = max(24, 1.5 * max(x1 - x0, y1 - y0))
            crop = im.crop((max(0, u - pad), max(0, v - pad), min(im.width, u + pad), min(im.height, v + pad)))
            crop.thumbnail((256, 256))
            cname = f'{stamp}-{k:03d}-{j:02d}.jpg'
            crop.save(out_dir / cname, quality=88)
            ray, why = photo_ray(meta, u, v, surf)
            hit = march(*ray, surf) if ray else None
            views.append({'photo': name, 'box': det['box'], 'confidence': det['score'], 'query': det['query'], 'crop': cname,
                          'ray': ray, 'hit': hit, 'why': why or (None if hit is not None else 'the ray leaves the 3D model')})
            report['detections'] += 1
    # group views of the same camera (surface hits within 6 m), then intersect the rays of a group
    groups, used = [], set()
    for i, a in enumerate(views):
        if i in used:
            continue
        used.add(i)
        g = [a]
        if a['hit'] is not None:
            for j in range(i + 1, len(views)):
                b = views[j]
                if j not in used and b['hit'] is not None and b['photo'] != a['photo'] and np.linalg.norm(b['hit'][:2] - a['hit'][:2]) <= 6.0:
                    used.add(j)
                    g.append(b)
        groups.append(g)
    cands = []
    for g in groups:
        rays = [v['ray'] for v in g if v['ray'] is not None]
        method, err, xyz = None, None, None
        if len(rays) >= 2 and max(_angle(rays[0][1], r[1]) for r in rays[1:]) >= 5:
            xyz, err = triangulate(rays)
            method = f'{len(rays)} photos intersected'
            if err > 2.0:
                xyz, method = None, None
        if xyz is None and g[0]['hit'] is not None:
            xyz, method = g[0]['hit'], 'one photo: point on the surface behind the camera'
        lat = lon = h = None
        if xyz is not None:
            lon, lat = to_ll.transform(xyz[0], xyz[1])
            ground = float(surf.ground(xyz[0], xyz[1]))
            h = round(float(xyz[2] - ground), 1) if method and 'intersected' in method else None
            if h is not None and not 0.3 <= h <= 120:
                h = None
        else:
            report['unplaced'] += 1
        cands.append({'lat': None if lat is None else round(lat, 7), 'lon': None if lon is None else round(lon, 7), 'heightM': h,
                      'detection': {'confidence': max(v['confidence'] for v in g), 'method': method, 'errorM': None if err is None else round(err, 2),
                                    'note': None if xyz is not None else g[0]['why'],
                                    'views': [{'photo': v['photo'], 'box': v['box'], 'confidence': v['confidence'], 'query': v['query'], 'crop': v['crop']} for v in g]}})
    added = inventory.add_candidates(folder, cands)
    report['candidates'] = len(added)
    if report['detections'] == 0:
        report['notes'].append('No camera detected. This does not mean the site has none: add the cameras you know of by hand.')
    return report
