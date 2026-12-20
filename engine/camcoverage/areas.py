"""Site work areas (excavation, material storage, loading/unloading, construction work, access roads), found in the
drone survey of the site and confirmed by the supervisor. They feed the camera plan as priority zones.

Who does what
  image model  OWLv2 (open vocabulary, runs locally) reads the orthophoto and proposes boxes for each kind of area
  3D model     every proposal is checked against the drone 3D model and the surface material map, which also give
               its outline: an excavation lies below the ground around it, a material pile stands 0.3-4 m above the
               ground and is not a roof, a truck is 1.5-4.5 m high on open ground, an access road is a long flat strip
               of bare soil, a construction area is bare soil or site sheeting rather than finished roofs. A proposal
               the 3D model contradicts is dropped. The 3D model alone also finds pits and dirt tracks the image model
               missed (marked as such).
  supervisor   every area is a CANDIDATE until confirmed; it can be corrected (type, outline) or rejected, and areas
               can be drawn by hand.
Only areas inside the site outline count. Nothing here is certain: a missed area is not proof there is none.

File: <analysis>/coverage/areas.json  {"areas": [record, ...], "search": {...last search report...}}
"""
import json
import math
import time
from pathlib import Path

import numpy as np

from heatsim.fileio import save_json

TYPES = ('excavation', 'storage', 'loading', 'work', 'road')
LABEL = {'excavation': 'Excavation', 'storage': 'Material storage', 'loading': 'Loading and unloading',
         'work': 'Construction work area', 'road': 'Access road'}
DEFAULT_PRIORITY = {'excavation': 'high', 'loading': 'high', 'work': 'medium', 'storage': 'medium', 'road': 'medium'}
STATUS = ('candidate', 'confirmed', 'rejected')

QUERIES = {
    'excavation': ['an excavation pit', 'a dug trench in the ground', 'excavated bare earth'],
    'storage': ['a pile of construction materials', 'stacked steel bars', 'stacked pallets and building materials', 'a pile of sand or gravel'],
    'loading': ['a dump truck', 'a truck parked at a construction site', 'a concrete mixer truck'],
    'work': ['a building under construction', 'concrete formwork', 'a construction site with scaffolding'],
    'road': ['a dirt road', 'an unpaved track for trucks'],
}
# look-alikes: a box that matches one of these better is dropped (checked on the Lima survey: streets, parking, roofs)
NEGATIVES = ['a finished building roof', 'a park with trees and grass', 'a paved city street with cars', 'a parking lot with cars']
RES = 0.25          # m per pixel of the working grid
THRESHOLD = 0.20    # image-model score to keep a proposal (low on purpose: the 3D check removes most false ones)
MIN_M2 = {'excavation': 15, 'storage': 12, 'loading': 25, 'work': 80, 'road': 60}
MAT_SOIL, MAT_METAL, MAT_ROOF, MAT_PLYWOOD = 3, 4, 5, 11   # heatsim/materials.py class ids


def path(folder: Path) -> Path:
    return Path(folder) / 'coverage' / 'areas.json'


def _raw(folder: Path) -> dict:
    p = path(folder)
    return json.loads(p.read_text()) if p.exists() else {'areas': []}


def load(folder: Path) -> list[dict]:
    return _raw(folder).get('areas') or []


def last_search(folder: Path) -> dict | None:
    return _raw(folder).get('search')


def _write(folder: Path, areas: list[dict], search: dict | None = None):
    d = _raw(folder)
    d['areas'] = areas
    if search is not None:
        d['search'] = search
    path(folder).parent.mkdir(parents=True, exist_ok=True)
    save_json(path(folder), d)


def _next_id(areas: list[dict]) -> str:
    n = max([int(a['id'][1:]) for a in areas if a.get('id', '').startswith('A') and a['id'][1:].isdigit()] or [0])
    return f'A{n + 1:02d}'


def upsert(folder: Path, rec: dict, user: str | None = None) -> dict:
    """Add or change an area (a drawn one, or a candidate confirmed / corrected / rejected)."""
    if rec.get('type') not in TYPES:
        raise ValueError(f"type: one of {', '.join(TYPES)}")
    if rec.get('status', 'confirmed') not in STATUS:
        raise ValueError('status: candidate, confirmed or rejected')
    g = rec.get('geometry') or {}
    if g.get('type') != 'Polygon' or not g.get('coordinates'):
        raise ValueError('geometry: a polygon')
    areas = load(folder)
    old = next((a for a in areas if a['id'] == rec.get('id')), None)
    out = {**(old or {'source': 'manual', 'id': _next_id(areas)}), 'type': rec['type'], 'status': rec.get('status', 'confirmed'),
           'geometry': g, 'areaM2': _area_m2(g), 'updated': time.strftime('%Y-%m-%dT%H:%M:%S'), 'by': user}
    areas = [out if a['id'] == out['id'] else a for a in areas] if old else [*areas, out]
    _write(folder, areas)
    return out


def remove(folder: Path, aid: str) -> bool:
    areas = load(folder)
    keep = [a for a in areas if a['id'] != aid]
    _write(folder, keep)
    return len(keep) < len(areas)


def confirmed(folder: Path) -> list[dict]:
    return [a for a in load(folder) if a.get('status') == 'confirmed']


def _area_m2(g: dict) -> float:
    from pyproj import Geod
    from shapely.geometry import shape
    return round(abs(Geod(ellps='WGS84').geometry_area_perimeter(shape(g))[0]), 1)


# ------------------------------------------------------------------ the search

class Grid:  # noqa: D101
    """The site's rasters on one 0.25 m grid (orthophoto RGB, surface, ground, object height, materials, site mask)."""

    def __init__(self, folder: Path):
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.features import geometry_mask
        from rasterio.transform import from_origin
        from rasterio.warp import reproject
        from shapely.geometry import shape, mapping
        from shapely.ops import transform as stx
        from pyproj import Transformer
        f = Path(folder)
        with rasterio.open(f / 'dsm.tif') as s:
            b, self.crs = s.bounds, s.crs
        self.transform = from_origin(b.left, b.top, RES, RES)
        self.shape = (int(round((b.top - b.bottom) / RES)), int(round((b.right - b.left) / RES)))

        def read(name, bands=1, how=Resampling.average, nodata=None):
            with rasterio.open(f / name) as s:
                out = np.full((bands, *self.shape), np.nan if nodata is None else nodata, np.float32)
                for i in range(bands):
                    reproject(rasterio.band(s, i + 1), out[i], dst_transform=self.transform, dst_crs=self.crs,
                              resampling=how, dst_nodata=np.nan if nodata is None else nodata)
                return out if bands > 1 else out[0]
        self.rgb = np.ascontiguousarray(np.moveaxis(np.nan_to_num(read('ortho.tif', 3), nan=0), 0, -1)).astype(np.uint8)
        self.dsm = read('dsm.tif')
        self.dtm = read('dtm.tif') if (f / 'dtm.tif').exists() else self.dsm.copy()
        self.dsm[self.dsm < -1000] = np.nan
        self.dtm[self.dtm < -1000] = np.nan
        self.ndsm = read('ndsm.tif') if (f / 'ndsm.tif').exists() else self.dsm - self.dtm
        self.ndsm[(self.ndsm < -100) | (self.ndsm > 500)] = np.nan
        self.mat = read('materials.tif', how=Resampling.mode, nodata=0).astype(np.uint8) if (f / 'materials.tif').exists() else np.zeros(self.shape, np.uint8)
        bnd = json.loads((f / 'boundary.geojson').read_text())
        g = bnd.get('geometry', bnd)
        to = Transformer.from_crs('EPSG:4326', self.crs, always_xy=True)
        self.site = stx(lambda x, y, z=None: to.transform(x, y), shape(g))
        self.inside = ~geometry_mask([mapping(self.site)], self.shape, self.transform)
        self.to_ll = Transformer.from_crs(self.crs, 'EPSG:4326', always_xy=True)
        self.bare = ((self.mat == MAT_SOIL) | _brown(self.rgb)) & (self.mat != MAT_ROOF) & (self.mat != 6) & (self.mat != 7)
        self.sheet = _tarp(self.rgb) | (self.mat == MAT_PLYWOOD) | (self.mat == MAT_METAL)

    def window(self, pad_m: float = 15.0):
        """Rows/cols of the site outline (plus a margin): the image model reads only this part."""
        r, c = np.nonzero(self.inside)
        p = int(pad_m / RES)
        return max(r.min() - p, 0), min(r.max() + p, self.shape[0]), max(c.min() - p, 0), min(c.max() + p, self.shape[1])


def _ring(box, shape, grow=0.5):
    r0, c0, r1, c1 = box
    dr, dc = max(int((r1 - r0) * grow), 8), max(int((c1 - c0) * grow), 8)
    R0, C0, R1, C1 = max(r0 - dr, 0), max(c0 - dc, 0), min(r1 + dr, shape[0]), min(c1 + dc, shape[1])
    m = np.zeros(shape, bool)
    m[R0:R1, C0:C1] = True
    m[r0:r1, c0:c1] = False
    return m


def _tarp(rgb):
    """Site sheeting and safety nets: strongly saturated blue / teal / green-blue, rare on finished surfaces here."""
    x = rgb.astype(np.float32) / 255
    mx, mn = x.max(-1), x.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    blue = (x[..., 2] >= x[..., 0] + 0.12) & (sat >= 0.35) & (mx >= 0.35)
    return blue


def _brown(rgb):
    """Bare earth by colour: a warm brown-yellow tint (the material map often calls pale soil concrete)."""
    x = rgb.astype(np.float32) / 255
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    return (r >= g) & (g >= b) & (r - b >= 0.07) & (sat >= 0.12) & (mx >= 0.30) & (mx <= 0.85)


def check(grid: Grid, kind: str, box) -> tuple[np.ndarray | None, dict | str]:
    """The 3D-model check of one proposal: (outline mask, {'code', 'v'}: what was found) or (None, why it was dropped).
    Codes: below (m below the ground around), pile (m high), vehicle, strip (of bare soil), sheeting (% bare soil or
    sheeting). method of a found area: image (image model, checked in 3D), 3d (3D model and colours only), both."""
    r0, c0, r1, c1 = box
    sub = np.zeros(grid.shape, bool)
    sub[r0:r1, c0:c1] = True
    sub &= grid.inside
    n = sub.sum()
    if n < 16:
        return None, 'outside the site'
    nd, mat = grid.ndsm, grid.mat
    if kind == 'excavation':
        ring = _ring(box, grid.shape) & (nd < 0.5)
        if ring.sum() < 20:
            return None, 'no open ground around it to compare with'
        ref = np.nanmedian(grid.dtm[ring])
        low = sub & (grid.dtm < ref - 1.0) & (nd < 0.5)
        if low.sum() < 0.12 * n:
            return None, 'not lower than the ground around it'
        return low, {'code': 'below', 'v': round(float(ref - np.nanmedian(grid.dtm[low])), 1)}
    if kind == 'storage':
        pile = sub & (nd >= 0.3) & (nd <= 4.0) & (mat != MAT_ROOF)
        if pile.sum() < 0.10 * n:
            return None, 'no low pile on the ground (roof or flat ground)'
        return pile, {'code': 'pile', 'v': round(float(np.nanmedian(nd[pile])), 1)}
    if kind == 'loading':
        truck = sub & (nd >= 1.5) & (nd <= 4.5) & (mat != MAT_ROOF)
        if truck.sum() < 0.15 * n:
            return None, 'no vehicle-sized object on open ground'
        ring = _ring(box, grid.shape, 1.0) & grid.inside & (nd < 0.3)
        if ring.sum() and (mat[ring] == 2).mean() > 0.5:
            return None, 'on an asphalt road: traffic, not a loading area'
        from scipy.ndimage import binary_dilation
        return binary_dilation(sub, iterations=int(6 / RES)) & grid.inside & (nd < 4.5), {'code': 'vehicle'}
    if kind == 'road':
        flat = sub & (nd < 0.3)
        soil = flat & grid.bare
        if soil.sum() < 0.25 * n:
            return None, 'not mostly bare soil on flat ground'
        if soil.sum() * RES * RES < 30:
            return None, 'too little bare soil'
        return soil, {'code': 'strip'}
    if kind == 'work':
        roof = sub & (mat == MAT_ROOF)
        site = sub & (grid.bare | grid.sheet) & ~roof
        if roof.sum() > 0.5 * n or site.sum() < 0.20 * n:
            return None, 'mostly finished roofs or paving, little bare soil or sheeting'
        return sub & ~roof, {'code': 'sheeting', 'v': round(float(100 * site.sum() / n))}
    return None, 'unknown type'


def _strip(p) -> bool:
    """A road: a strip, possibly bent, at most 10 m wide on average (2 x area / perimeter) and at least 40 m long."""
    return p.length > 0 and 2 * p.area / p.length <= 10 and p.length / 2 >= 40


def _elongation(mask) -> float:
    r, c = np.nonzero(mask)
    if len(r) < 10:
        return 0.0
    ev = np.linalg.eigvalsh(np.cov(np.vstack([c, r])))
    return float(math.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6)))


def _polygons(grid: Grid, mask, min_m2: float):
    """Outline(s) of a mask in the site CRS: holes closed, small bits dropped, simplified to 0.5 m."""
    from rasterio.features import shapes
    from scipy.ndimage import binary_closing, binary_opening
    from shapely.geometry import shape
    rr, cc = np.nonzero(mask)
    if not len(rr):
        return []
    p = 12
    R0, R1, C0, C1 = max(rr.min() - p, 0), min(rr.max() + p + 1, grid.shape[0]), max(cc.min() - p, 0), min(cc.max() + p + 1, grid.shape[1])
    m = binary_opening(binary_closing(mask[R0:R1, C0:C1], iterations=4), iterations=2) & grid.inside[R0:R1, C0:C1]
    tr = grid.transform * grid.transform.translation(C0, R0)
    out = []
    for g, v in shapes(m.astype(np.uint8), mask=m, transform=tr):
        p = shape(g).buffer(0.5).buffer(-0.5).simplify(0.5)
        if p.area >= min_m2:
            out.append(p.intersection(grid.site))
    return [p for p in out if not p.is_empty]


def _proposals(grid: Grid, detector, progress) -> list[tuple[str, float, tuple]]:
    """Image model on the site part of the orthophoto, at 0.25 m and (for large areas) 0.5 m per pixel."""
    from PIL import Image
    r0, r1, c0, c1 = grid.window()
    im = Image.fromarray(grid.rgb[r0:r1, c0:c1])
    out = []
    for k, scale in enumerate((1, 2)):
        img = im if scale == 1 else im.resize((im.width // 2, im.height // 2))
        progress(f'reading the drone photo ({k + 1} of 2)')
        for kind, score, (x0, y0, x1, y1) in detector(img):
            out.append((kind, score, (r0 + int(y0 * scale), c0 + int(x0 * scale), r0 + int(y1 * scale), c0 + int(x1 * scale))))
    return out


class OwlAreas:
    """OWLv2 on overlapping tiles with the area queries. __call__(PIL image) -> [(kind, score, (x0, y0, x1, y1))],
    after per-kind overlap removal and look-alike suppression."""

    def __init__(self, tile: int = 960, overlap: int = 240):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        from .detect import MODEL
        self.torch = torch
        self.dev = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
        self.proc = Owlv2Processor.from_pretrained(MODEL)
        self.model = Owlv2ForObjectDetection.from_pretrained(MODEL).to(self.dev).eval()
        self.tile, self.overlap = tile, overlap
        self.q = [q for v in QUERIES.values() for q in v] + NEGATIVES
        self.kind = [k for k, v in QUERIES.items() for _ in v] + [None] * len(NEGATIVES)
        self.name = 'OWLv2 base (open vocabulary)'

    def __call__(self, im):
        import torchvision
        torch = self.torch
        W, H = im.size
        T, step = self.tile, self.tile - self.overlap
        xs = sorted({*range(0, max(W - T, 0) + 1, step), max(W - T, 0)})
        ys = sorted({*range(0, max(H - T, 0) + 1, step), max(H - T, 0)})
        hits = []
        for y0 in ys:
            for x0 in xs:
                crop = im.crop((x0, y0, min(x0 + T, W), min(y0 + T, H)))
                inp = self.proc(text=[self.q], images=crop, return_tensors='pt').to(self.dev)
                with torch.no_grad():
                    o = self.model(**inp)
                r = self.proc.post_process_object_detection(o, threshold=0.15, target_sizes=torch.tensor([[max(crop.size)] * 2]))[0]
                for b, s, l in zip(r['boxes'].cpu().numpy(), r['scores'].cpu().numpy(), r['labels'].cpu().numpy()):
                    b = np.clip(b, 0, [crop.size[0], crop.size[1], crop.size[0], crop.size[1]]) + [x0, y0, x0, y0]
                    hits.append((self.kind[l], float(s), b))
        if not hits:
            return []
        B = torch.tensor(np.array([h[2] for h in hits]), dtype=torch.float32)
        S = torch.tensor([h[1] for h in hits])
        neg = [i for i, h in enumerate(hits) if h[0] is None and h[1] >= THRESHOLD]
        out = []
        for kind in QUERIES:
            ii = [i for i, h in enumerate(hits) if h[0] == kind and h[1] >= THRESHOLD]
            if not ii:
                continue
            for j in torchvision.ops.nms(B[ii], S[ii], 0.3).tolist():
                i = ii[j]
                if neg:
                    iou = torchvision.ops.box_iou(B[[i]], B[neg])[0]
                    if any(iou[n] > 0.4 and hits[neg[n]][1] > hits[i][1] for n in range(len(neg))):
                        continue
                out.append((kind, hits[i][1], tuple(float(v) for v in hits[i][2])))
        return out


def _from_3d(grid: Grid) -> list[tuple[str, np.ndarray, str]]:
    """What the 3D model and material map show on their own: pits at least 1 m deep, long strips of bare soil."""
    from scipy.ndimage import label, median_filter
    out = []
    ground = np.where(grid.ndsm < 0.5, grid.dtm, np.nan)
    k = 8   # the ground 20 m around, computed on a 2 m grid (a 40 m median on the 0.25 m grid takes minutes)
    H, W = ground.shape
    g2 = np.nan_to_num(ground, nan=np.nanmedian(ground))[: H // k * k, : W // k * k].reshape(H // k, k, W // k, k).mean((1, 3))
    ref = np.full(ground.shape, np.nanmedian(ground), np.float32)
    ref[: H // k * k, : W // k * k] = np.kron(median_filter(g2, size=int(40 / RES / k)), np.ones((k, k)))
    pit = grid.inside & (grid.dtm < ref - 1.0) & (grid.ndsm < 0.5)
    lab, n = label(pit)
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() * RES * RES >= 30 and grid.bare[m].mean() >= 0.4:   # sunken plazas and gaps between buildings are paved
            out.append(('excavation', m, {'code': 'below', 'v': round(float(np.nanmedian(ref[m] - grid.dtm[m])), 1)}))
    soil = grid.inside & grid.bare & (grid.ndsm < 0.3)
    lab, n = label(soil)
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() * RES * RES >= 120:
            out.append(('road', m, {'code': 'strip'}))
    from scipy.ndimage import uniform_filter
    signs = (grid.bare | grid.sheet).astype(np.float32) * grid.inside
    dens = uniform_filter(signs, size=int(20 / RES))   # share of bare soil, sheeting and formwork within 10 m
    lab, n = label(grid.inside & (dens >= 0.35) & (grid.mat != MAT_ROOF))
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() * RES * RES >= 400:
            out.append(('work', m, {'code': 'sheeting', 'v': round(float(100 * dens[m].mean()))}))
    return out


def search(folder: Path, detector=None, progress=lambda m: None) -> dict:
    """Find candidate work areas and save them (earlier candidates are replaced; confirmed, rejected and drawn areas
    stay, and a new find that overlaps one of them is not added again). Returns a report."""
    from shapely.geometry import box as sbox, mapping
    from shapely.ops import transform as stx, unary_union
    t0 = time.time()
    folder = Path(folder)
    progress('reading the drone model')
    grid = Grid(folder)
    detector = detector or OwlAreas()
    props = _proposals(grid, detector, progress)
    progress(f'checking {len(props)} proposals against the 3D model')
    found: dict[str, list] = {k: [] for k in TYPES}   # kind -> [(polygon, score, why, method)]
    dropped = 0
    for kind, score, box in sorted(props, key=lambda p: -p[1]):
        mask, why = check(grid, kind, box)
        if mask is None:
            dropped += 1
            continue
        for p in _polygons(grid, mask, MIN_M2[kind]):
            if kind != 'road' or _strip(p):
                found[kind].append((p, score, why, 'image'))
    for kind, mask, why in _from_3d(grid):
        for p in _polygons(grid, mask, MIN_M2[kind]):
            if kind != 'road' or _strip(p):
                found[kind].append((p, None, why, '3d'))
    # one area per place and kind: overlapping finds merge (the best score and its reason are kept)
    merged = []
    for kind, items in found.items():
        items = sorted(items, key=lambda x: -(x[1] or 0))
        groups: list[list] = []
        for it in items:
            g = next((g for g in groups if any(x[0].buffer(3).intersects(it[0]) for x in g)), None)
            (g.append(it) if g else groups.append([it]))
        for g in groups:
            poly = unary_union([x[0] for x in g]).buffer(0.5).buffer(-0.5).simplify(0.5)
            if poly.geom_type == 'MultiPolygon':
                poly = max(poly.geoms, key=lambda q: q.area)
            best = g[0]
            merged.append({'type': kind, 'poly': poly, 'confidence': None if best[1] is None else round(best[1], 2),
                           'why': best[2], 'method': 'both' if len({x[3] for x in g}) > 1 else g[0][3]})
    # a place claimed by two kinds keeps the more specific one (excavation, storage, loading, road, then work area)
    order = {k: i for i, k in enumerate(('excavation', 'storage', 'loading', 'road', 'work'))}
    merged.sort(key=lambda a: order[a['type']])
    final = []
    for a in merged:
        p = a['poly']
        for b in final:
            if b['type'] != 'work' and a['type'] == 'work':
                p = p.difference(b['poly'])
        if p.is_empty or p.area < MIN_M2[a['type']]:
            continue
        if p.geom_type == 'MultiPolygon':
            p = max(p.geoms, key=lambda q: q.area)
        final.append({**a, 'poly': p})
    keep = [a for a in load(folder) if a.get('status') != 'candidate']
    from shapely.geometry import shape
    keep_polys = [stx(lambda x, y, z=None: _inv(grid, x, y), shape(a['geometry'])) for a in keep]
    areas = list(keep)
    new = 0
    for a in final:
        if any(kp.intersection(a['poly']).area > 0.5 * a['poly'].area for kp in keep_polys):
            continue
        ll = stx(lambda x, y, z=None: grid.to_ll.transform(x, y), a['poly'])
        g = mapping(ll)
        rec = {'id': _next_id(areas), 'type': a['type'], 'status': 'candidate', 'source': 'detected',
               'geometry': {'type': 'Polygon', 'coordinates': [list(map(list, g['coordinates'][0]))]},
               'areaM2': round(a['poly'].area, 1), 'confidence': a['confidence'], 'why': a['why'], 'method': a['method'],
               'updated': time.strftime('%Y-%m-%dT%H:%M:%S')}
        areas.append(rec)
        new += 1
    report = {'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'proposals': len(props), 'droppedBy3d': dropped, 'candidates': new,
              'byType': {k: sum(1 for a in areas if a['status'] == 'candidate' and a['type'] == k) for k in TYPES},
              'detector': getattr(detector, 'name', 'custom'), 'seconds': round(time.time() - t0)}
    _write(folder, areas, report)
    return report


def _inv(grid: Grid, lon, lat):
    from pyproj import Transformer
    return Transformer.from_crs('EPSG:4326', grid.crs, always_xy=True).transform(lon, lat)


def masks(site, folder: Path) -> list[tuple[str, np.ndarray, str]]:
    """Confirmed areas as cell masks of the coverage grid: [(type, mask, id)]."""
    from pyproj import Transformer
    from shapely import contains_xy
    from shapely.geometry import shape
    from shapely.ops import transform as stx
    to = Transformer.from_crs('EPSG:4326', site.crs, always_xy=True)
    x, y = site.cells[:, 0], site.cells[:, 1]
    out = []
    for a in confirmed(folder):
        p = stx(lambda lo, la, z=None: to.transform(lo, la), shape(a['geometry']))
        out.append((a['type'], contains_xy(p, x, y), a['id']))
    return out
