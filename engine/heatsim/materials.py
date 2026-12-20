"""Surface-material map from the orthomosaic + height above ground, user corrections, and SOLWEIG parameters.

How SOLWEIG uses materials (solweig 0.1.0b96, verified in its source):
  * Surface properties come only from the land-cover class grid (ids 0–7): albedo, emissivity and the ground
    heating parameters Ts_deg, Tstart, TmaxLST (Lindberg et al. 2008; 2016). Per-pixel albedo/emissivity grids
    are ignored when a land-cover grid is given, so editable properties are passed as a custom parameter set.
  * Buildings are recognised by class 2 (components/gvf.py), so every raised solid cell must be class 2.
So each site gets its own class table (solweig_classes below): codes 1, 5, 6 and 7 carry the site's four most
common ground materials with their own values (SOLWEIG refuses codes 3 and 4, its tree classes; 2 = buildings).

Automatic classification is a set of transparent colour/height rules on an RGB orthophoto, not a trained
classifier. RGB cannot tell materials apart reliably (e.g. grey concrete vs. grey steel, green tarp vs. grass),
so every map is meant to be reviewed and corrected by the user.

Measured accuracy (rules v3, 2026-10-30; hand-labelled random points): Lima campus
construction site 72 % (93 points), Toledo rural 71 % (78 points); 69–70 % on the half not used for tuning.
Known confusions: pale bare soil vs. concrete (same colour), light asphalt vs. concrete, dry grass vs. soil, shadows.
"""
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject, transform_geom
from scipy.ndimage import uniform_filter

from . import walls
from heatsim.fileio import save_json

# SOLWEIG / UMEP defaults (parametersforsolweig.json shipped with solweig): albedo, emissivity, Ts_deg, Tstart, TmaxLST
UMEP = {
    0: ('Cobble_stone_2014a', 0.20, 0.95, 0.37, -3.41, 15.0),
    1: ('Dark_asphalt', 0.18, 0.95, 0.58, -9.78, 15.0),
    2: ('Roofs(buildings)', 0.18, 0.95, 0.58, -9.78, 15.0),
    4: ('Plywood', 0.30, 0.90, 0.58, -9.78, 15.0),  # not a UMEP class: wood literature values, asphalt-like heating
    5: ('Grass_unmanaged', 0.16, 0.94, 0.21, -3.38, 14.0),
    6: ('Bare_soil', 0.25, 0.94, 0.33, -3.01, 14.0),
    7: ('Water', 0.05, 0.98, 0.00, 0.00, 12.0),
}
UMEP_SRC = 'SOLWEIG/UMEP default (Lindberg et al. 2008; 2016)'
BUILDING_SLOT = 2

# id, key, label, colour, SOLWEIG slot, albedo, emissivity, source of the defaults
CLASSES = [
    (1, 'concrete', 'Concrete / paving', '#bdbdbd', 0, *UMEP[0][1:3], UMEP_SRC + ', paved class. Fresh concrete is often brighter (0.3–0.4); edit if measured.'),
    (2, 'asphalt', 'Asphalt', '#424242', 1, *UMEP[1][1:3], UMEP_SRC),
    (3, 'soil', 'Bare soil / gravel', '#a1887f', 6, *UMEP[6][1:3], UMEP_SRC),
    (4, 'metal', 'Metal (ground level: plates, sheeting)', '#90caf9', 3, 0.55, 0.30,
     'Typical new galvanised steel (literature range: albedo 0.5–0.7, emissivity 0.2–0.4); painted or rusted metal '
     'behaves like other surfaces (emissivity ≈ 0.9). Not a SOLWEIG class: ground heating parameters borrowed from asphalt.'),
    (5, 'roofing', 'Roof / structure (raised)', '#8d6e63', 2, *UMEP[2][1:3], UMEP_SRC + ', building class (all raised solid surfaces).'),
    (6, 'grass', 'Grass / low vegetation', '#8bc34a', 5, *UMEP[5][1:3], UMEP_SRC),
    (7, 'tree', 'Tree canopy (raised vegetation)', '#2e7d32', 5, *UMEP[5][1:3],
     'Goes to SOLWEIG\'s vegetation layer (CDSM, light partly transmitted); ground beneath treated as grass.'),
    (8, 'water', 'Water', '#1e88e5', 7, *UMEP[7][1:3], UMEP_SRC + '. Not detected automatically (looks like shadow in RGB): draw it.'),
    (9, 'shadecloth', 'Shade cloth / temporary cover (raised)', '#ffb300', 6, None, None,
     'Modelled as a raised shade structure at its measured height (geometric shadow), not as a ground surface. Draw it; colour cannot detect it.'),
    (10, 'unknown', 'Unknown', '#ff00ff', None, None, None, 'Uses the default ground surface you choose.'),
    (11, 'plywood', 'Plywood / formwork', '#d4a373', 4, *UMEP[4][1:3],
     'Not a SOLWEIG class. Wood literature values (albedo 0.25–0.35, emissivity 0.85–0.90); ground heating as asphalt, '
     'since Kim & Ham (2024) measured plywood hotter than asphalt. Not detected automatically: draw it.'),
    (12, 'wall', 'Wall (DSM edge)', '#f5f5f5', None, None, None,
     'Found by Canny edges on the height model (Kim & Ham 2024). Raised and solid; SOLWEIG uses its wall properties '
     '(albedo 0.20, emissivity 0.90).'),
]
BY_ID = {c[0]: c for c in CLASSES}
BY_KEY = {c[1]: c for c in CLASSES}
NODATA = 0
CLASSIFIER_VERSION = 6  # 5: ground repair only for free-standing patches; 6: heights layer, ground transparent  # bump when the rules change: older automatic maps are rebuilt
MAT_RES = 0.25          # material map resolution (m)
MAX_PX = 6000           # cap per side
RAISED_M = 1.0          # height above ground that counts as raised
VEG_EXG = 0.08          # excess-green threshold
DARK_V, BRIGHT_V = 0.30, 0.62   # HSV value (0–1): below = dark, above = pale (neutral pale = concrete, mid = asphalt)
WARM_SAT = 0.10         # minimum saturation for a red-brown-yellow tint to count (dusty concrete stays below)
DRY_VEG_SAT = 0.08
TEXTURE_M = 2.0         # window for local texture (m)
LEAF_EXG, LEAF_SAT = 0.025, 0.08  # weak green cast + some saturation: foliage incl. autumn colours
ROUGH = 0.05            # local brightness std above which a surface is rough (vegetation, rubble, shadows)
# Water is not detected automatically: in RGB it is indistinguishable from shadows. Draw it.


def legend():
    return [{'id': c[0], 'key': c[1], 'label': c[2], 'color': c[3], 'solweigClass': c[4], 'albedo': c[5], 'emissivity': c[6], 'source': c[7]}
            for c in CLASSES]


def _grid(out: Path):
    """Material grid: DSM CRS and footprint, MAT_RES (capped)."""
    with rasterio.open(out / 'dsm.tif') as src:
        b, crs = src.bounds, src.crs
    res = max(MAT_RES, (b.right - b.left) / MAX_PX, (b.top - b.bottom) / MAX_PX)
    w, h = int(np.ceil((b.right - b.left) / res)), int(np.ceil((b.top - b.bottom) / res))
    return rasterio.transform.from_origin(b.left, b.top, res, res), crs, w, h, res


def _onto(path: Path, band: int, tr, crs, w, h, resampling=Resampling.average):
    a = np.full((h, w), np.nan, np.float32)
    with rasterio.open(path) as src:
        reproject(rasterio.band(src, band), a, src_nodata=src.nodata, dst_transform=tr, dst_crs=crs, dst_nodata=np.nan, resampling=resampling)
    return a


def _majority(cls: np.ndarray, size: int = 5) -> np.ndarray:
    """Remove speckle: each pixel takes the most common class in a size×size window."""
    best = np.zeros(cls.shape, np.float32)
    out = cls.copy()
    for k in np.unique(cls):
        if k == NODATA:
            continue
        f = uniform_filter((cls == k).astype(np.float32), size)
        m = f > best
        out[m], best[m] = k, f[m]
    out[cls == NODATA] = NODATA
    return out


def classify(out: Path) -> dict:
    """Automatic material map (materials_auto.tif). Never modified afterwards; corrections are a separate layer."""
    tr, crs, w, h, res = _grid(out)
    nd = _onto(out / 'ndsm.tif', 1, tr, crs, w, h) if (out / 'ndsm.tif').exists() else np.zeros((h, w), np.float32)
    if not (out / 'ortho.tif').exists():  # imported DSM without imagery: heights only
        cls = np.where(np.isfinite(nd) & (nd >= RAISED_M), BY_KEY['roofing'][0], BY_KEY['unknown'][0]).astype(np.uint8)
        cls[~np.isfinite(nd)] = NODATA
        prof = {'driver': 'GTiff', 'width': w, 'height': h, 'count': 1, 'dtype': 'uint8', 'crs': crs, 'transform': tr,
                'nodata': NODATA, 'compress': 'deflate'}
        with rasterio.open(out / 'materials_auto.tif', 'w', **prof) as dst:
            dst.write(cls, 1)
            dst.write_colormap(1, _colormap())
        return {'resolutionM': res, 'shares': shares(cls), 'note': 'No orthomosaic: ground materials unknown, raised areas solid.'}
    r, g, b = (_onto(out / 'ortho.tif', k, tr, crs, w, h) for k in (1, 2, 3))
    valid = np.isfinite(r) & np.isfinite(g) & np.isfinite(b) & ((r + g + b) > 0)
    rgb = np.nan_to_num(np.stack([r, g, b])) / 255.0
    mx, mn = rgb.max(0), rgb.min(0)
    v = mx
    s = np.where(mx > 0, (mx - mn) / np.where(mx > 0, mx, 1), 0)
    d = np.where(mx - mn > 1e-6, mx - mn, 1)
    hue = np.select([mx == rgb[0], mx == rgb[1]], [((rgb[1] - rgb[2]) / d) % 6, (rgb[2] - rgb[0]) / d + 2], (rgb[0] - rgb[1]) / d + 4) * 60
    tot = rgb.sum(0)
    exg = np.where(tot > 0, (2 * rgb[1] - rgb[0] - rgb[2]) / np.where(tot > 0, tot, 1), 0)
    k = max(3, int(round(TEXTURE_M / res)))
    tex = np.sqrt(np.clip(uniform_filter(v**2, k) - uniform_filter(v, k) ** 2, 0, None))  # local brightness std
    raised = np.isfinite(nd) & (nd >= RAISED_M)
    green = exg > VEG_EXG
    warm = ((hue >= 330) | (hue <= 70)) & (s >= WARM_SAT)  # red-brown-yellow tints: soils, dry vegetation
    rough = tex >= ROUGH

    cls = np.full((h, w), BY_KEY['unknown'][0], np.uint8)
    ground = ~raised
    # order matters: later rules win
    cls[ground & ~warm & (v >= BRIGHT_V)] = BY_KEY['concrete'][0]                    # pale neutral/cool: concrete, paving
    cls[ground & (v >= DARK_V) & (v < BRIGHT_V) & ~warm & ~rough] = BY_KEY['asphalt'][0]  # mid grey, smooth: weathered asphalt
    cls[ground & (v < DARK_V) & ~rough & (s < 0.25)] = BY_KEY['asphalt'][0]          # dark smooth: asphalt (dark rough = shadow -> unknown)
    cls[ground & warm & (v >= DARK_V)] = BY_KEY['soil'][0]                             # brown/tan: bare soil, gravel, plowed ground
    cls[ground & warm & rough & (s >= DRY_VEG_SAT)] = BY_KEY['grass'][0]               # tan and rough: dry grass / meadow
    cls[ground & green] = BY_KEY['grass'][0]
    foliage = green | ((exg > LEAF_EXG) & (s >= LEAF_SAT))  # crowns keep a green cast; roofs (even beige, cluttered) do not
    cls[raised & foliage] = BY_KEY['tree'][0]
    cls[raised & ~foliage] = BY_KEY['roofing'][0]
    cls[~valid] = NODATA
    cls = _majority(cls)
    wall, _ = walls.wall_mask(np.where(np.isfinite(nd), nd, 0), res)
    cls[raised & wall & (cls == BY_KEY['roofing'][0])] = BY_KEY['wall'][0]  # after the majority filter: walls are thin

    prof = {'driver': 'GTiff', 'width': w, 'height': h, 'count': 1, 'dtype': 'uint8', 'crs': crs, 'transform': tr,
            'nodata': NODATA, 'compress': 'deflate'}
    with rasterio.open(out / 'materials_auto.tif', 'w', **prof) as dst:
        dst.write(cls, 1)
        dst.write_colormap(1, _colormap())
    return {'resolutionM': res, 'shares': shares(cls)}


def _colormap():
    cm = {0: (0, 0, 0, 0)}
    for c in CLASSES:
        hx = c[3].lstrip('#')
        cm[c[0]] = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), 255)
    return cm


def shares(cls: np.ndarray) -> dict:
    n = max(int((cls != NODATA).sum()), 1)
    return {BY_ID[k][1]: round(100 * float((cls == k).sum()) / n, 1) for k in BY_ID if (cls == k).any()}


def build(out: Path, edits: list[dict]) -> dict:
    """materials.tif = automatic map with the user's polygon corrections applied in order."""
    if not (out / 'materials_auto.tif').exists():
        classify(out)
    with rasterio.open(out / 'materials_auto.tif') as src:
        cls = src.read(1)
        prof = src.profile
        crs, tr = src.crs, src.transform
    for e in edits:
        geom = transform_geom('EPSG:4326', crs, e['geometry'])
        m = rasterize([(geom, 1)], out_shape=cls.shape, transform=tr, fill=0, dtype='uint8').astype(bool)
        cls[m & (cls != NODATA)] = BY_KEY[e['material']][0]
    with rasterio.open(out / 'materials.tif', 'w', **prof) as dst:
        dst.write(cls, 1)
        dst.write_colormap(1, _colormap())
    return {'shares': shares(cls), 'edits': len(edits)}


def preview(out: Path) -> dict:
    """Web-Mercator PNG of materials.tif (nearest neighbour, class colours)."""
    from PIL import Image
    from rasterio.warp import calculate_default_transform
    from pyproj import Transformer
    with rasterio.open(out / 'materials.tif') as src:
        t, w, h = calculate_default_transform(src.crs, 'EPSG:3857', src.width, src.height, *src.bounds)
        k = max(1.0, max(w, h) / 2048)
        w2, h2 = int(w / k), int(h / k)
        t2 = t * t.scale(w / w2, h / h2)
        a = np.zeros((h2, w2), np.uint8)
        reproject(rasterio.band(src, 1), a, dst_transform=t2, dst_crs='EPSG:3857', resampling=Resampling.nearest, src_nodata=NODATA, dst_nodata=NODATA)
    lut = np.zeros((256, 4), np.uint8)
    for kid, col in _colormap().items():
        lut[kid] = col
    Image.fromarray(lut[a], 'RGBA').save(out / 'preview_materials.png', optimize=True)
    to_ll = Transformer.from_crs('EPSG:3857', 'EPSG:4326', always_xy=True)
    (w_, s_), (e_, n_) = to_ll.transform(*(t2 * (0, h2))), to_ll.transform(*(t2 * (w2, 0)))
    return {'bounds': [[s_, w_], [n_, e_]]}


# ---------------------------------------------------------------- SOLWEIG parameters

BUILDING_CODE = 2                     # SOLWEIG finds buildings by code 2: every raised solid cell (roof, wall)
GROUND_CODES = (1, 5, 6, 7)           # the other codes UMEP SOLWEIG accepts (3 and 4 are refused: tree classes)
# ground materials, with what joins them on the ground: grass also under trees; soil also for unknown and shade cloth
GROUPS = {1: (1,), 2: (2,), 4: (4,), 11: (11,), 8: (8,), 6: (6, 7), 3: (3, 10, 9)}


def _props(mid: int) -> dict:
    """Albedo, emissivity and ground-heating parameters (Ts_deg, Tstart, TmaxLST) of one material."""
    c = BY_ID[mid]
    heat = UMEP.get(c[4], UMEP[1])[3:6] if c[4] is not None else UMEP[1][3:6]   # metal: heating as asphalt (see its source)
    alb, emi = (c[5], c[6]) if c[5] is not None else UMEP.get(c[4], UMEP[6])[1:3]
    return {'albedo': float(alb), 'emissivity': float(emi), 'Ts_deg': heat[0], 'Tstart': heat[1], 'TmaxLST': heat[2]}


def solweig_classes(shares: dict | None) -> dict:
    """This site's SOLWEIG land-cover table: material id -> code, and each code's name and values. UMEP SOLWEIG reads
    surface properties only from codes 1, 2, 5, 6 and 7 (2 = buildings), so the four most common ground materials get
    the four ground codes with their own values; rarer ones share the code of the material with the closest values
    (the table lists which materials share)."""
    shares = shares or {}
    share = lambda m: sum(shares.get(BY_ID[x][1], 0) for x in GROUPS[m])
    ranked = sorted(GROUPS, key=lambda m: (m != 8 or share(8) == 0, -share(m), m))   # drawn water first, then by area
    ranked = [m for m in ranked if share(m) > 0] or [1]
    own, rest = ranked[:len(GROUND_CODES)], ranked[len(GROUND_CODES):]
    by_mat, classes = {}, {}
    classes[BUILDING_CODE] = {'name': 'SG_roofing', **_props(5), 'materials': ['roofing', 'wall']}
    by_mat.update({5: BUILDING_CODE, 12: BUILDING_CODE})
    for code, m in zip(GROUND_CODES, own):
        classes[code] = {'name': f'SG_{BY_ID[m][1]}', **_props(m), 'materials': [BY_ID[x][1] for x in GROUPS[m]]}
        by_mat.update({x: code for x in GROUPS[m]})

    def closest(p):
        return min((k for k in classes if k != BUILDING_CODE), key=lambda k: abs(classes[k]['albedo'] - p['albedo'])
                   + abs(classes[k]['emissivity'] - p['emissivity']) + 0.5 * abs(classes[k]['Ts_deg'] - p['Ts_deg']))
    for m in rest + [m for m in GROUPS if m not in own and m not in rest]:   # rarer or absent: the closest code
        code = closest(_props(m))
        if m in rest:
            classes[code]['materials'] += [BY_ID[x][1] for x in GROUPS[m]]
        by_mat.update({x: code for x in GROUPS[m]})
    return {'byMaterial': {str(k): v for k, v in by_mat.items()}, 'classes': {str(k): v for k, v in classes.items()}}



def prepare(out: Path, edits: list[dict]) -> dict:
    """Everything stage F shows, built once: automatic map, corrected map, preview, cleaned simulation heights."""
    import json
    from . import outputs
    if not is_current(out):
        ground = None
        if (out / 'dtm.tif').exists():  # ground under wide roofs first: the material rules use height above ground
            ground = outputs.repair_dtm(out)
            outputs.previews(out)
        save_json((out / 'materials_auto.json'), {**classify(out), 'groundRepair': ground, 'version': CLASSIFIER_VERSION})
    rep = build(out, edits)
    save_json((out / 'materials.json'), {**rep, 'preview': preview(out)})
    outputs.simulation_ndsm(out)  # after the material map: its paved-ground noise uses it
    return rep


def is_current(out: Path) -> bool:
    import json
    p = out / 'materials_auto.json'
    return (out / 'materials_auto.tif').exists() and p.exists() and json.loads(p.read_text()).get('version') == CLASSIFIER_VERSION
