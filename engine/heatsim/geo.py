"""Site GeoJSON (lon/lat) -> SOLWEIG rasters on a local metric grid.

The grid is an azimuthal-equidistant projection centred on the site, north up,
with a margin around the boundary so nearby buildings can cast shadow in.

Feature kinds (properties.kind):
  boundary                       site outline (required, one)
  building, structure            solid obstacles, properties.height (m)
  tree                           canopy, properties.height (m), crown radius from radius / area
  shadeStructure                 raised shade (sail, canopy), properties.height = underside..top;
                                 NOT given to SOLWEIG, cast separately
  asphalt, concrete, soil, grass, water   surface cover
  workArea                       properties.workload: easy | moderate | hard
  restArea, sensor               existing controls / sensors (used by the recommenders)
"""
from dataclasses import dataclass, field


import numpy as np
from pyproj import Transformer
from rasterio import features as rfeatures
from rasterio.transform import from_origin
from shapely.geometry import mapping, shape
from shapely.ops import transform as shp_transform

# UMEP land-cover ids
LC = {'concrete': 0, 'asphalt': 1, 'building': 2, 'grass': 5, 'soil': 6, 'water': 7}
LC_NAME = {v: k for k, v in LC.items()}
SURFACES = ('soil', 'grass', 'concrete', 'asphalt', 'water')  # painted in this order, later wins
OBSTACLES = ('structure', 'building')


@dataclass
class SiteGrid:
    lat0: float
    lon0: float
    cell: float
    rows: int
    cols: int
    x0: float  # local metres, west edge
    y1: float  # local metres, north edge
    dsm: np.ndarray  # height above ground (m) of buildings/structures
    cdsm: np.ndarray  # canopy height (m)
    land_cover: np.ndarray
    boundary: np.ndarray  # 1 inside site
    obstacle: np.ndarray  # 1 building/structure cell
    work: np.ndarray  # index into work_areas, -1 none
    work_areas: list = field(default_factory=list)  # [{id, name, workload}]
    shade_structures: list = field(default_factory=list)  # [{id, name, z (m), poly (local shapely)}]
    rest_areas: list = field(default_factory=list)  # local shapely polygons
    sources: dict = field(default_factory=dict)  # which input filled each layer
    material_slots: dict | None = None  # SOLWEIG class slot -> (name, albedo, emissivity, Ts_deg, Tstart, TmaxLST)

    @property
    def transform(self):
        return from_origin(self.x0, self.y1, self.cell, self.cell)

    def to_local(self):
        return Transformer.from_crs('EPSG:4326', self.crs, always_xy=True)

    @property
    def crs(self):
        return f'+proj=aeqd +lat_0={self.lat0} +lon_0={self.lon0} +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs'

    def cell_xy(self, r, c):
        return self.x0 + (c + 0.5) * self.cell, self.y1 - (r + 0.5) * self.cell

    def lonlat(self, r, c):
        x, y = self.cell_xy(r, c)
        return Transformer.from_crs(self.crs, 'EPSG:4326', always_xy=True).transform(x, y)

    def bounds_lonlat(self):
        t = Transformer.from_crs(self.crs, 'EPSG:4326', always_xy=True)
        xs = [self.x0, self.x0 + self.cols * self.cell]
        ys = [self.y1 - self.rows * self.cell, self.y1]
        pts = [t.transform(x, y) for x in xs for y in ys]
        return {'west': min(p[0] for p in pts), 'east': max(p[0] for p in pts),
                'south': min(p[1] for p in pts), 'north': max(p[1] for p in pts)}

    def meta(self):
        return {'lat0': self.lat0, 'lon0': self.lon0, 'cell': self.cell, 'rows': self.rows, 'cols': self.cols,
                'x0': self.x0, 'y1': self.y1, 'crs': self.crs, 'bounds': self.bounds_lonlat()}


def _local(geom, fwd):
    return shp_transform(lambda x, y, z=None: fwd.transform(x, y), geom)


def _burn(shapes, out_shape, transform, dtype='float32', fill=0):
    shapes = [(mapping(g), v) for g, v in shapes if g is not None and not g.is_empty]
    if not shapes:
        return np.full(out_shape, fill, dtype)
    return rfeatures.rasterize(shapes, out_shape=out_shape, transform=transform, fill=fill, dtype=dtype, all_touched=False)


def build_grid(site: dict, cell: float = 1.0, margin: float = 30.0, default_surface: str = 'soil') -> SiteGrid:
    feats = site['features']
    bnd = [f for f in feats if f['properties'].get('kind') == 'boundary']
    if not bnd:
        raise ValueError('Site has no boundary.')
    bgeom = shape(bnd[0]['geometry'])
    lon0, lat0 = bgeom.centroid.x, bgeom.centroid.y
    crs = f'+proj=aeqd +lat_0={lat0} +lon_0={lon0} +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs'
    fwd = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    bl = _local(bgeom, fwd)
    minx, miny, maxx, maxy = bl.bounds
    x0 = np.floor((minx - margin) / cell) * cell
    y1 = np.ceil((maxy + margin) / cell) * cell
    cols = int(np.ceil((maxx + margin - x0) / cell))
    rows = int(np.ceil((y1 - (miny - margin)) / cell))
    if rows * cols > 1_200_000:
        raise ValueError(f'Grid {rows}×{cols} too large; use a larger cell size.')
    tr = from_origin(x0, y1, cell, cell)
    shp_ = (rows, cols)

    local = []
    for f in feats:
        p = f['properties']
        try:
            g = _local(shape(f['geometry']), fwd)
        except Exception:
            continue
        local.append((p, g))

    def of(kind):
        return [(p, g) for p, g in local if p.get('kind') == kind]

    # surfaces: default inside the site, concrete outside (streets, yards)
    land = np.full(shp_, LC['concrete'], np.int32)
    land[_burn([(bl, 1)], shp_, tr, 'uint8') == 1] = LC[default_surface]
    for kind in SURFACES:
        m = _burn([(g, 1) for p, g in of(kind) if g.geom_type != 'Point'], shp_, tr, 'uint8')
        land[m == 1] = LC[kind]

    # obstacles: tallest wins
    dsm = np.zeros(shp_, np.float32)
    for kind in OBSTACLES:
        for p, g in of(kind):
            h = float(p.get('height') or (10.0 if kind == 'building' else 3.0))
            m = _burn([(g, 1)], shp_, tr, 'uint8') == 1
            dsm[m] = np.maximum(dsm[m], h)
    obstacle = (dsm >= 1.0).astype(np.uint8)
    land[obstacle == 1] = LC['building']

    # trees: points get a crown of properties.radius (default 3 m)
    cdsm = np.zeros(shp_, np.float32)
    for p, g in of('tree'):
        if g.geom_type == 'Point':
            g = g.buffer(float(p.get('radius') or 3.0))
        h = float(p.get('height') or 8.0)
        m = _burn([(g, 1)], shp_, tr, 'uint8') == 1
        cdsm[m] = np.maximum(cdsm[m], h)
    cdsm[obstacle == 1] = 0

    boundary = _burn([(bl, 1)], shp_, tr, 'uint8')
    work = np.full(shp_, -1, np.int32)
    work_areas = []
    for k, (p, g) in enumerate(of('workArea')):
        work_areas.append({'id': p.get('id'), 'name': p.get('name', f'Work area {k + 1}'), 'workload': p.get('workload', 'moderate')})
        work[(_burn([(g, 1)], shp_, tr, 'uint8') == 1) & (work < 0)] = k

    shade = [{'id': p.get('id'), 'name': p.get('name', 'Shade'), 'z': float(p.get('height') or 4.0), 'poly': g}
             for p, g in of('shadeStructure') if g.geom_type in ('Polygon', 'MultiPolygon')]
    rest = [g for p, g in of('restArea')]
    sources = {'geometry': sorted({p.get('source', 'drawn') for p, g in local if p.get('kind') in OBSTACLES + ('tree',)}) or ['none']}
    return SiteGrid(lat0, lon0, cell, rows, cols, float(x0), float(y1), dsm, cdsm, land, boundary, obstacle, work,
                    work_areas, shade, rest, sources)
