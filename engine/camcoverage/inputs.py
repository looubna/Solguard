"""Site inputs for camera coverage, from the existing digital twin, with a check of what is there and what each
missing input means. Nothing is invented: a missing layer is reported and the computation that needs it is skipped.

Obstacles (3D): the drone point cloud (pointcloud.laz, through the cached scene of workload/camreg.py) put into
voxels; points within 0.4 m of the terrain are ground. Buildings (DSM >= 2.5 m above the terrain, workload/buildings.tif)
are filled from the ground to the roof, because a point cloud only has their skin. Without a point cloud: columns
from the terrain to the surface model (2.5D: an overhang such as a crane jib becomes a full column).
Targets: a worker standing on each open cell inside the site boundary (ankle, torso and head heights).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.warp import Resampling
from shapely.geometry import shape
from shapely.ops import transform as stx

from .visibility import Space

TREE = 7  # heatsim/materials.py class id for tree canopy


@dataclass
class Site:
    folder: Path
    crs: str
    space: Space
    boundary: object            # shapely polygon, site CRS
    cells: np.ndarray           # (n, 2) x, y of target cells
    targets: np.ndarray         # (n, 3, 3) ankle / torso / head points
    ground_xy: tuple            # (x0, y0, res, shape) of the 1 m grid the layers use
    cell_ix: np.ndarray         # (n, 2) grid index of each cell
    building: np.ndarray        # bool grid
    surface: np.ndarray         # DSM on the grid
    report: list
    trees: np.ndarray | None = None  # bool grid: tree canopy (material map), None when unknown


def _model(folder: Path) -> Path:
    m = folder / 'model'
    return m if (m / 'dsm.tif').exists() and (m / 'dem.tif').exists() else folder


def _read(path: Path, shape_, transform, crs, resampling=Resampling.bilinear):
    from rasterio.warp import reproject
    out = np.full(shape_, np.nan, np.float32)
    with rasterio.open(path) as s:
        reproject(rasterio.band(s, 1), out, dst_transform=transform, dst_crs=crs, resampling=resampling, dst_nodata=np.nan)
    return out


def load(folder: Path, cfg: dict, boxes: list | None = None) -> Site:
    folder = Path(folder)
    report = []
    model = _model(folder)
    dsm_p, dem_p = (model / 'dsm.tif', model / 'dem.tif') if model != folder else (folder / 'dsm.tif', folder / 'dtm.tif')
    if not dsm_p.exists():
        raise FileNotFoundError('No surface model yet: run the drone model (Site & Drone) first.')
    if not dem_p.exists():
        dem_p = None
    res = float(cfg['voxel_m'])
    with rasterio.open(dsm_p) as s:
        crs = s.crs
        b = s.bounds
    nx, ny = int(np.ceil((b.right - b.left) / res)), int(np.ceil((b.top - b.bottom) / res))
    tr = rasterio.transform.from_origin(b.left, b.top, res, res)  # rows = north -> south
    dsm = _read(dsm_p, (ny, nx), tr, crs, Resampling.max)
    dem = _read(dem_p, (ny, nx), tr, crs) if dem_p else None
    report.append({'input': 'surface model (DSM)', 'available': True, 'note': f'{dsm_p.relative_to(folder)}, resampled to {res:g} m'})
    if dem is None or not np.isfinite(dem).any():
        dem = np.where(np.isfinite(dsm), np.nanpercentile(dsm, 5), 0).astype(np.float32)
        report.append({'input': 'terrain model (DTM)', 'available': False, 'note': 'flat ground at the 5th percentile of the surface: slopes are ignored'})
    else:
        report.append({'input': 'terrain model (DTM)', 'available': True, 'note': ''})
    dem = np.where(np.isfinite(dem), dem, np.nanmedian(dem))
    dsm = np.where(np.isfinite(dsm), dsm, dem)
    # grid arrays as [ix (east), iy (north)] with origin at the south-west corner
    ground = np.flipud(dem).T.copy()
    surface = np.flipud(dsm).T.copy()
    x0, y0 = b.left, b.top - ny * res
    z0 = float(np.floor(ground.min())) - 1.0
    nz = int(np.ceil((surface.max() - z0) / res)) + 2
    occ = np.zeros((nx, ny, nz), bool)

    bpath = folder / 'workload' / 'buildings.tif'
    if bpath.exists():
        bld = np.flipud(_read(bpath, (ny, nx), tr, crs, Resampling.nearest)).T > 0.5
    else:
        bld = (surface - ground) >= 2.5
        report.append({'input': 'building mask', 'available': False, 'note': 'buildings taken as surface >= 2.5 m above the terrain'})
    trees = None
    if (folder / 'materials.tif').exists():
        trees = np.flipud(_read(folder / 'materials.tif', (ny, nx), tr, crs, Resampling.mode)).T == TREE
    else:
        report.append({'input': 'material map (trees)', 'available': False, 'note': 'trees cannot be told apart from structures'})

    scene = folder / 'workload' / 'scene_points.npz'
    pts = None
    if scene.exists():
        d = np.load(scene, allow_pickle=False)
        pts = d['xyz'].astype(np.float64) + d['origin']
    elif (folder / 'pointcloud.laz').exists():
        import laspy
        las = laspy.read(str(folder / 'pointcloud.laz'))
        keep = np.random.default_rng(0).choice(len(las.points), min(6_000_000, len(las.points)), replace=False)
        pts = np.c_[las.x[keep], las.y[keep], las.z[keep]]
    if pts is not None:
        ix = np.floor((pts[:, 0] - x0) / res).astype(int)
        iy = np.floor((pts[:, 1] - y0) / res).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix, iy, z = ix[ok], iy[ok], pts[ok, 2]
        above = z > ground[ix, iy] + 0.4
        ix, iy, z = ix[above], iy[above], z[above]
        iz = np.clip(np.floor((z - z0) / res).astype(int), 0, nz - 1)
        cnt = np.zeros(occ.shape, np.uint16)
        np.add.at(cnt, (ix, iy, iz), 1)
        occ = cnt >= 2
        report.append({'input': 'point cloud (3D obstacles)', 'available': True,
                       'note': f'{len(pts):,} points; overhangs (crane jibs, scaffolds) keep the space under them open'})
    else:
        report.append({'input': 'point cloud (3D obstacles)', 'available': False,
                       'note': 'obstacles from the surface model only (2.5D): anything overhanging is treated as a solid column'})
    # solid columns: buildings always; everything raised when there is no point cloud
    fill = bld | (((surface - ground) >= 0.4) if pts is None else False)
    kk = np.arange(nz)[None, None, :] * res + z0 + res / 2
    occ |= fill[..., None] & (kk >= ground[..., None]) & (kk <= surface[..., None])
    if trees is not None and not cfg['trees_block']:
        occ &= ~trees[..., None]
    space = Space(x0, y0, z0, res, occ, ground).with_boxes(boxes or [])

    to_crs = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    bgeom = stx(lambda x, y, z=None: to_crs.transform(x, y), shape(json.loads((folder / 'boundary.geojson').read_text())['geometry']))
    from shapely import contains_xy
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    cx, cy = x0 + (gx + 0.5) * res, y0 + (gy + 0.5) * res
    inside = contains_xy(bgeom, cx, cy)
    raised = (surface - ground) >= 1.0
    keep = inside & (~raised | (bld & cfg['roof_targets']))
    sel = np.argwhere(keep)
    cells = np.c_[cx[keep], cy[keep]]
    base = np.where(raised[keep], surface[keep], ground[keep])
    targets = np.stack([np.c_[cells, base + h] for h in cfg['person_heights_m']], 1)
    report.append({'input': 'site boundary', 'available': True, 'note': f'{len(cells):,} cells of {res:g} m where a worker can stand'})
    return Site(folder, str(crs), space, bgeom, cells, targets, (x0, y0, res, (nx, ny)), sel, bld, surface, report, trees)
