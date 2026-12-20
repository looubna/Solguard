"""Photogrammetry outputs: unpack ODM's all.zip, register assets with their geospatial metadata,
check them for consistency, build map previews, and answer point queries.

Kept from ODM (paths inside all.zip, ODM 3.x):
  odm_orthophoto/odm_orthophoto.tif   orthomosaic           -> ortho.tif
  odm_dem/dsm.tif, odm_dem/dtm.tif    surface/terrain model -> dsm.tif, dtm.tif
  odm_georeferencing/odm_georeferenced_model.laz            -> pointcloud.laz
  odm_texturing*/                     textured mesh          -> model.zip
  odm_report/report.pdf, odm_report/stats.json             -> report.pdf, stats.json
  cameras.json                        camera calibration    -> cameras.json
"""
import json
import shutil
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject
from pyproj import Transformer
from heatsim.fileio import save_json


ASSET_SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
  id TEXT PRIMARY KEY,
  survey_id TEXT NOT NULL REFERENCES surveys(id) ON DELETE CASCADE,
  job_id TEXT NOT NULL,
  kind TEXT NOT NULL,          -- ortho | dsm | dtm | pointcloud | model | report | stats | cameras
  filename TEXT NOT NULL,      -- relative to the job's output folder
  bytes INTEGER NOT NULL,
  meta TEXT NOT NULL,          -- JSON: CRS, resolution, bounds, nodata, stats, preview
  created_at TEXT NOT NULL
);
"""
KEEP = {
    'odm_orthophoto/odm_orthophoto.tif': ('ortho', 'ortho.tif'),
    'odm_dem/dsm.tif': ('dsm', 'dsm.tif'),
    'odm_dem/dtm.tif': ('dtm', 'dtm.tif'),
    'odm_georeferencing/odm_georeferenced_model.laz': ('pointcloud', 'pointcloud.laz'),
    'odm_report/report.pdf': ('report', 'report.pdf'),
    'odm_report/stats.json': ('stats', 'stats.json'),
    'cameras.json': ('cameras', 'cameras.json'),
}
PREVIEW_MAX = 2048
NDSM_MAX = 20.0  # colour scale for height above ground (m); taller is drawn as 20 m
NDSM_GROUND = 0.5  # below this the heights layer is transparent, so the photo shows the ground


def _to_mercator(path: Path, bands, resampling) -> tuple[np.ndarray, list]:
    """Reproject to Web Mercator at a capped size so a Leaflet image overlay lines up exactly."""
    with rasterio.open(path) as src:
        tr, w, h = calculate_default_transform(src.crs, 'EPSG:3857', src.width, src.height, *src.bounds)
        scale = max(1.0, max(w, h) / PREVIEW_MAX)
        w2, h2 = int(w / scale), int(h / scale)
        tr2 = tr * tr.scale(w / w2, h / h2)
        out = np.full((len(bands), h2, w2), np.nan, np.float32)
        for k, b in enumerate(bands):
            reproject(rasterio.band(src, b), out[k], dst_transform=tr2, dst_crs='EPSG:3857', resampling=resampling,
                      src_nodata=src.nodata, dst_nodata=np.nan)
        left, top = tr2 * (0, 0)
        right, bottom = tr2 * (w2, h2)
        to_ll = Transformer.from_crs('EPSG:3857', 'EPSG:4326', always_xy=True)
        (w_, s_), (e_, n_) = to_ll.transform(left, bottom), to_ll.transform(right, top)
        return out, [[s_, w_], [n_, e_]]


def _ramp(x: np.ndarray, stops) -> np.ndarray:
    """x in 0..1 -> RGB via linear colour stops [(t, (r,g,b)), ...]."""
    t = np.array([s for s, _ in stops])
    rgb = np.stack([np.interp(x, t, [c[i] for _, c in stops]) for i in range(3)], -1)
    return rgb.astype(np.uint8)


TERRAIN = [(0, (40, 70, 160)), (0.25, (50, 150, 170)), (0.5, (90, 180, 90)), (0.75, (230, 200, 90)), (1, (180, 70, 50))]
HEIGHT = [(0, (255, 245, 180)), (0.15, (254, 204, 92)), (0.35, (253, 141, 60)), (0.65, (227, 26, 28)), (1, (128, 0, 38))]


def _png(rgb: np.ndarray, alpha: np.ndarray, path: Path):
    Image.fromarray(np.dstack([rgb, alpha.astype(np.uint8)]), 'RGBA').save(path, optimize=True)


def previews(out: Path) -> dict:
    """PNG overlays in Web Mercator + their lat/lng bounds."""
    pv = {}
    if (out / 'ortho.tif').exists():
        with rasterio.open(out / 'ortho.tif') as src:
            bands = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
            has_alpha = src.count >= 4
        a, b = _to_mercator(out / 'ortho.tif', bands + ([4] if has_alpha else []), Resampling.average)
        valid = ~np.isnan(a[0]) & ((a[3] > 0) if has_alpha else True)
        _png(np.nan_to_num(np.moveaxis(a[:3], 0, -1)).clip(0, 255).astype(np.uint8), valid * 255, out / 'preview_ortho.png')
        pv['ortho'] = {'bounds': b}
    for kind in ('dsm', 'dtm'):
        if (out / f'{kind}.tif').exists():
            a, b = _to_mercator(out / f'{kind}.tif', [1], Resampling.bilinear)
            v = a[0]
            ok = ~np.isnan(v)
            lo, hi = (np.percentile(v[ok], [2, 98]) if ok.any() else (0, 1))
            _png(_ramp(np.nan_to_num((v - lo) / max(hi - lo, 1e-6)).clip(0, 1), TERRAIN), ok * 255, out / f'preview_{kind}.png')
            pv[kind] = {'bounds': b, 'range': [round(float(lo), 1), round(float(hi), 1)]}
    if (out / 'dsm.tif').exists() and (out / 'dtm.tif').exists():
        nd = ndsm_array(out)
        if nd is not None:
            with rasterio.open(out / 'dsm.tif') as src:
                prof = src.profile | {'dtype': 'float32', 'nodata': -9999.0, 'count': 1, 'compress': 'deflate'}
            with rasterio.open(out / 'ndsm.tif', 'w', **prof) as dst:
                dst.write(np.where(np.isnan(nd), -9999.0, nd).astype(np.float32), 1)
            a, b = _to_mercator(out / 'ndsm.tif', [1], Resampling.bilinear)
            v = a[0]
            ok = ~np.isnan(v) & (np.nan_to_num(v) >= NDSM_GROUND)
            _png(_ramp(np.nan_to_num(v / NDSM_MAX).clip(0, 1), HEIGHT), ok * 230, out / 'preview_ndsm.png')
            pv['ndsm'] = {'bounds': b, 'range': [0, NDSM_MAX]}
    return pv


def ndsm_array(out: Path):
    """Height above ground = DSM − DTM on the DSM grid (DTM resampled onto it if grids differ)."""
    with rasterio.open(out / 'dsm.tif') as ds, rasterio.open(out / 'dtm.tif') as dt:
        dsm = ds.read(1, masked=True).astype(np.float32).filled(np.nan)
        dtm = np.full_like(dsm, np.nan)
        reproject(rasterio.band(dt, 1), dtm, dst_transform=ds.transform, dst_crs=ds.crs, resampling=Resampling.bilinear,
                  src_nodata=dt.nodata, dst_nodata=np.nan)
    return dsm - dtm


MESH_MAX = 400      # vertices per side for the 3D view
TEXTURE_MAX = 2048  # texture pixels per side


POINTS_MAX = 1_500_000
TEXTURE_VIEW_MAX = 4096


SIM_RES = 0.5          # resolution of the simulation-ready height model (m)
SPIKE_M = 3.0          # a cell this much above its 5×5 median, and small, is a spike
SMALL_HOLE_M2 = 25.0   # holes up to this size are filled from their surroundings


def simulation_ndsm(out: Path) -> dict:
    """Clean height-above-ground for simulation (ndsm_sim.tif at SIM_RES): spikes removed, small holes filled,
    large holes left empty (reported; the simulation then falls back to drawn geometry there)."""
    from scipy.ndimage import distance_transform_edt, label, median_filter
    with rasterio.open(out / 'ndsm.tif') as src:
        k = SIM_RES / abs(src.res[0])
        w, h = max(1, int(src.width / k)), max(1, int(src.height / k))
        nd = src.read(1, out_shape=(h, w), resampling=Resampling.average, masked=True).astype(np.float32).filled(np.nan)
        tr = src.transform * src.transform.scale(src.width / w, src.height / h)
        crs = src.crs
    hole = np.isnan(nd)
    filled0 = np.where(hole, 0, nd)
    med = median_filter(filled0, size=5)
    spike = ~hole & (filled0 - med > SPIKE_M)
    lab, n = label(spike)
    if n:
        sizes = np.bincount(lab.ravel())
        spike &= sizes[lab] * SIM_RES**2 <= 4.0  # only isolated specks (≤ 4 m²); real objects are larger
    nd = np.where(spike, med, nd)
    nd = np.where(nd < 0, 0, nd)

    hl, nh = label(hole)
    small = np.zeros_like(hole)
    big_m2 = 0.0
    if nh:
        sizes = np.bincount(hl.ravel()) * SIM_RES**2
        small = hole & (sizes[hl] <= SMALL_HOLE_M2)
        big_m2 = float(sizes[1:][sizes[1:] > SMALL_HOLE_M2].sum())
    if small.any() and (~hole).any():
        idx = distance_transform_edt(hole, return_distances=False, return_indices=True)
        nd = np.where(small, nd[tuple(idx)], nd)

    prof = {'driver': 'GTiff', 'width': w, 'height': h, 'count': 1, 'dtype': 'float32', 'crs': crs, 'transform': tr,
            'nodata': -9999.0, 'compress': 'deflate'}
    with rasterio.open(out / 'ndsm_sim.tif', 'w', **prof) as dst:
        dst.write(np.where(np.isnan(nd), -9999.0, nd).astype(np.float32), 1)
    area = float((~hole).sum()) * SIM_RES**2 or 1.0
    rep = {'resolutionM': SIM_RES, 'spikesRemovedM2': round(float(spike.sum()) * SIM_RES**2, 1),
           'smallHolesFilledM2': round(float(small.sum()) * SIM_RES**2, 1), 'largeHolesM2': round(big_m2, 1),
           'dataAreaM2': round(area)}
    # roughness of ground that should be flat (paved, by the material map): a noise indicator, not an accuracy
    if (out / 'materials.tif').exists():
        mat = np.zeros((h, w), np.uint8)
        with rasterio.open(out / 'materials.tif') as m:
            reproject(rasterio.band(m, 1), mat, dst_transform=tr, dst_crs=crs, resampling=Resampling.mode, src_nodata=0, dst_nodata=0)
        paved = np.isin(mat, [1, 2]) & ~np.isnan(nd) & (nd < RAISED_GROUND_M)
        if paved.sum() > 100:
            rep['pavedGroundNoiseCm'] = round(100 * float(np.std(nd[paved])), 1)
    save_json((out / 'ndsm_sim.json'), rep)
    return rep


RAISED_GROUND_M = 1.0


GROUND_WINDOWS_M = (120.0, 60.0, 30.0)  # the widest exceeds the largest roof expected on a site
GROUND_STEP_M = 2.0      # a plateau this far above the ground estimate is a candidate structure
GROUND_WALL = 0.5        # share of its outline that must be a near-vertical step (walls; hills have gentle sides)
GROUND_ENCLOSED = 0.8   # share of the surroundings that must lie a full step below the patch (roofs stand free)
GROUND_LAWN = 0.10       # share of smooth green (lawn) above which a patch is a ground terrace, not a roof or canopy


def estimate_dtm(out: Path, window_m: float = 40.0) -> None:
    """Ground estimate from a DSM alone (no DTM supplied): morphological opening at 1 m with a window wider
    than the largest building, then smoothing. Rough; marked as estimated wherever it is used."""
    from scipy.ndimage import grey_opening, uniform_filter
    with rasterio.open(out / 'dsm.tif') as src:
        k = max(1.0, 1.0 / abs(src.res[0]))
        w, h = max(1, int(src.width / k)), max(1, int(src.height / k))
        z = src.read(1, out_shape=(h, w), resampling=Resampling.average, masked=True).astype(np.float32)
        tr = src.transform * src.transform.scale(src.width / w, src.height / h)
        crs = src.crs
    zf = z.filled(np.nan)
    fill = np.where(np.isnan(zf), np.nanpercentile(zf, 5), zf)
    n = max(3, int(window_m / abs(tr.a)))
    ground = uniform_filter(grey_opening(fill, size=(n, n)), size=max(3, n // 3))
    ground = np.where(np.isnan(zf), np.nan, np.minimum(ground, fill))
    prof = {'driver': 'GTiff', 'width': w, 'height': h, 'count': 1, 'dtype': 'float32', 'crs': crs, 'transform': tr,
            'nodata': -9999.0, 'compress': 'deflate'}
    with rasterio.open(out / 'dtm.tif', 'w', **prof) as dst:
        dst.write(np.where(np.isnan(ground), -9999.0, ground).astype(np.float32), 1)



def repair_dtm(out: Path) -> dict:
    """Put the ground back under large flat roofs and dense tree stands.

    ODM's ground filter (SMRF, 18 m default window) takes the top of anything wider than ~36 m for ground, so those
    buildings get zero height and cast no shade in the simulation. Here: a ground estimate from the DSM with a much
    wider window (morphological opening); where ODM's DTM sits well above it on a patch bounded mostly by steep steps
    (walls, canopy edges), the DTM is replaced by that estimate, shifted to match the true ground around the patch.
    Gentle hills, and terraces with lawns (smooth green: roofs and tree crowns are not), are left alone. The original is kept as dtm_odm.tif; running again starts from it."""
    from scipy.ndimage import (binary_dilation, binary_erosion, distance_transform_edt, grey_opening, label,
                               maximum_filter, minimum_filter, uniform_filter)
    orig = out / 'dtm_odm.tif'
    if not orig.exists():
        shutil.copy(out / 'dtm.tif', orig)
    with rasterio.open(out / 'dsm.tif') as ds, rasterio.open(orig) as dt:
        k = max(1.0, 1.0 / abs(ds.res[0]))
        w, h = max(1, int(ds.width / k)), max(1, int(ds.height / k))
        tr = ds.transform * ds.transform.scale(ds.width / w, ds.height / h)
        z = ds.read(1, out_shape=(h, w), resampling=Resampling.average, masked=True).astype(np.float32).filled(np.nan)
        g0 = np.full((h, w), np.nan, np.float32)
        reproject(rasterio.band(dt, 1), g0, dst_transform=tr, dst_crs=ds.crs, src_nodata=dt.nodata, dst_nodata=np.nan,
                  resampling=Resampling.average)
        dt_prof, dt_tr, dt_crs = dt.profile, dt.transform, dt.crs
        dtm = dt.read(1, masked=True).astype(np.float32).filled(np.nan)
        green = np.zeros((h, w), bool)
        if (out / 'ortho.tif').exists():
            with rasterio.open(out / 'ortho.tif') as o:
                if o.count >= 3:
                    r, g, b = (np.zeros((h, w), np.float32) for _ in range(3))
                    for band, a in zip((1, 2, 3), (r, g, b)):
                        reproject(rasterio.band(o, band), a, dst_transform=tr, dst_crs=ds.crs, resampling=Resampling.average)
                    green = (2 * g - r - b) / np.maximum(r + g + b, 1) > 0.05
    px = abs(tr.a)
    hole = np.isnan(z) | np.isnan(g0)
    if hole.all():
        return {'patches': 0, 'areaM2': 0.0}
    idx = distance_transform_edt(hole, return_distances=False, return_indices=True)
    zf, gf = z[tuple(idx)], g0[tuple(idx)]
    relief = maximum_filter(zf, 3) - minimum_filter(zf, 3)
    steep = relief > GROUND_STEP_M / 2
    lawn = green & (relief < 0.5)
    fixed = np.zeros(hole.shape, bool)
    new = gf.copy()
    ring_w = max(2, int(6 / px))
    for win in GROUND_WINDOWS_M:  # widest first; narrower passes find roofs standing on terraces
        n = max(3, int(win / px))
        est = uniform_filter(grey_opening(zf, size=(n, n)), size=max(3, int(10 / px)))
        cand = ~hole & (new - est > GROUND_STEP_M)
        lab, m = label(cand)
        for i in range(1, m + 1):
            reg = lab == i
            if reg.sum() * px * px < 50:  # small: SMRF handles these
                continue
            edge = reg & ~binary_erosion(reg)
            if (edge & binary_dilation(steep, iterations=2)).sum() < GROUND_WALL * edge.sum():
                continue
            if lawn[reg].mean() > GROUND_LAWN:
                continue
            ring = binary_dilation(reg, iterations=ring_w) & ~binary_dilation(reg, iterations=2) & ~cand & ~hole
            if ring.sum() < 10:
                continue
            # a roof stands above its surroundings all round; a terrace next to a pit or slope only on one side
            around = binary_dilation(reg, iterations=ring_w) & ~binary_dilation(reg, iterations=2) & ~hole
            if (zf[around] < np.median(zf[reg]) - GROUND_STEP_M).mean() < GROUND_ENCLOSED:
                continue
            new[reg] = est[reg] + float(np.median(new[ring] - est[ring]))  # opening sits low on slopes: re-level to the ring
            fixed |= reg
    rep = {'patches': int(label(fixed)[1]), 'areaM2': round(float(fixed.sum()) * px * px)}
    if fixed.any():
        corr = np.where(fixed, new - gf, 0).astype(np.float32)
        c = np.zeros(dtm.shape, np.float32)
        reproject(corr, c, src_transform=tr, src_crs=dt_crs, dst_transform=dt_tr, dst_crs=dt_crs,
                  resampling=Resampling.nearest)
        dtm = np.where(np.isnan(dtm), np.nan, dtm + c)
    with rasterio.open(out / 'dtm.tif', 'w', **(dt_prof | {'dtype': 'float32', 'nodata': -9999.0, 'compress': 'deflate'})) as dst:
        dst.write(np.where(np.isnan(dtm), -9999.0, dtm).astype(np.float32), 1)
    return rep
