"""3D camera visibility: frustum (rectangular pyramid, Tran et al. 2024 §3.2), line of sight through an obstacle grid
(Kim et al. 2019: cells behind an obstacle are invisible; Tran et al. 2024 Eq. 1-2: segment camera -> target blocked
or not), and pixel density on a person (SOLGUARD addition: seen / worker detectable / activity recognizable).

Coordinates: site metres (the analysis CRS), z = elevation. Pan = compass direction of the view (0 = north,
90 = east), tilt = degrees below the horizon.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Space:
    """Obstacle voxels + terrain on one horizontal grid. occ[ix, iy, iz] True = solid; ground[ix, iy] = terrain z."""
    x0: float
    y0: float
    z0: float
    res: float
    occ: np.ndarray
    ground: np.ndarray

    def ground_at(self, x, y):
        ix = np.clip(((np.asarray(x) - self.x0) / self.res).astype(int), 0, self.ground.shape[0] - 1)
        iy = np.clip(((np.asarray(y) - self.y0) / self.res).astype(int), 0, self.ground.shape[1] - 1)
        return self.ground[ix, iy]

    def with_boxes(self, boxes: list[dict]) -> 'Space':
        """Add obstacles the drone model misses (crane mast, new containers): axis-aligned boxes
        {x, y, w, l, h, base?} with x, y the centre, base the bottom z (default: terrain there)."""
        occ = self.occ.copy()
        nx, ny, nz = occ.shape
        for b in boxes:
            base = b.get('base')
            base = float(self.ground_at(b['x'], b['y'])) if base is None else float(base)
            i0, i1 = [int(np.floor((b['x'] + s * b['w'] / 2 - self.x0) / self.res)) for s in (-1, 1)]
            j0, j1 = [int(np.floor((b['y'] + s * b['l'] / 2 - self.y0) / self.res)) for s in (-1, 1)]
            k0, k1 = [int(np.floor((z - self.z0) / self.res)) for z in (base, base + b['h'])]
            occ[max(i0, 0):min(i1 + 1, nx), max(j0, 0):min(j1 + 1, ny), max(k0, 0):min(k1 + 1, nz)] = True
        return Space(self.x0, self.y0, self.z0, self.res, occ, self.ground)


def axes(pan_deg: float, tilt_deg: float) -> np.ndarray:
    """Rows: forward, right, up (unit vectors)."""
    p, t = np.radians(pan_deg), np.radians(tilt_deg)
    fwd = np.array([np.sin(p) * np.cos(t), np.cos(p) * np.cos(t), -np.sin(t)])
    right = np.array([np.cos(p), -np.sin(p), 0.0])
    up = np.cross(right, fwd)
    return np.stack([fwd, right, up])


def pan_tilt(fwd) -> tuple[float, float]:
    fwd = np.asarray(fwd, float) / np.linalg.norm(fwd)
    return float(np.degrees(np.arctan2(fwd[0], fwd[1])) % 360), float(np.degrees(-np.arcsin(np.clip(fwd[2], -1, 1))))


def line_of_sight(space: Space, cam, pts, step: float = 0.5, start_clear: float = 1.0, end_clear: float = 0.6,
                  chunk: int = 4096) -> np.ndarray:
    """True where the straight segment camera -> point crosses no solid voxel and stays above the terrain.
    The first `start_clear` m (the mount itself) and last `end_clear` m (the worker's own spot) are not tested."""
    cam = np.asarray(cam, float)
    pts = np.asarray(pts, float)
    out = np.ones(len(pts), bool)
    nx, ny, nz = space.occ.shape
    for a in range(0, len(pts), chunk):
        p = pts[a:a + chunk]
        d = p - cam
        L = np.linalg.norm(d, axis=1)
        u = d / np.maximum(L, 1e-9)[:, None]
        k = int(np.ceil(L.max() / step)) + 1 if len(L) else 0
        s = np.arange(k) * step  # (k,)
        valid = (s[None, :] >= start_clear) & (s[None, :] <= (L - end_clear)[:, None])
        q = cam[None, None, :] + u[:, None, :] * s[None, :, None]  # (n, k, 3)
        ix = np.floor((q[..., 0] - space.x0) / space.res).astype(np.int64)
        iy = np.floor((q[..., 1] - space.y0) / space.res).astype(np.int64)
        iz = np.floor((q[..., 2] - space.z0) / space.res).astype(np.int64)
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ixc, iyc = np.clip(ix, 0, nx - 1), np.clip(iy, 0, ny - 1)
        solid = inside & (iz >= 0) & (iz < nz) & space.occ[ixc, iyc, np.clip(iz, 0, nz - 1)]
        under = inside & (q[..., 2] < space.ground[ixc, iyc] - 0.1)
        out[a:a + chunk] = ~((solid | under) & valid).any(1)
    return out


def frustum(ax: np.ndarray, cam, pts, hfov: float, vfov: float, cylindrical: bool = False):
    """Depth along the view and whether each point is inside the pyramid (pinhole), or inside the angular sector of a
    stitched panoramic camera (cylindrical: horizontal angle from the view axis, elevation from the horizontal plane
    of the camera's view). For the cylindrical case the returned depth is the distance in the camera's x-z plane."""
    v = np.asarray(pts, float) - np.asarray(cam, float)
    z, x, y = v @ ax[0], v @ ax[1], v @ ax[2]
    if cylindrical:
        r = np.hypot(x, z)
        inside = (np.abs(np.arctan2(x, z)) <= np.radians(hfov) / 2) & (np.abs(np.arctan2(y, r)) <= np.radians(vfov) / 2) & (r > 0)
        return r, inside
    tz = np.maximum(z, 1e-9)
    inside = (z > 0) & (np.abs(x) / tz <= np.tan(np.radians(hfov) / 2)) & (np.abs(y) / tz <= np.tan(np.radians(vfov) / 2))
    return z, inside


def pixels_per_m(depth, width_px: int, hfov: float, cylindrical: bool = False):
    """Horizontal pixels per metre at a given depth (pinhole camera), or at a given distance (cylindrical panorama:
    the pixels are spread evenly over the angle, so px/m = width / (hfov in radians x distance))."""
    if cylindrical:
        return width_px / (np.radians(hfov) * np.maximum(depth, 1e-6))
    return width_px / (2.0 * np.maximum(depth, 1e-6) * np.tan(np.radians(hfov) / 2))


def depression(cam, pts):
    """Degrees below the horizon from the camera to each point (90 = straight down)."""
    v = np.asarray(pts, float) - np.asarray(cam, float)
    return np.degrees(np.arctan2(-v[..., 2], np.hypot(v[..., 0], v[..., 1])))


def levels(ax, cam, targets, seen, lens: dict, cfg: dict):
    """targets: (n, 3, 3) ankle / torso / head points of a worker on each cell; seen: (n, 3) line of sight.
    Returns three boolean arrays (n,): geometric (torso or head in view), detect (torso + head in view at the detection
    pixel density), recognize = activity recognizable by Agent 1 (whole body in view at the observation density, and
    the view not steeper than activity_max_depression_deg below the horizon)."""
    n = len(targets)
    cyl = lens.get('projection') == 'cylindrical'
    flat = targets.reshape(-1, 3)
    z, inside = frustum(ax, cam, flat, lens['hfov'], lens['vfov'], cyl)
    z, inside = z.reshape(n, 3), inside.reshape(n, 3)
    dist = np.linalg.norm(targets[:, 1, :] - np.asarray(cam, float), axis=1)
    ok = inside & seen & (dist <= cfg['max_range_m'])[:, None]
    ppm = pixels_per_m(z[:, 1], lens['width_px'], lens['hfov'], cyl)
    geom = ok[:, 1] | ok[:, 2]
    detect = ok[:, 1] & ok[:, 2] & (ppm >= cfg['detect_ppm'])
    steep = depression(cam, targets[:, 1, :]) > cfg.get('activity_max_depression_deg', 90.0)
    recog = ok.all(1) & (ppm >= cfg['recognize_ppm']) & ~steep
    return geom, detect, recog


def range_for(lens: dict, ppm: float) -> float:
    """Distance (along the view) at which the pixel density falls to `ppm`."""
    if lens.get('projection') == 'cylindrical':
        return float(lens['width_px'] / (np.radians(lens['hfov']) * ppm))
    return float(lens['width_px'] / (2.0 * ppm * np.tan(np.radians(lens['hfov']) / 2)))
