"""Automatic camera calibration: find a site camera's position, direction, zoom and lens bend from one picture and the
drone's 3D model, so nobody has to click 4 points (render-and-compare camera registration, as in MeshLoc, Panek et
al. 2022).

  1 scene     the drone point cloud (WebODM, coloured, site metres), thinned and cached once per site
  2 render    the scene seen from candidate camera positions (around a pin the user may drop, else along the site
              edge), at mast heights, facing in many directions
  3 match     camera picture <-> each render with ALIKED + LightGlue (kornia; BSD-3 / Apache-2.0 weights; SuperPoint
              is not used: its weights are for non-commercial research only)
  4 pose      each match in a render has a 3D point (from the render's depth): 2D-3D pairs -> PnP + RANSAC (OpenCV),
              trying zooms; then focal length + first lens-bend term refined on the inliers
  5 refine    render again from the found pose at the picture's size, match, solve again (twice)
  6 quality   inliers, reprojection error (px) and its size on the ground (m); below the thresholds it says so and the
              4-point clicking stays available

CameraPose.to_ground(uv) replaces the flat-ground homography: each foot pixel becomes a ray from the camera that
stops where it meets the terrain model (dem.tif), so slopes and level changes are handled.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCENE_POINTS = 6_000_000
RENDER_W = 640
MIN_INLIERS = 40
MAX_GROUND_ERR_M = 1.0
FOV_TRY = (45, 55, 65, 75, 90, 105)
AMBIGUOUS_M = 5.0       # two solutions this far apart ...
AMBIGUOUS_SHARE = 0.6   # ... with this share of the best one's matching points: ambiguous
MIN_DEPTH_SPREAD = 0.5  # (p90 - p10) / median depth of the matched points: below, zoom and distance can trade off


# ---------------------------------------------------------------- scene

@dataclass
class Scene:
    xyz: np.ndarray        # (n, 3) float32, metres relative to origin
    rgb: np.ndarray        # (n, 3) uint8
    origin: np.ndarray     # (3,) float64, site CRS
    crs: str
    ground: np.ndarray     # terrain heights (local z), float32
    g_inv: object          # affine: local x, y -> ground raster col, row

    def ground_z(self, x, y):
        c, r = self.g_inv * (np.asarray(x), np.asarray(y))
        r = np.clip(np.floor(r).astype(int), 0, self.ground.shape[0] - 1)
        c = np.clip(np.floor(c).astype(int), 0, self.ground.shape[1] - 1)
        return self.ground[r, c]


def build_scene(site: Path, cache: Path, n: int = SCENE_POINTS, seed: int = 0) -> Scene:
    """Coloured points from pointcloud.laz (thinned to n), the terrain from model/dem.tif; cached as an npz."""
    import rasterio
    from affine import Affine
    if not cache.exists():
        import laspy
        las = laspy.read(str(site / 'pointcloud.laz'))
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(las.points), min(n, len(las.points)), replace=False)
        xyz = np.c_[las.x[keep], las.y[keep], las.z[keep]].astype(np.float64)
        rgb = np.c_[las.red[keep], las.green[keep], las.blue[keep]]
        rgb = (rgb / (257.0 if rgb.max() > 255 else 1.0)).clip(0, 255).astype(np.uint8)
        origin = xyz.mean(0)
        crs = str(las.header.parse_crs() or '')
        np.savez(cache, xyz=(xyz - origin).astype(np.float32), rgb=rgb, origin=origin, crs=crs)
    d = np.load(cache, allow_pickle=False)
    origin = d['origin']
    model = site / 'model' if (site / 'model' / 'dem.tif').exists() else site
    with rasterio.open(model / 'dem.tif') as s:
        g = s.read(1, masked=True).filled(np.nan).astype(np.float32) - np.float32(origin[2])
        crs = str(d['crs']) or str(s.crs)
        tr = Affine.translation(-origin[0], -origin[1]) * s.transform  # raster -> local
        g = np.where(np.isfinite(g), g, np.nanmedian(g))
    return Scene(d['xyz'], d['rgb'], origin, crs or 'EPSG:32632', g, ~tr)


# ---------------------------------------------------------------- camera geometry

def intrinsics(w: int, h: int, fov_deg: float) -> np.ndarray:
    f = (w / 2) / np.tan(np.radians(fov_deg) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)


def look(c: np.ndarray, yaw_deg: float, pitch_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """World->camera rotation R and translation t for a camera at c, heading yaw (0 = +y north, clockwise), pitch
    (negative = looking down). Camera axes: x right, y down, z forward (OpenCV)."""
    yw, pt = np.radians(yaw_deg), np.radians(pitch_deg)
    fwd = np.array([np.sin(yw) * np.cos(pt), np.cos(yw) * np.cos(pt), np.sin(pt)])
    right = np.array([np.cos(yw), -np.sin(yw), 0.0])
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    return R, -R @ c


def render(sc: Scene, K: np.ndarray, R: np.ndarray, t: np.ndarray, w: int, h: int, dist: np.ndarray | None = None):
    """Colour image (h, w, 3) and depth (h, w; 0 = empty) of the scene seen by this camera. Nearest point per pixel
    (z-buffer); points seen through gaps (much farther than their neighbours) are removed; small holes are filled."""
    import cv2
    pc = sc.xyz @ R.T + t
    front = pc[:, 2] > 0.5
    pc, col = pc[front], sc.rgb[front]
    uv = pc[:, :2] / pc[:, 2:3]
    if dist is not None and abs(dist[0]) > 1e-9:  # radial lens bend (k1) on normalised coordinates
        r2 = (uv ** 2).sum(1, keepdims=True)
        uv = uv * (1 + dist[0] * r2)
    u = (K[0, 0] * uv[:, 0] + K[0, 2]).astype(np.int32)
    v = (K[1, 1] * uv[:, 1] + K[1, 2]).astype(np.int32)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z, col = u[ok], v[ok], pc[ok, 2].astype(np.float32), col[ok]
    lin = v * w + u
    order = np.argsort(z, kind='stable')
    _, first = np.unique(lin[order], return_index=True)
    pick = order[first]
    depth = np.zeros(h * w, np.float32)
    img = np.zeros((h * w, 3), np.uint8)
    depth[lin[pick]] = z[pick]
    img[lin[pick]] = col[pick]
    depth, img = depth.reshape(h, w), img.reshape(h, w, 3)
    big = np.where(depth > 0, depth, 1e6).astype(np.float32)
    near = cv2.erode(big, np.ones((7, 7), np.uint8))
    leak = (depth > 0) & (depth > 1.15 * near + 0.5)  # behind a closer surface: seen through a gap between points
    depth[leak] = 0
    hole = (depth == 0).astype(np.uint8)
    img = cv2.inpaint(img, hole, 3, cv2.INPAINT_TELEA)
    return img, depth


def backproject(K, R, t, uv: np.ndarray, depth: np.ndarray, dist=None) -> np.ndarray:
    """Pixels with camera depth -> local world points."""
    x = (uv[:, 0] - K[0, 2]) / K[0, 0]
    y = (uv[:, 1] - K[1, 2]) / K[1, 1]
    if dist is not None and abs(dist[0]) > 1e-9:  # undo k1 (two fixed-point steps are enough for small bends)
        xd, yd = x.copy(), y.copy()
        for _ in range(3):
            s = 1 + dist[0] * (x * x + y * y)
            x, y = xd / s, yd / s
    pc = np.c_[x * depth, y * depth, depth]
    return (pc - t) @ R  # R orthonormal: R^T (pc - t)


# ---------------------------------------------------------------- matching

class Matcher:
    """ALIKED keypoints + LightGlue matching (kornia)."""

    def __init__(self, device: str | None = None, max_kp: int = 2048):
        import torch
        import kornia.feature as KF
        self.torch, self.KF = torch, KF
        self.device = torch.device(device or 'cpu')
        self.det = KF.ALIKED.from_pretrained('aliked-n16', max_num_keypoints=max_kp, device=self.device).eval()
        self.lg = KF.LightGlueMatcher('aliked').to(self.device).eval()

    def features(self, img: np.ndarray):
        t = self.torch.from_numpy(img).permute(2, 0, 1).float()[None].to(self.device) / 255.0
        with self.torch.no_grad():
            f = self.det(t)[0]
        return f.keypoints, f.descriptors, img.shape[:2]

    def match(self, fa, fb) -> tuple[np.ndarray, np.ndarray]:
        (ka, da, hwa), (kb, db, hwb) = fa, fb
        if len(ka) < 8 or len(kb) < 8:
            return np.zeros((0, 2)), np.zeros((0, 2))
        la = self.KF.laf_from_center_scale_ori(ka[None], self.torch.full((1, len(ka), 1, 1), 10.0, device=self.device))
        lb = self.KF.laf_from_center_scale_ori(kb[None], self.torch.full((1, len(kb), 1, 1), 10.0, device=self.device))
        with self.torch.no_grad():
            _, idx = self.lg(da, db, la, lb, hw1=hwa, hw2=hwb)
        idx = idx.cpu().numpy()
        return ka.cpu().numpy()[idx[:, 0]], kb.cpu().numpy()[idx[:, 1]]


# ---------------------------------------------------------------- pose from 2D-3D pairs

def solve(uv: np.ndarray, X: np.ndarray, w: int, h: int, fov_guess: float | None = None, refine: bool = True,
          fov_fixed: float | None = None):
    """PnP + RANSAC over several zooms; then focal length and k1 refined on the inliers (principal point fixed at the
    centre, square pixels). Returns dict(K, dist, R, t, inliers, rms_px) or None."""
    import cv2
    if len(uv) < 12:
        return None
    best = None
    fovs = (fov_fixed,) if fov_fixed else (fov_guess,) if fov_guess else FOV_TRY
    for fov in fovs:
        K = intrinsics(w, h, fov)
        ok, rv, tv, inl = cv2.solvePnPRansac(X.astype(np.float64), uv.astype(np.float64), K, None, iterationsCount=2000,
                                             reprojectionError=max(4.0, w / 160), confidence=0.999, flags=cv2.SOLVEPNP_SQPNP)
        if ok and inl is not None and (best is None or len(inl) > len(best[3])):
            best = (K, rv, tv, inl.ravel())
    if best is None or len(best[3]) < 12:
        return None
    K, rv, tv, inl = best
    dist = np.zeros(5)
    if refine and len(inl) >= 30:
        flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
                 cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
        if fov_fixed:  # zoom known from the camera's specification: only the lens bend is fitted
            flags |= cv2.CALIB_FIX_FOCAL_LENGTH
        try:
            rms, K2, d2, rvs, tvs = cv2.calibrateCamera([X[inl].astype(np.float32)], [uv[inl].astype(np.float32)], (w, h),
                                                        K.copy(), dist.copy(), flags=flags)
            if np.isfinite(rms) and 0.3 * K[0, 0] < K2[0, 0] < 3 * K[0, 0] and abs(d2.ravel()[0]) < 1.0:
                K, dist, rv, tv = K2, d2.ravel(), rvs[0], tvs[0]
        except cv2.error:
            pass
        # re-select inliers with the refined camera
        pr, _ = cv2.projectPoints(X.astype(np.float64), rv, tv, K, dist)
        e = np.linalg.norm(pr.reshape(-1, 2) - uv, axis=1)
        inl = np.flatnonzero(e < max(4.0, w / 160))
    pr, _ = cv2.projectPoints(X[inl].astype(np.float64), rv, tv, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - uv[inl]) ** 2, 1)))) if len(inl) else np.inf
    R, _ = cv2.Rodrigues(rv)
    return {'K': K, 'dist': dist, 'R': R, 't': tv.ravel(), 'inliers': inl, 'rms_px': rms}


def pairs(m: Matcher, f_img, img_scale: float, sc: Scene, K, R, t, w, h, dist=None):
    """Render the scene from (K, R, t), match the picture to it, and return picture pixels (at the picture's full size)
    with their 3D points."""
    rimg, depth = render(sc, K, R, t, w, h, dist)
    a, b = m.match(f_img, m.features(rimg))
    if len(a) == 0:
        return np.zeros((0, 2)), np.zeros((0, 3)), rimg
    bi = np.round(b).astype(int)
    bi[:, 0] = bi[:, 0].clip(0, w - 1)
    bi[:, 1] = bi[:, 1].clip(0, h - 1)
    d = depth[bi[:, 1], bi[:, 0]]
    ok = d > 0
    X = backproject(K, R, t, b[ok], d[ok], dist)
    return a[ok] / img_scale, X, rimg


# ---------------------------------------------------------------- the search

def candidates(sc: Scene, pin_xy: np.ndarray | None, boundary_xy: np.ndarray | None):
    """Camera positions (local x, y, z) to try with their headings: around the pin, else along the site edge facing in."""
    out = []
    heights = (4.0, 8.0, 14.0, 25.0)
    pitches = (-15.0, -32.0, -50.0)
    if pin_xy is not None:
        for hgt in heights:
            z = float(sc.ground_z(pin_xy[0], pin_xy[1])) + hgt
            for yaw in range(0, 360, 30):
                for p in pitches:
                    out.append((np.array([pin_xy[0], pin_xy[1], z]), float(yaw), p))
        return out
    pts = boundary_xy if boundary_xy is not None and len(boundary_xy) >= 3 else None
    if pts is None:  # no boundary: a ring around the scene
        cx, cy = np.median(sc.xyz[:, 0]), np.median(sc.xyz[:, 1])
        rad = float(np.percentile(np.hypot(sc.xyz[:, 0] - cx, sc.xyz[:, 1] - cy), 80))
        pts = np.c_[cx + rad * np.cos(np.linspace(0, 2 * np.pi, 16, endpoint=False)),
                    cy + rad * np.sin(np.linspace(0, 2 * np.pi, 16, endpoint=False))]
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    seg = np.r_[pts, pts[:1]]
    ring = []
    for a, b in zip(seg[:-1], seg[1:]):
        n = max(1, int(np.hypot(*(b - a)) // 25))
        ring += [a + (b - a) * k / n for k in range(n)]
    for p in ring:
        inward = np.degrees(np.arctan2(cx - p[0], cy - p[1]))
        for hgt in (6.0, 15.0):
            z = float(sc.ground_z(p[0], p[1])) + hgt
            for dy in (-45, 0, 45):
                for pt in (-20.0, -40.0):
                    out.append((np.array([p[0], p[1], z]), inward + dy, pt))
    return out


def register(picture: np.ndarray, sc: Scene, pin_xy: np.ndarray | None = None, boundary_xy: np.ndarray | None = None,
             matcher: Matcher | None = None, progress=lambda p: None, top: int = 5, fov_deg: float | None = None) -> dict:
    """Find the camera from one picture (RGB). Returns the camera (K, dist, R, t in local scene metres), its quality,
    and whether it passes; never raises for a failed match (status 'failed')."""
    import cv2
    m = matcher or Matcher()
    H, W = picture.shape[:2]
    s = RENDER_W / W
    small = cv2.resize(picture, (RENDER_W, int(round(H * s))))
    w, h = small.shape[1], small.shape[0]
    f_small = m.features(small)
    cands = candidates(sc, pin_xy, boundary_xy)
    coarse = Scene(sc.xyz[::4], sc.rgb[::4], sc.origin, sc.crs, sc.ground, sc.g_inv)  # search on a quarter of the points
    scored = []
    for i, (c, yaw, pitch) in enumerate(cands):
        K = intrinsics(w, h, 70.0)
        R, t = look(c, yaw, pitch)
        a, X, _ = pairs(m, f_small, 1.0, coarse, K, R, t, w, h)
        scored.append((len(a), i))
        progress(0.7 * (i + 1) / len(cands))
    scored.sort(reverse=True)
    sols = []
    for n_match, i in scored[:top]:  # solve from the most promising views, keep the one with most inliers
        if n_match < 12:
            break
        c, yaw, pitch = cands[i]
        K0 = intrinsics(w, h, 70.0)
        R0, t0 = look(c, yaw, pitch)
        a, X, _ = pairs(m, f_small, 1.0, sc, K0, R0, t0, w, h)
        sol = solve(a, X, w, h, fov_fixed=fov_deg)
        if sol:
            sols.append(sol)
    sols.sort(key=lambda x: -len(x['inliers']))
    progress(0.8)
    if not sols:
        return {'status': 'failed', 'reason': 'no view of the 3D model matched the picture', 'tried': len(cands)}
    # refine at (up to) 1280 px: render from the found camera, match, solve again
    big_w = min(W, 1280)
    big_h = int(round(H * big_w / W))
    f_big = m.features(cv2.resize(picture, (big_w, big_h)))

    def refine(s0):
        sol, sol_w = s0, w
        for _ in range(2):
            Kb = sol['K'].copy()
            Kb[:2] *= big_w / sol_w
            Kb[0, 2], Kb[1, 2] = big_w / 2, big_h / 2
            sol_b = {**sol, 'K': Kb}
            a, X, _ = pairs(m, f_big, 1.0, sc, Kb, sol['R'], sol['t'], big_w, big_h, sol['dist'])
            nxt = solve(a, X, big_w, big_h, fov_guess=float(np.degrees(2 * np.arctan(big_w / 2 / Kb[0, 0]))), fov_fixed=fov_deg)
            if nxt is None or len(nxt['inliers']) < max(MIN_INLIERS // 2, 0.5 * len(sol['inliers'])):
                return sol_b, big_w
            sol, sol_w = nxt, big_w
        return sol, sol_w

    sol, sol_w = refine(sols[0])
    # ambiguity: another, clearly different camera position that still fits almost as well after the same refinement
    rival = None
    cb = -sol['R'].T @ sol['t']
    for o in sols[1:]:
        if np.linalg.norm((-o['R'].T @ o['t']) - cb) <= AMBIGUOUS_M:
            continue
        ro, _ = refine(o)
        d = float(np.linalg.norm((-ro['R'].T @ ro['t']) - cb))
        if d > AMBIGUOUS_M and len(ro['inliers']) >= AMBIGUOUS_SHARE * len(sol['inliers']):
            rival = (d, len(ro['inliers']))
            break
        if len(ro['inliers']) > len(sol['inliers']) and d > AMBIGUOUS_M:  # the rival is the better one: swap
            rival, sol = (d, len(sol['inliers'])), ro
            break
    progress(0.95)
    K_full = sol['K'].copy()
    K_full[:2] *= W / sol_w
    K_full[0, 2], K_full[1, 2] = W / 2, H / 2
    Rm, tv = sol['R'], sol['t']
    C = -Rm.T @ tv
    # size on the ground of the reprojection error: rms (px at sol_w) x median depth of the matched points / focal
    a, X, _ = pairs(m, f_big, 1.0, sc, sol['K'], Rm, tv, big_w, big_h, sol['dist']) if sol_w == big_w else (None, None, None)
    dz = (X @ Rm.T + tv)[:, 2] if X is not None and len(X) else np.array([30.0])
    depth_med = float(np.median(dz))
    # zoom and distance can trade off when all matched points are at similar distances (a far, flat view)
    spread = float((np.percentile(dz, 90) - np.percentile(dz, 10)) / max(depth_med, 1e-6)) if len(dz) > 10 else 0.0
    err_m = sol['rms_px'] * depth_med / sol['K'][0, 0]
    n_in = len(sol['inliers'])
    height = float(C[2] - sc.ground_z(C[0], C[1]))
    codes = []  # why a result is weak (the dashboard translates the codes)
    if n_in < MIN_INLIERS:
        codes.append({'code': 'few_points', 'n': n_in})
    if err_m > MAX_GROUND_ERR_M:
        codes.append({'code': 'ground_error', 'e': round(float(err_m), 1)})
    if rival:
        codes.append({'code': 'ambiguous', 'd': round(rival[0]), 'n': rival[1]})
    if fov_deg is None and spread < MIN_DEPTH_SPREAD:
        codes.append({'code': 'zoom_uncertain'})
    if not (0.5 <= height <= 80):
        codes.append({'code': 'height', 'h': round(height)})
    text = {'few_points': 'only {n} matching points', 'ground_error': 'about {e} m error on the ground',
            'ambiguous': 'another camera position {d} m away fits almost as well ({n} points)',
            'zoom_uncertain': 'zoom uncertain (matched points at similar distances)', 'height': 'camera {h} m above the ground is not plausible'}
    ok = not codes
    return {'status': 'ok' if ok else 'weak', 'reasons': codes,
            'reason': '; '.join(text[c['code']].format(**c) for c in codes) or None, 'height_m': round(height, 1),
            'depth_spread': round(spread, 2), 'fov_given': fov_deg, 'K': K_full.tolist(), 'dist': [float(x) for x in sol['dist'][:2]],
            'R': Rm.tolist(), 't': tv.tolist(), 'size': [W, H], 'inliers': n_in, 'rms_px': round(float(sol['rms_px']), 2),
            'ground_error_m': round(float(err_m), 2), 'camera_xyz_local': C.tolist(),
            'fov_deg': round(float(np.degrees(2 * np.arctan(W / 2 / K_full[0, 0]))), 1), 'tried': len(cands)}


# ---------------------------------------------------------------- using the result

class CameraPose:
    """Drop-in for geometry.Ground: image pixels -> site metres, by intersecting each pixel's ray with the terrain."""

    def __init__(self, cal: dict, sc: Scene):
        self.K = np.array(cal['K'], float)
        self.dist = np.array(cal.get('dist', [0, 0]) + [0, 0, 0], float)[:5]
        self.R = np.array(cal['R'], float)
        self.t = np.array(cal['t'], float)
        self.C = -self.R.T @ self.t
        self.sc = sc
        self.origin = sc.origin
        self.crs = sc.crs
        self.err = float(cal.get('ground_error_m') or 0.0)

    def rays(self, uv):
        import cv2
        uv = np.atleast_2d(np.asarray(uv, np.float64))
        n = cv2.undistortPoints(uv.reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        d = np.c_[n, np.ones(len(n))] @ self.R  # R^T [x, y, 1]
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def to_ground(self, uv, max_m: float = 400.0, step: float = 0.5) -> np.ndarray:
        """Site coordinates (CRS metres) where each pixel's ray meets the terrain; NaN where it never does."""
        uv = np.atleast_2d(np.asarray(uv, np.float64))
        out = np.full((len(uv), 2), np.nan)
        good = np.isfinite(uv).all(1)
        if not good.any():
            return out
        d = self.rays(uv[good])
        hit = np.full((len(d), 2), np.nan)
        prev = np.zeros(len(d))
        done = np.zeros(len(d), bool)
        for s in np.arange(step, max_m, step):
            p = self.C + d * s
            below = ~done & (p[:, 2] <= self.sc.ground_z(p[:, 0], p[:, 1]))
            if below.any():
                lo, hi = prev[below], np.full(below.sum(), s)
                for _ in range(6):  # bisection between the last point above and the first below the ground
                    mid = (lo + hi) / 2
                    q = self.C + d[below] * mid[:, None]
                    under = q[:, 2] <= self.sc.ground_z(q[:, 0], q[:, 1])
                    hi, lo = np.where(under, mid, hi), np.where(under, lo, mid)
                q = self.C + d[below] * hi[:, None]
                hit[below] = q[:, :2]
                done |= below
            prev = np.where(done, prev, s)
            if done.all():
                break
        out[good] = hit + self.origin[:2]
        return out

    def reprojection_error_m(self) -> float:
        return self.err

    def metres_per_pixel(self, uv) -> float:
        a, b = self.to_ground([uv, [uv[0] + 1, uv[1]]])
        return float(np.linalg.norm(b - a))


def save_overlay(picture: np.ndarray, sc: Scene, cal: dict, path: Path):
    """The picture with the model's points drawn over it where the found camera says they are (for the user to check)."""
    import cv2
    K, dist = np.array(cal['K']), np.array(cal['dist'] + [0, 0, 0])[:5]
    R, t = np.array(cal['R']), np.array(cal['t'])
    H, W = picture.shape[:2]
    rimg, depth = render(sc, K, R, t, W, H, dist)
    edges = cv2.Canny(cv2.cvtColor(rimg, cv2.COLOR_RGB2GRAY), 60, 160)
    out = picture.copy()
    out[edges > 0] = (255, 200, 0)
    cv2.imwrite(str(path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def to_json(cal: dict) -> str:
    return json.dumps(cal)
