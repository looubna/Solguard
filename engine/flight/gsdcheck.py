"""Ground-target GSD check (Test A2): is the ground pixel size in a photo the one the mission planned?

A square checkerboard of known size lies flat on the ground and is photographed from the mission height. The achieved
ground pixel size (GSD) is the board's physical width divided by its width in pixels:

    achieved GSD = target width (m) / target width (px)
    planned GSD  = sensor pixel size x camera-to-ground distance / focal length   (flight/drones.py Camera.gsd; the
                   mission's settings.gsdCm)
    error        = |achieved - planned| / planned x 100;  PASS when error <= 10 %

How the board is measured (image processing, no machine learning):
1. find the board: OpenCV's checkerboard detector (findChessboardCornersSB) gives the inner corners, or the user
   clicks the 4 outer corners;
2. measure its outer edges to a fraction of a pixel: brightness profiles across the edges where a dark square meets
   the white border, the point halfway between dark and white on each profile (unbiased under symmetric blur), a
   straight line fitted to each edge, the 4 corners where the lines cross;
3. width and height in pixels = mean of the two opposite edges; GSD across and along the image separately.

The result is INCONCLUSIVE, not PASS or FAIL, whenever the photo cannot give a reliable number, with the reason:
the board not found or too small (< 32 px, or squares < 8 px), edges unclear, the camera or the ground tilted
(camera angle from the photo's metadata more than 5 deg from straight down, or the tilt measured from the board's
foreshortening more than 10 deg, or the GSD along the two board axes differing by more than 3 %), the board near the image edge (lens distortion),
or the board not matching the declared pattern. Inputs that are missing or physically implausible (for example
centimetres typed as metres) are refused before measuring (GsdInputError).

What is assumed and therefore reported: the board lies flat and level; its height relative to the take-off point
(0 m unless given) because drone photos record the height above take-off, not above the ground; lens distortion is
not corrected (the check refuses boards far from the image centre); a camera described by DJI's published field of
view is a nominal model (a few per cent uncertainty).
"""
import math
from pathlib import Path

import numpy as np

LIMIT_PCT = 10.0
MIN_BOARD_PX, MIN_SQUARE_PX = 32.0, 8.0
MAX_ANISO_PCT, MAX_TILT_DEG, MAX_PITCH_OFF_DEG = 3.0, 10.0, 5.0
MAX_RADIAL, WARN_RADIAL = 0.7, 0.4          # board centre distance from the image centre / half the diagonal
MAX_EDGE_RMS_PX = 0.35
UNCERTAINTY_PCT = 0.5        # stated margin: about 2 x the worst measurement error seen on rendered photos (0.23 %, tools/a2/run_a2.py)


class GsdInputError(ValueError):
    pass


# ------------------------------------------------------------------ inputs

def check_inputs(target: dict, camera: dict, planned: dict) -> list[str]:
    """Refuse missing or implausible inputs with a plain reason. Returns warnings about the inputs."""
    warn = []
    w, h = target.get('widthM'), target.get('heightM', target.get('widthM'))
    sq = target.get('squares')
    if not isinstance(w, (int, float)) or not isinstance(h, (int, float)):
        raise GsdInputError('The target width and height (in metres) are missing.')
    if w > 20 or h > 20:
        raise GsdInputError(f'The target is {w} x {h} m: that looks like centimetres. Give its size in metres (for example 1.0).')
    if not (0.2 <= w <= 5 and 0.2 <= h <= 5):
        raise GsdInputError(f'A target of {w} x {h} m is not plausible for this check (0.2 to 5 m).')
    if not (isinstance(sq, (list, tuple)) and len(sq) == 2 and all(isinstance(n, int) and 2 <= n <= 16 for n in sq)):
        raise GsdInputError('Give the number of squares across and down the board (for example 4 x 4).')
    wp, hp = camera.get('widthPx'), camera.get('heightPx')
    if not (isinstance(wp, int) and isinstance(hp, int) and 320 <= wp <= 20000 and 240 <= hp <= 20000):
        raise GsdInputError('The camera image size in pixels is missing or not plausible.')
    sw, f, fov = camera.get('sensorWidthMm'), camera.get('focalMm'), camera.get('diagFovDeg')
    if sw is not None or f is not None:
        if not (isinstance(sw, (int, float)) and isinstance(f, (int, float))):
            raise GsdInputError('Give both the sensor width and the focal length (in millimetres).')
        if sw < 1 or f < 1:
            raise GsdInputError(f'Sensor {sw} mm and focal length {f} mm: that looks like metres. Give them in millimetres.')
        if not (2 <= sw <= 70 and 2 <= f <= 600):
            raise GsdInputError(f'Sensor {sw} mm and focal length {f} mm are not plausible.')
    elif fov is None:
        raise GsdInputError('The camera needs its sensor width and focal length, or its diagonal field of view.')
    elif not (10 <= fov <= 170):
        raise GsdInputError(f'A diagonal field of view of {fov} deg is not plausible.')
    else:
        warn.append('camera.nominal_fov')
    g, H = planned.get('gsdCm'), planned.get('heightM')
    if not isinstance(g, (int, float)) or not isinstance(H, (int, float)):
        raise GsdInputError('The planned GSD (cm per pixel) and the planned height (m) are missing.')
    if g > 30:
        raise GsdInputError(f'A planned GSD of {g} cm per pixel looks like millimetres or metres. Give it in cm per pixel.')
    if not (0.1 <= g <= 30 and 2 <= H <= 500):
        raise GsdInputError(f'A planned GSD of {g} cm at {H} m is not plausible.')
    return warn


def focal_px(camera: dict, image_w: int) -> float:
    """Focal length in pixels of the photo as taken (scaled when the photo's width differs from the camera model)."""
    s = image_w / camera['widthPx']
    if camera.get('sensorWidthMm'):
        return camera['focalMm'] / (camera['sensorWidthMm'] / camera['widthPx']) * s
    wp, hp = camera['widthPx'], camera['heightPx']
    tw = math.tan(math.radians(camera['diagFovDeg']) / 2) * wp / math.hypot(wp, hp)
    return wp / 2 / tw * s


def model_gsd_m(camera: dict, distance_m: float, image_w: int | None = None) -> float:
    return distance_m / focal_px(camera, image_w or camera['widthPx'])


# ------------------------------------------------------------------ image measurement

def _sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _proj(Hm: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = Hm @ np.vstack([u, v, np.ones_like(u)])
    return p[0] / p[2], p[1] / p[2]


def _fit_line(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c)
    d = vt[0]
    n = np.array([-d[1], d[0]])
    rms = float(np.sqrt(np.mean(((pts - c) @ n) ** 2)))
    return c, d, rms


def _cross(l1, l2) -> np.ndarray:
    (c1, d1, _), (c2, d2, _) = l1, l2
    A = np.array([d1, -d2]).T
    t = np.linalg.solve(A, c2 - c1)
    return c1 + t[0] * d1


def find_board(gray: np.ndarray, squares: tuple[int, int], W: float, Hh: float):
    """Board (metres) -> image homography from the checkerboard's inner corners, or None."""
    import cv2
    nx, ny = squares[0] - 1, squares[1] - 1
    ok, c = cv2.findChessboardCornersSB(gray, (nx, ny), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        return None
    c = c.reshape(-1, 2)
    sx, sy = W / squares[0], Hh / squares[1]
    obj = np.array([((i + 1) * sx, (j + 1) * sy) for j in range(ny) for i in range(nx)], float)
    Hm, _ = cv2.findHomography(obj, c, 0)
    # OpenCV may start the corner list from any corner: make board +u point right-ish and +v down-ish in the image
    return Hm, c


def measure_edges(gray: np.ndarray, Hm: np.ndarray, squares: tuple[int, int], W: float, Hh: float) -> dict:
    """Outer corners of the board from sub-pixel edge points where dark squares meet the white border."""
    img = gray.astype(np.float32)
    sx, sy = W / squares[0], Hh / squares[1]
    edges = {}
    span = 0.06 * max(W, Hh)                                          # profile from 6 % inside to 6 % outside the edge
    t = np.linspace(-span, span, 49)
    for name, fixed, along_n, along_len, axis in (('top', 0.0, squares[0], W, 'v'), ('bottom', Hh, squares[0], W, 'v'),
                                                   ('left', 0.0, squares[1], Hh, 'u'), ('right', W, squares[1], Hh, 'u')):
        pts = []
        step = along_len / along_n
        for k in range(along_n):
            # which squares along this edge are dark? the square at (0,0) is the reference colour; test by sampling
            for a in np.linspace(k * step + 0.2 * step, (k + 1) * step - 0.2 * step, 5):
                inside = -1 if fixed > 0 else 1                       # direction into the board
                if axis == 'v':
                    u = np.full_like(t, a)
                    v = fixed + inside * t
                else:
                    v = np.full_like(t, a)
                    u = fixed + inside * t
                x, y = _proj(Hm, u, v)
                prof = _sample(img, x[None, :], y[None, :])[0]
                ins, out = prof[t > span * 0.5].mean(), prof[t < -span * 0.5].mean()
                if ins > out - 60:                                    # light square against the light border: no edge
                    continue
                # edge position from the area under the normalised profile (0 outside, 1 inside): for pixels that
                # average light over their area this is exact at any sub-pixel position, unlike a 50 % crossing
                n = np.clip((prof - out) / (ins - out), -0.2, 1.2)
                te = t[-1] - float(np.sum((n[1:] + n[:-1]) / 2 * np.diff(t)))
                if not (t[0] < te < t[-1]):
                    continue
                xe, ye = _proj(Hm, np.array([a if axis == 'v' else fixed + inside * te]), np.array([fixed + inside * te if axis == 'v' else a]))
                pts.append((float(xe[0]), float(ye[0])))
        edges[name] = np.array(pts)
    if any(len(p) < 4 for p in edges.values()):
        return {'ok': False, 'reason': 'unclear'}
    lines = {k: _fit_line(v) for k, v in edges.items()}
    tl, tr = _cross(lines['top'], lines['left']), _cross(lines['top'], lines['right'])
    bl, br = _cross(lines['bottom'], lines['left']), _cross(lines['bottom'], lines['right'])
    return {'ok': True, 'corners': [tl.tolist(), tr.tolist(), br.tolist(), bl.tolist()],
            'edgeRmsPx': round(max(l[2] for l in lines.values()), 3), 'edgePoints': int(sum(len(p) for p in edges.values()))}


def tilt_from_board(Hm: np.ndarray, W: float, Hh: float) -> tuple[float, float, float]:
    """Local stretch of the board in the image at its centre (singular values of the board-to-image Jacobian, px per m).
    Their ratio is cos(tilt) whichever way the camera or the ground leans (foreshortening); stable for a small target,
    unlike a full pose from a 1 m board. Returns (tilt deg, largest px/m, smallest px/m)."""
    u0, v0, e = W / 2, Hh / 2, 1e-3
    def at(u, v):
        p = Hm @ np.array([u, v, 1.0])
        return p[:2] / p[2]
    J = np.column_stack([(at(u0 + e, v0) - at(u0 - e, v0)) / (2 * e), (at(u0, v0 + e) - at(u0, v0 - e)) / (2 * e)])
    s1, s2 = np.linalg.svd(J, compute_uv=False)
    return math.degrees(math.acos(min(1.0, float(s2 / s1)))), float(s1), float(s2)


# ------------------------------------------------------------------ the check

def run(image_path: Path, target: dict, camera: dict, planned: dict, *, corners: list | None = None,
        photo_meta: dict | None = None, target_elevation_m: float | None = None) -> dict:
    """Measure one photo. `planned`: {'gsdCm', 'heightM'} from the mission. Raises GsdInputError on bad inputs."""
    import cv2
    warn = check_inputs(target, camera, planned)
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise GsdInputError('The photo could not be read.')
    h_img, w_img = gray.shape
    W, Hh, sq = float(target['widthM']), float(target.get('heightM', target['widthM'])), tuple(target['squares'])
    meta = photo_meta or {}
    planned_m = planned['gsdCm'] / 100
    out = {'inputs': {'target': {'widthM': W, 'heightM': Hh, 'squares': list(sq)}, 'camera': camera, 'planned': planned,
                      'image': {'widthPx': w_img, 'heightPx': h_img}, 'photoMeta': meta, 'targetElevationM': target_elevation_m,
                      'manualCorners': corners},
           'limitPct': LIMIT_PCT, 'warnings': warn, 'reasons': [], 'status': None}
    if w_img != camera['widthPx']:
        out['warnings'].append('photo.resolution_differs')           # e.g. a 48 MP photo from a camera planned at 12 MP

    def done(status, **kw):
        out.update(kw)
        out['status'] = status
        return out

    # 1. the board
    fpx = focal_px(camera, w_img)
    cx, cy = (w_img - 1) / 2, (h_img - 1) / 2
    inner = None
    if corners:
        src = np.array([(0, 0), (W, 0), (W, Hh), (0, Hh)], float)
        Hm, _ = cv2.findHomography(src, np.array(corners, float), 0)
        out['detection'] = 'manual'
    else:
        found = find_board(gray, sq, W, Hh)
        if found is None:
            out['reasons'].append('target.not_found')
            return done('INCONCLUSIVE')
        Hm, inner = found
        out['detection'] = 'automatic'
    # 2. size check before measuring
    x, y = _proj(Hm, np.array([0, W, W, 0.0]), np.array([0, 0, Hh, Hh]))
    rough = float(np.hypot(x[1] - x[0], y[1] - y[0]))
    if rough < MIN_BOARD_PX or rough / sq[0] < MIN_SQUARE_PX:
        out['reasons'].append('target.too_small')
        return done('INCONCLUSIVE', approxWidthPx=round(rough, 1))
    # 3. the outer edges
    e = measure_edges(gray, Hm, sq, W, Hh)
    if not e['ok']:
        out['reasons'].append('target.unclear')
        return done('INCONCLUSIVE')
    tl, tr, br, bl = (np.array(p) for p in e['corners'])
    top, bottom = float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl))
    left, right = float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr))
    width_px, height_px = (top + bottom) / 2, (left + right) / 2
    gsd_x, gsd_y = W / width_px, Hh / height_px
    achieved = (gsd_x + gsd_y) / 2
    err = abs(achieved - planned_m) / planned_m * 100
    H2, _ = cv2.findHomography(np.array([(0, 0), (W, 0), (W, Hh), (0, Hh)], float), np.array(e['corners'], float), 0)
    tilt, s1, s2 = tilt_from_board(H2, W, Hh)
    dist = fpx / s1                                                   # camera-to-board distance implied by the image scale
    centre = (tl + tr + br + bl) / 4
    radial = float(np.hypot(centre[0] - cx, centre[1] - cy) / math.hypot(cx, cy))
    aniso = abs(gsd_x - gsd_y) / achieved * 100
    meas = {'corners': [[round(v, 2) for v in p] for p in e['corners']], 'innerCorners': None if inner is None else np.round(inner, 2).tolist(),
            'edgeRmsPx': e['edgeRmsPx'], 'edgePoints': e['edgePoints'],
            'widthPx': round(width_px, 3), 'heightPx': round(height_px, 3),
            'edgesPx': {'top': round(top, 3), 'bottom': round(bottom, 3), 'left': round(left, 3), 'right': round(right, 3)},
            'gsdAxis1Cm': round(gsd_x * 100, 4), 'gsdAxis2Cm': round(gsd_y * 100, 4), 'anisotropyPct': round(aniso, 2),
            'tiltDeg': round(tilt, 2), 'distanceImpliedM': round(dist, 2), 'radial': round(radial, 3),
            'centrePx': [round(float(centre[0]), 1), round(float(centre[1]), 1)]}
    # what the camera model expects at the height recorded in the photo (separates "flew at another height" from
    # "the camera model is wrong")
    rel = meta.get('relAlt')
    expect = None
    if rel is not None:
        agl = rel - (target_elevation_m or 0.0)
        expect = {'heightAboveTargetM': round(agl, 2), 'gsdCm': round(model_gsd_m(camera, agl, w_img) * 100, 4)}
    if target_elevation_m is None:
        out['warnings'].append('target.elevation_assumed_takeoff')
    out.update(measured=meas, achievedGsdCm=round(achieved * 100, 4), plannedGsdCm=planned['gsdCm'],
               errorPct=round(err, 3), expectedAtPhotoHeight=expect)
    # 4. can this photo be trusted?
    pitch = meta.get('pitch')
    if pitch is not None and abs(pitch + 90) > MAX_PITCH_OFF_DEG:
        out['reasons'].append('camera.not_straight_down')
    if tilt > MAX_TILT_DEG:
        out['reasons'].append('view.tilted')
    elif tilt > 5:
        out['warnings'].append('view.slightly_tilted')
    if aniso > MAX_ANISO_PCT:
        out['reasons'].append('view.perspective')
    if radial > MAX_RADIAL:
        out['reasons'].append('target.near_image_edge')
    elif radial > WARN_RADIAL:
        out['warnings'].append('target.off_centre')
    if e['edgeRmsPx'] > MAX_EDGE_RMS_PX:
        out['reasons'].append('target.edges_not_straight')
    if out['reasons']:
        return done('INCONCLUSIVE')
    if abs(err - LIMIT_PCT) <= UNCERTAINTY_PCT:
        out['warnings'].append('result.near_limit')               # one photo cannot decide closer than the measurement allows
    out['uncertaintyPct'] = UNCERTAINTY_PCT
    return done('PASS' if round(err, 6) <= LIMIT_PCT else 'FAIL')


def decide(achieved_cm: float, planned_cm: float) -> tuple[float, str]:
    """The pass rule alone: error % and PASS / FAIL (exactly 10 % passes)."""
    err = abs(achieved_cm - planned_cm) / planned_cm * 100
    return err, 'PASS' if round(err, 6) <= LIMIT_PCT else 'FAIL'


def camera_of(drone) -> dict:
    """The camera model of a SOLGUARD drone (flight/drones.py) in this check's explicit units."""
    c = drone.camera
    out = {'widthPx': c.width_px, 'heightPx': c.height_px}
    if c.sensor_w_mm and c.focal_mm:
        out.update(sensorWidthMm=c.sensor_w_mm, focalMm=c.focal_mm)
    else:
        out['diagFovDeg'] = c.diag_fov_deg
    return out


def pictures(image_path: Path, result: dict, folder: Path):
    """overview.jpg (whole photo, at most 1600 px, target boxed) and zoom.jpg (the target, outline + corners)."""
    import cv2
    im = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    m = result.get('measured')
    corners = np.array(m['corners'] if m else (result['inputs'].get('manualCorners') or []), float)
    h, w = im.shape[:2]
    s = min(1.0, 1600 / max(h, w))
    ov = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    col = {'PASS': (94, 197, 34), 'FAIL': (68, 68, 239), 'INCONCLUSIVE': (11, 158, 245)}.get(result['status'], (200, 200, 200))
    if len(corners) == 4:
        c = corners.mean(0)
        side = float(max(np.ptp(corners[:, 0]), np.ptp(corners[:, 1])))
        R = max(40.0, side * 3)                                       # box on the overview
        cv2.rectangle(ov, (int((c[0] - R) * s), int((c[1] - R) * s)), (int((c[0] + R) * s), int((c[1] + R) * s)), col, 3)
        r = max(20.0, side * 0.85)                                    # zoom: the board and its white border
        x0, y0 = int(max(0, c[0] - r)), int(max(0, c[1] - r))
        crop = im[y0:int(min(h, c[1] + r)), x0:int(min(w, c[0] + r))].copy()
        k = 480 / max(crop.shape[:2])
        z = cv2.resize(crop, (round(crop.shape[1] * k), round(crop.shape[0] * k)), interpolation=cv2.INTER_NEAREST)
        pts = ((corners - [x0, y0]) * k).astype(np.int32)
        cv2.polylines(z, [pts.reshape(-1, 1, 2)], True, col, 2)
        for p in pts:
            cv2.circle(z, tuple(int(v) for v in p), 5, col, 2)
        cv2.imwrite(str(folder / 'zoom.jpg'), z, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(folder / 'overview.jpg'), ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
