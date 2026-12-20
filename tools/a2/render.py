"""Synthetic drone photos of a ground target with a known size, for Test A2 (software validation, NOT a field test).

Independent of SOLGUARD: plain pinhole-camera geometry written here, no planner, no detector code. Each photo comes
with its ground truth (the GSD at the target, computed analytically from the camera and the distance).

Scene: flat ground (z = 0) with a light gravel texture; a 1.0 x 1.0 m checkerboard (4 x 4 squares of 0.25 m) inside a
white 0.15 m border, centred at (tx, ty). Camera at height H above the ground, looking straight down (pitch -90) or
tilted by `tilt_deg` about the image x-axis; optional radial lens distortion (Brown k1, k2), defocus blur, noise, JPEG.

Rendering: for every pixel (2 x 2 samples), undistort, cast the ray, intersect the ground, read the board/texture
colour. Ground truth GSD at the board centre for a straight-down camera = pixel pitch x H / f (all in metres).
"""
import json
import math
from pathlib import Path

import numpy as np


def _ground_colour(X: np.ndarray, Y: np.ndarray, board: dict, rng_tex: np.ndarray) -> np.ndarray:
    W, n, border = board['size_m'], board['squares'], board['border_m']
    u, v = X - (board['x'] - W / 2), Y - (board['y'] - W / 2)
    # gravel: smooth texture from a fixed random field, values 95..140
    ix = np.floor(X * 20).astype(np.int64) % rng_tex.shape[1]
    iy = np.floor(Y * 20).astype(np.int64) % rng_tex.shape[0]
    g = 95 + 45 * rng_tex[iy, ix]
    inb = (u >= -border) & (u < W + border) & (v >= -border) & (v < W + border)
    g = np.where(inb, 235.0, g)                                         # white border
    onb = (u >= 0) & (u < W) & (v >= 0) & (v < W)
    sq = (np.floor(u / (W / n)).astype(np.int64) + np.floor(v / (W / n)).astype(np.int64)) % 2
    return np.where(onb, np.where(sq == 0, 20.0, 235.0), g)


def render(cam: dict, H: float, *, board_xy=(0.0, 0.0), tilt_deg=0.0, yaw_deg=0.0, k1=0.0, k2=0.0, blur_px=0.0,
           noise=2.0, image_offset_px=(0.0, 0.0), seed=1) -> tuple[np.ndarray, dict]:
    """cam: width_px, height_px, sensor_w_mm, focal_mm. Returns (8-bit grey image, ground truth)."""
    w, h = cam['width_px'], cam['height_px']
    pitch = cam['sensor_w_mm'] / 1000 / w                               # m per pixel on the sensor
    f = cam['focal_mm'] / 1000
    fpx = f / pitch                                                      # focal length in pixels
    cx, cy = (w - 1) / 2, (h - 1) / 2
    # where the board appears: place the camera so the board centre is at image_offset_px from the image centre
    ox, oy = image_offset_px
    bx, by = board_xy
    camx, camy = bx - ox * H / fpx, by + oy * H / fpx                   # straight-down approximation for the placement
    board = {'x': bx, 'y': by, 'size_m': 1.0, 'squares': 4, 'border_m': 0.15}
    rng = np.random.default_rng(seed)
    tex = rng.random((256, 256))
    tex = (tex + np.roll(tex, 1, 0) + np.roll(tex, 1, 1) + np.roll(tex, (1, 1), (0, 1))) / 4
    t, yw = math.radians(tilt_deg), math.radians(yaw_deg)
    # camera axes in the world: x right (east), y down the image (south), z forward (down); then tilt about x, yaw about z
    R0 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    Rt = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    Ry = np.array([[math.cos(yw), -math.sin(yw), 0], [math.sin(yw), math.cos(yw), 0], [0, 0, 1]])
    R = Ry @ R0 @ Rt                                                     # camera -> world
    C = np.array([camx, camy, H])
    def shade(xs, rows, n):
        """Mean colour of each pixel from n x n samples (a pixel covers +-0.5 around its integer centre)."""
        offs = (np.arange(n) + 0.5) / n - 0.5
        acc = np.zeros((len(rows), len(xs)))
        for sy in offs:
            for sx in offs:
                px, py = np.meshgrid(xs + sx, rows + sy)
                xd, yd = (px - cx) / fpx, (py - cy) / fpx                # distorted normalised coordinates
                xu, yu = xd.copy(), yd.copy()
                for _ in range(8):                                       # invert Brown radial distortion
                    r2 = xu * xu + yu * yu
                    d = 1 + k1 * r2 + k2 * r2 * r2
                    xu, yu = xd / d, yd / d
                dirs = np.stack([xu, yu, np.ones_like(xu)], -1) @ R.T
                s = -C[2] / dirs[..., 2]
                X, Y = C[0] + s * dirs[..., 0], C[1] + s * dirs[..., 1]
                acc += _ground_colour(X, Y, board, tex)
        return acc / (n * n)

    img = np.zeros((h, w), np.float32)
    xs = np.arange(w, dtype=np.float64)
    for r0 in range(0, h, 256):                                          # whole photo: 2 x 2 samples
        rows = np.arange(r0, min(h, r0 + 256), dtype=np.float64)
        img[r0:r0 + len(rows)] = shade(xs, rows, 2)
    # the target and its border: 12 x 12 samples, so its edges are exact to about 1/24 px (no staircase bias)
    pts = []
    for X in (bx - 0.8, bx + 0.8):
        for Y in (by - 0.8, by + 0.8):
            pc = R.T @ (np.array([X, Y, 0.0]) - C)
            xu, yu = pc[0] / pc[2], pc[1] / pc[2]
            r2 = xu * xu + yu * yu
            dd = 1 + k1 * r2 + k2 * r2 * r2
            pts.append((cx + fpx * xu * dd, cy + fpx * yu * dd))
    x0, x1 = max(0, int(min(p[0] for p in pts)) - 3), min(w, int(max(p[0] for p in pts)) + 4)
    y0, y1 = max(0, int(min(p[1] for p in pts)) - 3), min(h, int(max(p[1] for p in pts)) + 4)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = shade(np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64), 12)
    if blur_px > 0:
        import cv2
        img = cv2.GaussianBlur(img, (0, 0), blur_px)
    img = img + rng.normal(0, noise, img.shape)
    out = np.clip(img, 0, 255).astype(np.uint8)
    # ground truth: distance along the optical axis to the board centre and the GSD there
    v = np.array([bx, by, 0.0]) - C
    depth = float(v @ (R @ np.array([0, 0, 1.0])))
    truth = {'camera': cam, 'heightM': H, 'tiltDeg': tilt_deg, 'yawDeg': yaw_deg, 'k1': k1, 'k2': k2, 'blurPx': blur_px, 'noise': noise,
             'board': {'sizeM': 1.0, 'squares': [4, 4], 'borderM': 0.15}, 'imageOffsetPx': list(image_offset_px),
             'pixelPitchM': pitch, 'focalM': f, 'focalPx': fpx,
             'gsdNadirM': pitch * H / f,                                  # the planner's definition: straight down at height H
             'gsdAtTargetM': pitch * depth / f,                           # at the board (differs when tilted)
             'distanceToTargetM': float(np.linalg.norm(v))}
    return out, truth


def save(path: Path, img: np.ndarray, truth: dict, quality: int = 95):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    path.with_suffix('.truth.json').write_text(json.dumps(truth, indent=1))
