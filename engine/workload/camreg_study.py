"""Test of automatic camera calibration (camreg.py) with known answers.

No real camera of the test site exists (its cameras' clips are downloaded construction videos), so "camera pictures"
are rendered from the site's own drone model at known positions, made harder than the matching renders:
  - a different random sample of the point cloud (different pixels from the scene used for matching)
  - light and colour changed (gamma, contrast, colour cast), blur, sensor noise, JPEG compression
  - a real lens bend (k1) and a zoom the method must find
Each camera is registered with a pin dropped 5 m from the true position, and with no pin (search along the site edge).
Measured: camera position error (m), heading error (deg), zoom error (deg of field of view), and the error of
ground points: pixels in the lower 60 % of the picture placed on the site by the true and the found camera (m).
This is optimistic (same drone colours, same day, no site changes); real cameras must be checked too.

Run: .venv/bin/python -m workload.camreg_study [site_id]  -> docs/agents/camreg_results.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import camreg as CR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / 'docs' / 'agents' / 'camreg_results.json'


def degrade(img: np.ndarray, rng) -> np.ndarray:
    import cv2
    x = img.astype(np.float32) / 255
    x = x ** rng.uniform(0.75, 1.3)                            # light
    x = (x - 0.5) * rng.uniform(0.8, 1.2) + 0.5                # contrast
    x = x * rng.uniform(0.9, 1.1, 3)                           # colour cast
    x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.6, 1.4))
    x = x + rng.normal(0, 0.02, x.shape)
    x = (x.clip(0, 1) * 255).astype(np.uint8)
    ok, buf = cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def true_cameras(sc: CR.Scene, n: int, rng):
    """Plausible CCTV mounts: near the edge of the scene, 5-20 m above the ground, looking towards the middle."""
    cx, cy = np.median(sc.xyz[:, 0]), np.median(sc.xyz[:, 1])
    rad = float(np.percentile(np.hypot(sc.xyz[:, 0] - cx, sc.xyz[:, 1] - cy), 70))
    out = []
    for k in range(n):
        a = 2 * np.pi * k / n + rng.uniform(-0.2, 0.2)
        x, y = cx + rad * np.cos(a), cy + rad * np.sin(a)
        z = float(sc.ground_z(x, y)) + rng.uniform(5, 20)
        yaw = float(np.degrees(np.arctan2(cx - x, cy - y)) + rng.uniform(-25, 25))
        out.append({'c': np.array([x, y, z]), 'yaw': yaw, 'pitch': float(rng.uniform(-40, -15)),
                    'fov': float(rng.uniform(55, 95)), 'k1': float(rng.uniform(-0.15, 0.0))})
    return out


def ground_error(cal: dict, true: dict, sc: CR.Scene, W: int, H: int) -> float:
    K = CR.intrinsics(W, H, true['fov'])
    R, t = CR.look(true['c'], true['yaw'], true['pitch'])
    tc = CR.CameraPose({'K': K.tolist(), 'dist': [true['k1'], 0], 'R': R.tolist(), 't': t.tolist()}, sc)
    ec = CR.CameraPose(cal, sc)
    uu, vv = np.meshgrid(np.linspace(0.05 * W, 0.95 * W, 12), np.linspace(0.4 * H, 0.95 * H, 8))
    uv = np.c_[uu.ravel(), vv.ravel()]
    a, b = tc.to_ground(uv), ec.to_ground(uv)
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1) & (np.linalg.norm(a - tc.C[:2] - sc.origin[:2], axis=1) < 150)
    return float(np.median(np.linalg.norm(a[ok] - b[ok], axis=1))) if ok.any() else float('nan')


def main(site_id: str = 'site-8f0a', n_cams: int = 6, only: list | None = None, out: Path = OUT):
    site = ROOT / 'data' / 'analyses' / site_id
    sc = CR.build_scene(site, site / 'workload' / 'scene_points.npz')
    test_sc = CR.build_scene(site, Path('/tmp') / f'{site_id}_scene_test.npz', seed=1)  # different points for the pictures
    rng = np.random.default_rng(0)
    m = CR.Matcher()
    W, H = 1280, 720
    rows = []
    for i, tr in enumerate(true_cameras(test_sc, n_cams, rng)):
        K = CR.intrinsics(W, H, tr['fov'])
        R, t = CR.look(tr['c'], tr['yaw'], tr['pitch'])
        pic, depth = CR.render(test_sc, K, R, t, W, H, np.array([tr['k1'], 0, 0, 0, 0]))
        pic = degrade(pic, np.random.default_rng(100 + i))  # fixed per camera: reruns see the same pictures
        for mode in ('pin', 'no_pin'):
            if only and (i, mode) not in only:
                continue
            pin = tr['c'][:2] + np.random.default_rng(200 + i).normal(0, 5 / np.sqrt(2), 2) if mode == 'pin' else None
            t0 = time.time()
            cal = CR.register(pic, sc, pin_xy=pin, matcher=m)
            secs = time.time() - t0
            row = {'camera': i, 'mode': mode, 'true': {'height_m': round(float(tr['c'][2] - sc.ground_z(*tr['c'][:2])), 1),
                   'fov': round(tr['fov'], 1), 'pitch': round(tr['pitch'], 1), 'k1': round(tr['k1'], 3)},
                   'status': cal['status'], 'reason': cal.get('reason'), 'seconds': round(secs, 1), 'tried': cal.get('tried')}
            if cal['status'] != 'failed':
                Re = np.array(cal['R'])
                C = np.array(cal['camera_xyz_local'])
                ang = float(np.degrees(np.arccos(np.clip((np.trace(Re @ R.T) - 1) / 2, -1, 1))))
                row.update(position_error_m=round(float(np.linalg.norm(C - tr['c'])), 2), rotation_error_deg=round(ang, 2),
                           fov_error_deg=round(abs(cal['fov_deg'] - tr['fov']), 1), inliers=cal['inliers'],
                           reported_ground_error_m=cal['ground_error_m'],
                           ground_error_m=round(ground_error(cal, tr, sc, W, H), 2))
            rows.append(row)
            print(row, flush=True)
    res = {'site': site_id, 'pictures': f'{n_cams} rendered camera views, {W}x{H}, degraded (light, colour, blur, noise, JPEG, lens bend)',
           'matcher': 'ALIKED + LightGlue (kornia)', 'rows': rows}
    for mode in ('pin', 'no_pin'):
        r = [x for x in rows if x['mode'] == mode]
        okr = [x for x in r if x['status'] == 'ok']
        ge = [x['ground_error_m'] for x in r if 'ground_error_m' in x and np.isfinite(x['ground_error_m'])]
        res[mode] = {'cameras': len(r), 'passed': len(okr), 'weak': sum(x['status'] == 'weak' for x in r),
                     'failed': sum(x['status'] == 'failed' for x in r),
                     'ground_error_m_median': round(float(np.median(ge)), 2) if ge else None,
                     'seconds_median': round(float(np.median([x['seconds'] for x in r])), 1)}
    out.write_text(json.dumps(res, indent=1))
    print({k: res[k] for k in ('pin', 'no_pin')})


if __name__ == '__main__':
    main(*sys.argv[1:2])
