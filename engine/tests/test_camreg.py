"""Automatic camera calibration geometry (workload/camreg.py): no matcher needed."""
import numpy as np
from affine import Affine

from workload import camreg as CR


def flat_scene(n=200_000, seed=0):
    """A 100 x 100 m flat site at z = 0 with a 10 m high, 20 m wide wall at y = 60, random colours."""
    rng = np.random.default_rng(seed)
    g = np.c_[rng.uniform(-50, 50, n), rng.uniform(-50, 50, n), np.zeros(n)]
    w = np.c_[rng.uniform(-10, 10, n // 4), np.full(n // 4, 60.0), rng.uniform(0, 10, n // 4)]
    xyz = np.r_[g, w].astype(np.float32)
    rgb = rng.integers(0, 255, (len(xyz), 3), dtype=np.uint8)
    ground = np.zeros((200, 200), np.float32)
    g_inv = ~(Affine.translation(-100, 100) * Affine.scale(1, -1))  # 1 m cells over -100..100
    return CR.Scene(xyz, rgb, np.array([500000.0, 5000000.0, 400.0]), 'EPSG:32632', ground, g_inv)


def test_look_and_intrinsics():
    R, t = CR.look(np.array([0.0, -40, 10]), 0.0, -20.0)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    K = CR.intrinsics(1280, 720, 90.0)
    assert abs(K[0, 0] - 640) < 1e-6
    # a point straight ahead on the optical axis lands in the image centre
    fwd = R[2]
    p = np.array([0.0, -40, 10]) + 30 * fwd
    pc = R @ p + t
    assert abs(K[0, 0] * pc[0] / pc[2]) < 1e-6 and abs(K[1, 1] * pc[1] / pc[2]) < 1e-6


def test_ray_meets_flat_ground():
    sc = flat_scene(10_000)
    K = CR.intrinsics(1280, 720, 70.0)
    c = np.array([0.0, -40.0, 12.0])
    R, t = CR.look(c, 0.0, -30.0)
    cam = CR.CameraPose({'K': K.tolist(), 'dist': [0, 0], 'R': R.tolist(), 't': t.tolist()}, sc)
    p = cam.to_ground([[640, 360]])[0] - sc.origin[:2]
    # optical axis at 30 deg down from 12 m: hits the ground 12 / tan(30 deg) = 20.8 m ahead (north)
    assert abs(p[0]) < 0.05 and abs(p[1] - (-40 + 12 / np.tan(np.radians(30)))) < 0.1
    far = cam.to_ground([[640, 100]])[0] - sc.origin[:2]
    assert far[1] > p[1]  # higher in the picture = farther away


def test_pnp_recovers_camera_zoom_and_lens_bend():
    import cv2
    rng = np.random.default_rng(1)
    W, H, fov, k1 = 1280, 720, 63.0, -0.08
    K = CR.intrinsics(W, H, fov)
    c = np.array([5.0, -45.0, 14.0])
    R, t = CR.look(c, 10.0, -25.0)
    X = np.c_[rng.uniform(-30, 30, 600), rng.uniform(-20, 40, 600), rng.uniform(0, 8, 600)]
    rv, _ = cv2.Rodrigues(R)
    uv, _ = cv2.projectPoints(X, rv, t, K, np.array([k1, 0, 0, 0, 0]))
    uv = uv.reshape(-1, 2) + rng.normal(0, 0.7, (len(X), 2))
    ok = (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)
    X, uv = X[ok], uv[ok]
    bad = rng.choice(len(X), len(X) // 5, replace=False)  # 20 % wrong matches
    uv[bad] = rng.uniform(0, [W, H], (len(bad), 2))
    sol = CR.solve(uv, X, W, H)
    C = -sol['R'].T @ sol['t']
    assert np.linalg.norm(C - c) < 0.5
    assert abs(np.degrees(2 * np.arctan(W / 2 / sol['K'][0, 0])) - fov) < 1.5
    assert abs(sol['dist'][0] - k1) < 0.03


def test_render_depth_backprojects_to_the_scene():
    sc = flat_scene()
    K = CR.intrinsics(640, 360, 70.0)
    R, t = CR.look(np.array([0.0, -40.0, 12.0]), 0.0, -25.0)
    img, depth = CR.render(sc, K, R, t, 640, 360)
    assert img.shape == (360, 640, 3) and (depth > 0).mean() > 0.15  # sparse test scene: holes are filled in colour only
    v, u = np.nonzero(depth > 0)
    pick = np.random.default_rng(0).choice(len(u), 300, replace=False)
    X = CR.backproject(K, R, t, np.c_[u[pick], v[pick]].astype(float), depth[v[pick], u[pick]])
    on_ground = np.abs(X[:, 2]) < 0.3
    on_wall = np.abs(X[:, 1] - 60) < 0.3
    assert (on_ground | on_wall).mean() > 0.95  # every rendered pixel lies on the scene's surfaces
