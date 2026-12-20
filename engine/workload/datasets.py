"""Training data for Agent 1's activity model: every source turned into the same 2-s pose windows (features.py).

Sources (all public; licences in docs/agents/licences.md):
  vtt   VTT-ConIoT: 13 workers, 16 construction tasks, COCO-17 video keypoints (staged, indoors)
  sard  SARD: real construction clips (public videos) through Agent 1's own chain (YOLO11 + RTMPose); grouped by
        source video, so clips cut from one video never sit on both sides of a test
  hmdb  HMDB51: real videos with 2D HRNet skeletons (pyskl); standing/idle, walking, climbing, picking up, pushing
  cmdl  Construction Motion Data Library: 3D motion capture of construction motions, projected to 2D from random
        CCTV-like viewpoints (height, angle, distance, lens) with keypoint noise, so the model learns how work looks
        from any camera position
Each window carries: features, the Agent 1 activity, a group (who/which video, for honest splits) and the source.
"""
import json
from pathlib import Path

import numpy as np

from . import features as F

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'workload'
DATA = ROOT / 'datasets'
CACHE = ROOT / 'cache'
FPS, WIN_S, STEP_S = 10.0, 2.0, 1.0

HMDB51 = ['brush_hair', 'cartwheel', 'catch', 'chew', 'clap', 'climb', 'climb_stairs', 'dive', 'draw_sword', 'dribble', 'drink',
          'eat', 'fall_floor', 'fencing', 'flic_flac', 'golf', 'handstand', 'hit', 'hug', 'jump', 'kick', 'kick_ball', 'kiss',
          'laugh', 'pick', 'pour', 'pullup', 'punch', 'push', 'pushup', 'ride_bike', 'ride_horse', 'run', 'shake_hands',
          'shoot_ball', 'shoot_bow', 'shoot_gun', 'sit', 'situp', 'smile', 'smoke', 'somersault', 'stand', 'swing_baseball',
          'sword', 'sword_exercise', 'talk', 'throw', 'turn', 'walk', 'wave']
HMDB_MAP = {'climb': 'climb', 'climb_stairs': 'climb', 'pick': 'lift_lower', 'push': 'push_pull', 'walk': 'walk',
            'stand': 'idle', 'talk': 'idle', 'smoke': 'idle', 'drink': 'idle', 'sit': 'idle'}
CMDL_MAP = {'walking': 'walk', 'walkOnUnevenTerrain': 'walk', 'stairUp': 'climb', 'stairDown': 'climb', 'climbUp': 'climb',
            'climbDown': 'climb', 'bending': 'lift_lower', 'pickingUp': 'lift_lower', 'weightLifting': 'lift_lower',
            'movingObject': 'lift_lower', 'pushing': 'push_pull', 'pulling': 'push_pull', 'standing': 'idle', 'sitting': 'idle',
            'hammer': 'hand_tool', 'sawing': 'hand_tool', 'knocking': 'hand_tool', 'boltTighteningOrLoosening': 'hand_tool',
            'drawing': 'hand_tool', 'pokingGround': 'dig_shovel', 'digging': 'dig_shovel', 'crawling': 'floor_work'}
SARD_MAP = {'Carry object': 'carry', 'Climb ladders': 'climb', 'Shovel': 'dig_shovel', 'Mix concrete': 'dig_shovel',
            'Hammer nails': 'hand_tool', 'Saw': 'hand_tool', 'Measure': 'hand_tool', 'Weld': 'hand_tool', 'Laying bricks': 'hand_tool',
            'Install scaffolding': 'overhead_work'}


def windows_of(kp: np.ndarray, fps_in: float, min_conf: float = F.MIN_CONF) -> list[np.ndarray]:
    """2-s windows every 1 s of one person's keypoints (T, 17, 3) recorded at fps_in, resampled to the live 10 fps."""
    if len(kp) < 2:
        return []
    t = np.arange(len(kp)) / fps_in
    tt = np.arange(0, t[-1], 1 / FPS)
    kp = kp[np.clip(np.searchsorted(t, tt), 0, len(kp) - 1)]
    win, step = int(WIN_S * FPS), int(STEP_S * FPS)
    if len(kp) < win:
        return []
    f = F.frame_features(F.clean(kp, min_conf=min_conf))
    return [F.window_features(f, slice(s, s + win), FPS)[0] for s in range(0, len(kp) - win + 1, step)]


# ---------------------------------------------------------------- sources

def vtt():
    from .study import CANON, TASKS, pose_windows
    for u in range(1, 14):
        for k in TASKS:
            for _, x, _ in pose_windows(u, k):
                yield x, CANON[k], f'vtt:{u}'


def sard_group(stem: str) -> str:
    """Source video of a SARD clip: YouTube ID (11 chars) before a time suffix, the first number of 'a_b' names,
    else the whole name."""
    import re
    m = re.match(r'^([A-Za-z0-9_-]{11})_\d', stem)
    if m:
        return m.group(1)
    m = re.match(r'^(\d+)_\d+$', stem)
    return m.group(1) if m else stem


def sard():
    from .sard import CACHE as SC
    for c in sorted(SC.glob('*.npz')):
        d = np.load(c, allow_pickle=False)
        lab = str(d['label'])
        if lab not in SARD_MAP or len(d['kp']) == 0:
            continue
        stem = c.stem.split('__', 1)[1]
        for x in windows_of(d['kp'], 8.0):  # extracted at 8 fps
            yield x, SARD_MAP[lab], f'sard:{sard_group(stem)}'


def hmdb():
    from . import safe_pickle
    d = safe_pickle.load(DATA / 'hmdb51' / 'hmdb51_hrnet.pkl')
    for a in d['annotations']:
        name = HMDB51[a['label']]
        if name not in HMDB_MAP:
            continue
        k, s = a['keypoint'], a['keypoint_score']
        p = int(np.argmax(s.mean(axis=(1, 2))))  # the most visible person
        kp = np.concatenate([k[p], s[p][..., None]], axis=2)
        for x in windows_of(kp, 30.0):
            yield x, HMDB_MAP[name], f'hmdb:{a["frame_dir"].split("_")[0]}'


CMDL_J = {'nose': 'Head', 'l_sho': 'Leftshoulder', 'r_sho': 'Rightshoulder', 'l_elb': 'Leftelbow', 'r_elb': 'Rightelbow',
          'l_wri': 'Leftwrist', 'r_wri': 'Rightwrist', 'l_hip': 'Lefthip', 'r_hip': 'Righthip', 'l_knee': 'Leftknee',
          'r_knee': 'Rightknee', 'l_ank': 'Leftankle', 'r_ank': 'Rightankle'}


def project(xyz: np.ndarray, rng, fps_in: float = 30.0) -> np.ndarray:
    """3D joints (T, 20 CMDL joints mapped to COCO-17, metres, z up) -> 2D keypoints seen by a random site camera:
    3-8 m high, 10-60 deg down, 8-30 m away, any direction, focal length giving 60-350 px people; noise and dropouts
    like a real pose estimator."""
    T = len(xyz)
    c0 = xyz[0].mean(0)
    az = rng.uniform(0, 2 * np.pi)
    el = np.radians(rng.uniform(10, 60))
    dist = rng.uniform(8, 30)
    cam = c0 + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    fwd = (c0 - cam) / np.linalg.norm(c0 - cam)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f = rng.uniform(800, 2500)
    rel = xyz - cam
    xc, yc, zc = rel @ right, rel @ up, rel @ fwd
    uv = np.stack([f * xc / zc, -f * yc / zc], axis=-1) + np.array([960, 540])
    h = np.nanmedian(np.ptp(uv[..., 1], axis=1))
    uv += rng.normal(0, 0.012 * h, uv.shape)                      # pose-estimator jitter
    conf = rng.uniform(0.55, 0.95, (T, 17))
    conf[rng.random((T, 17)) < 0.05] = 0.0                        # missed joints
    return np.concatenate([uv, conf[..., None]], axis=2)


def cmdl(seed: int = 0, target_per_class: int = 400):
    rng = np.random.default_rng(seed)
    base = DATA / 'cmdl' / 'Construction_Related_Data' / '20_nodes'
    files = [(p, p.parent.name.lstrip('0123456789')) for p in sorted(base.glob('*/*.json'))]
    files = [(p, c) for p, c in files if c in CMDL_MAP]
    count = {}
    for _, c in files:
        count[CMDL_MAP[c]] = count.get(CMDL_MAP[c], 0) + 1
    for p, c in files:
        d = json.loads(p.read_text())
        b = d['bones']
        T = d['tdata']
        a = np.array([T[k] for k in sorted(T, key=int)], float).reshape(len(T), -1, 3)
        idx = {n: b.index(m) for n, m in CMDL_J.items()}
        coco = np.full((len(a), 17, 3), np.nan)
        for n, i in idx.items():
            coco[:, F.J[n]] = a[:, i]
        head, neck = a[:, b.index('Head')], a[:, b.index('Shouldercentre')]
        coco[:, F.J['nose']] = head + 0.3 * (neck - head)           # CMDL "Head" is the top of the head
        for e in ('l_eye', 'r_eye', 'l_ear', 'r_ear'):
            coco[:, F.J[e]] = coco[:, F.J['nose']]
        views = int(np.clip(round(target_per_class / max(count[CMDL_MAP[c]], 1)), 1, 8))
        for v in range(views):
            for x in windows_of(project(coco, rng), 30.0):
                yield x, CMDL_MAP[c], f'cmdl:{d.get("data source", "?")}:{p.stem}'


SOURCES = {'vtt': vtt, 'sard': sard, 'hmdb': hmdb, 'cmdl': cmdl}


def load(name: str, refresh: bool = False):
    """(X, y, groups) for one source, cached as .npz (features only; no images or keypoints)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f'windows_{name}.npz'
    if p.exists() and not refresh:
        d = np.load(p, allow_pickle=False)
        return d['X'], d['y'], d['g']
    rows = list(SOURCES[name]())
    X = np.stack([r[0] for r in rows]).astype(np.float32)
    y = np.array([r[1] for r in rows])
    g = np.array([r[2] for r in rows])
    np.savez_compressed(p, X=X, y=y, g=g)
    return X, y, g
