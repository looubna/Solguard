"""Features of one tracked worker: per-frame posture and motion, then per-window statistics for the classifier.

Keypoints use the COCO-17 order (RTMPose, YOLO-pose); other layouts are mapped to it (to_coco17). Everything is
scale-free (body heights) so a near and a far worker look alike; when the camera is calibrated (geometry.Ground)
speeds are also given in m/s. Window features follow Kikuta & Chun 2024 (pose + object proximity) with their best
geometric features (joint positions relative to the hips, joint-to-line distances), plus intensity measures
(motion energy, repetition rate, trunk flexion share) for the workload rules.
"""
import warnings

import numpy as np

warnings.filterwarnings('ignore', message='(Mean of empty slice|All-NaN slice|Degrees of freedom)')  # windows with hidden joints

COCO = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_sho', 'r_sho', 'l_elb', 'r_elb', 'l_wri', 'r_wri',
        'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ank', 'r_ank']
J = {n: i for i, n in enumerate(COCO)}
BODY = [J[n] for n in ('nose', 'l_sho', 'r_sho', 'l_elb', 'r_elb', 'l_wri', 'r_wri', 'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ank', 'r_ank')]
# OpenPose BODY_25 -> COCO-17 (BODY_25: 0 nose, 1 neck, 2 r_sho, 3 r_elb, 4 r_wri, 5 l_sho, 6 l_elb, 7 l_wri, 8 mid_hip,
# 9 r_hip, 10 r_knee, 11 r_ank, 12 l_hip, 13 l_knee, 14 l_ank, 15 r_eye, 16 l_eye, 17 r_ear, 18 l_ear, ...)
BODY25_TO_COCO = [0, 16, 15, 18, 17, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11]
MIN_CONF = 0.3


def to_coco17(kp: np.ndarray, layout: str) -> np.ndarray:
    """(T, K, 3) keypoints (x, y, conf) in another layout -> (T, 17, 3) COCO order."""
    if layout == 'coco17':
        return kp
    if layout == 'body25':
        return kp[:, BODY25_TO_COCO]
    raise ValueError(f'unknown keypoint layout {layout}')


def _angle(a, b, c):
    """Angle ABC in degrees (vectors BA, BC), NaN where a point is missing."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _from_vertical(top, bottom):
    """Angle of the segment bottom->top from image vertical (y grows downwards), degrees."""
    d = top - bottom
    return np.degrees(np.arctan2(np.abs(d[..., 0]), -d[..., 1]))


def clean(kp: np.ndarray, max_gap: int = 5, min_conf: float = MIN_CONF) -> np.ndarray:
    """Hide low-confidence joints and fill short gaps by linear interpolation (as Kikuta & Chun). min_conf depends on
    the pose model's confidence scale (RTMPose ~0.3; VTT-ConIoT's keypoints are on a lower scale, ~0.05)."""
    kp = kp.astype(np.float64).copy()
    bad = kp[..., 2] < min_conf
    kp[bad, 2] = 0.0
    kp[bad, :2] = np.nan
    idx = np.arange(len(kp))
    for j in range(kp.shape[1]):
        ok = np.isfinite(kp[:, j, 0])
        if ok.sum() < 2:
            continue
        # length of the missing run each frame belongs to; only interior runs up to max_gap frames are filled
        edges = np.flatnonzero(np.diff(np.r_[1, ok.astype(int), 1]))
        fill = np.zeros(len(kp), bool)
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a <= max_gap and a > 0 and b < len(kp):
                fill[a:b] = True
        for c in range(2):
            kp[fill, j, c] = np.interp(idx[fill], idx[ok], kp[ok, j, c])
    return kp


def frame_features(kp: np.ndarray) -> dict:
    """Per-frame posture features from (T, 17, 3) cleaned COCO keypoints; returns arrays of length T."""
    P = kp[..., :2]
    sho = (P[:, J['l_sho']] + P[:, J['r_sho']]) / 2
    hip = (P[:, J['l_hip']] + P[:, J['r_hip']]) / 2
    ank = (P[:, J['l_ank']] + P[:, J['r_ank']]) / 2
    torso = np.linalg.norm(sho - hip, axis=1)
    height = np.nanmedian(np.where(np.isfinite(torso), torso, np.nan)) * 3.0 if np.isfinite(torso).any() else np.nan  # ~ body height
    f = {
        'trunk': _from_vertical(sho, hip),
        'neck': np.abs(_from_vertical(P[:, J['nose']], sho) - _from_vertical(sho, hip)),
        'knee': np.fmax(180 - _angle(P[:, J['l_hip']], P[:, J['l_knee']], P[:, J['l_ank']]),
                        180 - _angle(P[:, J['r_hip']], P[:, J['r_knee']], P[:, J['r_ank']])),
        'upper_arm': np.fmax(_angle(hip, sho, P[:, J['l_elb']]), _angle(hip, sho, P[:, J['r_elb']])),
        'elbow': np.fmin(180 - _angle(P[:, J['l_sho']], P[:, J['l_elb']], P[:, J['l_wri']]),
                         180 - _angle(P[:, J['r_sho']], P[:, J['r_elb']], P[:, J['r_wri']])),
        # wrist height above the shoulders and hip height above the ankles, in body heights (up = positive)
        'wrist_up': np.fmax(sho[:, 1] - P[:, J['l_wri'], 1], sho[:, 1] - P[:, J['r_wri'], 1]) / height,
        'hip_up': (ank[:, 1] - hip[:, 1]) / height,
        # hands' height above the ankles, in body heights (lift start/end heights for the Garg formula)
        'hand_h': (ank[:, 1] - np.nanmean(np.stack([P[:, J['l_wri'], 1], P[:, J['r_wri'], 1]]), axis=0)) / height,
        'hands_gap': np.linalg.norm(P[:, J['l_wri']] - P[:, J['r_wri']], axis=1) / height,
    }
    with np.errstate(all='ignore'):  # body centre from the visible torso joints (hips are often hidden when kneeling)
        centre = np.nanmean(np.stack([sho, hip]), axis=0)
    rel = (P[:, BODY] - centre[:, None, :]) / height  # joint positions relative to the body centre (Kikuta's "RP")
    f['rel'] = rel.reshape(len(P), -1)
    # joint-to-line distances (Kikuta's "JLD"): wrists and knees to the trunk line (hip -> shoulder)
    d = sho - hip
    n = np.c_[-d[:, 1], d[:, 0]] / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
    for name in ('l_wri', 'r_wri', 'l_knee', 'r_knee'):
        f[f'jld_{name}'] = np.abs(((P[:, J[name]] - hip) * n).sum(1)) / height
    f['height_px'] = np.full(len(P), height)
    f['centre'] = centre
    f['ground_px'] = np.where(np.isfinite(ank), ank, hip)
    f['limbs'] = P[:, [J['l_wri'], J['r_wri'], J['l_ank'], J['r_ank']]]
    seen = np.isfinite(P[..., 0])
    f['visible'] = seen.mean(1)
    f['conf'] = np.where(seen, kp[..., 2], np.nan)
    return f


def _stats(x):
    x = x[np.isfinite(x)]
    return [np.mean(x), np.std(x), np.min(x), np.max(x)] if len(x) else [np.nan] * 4


def repetition_per_min(signal: np.ndarray, fps: float) -> float:
    """Dominant movement cycle rate from the autocorrelation of a (wrist) signal, in cycles per minute."""
    s = signal[np.isfinite(signal)]
    if len(s) < fps * 1.5 or np.std(s) < 1e-3:
        return 0.0
    s = s - s.mean()
    ac = np.correlate(s, s, 'full')[len(s) - 1:]
    ac /= ac[0] + 1e-9
    lo, hi = max(2, int(fps * 0.5)), min(len(ac) - 2, int(fps * 6))  # 10 to 120 cycles/min (manual work cycles)
    if hi <= lo:
        return 0.0
    # first clear local peak of the autocorrelation (a real cycle repeats; jitter gives no peak)
    for k in range(lo, hi + 1):
        if ac[k] > 0.4 and ac[k] >= ac[k - 1] and ac[k] >= ac[k + 1]:
            return 60.0 * fps / k
    return 0.0


def window_features(f: dict, sl: slice, fps: float, ground_xy: np.ndarray | None = None, objects: dict | None = None) -> tuple[np.ndarray, dict]:
    """Feature vector (for the classifier) and intensity metrics (for the workload rules) of one window."""
    h = np.nanmedian(f['height_px'][sl])
    feats = []
    for k in ('trunk', 'neck', 'knee', 'upper_arm', 'elbow', 'wrist_up', 'hip_up', 'hands_gap',
              'jld_l_wri', 'jld_r_wri', 'jld_l_knee', 'jld_r_knee'):
        feats += _stats(f[k][sl])
    rel = f['rel'][sl]
    feats += list(np.nanmean(rel, 0)) + list(np.nanstd(rel, 0))
    # motion: centre and limb speeds in body heights per second
    c = f['centre'][sl]
    vc = np.linalg.norm(np.diff(c, axis=0), axis=1) * fps / h if len(c) > 1 else np.array([np.nan])
    limbs = f['limbs'][sl]
    vl = np.linalg.norm(np.diff(limbs, axis=0), axis=2) * fps / h if len(limbs) > 1 else np.full((1, 4), np.nan)
    rel_limb = vl - vc[:, None]  # limb motion on top of whole-body motion
    feats += _stats(vc) + _stats(np.nanmean(vl, 1)) + _stats(np.nanmean(rel_limb, 1))
    wrist_y = np.nanmean(f['limbs'][sl][:, :2, 1], 1) / h
    rep = repetition_per_min(wrist_y, fps)
    feats += [rep]
    speed = None
    if ground_xy is not None and len(ground_xy[sl]) > 1:
        from .geometry import ground_speed
        sp = ground_speed(ground_xy[sl], np.arange(len(ground_xy[sl])) / fps)
        speed = float(np.nanmedian(sp)) if np.isfinite(sp).any() else None
    feats += [speed if speed is not None else np.nan]
    obj = objects or {}
    feats += [obj.get('near_hand_min', np.nan), obj.get('moves_with', np.nan), obj.get('near_tool', np.nan)]
    trunk = f['trunk'][sl]
    it = {
        'speed_mps': round(speed, 2) if speed is not None else None,
        'motion_energy': round(float(np.nanmean(rel_limb)), 3) if np.isfinite(rel_limb).any() else None,
        'body_speed_hps': round(float(np.nanmedian(vc)), 3) if np.isfinite(vc).any() else None,
        'repetition_per_min': round(rep, 1),
        'trunk_flexion_pct': round(100 * float(np.nanmean(trunk > 20)), 1) if np.isfinite(trunk).any() else None,
        'arms_overhead_pct': round(100 * float(np.nanmean(f['wrist_up'][sl] > 0.05)), 1),
        'carrying_detected': bool(obj.get('moves_with', 0) and obj['moves_with'] > 0.5),
    }
    q = {'visible_frac': round(float(np.nanmean(f['visible'][sl])), 2),
         'kp_conf': round(float(np.nanmean(f['conf'][sl])), 2) if np.isfinite(f['conf'][sl]).any() else 0.0,
         'height_px': round(float(h), 1) if np.isfinite(h) else None}
    return np.array(feats, np.float32), {'intensity': it, 'quality': q}


def feature_names() -> list[str]:
    names = []
    for k in ('trunk', 'neck', 'knee', 'upper_arm', 'elbow', 'wrist_up', 'hip_up', 'hands_gap',
              'jld_l_wri', 'jld_r_wri', 'jld_l_knee', 'jld_r_knee'):
        names += [f'{k}_{s}' for s in ('mean', 'sd', 'min', 'max')]
    joints = [COCO[i] for i in BODY]
    names += [f'rel_{j}_{a}_mean' for j in joints for a in 'xy'] + [f'rel_{j}_{a}_sd' for j in joints for a in 'xy']
    for k in ('body_speed', 'limb_speed', 'limb_rel_speed'):
        names += [f'{k}_{s}' for s in ('mean', 'sd', 'min', 'max')]
    return names + ['repetition', 'ground_speed', 'obj_near_hand', 'obj_moves_with', 'obj_near_tool']
