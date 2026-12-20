"""Agent 1 chain: video -> tracks -> poses -> windows -> activities and intensity -> bouts -> workload -> messages.

analyse_video() is what the engine's upload job and the live camera loop call. Without a trained activity model it
falls back to transparent motion/posture rules (rule_probs), so the chain always runs; messages say which was used.
"""
import datetime as dt

import numpy as np

from heatsim import clock

from . import ACTIVITIES, contract, effort, features as F, vlm, workload
from .activity import Classifier, bouts, to_canonical

MODEL_NAME = 'activity-pose'
WINDOW_S, STEP_S = 2.0, 1.0


def rule_probs(it: dict, f: dict, sl: slice) -> dict:
    """Fallback activity guess from measured motion and posture only (no trained model): transparent and coarse."""
    v = it.get('speed_mps')
    body = it.get('body_speed_hps') or 0.0
    moving = (v is not None and v > 0.4) or (v is None and body > 0.25)
    hip = np.nanmedian(f['hip_up'][sl])
    if it.get('arms_overhead_pct', 0) > 50 and not moving:
        return {'overhead_work': 0.7, 'hand_tool': 0.3}
    if np.isfinite(hip) and hip < 0.3 and not moving:
        return {'floor_work': 0.7, 'lift_lower': 0.3}
    if moving:
        return {'carry': 0.6, 'walk': 0.4} if it.get('carrying_detected') else {'walk': 0.8, 'carry': 0.2}
    if (it.get('trunk_flexion_pct') or 0) > 50:
        return {'lift_lower': 0.5, 'dig_shovel': 0.3, 'floor_work': 0.2}
    if (it.get('motion_energy') or 0) > 0.15:
        return {'hand_tool': 0.6, 'dig_shovel': 0.2, 'idle': 0.2}
    return {'idle': 0.7, 'hand_tool': 0.3}


def _confidence(q: dict) -> float:
    """0..1 from visibility, keypoint confidence and person size (small people give poor poses)."""
    size = 1.0 if (q.get('height_px') or 0) >= 120 else max(0.2, (q.get('height_px') or 0) / 120)
    return round(float(np.clip(q.get('visible_frac', 0) * (q.get('kp_conf') or 0) / 0.7, 0, 1) * size), 2)


def load_appearance():
    """The appearance classifier (eval_appearance.fit_final) or None."""
    import joblib
    from .activity import MODEL_DIR
    p = MODEL_DIR / 'activity-appearance.joblib'
    return joblib.load(p) if p.exists() else None


def analyse_track(track, fps: float, t0: dt.datetime, camera: str, ground=None, model: Classifier | None = None,
                  report_s: float = 60.0, mapping: dict | None = None, profile: dict | None = None,
                  app: list | None = None, probe=None, terrain=None, slow: list | None = None) -> list[dict]:
    """app: this track's X-CLIP windows [[start s, embedding, zero-shot], ...] (appearance path: the main activity
    signal on real sites); pose decides only where no appearance window is near. terrain: the site's ground model
    (workload.terrain) for the slope walked in each minute. slow: this track's slow-path checks [[start s, {activity: p}, why?],
    ...] (workload.vlm, every ~30 s), blended into the windows near each check."""
    frames, boxes, kps = track.arrays()
    if len(frames) < WINDOW_S * fps:
        return []
    kp = F.clean(kps)
    f = F.frame_features(kp)
    hip_ang, knee_ang, side = effort.camera_leg_angles(kp)  # effort inputs (pose + speed model)
    t_frames = frames / fps
    gxy = ground.to_ground(f['ground_px']) if ground is not None else None
    win, step = int(WINDOW_S * fps), int(STEP_S * fps)
    rows = []
    from .perceive import object_context
    for s in range(0, len(frames) - win + 1, step):
        sl = slice(s, s + win)
        obj = object_context(track, sl, float(np.nanmedian(f['height_px'][sl])))
        x, extra = F.window_features(f, sl, fps, gxy, obj)
        t_s = frames[s] / fps
        near = min(app, key=lambda a: abs(a[0] - t_s)) if app else None
        if near is not None and abs(near[0] - t_s) <= 1.5:
            from .appearance import combine
            if probe is not None:
                p = combine(probe, near[1], near[2], probe['zs_classes'])
            else:
                from .appearance import PROMPTS
                p = {c: float(v) for c, v in zip(PROMPTS, near[2])}
            src = 'appearance'
        elif model is not None:
            p, src = to_canonical(model.probs_dict(x), mapping or {c: c for c in model.classes}), 'pose'
        else:
            p, src = rule_probs(extra['intensity'], f, sl), 'rules'
        chk = min(slow, key=lambda c: abs(c[0] - t_s)) if slow else None
        if chk is not None and abs(chk[0] - t_s) <= vlm.HOLD_S:
            p, src = vlm.combine_slow(p, chk[1]), 'vlm+' + src
        rows.append({'t': frames[s] / fps, 'probs': p, 'src': src, 'it': extra['intensity'], 'q': extra['quality'],
                     'xy': gxy[sl].mean(0).tolist() if gxy is not None else None})
    if not rows:
        return []
    cls = [a for a in ACTIVITIES]
    P = np.array([[r['probs'].get(a, 0.0) for a in cls] for r in rows])
    P = P / np.clip(P.sum(1, keepdims=True), 1e-9, None)
    out = []
    t_first = rows[0]['t']
    n_rep = max(1, int(round(report_s / STEP_S)))
    for i in range(0, len(rows), n_rep):
        part = rows[i:i + n_rep]
        Pp = P[i:i + n_rep]
        mean_p = Pp.mean(0)
        b = bouts(Pp, cls, part[0]['t'], STEP_S)
        it = {}
        for k in ('speed_mps', 'motion_energy', 'body_speed_hps', 'repetition_per_min', 'trunk_flexion_pct', 'arms_overhead_pct'):
            vals = [r['it'][k] for r in part if r['it'].get(k) is not None and np.isfinite(r['it'][k])]
            it[k] = round(float(np.mean(vals)), 3) if vals else None
        it['carrying_detected'] = bool(np.mean([r['it']['carrying_detected'] for r in part]) > 0.5)
        it['load_class'] = 'unknown'
        it['source'] = 'cctv'
        q = {k: round(float(np.mean([r['q'][k] or 0 for r in part])), 2) for k in ('visible_frac', 'kp_conf', 'height_px')}
        q['confidence'] = _confidence(q)
        q['fps'] = fps
        q['windows'] = len(part)
        q['flags'] = [fl for fl, c in (('small_person', (q['height_px'] or 0) < 80), ('occluded', q['visible_frac'] < 0.6),
                                       ('low_keypoint_conf', q['kp_conf'] < 0.4),
                                       ('poor_view', q['confidence'] < effort.MIN_VIEW_CONF)) if c]
        probs = {a: round(float(v), 3) for a, v in zip(cls, mean_p) if v >= 0.005}
        s = sum(probs.values())
        probs = {a: round(v / s, 3) for a, v in probs.items()}
        wl = workload.estimate(probs, it, q['confidence'], mass_kg=(profile or {}).get('weightKg'))
        # effort inputs for this minute; the engine computes M with the linked worker's body (workload.effort)
        ta, tb = part[0]['t'], part[-1]['t'] + WINDOW_S
        fm = (t_frames >= ta) & (t_frames < tb)
        gait = effort.gait_features(hip_ang[fm], knee_ang[fm], fps) if fm.sum() >= 10 else None
        ok_xy = [r['xy'] for r in part if r['xy'] is not None and np.isfinite(r['xy']).all()]
        xy_a, xy_b = (ok_xy[0], ok_xy[-1]) if ok_xy else (None, None)
        slope = terrain.slope_pct(xy_a, xy_b) if terrain is not None else None
        hh = f['hand_h'][fm]
        hh = hh[np.isfinite(hh)]
        e_in = {'gait': gait, 'side_on': round(float(np.nanmedian(side[fm])), 2) if np.isfinite(side[fm]).any() else None,
                'pose_conf': q['kp_conf'], 'view_conf': q['confidence'], 'slope_pct': None if slope is None else round(slope, 1),
                'lift_h1_bh': round(float(np.percentile(hh, 10)), 2) if len(hh) >= 5 else None,
                'lift_h2_bh': round(float(np.percentile(hh, 90)), 2) if len(hh) >= 5 else None}
        eff = effort.from_inputs(probs, it, e_in, {})
        loc = None
        xs = [r['xy'] for r in part if r['xy'] is not None]
        if xs:
            loc = {'x_m': round(float(np.mean([x[0] for x in xs])), 2), 'y_m': round(float(np.mean([x[1] for x in xs])), 2)}
        out.append(contract.message(
            ts=t0 + dt.timedelta(seconds=part[0]['t']), window_s=round(len(part) * STEP_S, 1), track_id=f'{camera}-{track.tid}',
            camera=camera, location=loc,
            activity={'current': b[-1]['label'] if b else None, 'probs': probs,
                      'slow_checks': [{'t': (t0 + dt.timedelta(seconds=c[0])).isoformat(timespec='seconds'),
                                       'top': max(c[1], key=c[1].get), 'p': round(max(c[1].values()), 3), **(c[2] if len(c) > 2 else {})}
                                      for c in (slow or []) if ta <= c[0] < ta + len(part) * STEP_S],
                      'bouts': [{**x, 'start': (t0 + dt.timedelta(seconds=x['start_s'])).isoformat(timespec='seconds'),
                                 'end': (t0 + dt.timedelta(seconds=x['end_s'])).isoformat(timespec='seconds')} for x in b],
                      'source': max({r['src'] for r in part}, key=[r['src'] for r in part].count)},
            intensity=it,
            workload=wl, effort={'inputs': e_in, 'reference': eff}, quality=q, model=('site-vlm (InternVL3-1B + LoRA) + ' if any(r['src'].startswith('vlm') for r in part) else '') + ('appearance-xclip + ' if any(r['src'].endswith('appearance') for r in part) else '')
            + (model.card.get('name', MODEL_NAME) if model is not None else 'rules-fallback'),
            rules=wl.get('rules', '')))
    return out


def perceive_video(source: str, fps: float = 10.0, max_seconds: float | None = None, progress=lambda p: None,
                   detector=None, pose_model=None, snapshot: str | None = None, appearance: bool = True,
                   slow: bool = True) -> tuple[dict, dict]:
    """Detection, tracking and pose (PyTorch + ONNX Runtime). Run in its own process (run_clip.py): these runtimes
    and XGBoost each bring an OpenMP library that crash or deadlock each other inside one process on macOS.
    snapshot: path for one still of the camera, used to calibrate it."""
    from . import perceive, video
    info = video.probe(source)
    total = int(min(info.get('seconds') or 1e9, max_seconds or 1e9) * fps) or None
    detector = detector or perceive.UltralyticsDetector()

    def frames():
        for i, img in video.frames(source, fps, max_seconds):
            if total:
                progress(min(0.99, i / total))
            if i == 0 and snapshot:
                perceive.save_snapshot(img, detector, snapshot)
            yield i, img
    tracks, pinfo = perceive.run(frames(), detector, pose_model)
    info = {**info, **pinfo, 'fps_used': fps}
    if appearance:
        from .appearance import track_appearance
        try:
            info['appearance'] = track_appearance(source, tracks, fps)
        except Exception as e:  # noqa: BLE001 - the pose path still works without it
            info['appearance_error'] = str(e)
    from . import vlm
    if slow and vlm.available():  # slow path: site-adapted video-language model, one check per worker every ~30 s
        try:
            info['vlm'] = vlm.track_vlm(source, tracks, fps)
        except Exception as e:  # noqa: BLE001 - the fast path still works without it
            info['vlm_error'] = str(e)
    return tracks, info


def analyse_tracks(tracks: dict, info: dict, camera: str = 'cam1', t0: dt.datetime | None = None, ground=None,
                   model: Classifier | None | str = 'auto', report_s: float = 60.0, terrain=None) -> dict:
    """Activities, bouts, workload and effort for tracked people (XGBoost + rules; no PyTorch)."""
    fps = info['fps_used']
    if model == 'auto':
        model = Classifier.load(MODEL_NAME)
    t0 = t0 or clock.now_local()
    mapping = (model.card.get('mapping') if model is not None else None)
    trails = {f'{camera}-{tr.tid}': track_trail(tr, fps, ground) for tr in tracks.values()} if ground is not None else {}
    app = info.get('appearance') or {}
    probe = load_appearance() if app else None
    slow = info.get('vlm') or {}
    msgs = []
    for tr in tracks.values():
        msgs += analyse_track(tr, fps, t0, camera, ground, model, report_s, mapping, app=app.get(tr.tid), probe=probe,
                              terrain=terrain, slow=slow.get(tr.tid))
    info = {k: v for k, v in info.items() if k not in ('appearance', 'vlm')}
    info['slowChecks'] = sum(len(v) for v in slow.values())
    summary = {str(t.tid): {'frames': len(t.frames), 'first': t.frames[0] / fps, 'last': t.frames[-1] / fps} for t in tracks.values()}
    return {'messages': msgs, 'tracks': summary, 'trails': {k: v for k, v in trails.items() if v},
            'info': {**info, 'model': msgs[0]['model'] if msgs else None}}


def analyse_video(source: str, camera: str = 'cam1', fps: float = 10.0, t0: dt.datetime | None = None, ground=None,
                  model: Classifier | None | str = 'auto', max_seconds: float | None = None, progress=lambda p: None,
                  report_s: float = 60.0, detector=None, pose_model=None) -> dict:
    """Both steps in one process (scripts and studies; the engine uses run_clip.py for the first step).
    PyTorch is loaded before XGBoost, the order that works when both must share a process."""
    import torch  # noqa: F401
    tracks, info = perceive_video(source, fps, max_seconds, progress, detector, pose_model)
    r = analyse_tracks(tracks, info, camera, t0, ground, model, report_s)
    progress(1.0)
    return r


def track_trail(track, fps: float, ground, every_s: float = 1.0) -> list[list[float]]:
    """A track's path on the site plane, about once per second: [[seconds from clip start, x m, y m], ...] (feet
    point, smoothed over 1 s). Used to recognise the worker from their wristband's GPS (workload/identity.py)."""
    frames, boxes, kps = track.arrays()
    if len(frames) < 2:
        return []
    f = F.frame_features(F.clean(kps))
    px = f['ground_px'].copy()
    miss = ~np.isfinite(px).all(1)  # feet hidden: bottom centre of the box
    px[miss] = np.c_[(boxes[miss, 0] + boxes[miss, 2]) / 2, boxes[miss, 3]]
    xy = ground.to_ground(px)
    t = frames / fps
    out = []
    for s in np.arange(t[0], t[-1] + 1e-9, every_s):
        m = np.abs(t - s) <= 0.5 * every_s + 0.5 / fps
        if m.any():
            x, y = xy[m].mean(0)
            out.append([round(float(s), 2), round(float(x), 2), round(float(y), 2)])
    return out
