"""Real-footage test of Agent 1's camera chain on SARD (Site Activity Recognition Dataset, Zenodo 19926448, CC BY 4.0):
construction clips (mostly from public videos) sorted by activity. The full chain runs on each clip: YOLO11
detection + BoT-SORT tracking + RTMPose; the main worker (longest track) gives 2-s windows.

  1  transfer: the VTT-trained pose model applied to real RTMPose output on other sites (where classes overlap)
  2  grouped 10-fold on SARD (a clip is never split) for the classes VTT lacks (carrying, digging/shovelling)
  3  the combined model (VTT + SARD) that Agent 1 v0.1 ships, scored by grouped 10-fold (groups: VTT worker, SARD clip)
Pose tracks are cached in data/workload/cache (the clips themselves are third-party videos and are not redistributed).

Run:  cd engine && .venv/bin/python -m workload.sard
"""
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from . import features as F, perceive, video
from .activity import Classifier, to_canonical
from .study import OUT, loso, scores

ROOT = Path(__file__).resolve().parents[1]
SARD = ROOT / 'data' / 'workload' / 'datasets' / 'sard' / 'CoreSet'
CACHE = ROOT / 'data' / 'workload' / 'cache' / 'sard'
FPS, MAX_S = 8.0, 12.0
CANON = {'Carry object': 'carry', 'Climb ladders': 'climb', 'Shovel': 'dig_shovel', 'Mix concrete': 'dig_shovel',
         'Hammer nails': 'hand_tool', 'Saw': 'hand_tool', 'Measure': 'hand_tool', 'Weld': 'hand_tool', 'Laying bricks': 'hand_tool'}


def extract(detector, pose) -> list[Path]:
    CACHE.mkdir(parents=True, exist_ok=True)
    out = []
    clips = sorted(p for p in SARD.rglob('*') if p.suffix.lower() in ('.mp4', '.webm'))
    for i, p in enumerate(clips):
        c = CACHE / f'{p.parent.name}__{p.stem}.npz'
        if not c.exists():
            t = time.time()
            detector.reset()
            try:
                tracks, _ = perceive.run(video.frames(str(p), FPS, MAX_S, max_side=960), detector, pose)
            except Exception as e:  # noqa: BLE001 - unreadable clip
                print('skip', p.name, e)
                continue
            if not tracks:
                np.savez(c, kp=np.zeros((0, 17, 3)), label=p.parent.name)
                continue
            tr = max(tracks.values(), key=lambda x: len(x.frames))
            _, boxes, kps = tr.arrays()
            np.savez(c, kp=kps, boxes=boxes, frames=np.array(tr.frames), label=p.parent.name, tracks=len(tracks))
            print(f'{i + 1}/{len(clips)} {p.parent.name} {len(tr.frames)} frames, {len(tracks)} tracks, {time.time() - t:.0f}s')
        out.append(c)
    return out


def windows(c: Path):
    d = np.load(c, allow_pickle=True)
    kp = d['kp']
    if len(kp) < 2 * FPS:
        return []
    f = F.frame_features(F.clean(kp))
    win, step = int(2 * FPS), int(FPS)
    return [F.window_features(f, slice(s, s + win), FPS)[0] for s in range(0, len(kp) - win + 1, step)]


def main():
    t0 = time.time()
    cache = sorted(CACHE.glob('*.npz')) if CACHE.exists() and len(list(CACHE.glob('*.npz'))) else extract(
        perceive.UltralyticsDetector(device='mps'), perceive.RTMPoseEstimator())
    rows = []
    for c in cache:
        lab = str(np.load(c, allow_pickle=True)['label'])
        for x in windows(c):
            rows.append({'clip': c.stem, 'label': lab, 'canon': CANON[lab], 'x': x})
    X = np.stack([r['x'] for r in rows])
    res = json.loads(OUT.read_text()) if OUT.exists() else {'results': {}}
    S = {'dataset': 'SARD CoreSet sample (Zenodo 19926448, CC BY 4.0)', 'clips': len({r['clip'] for r in rows}), 'windows': len(rows),
         'pipeline': 'YOLO11m + BoT-SORT + RTMPose-m (body7), main track per clip, 8 fps, 2-s windows'}
    # 1 transfer of the VTT model (overlapping classes only)
    vtt = Classifier.load('activity-pose')
    P = vtt.predict_proba(X)
    pred = np.array(vtt.classes)[P.argmax(1)]
    overlap = [i for i, r in enumerate(rows) if r['canon'] in vtt.classes]
    S['1_transfer_vtt_model'] = {'note': 'model trained only on VTT (staged indoor tasks, other camera and pose estimator)',
                                 'windows': len(overlap), 'accuracy_on_overlapping_classes': round(float(accuracy_score([rows[i]['canon'] for i in overlap], pred[overlap])), 3),
                                 'predicted_mix_by_true_class': {c: {k: round(float(np.mean(pred[[i for i, r in enumerate(rows) if r['canon'] == c]] == k)), 3) for k in vtt.classes}
                                                                 for c in sorted({r['canon'] for r in rows})}}
    print('1', S['1_transfer_vtt_model']['accuracy_on_overlapping_classes'])
    # 2 leave-one-clip-out on SARD
    y = np.array([r['canon'] for r in rows])
    g = np.array([r['clip'] for r in rows])
    cls = sorted(set(y))
    Pl = loso(X, y, g, cls, F.feature_names(), n_splits=10)
    S['2_sard_grouped_10fold'] = scores(y, np.array(cls)[Pl.argmax(1)], cls)
    print('2', S['2_sard_grouped_10fold']['accuracy'], S['2_sard_grouped_10fold']['macro_f1'])
    # 3 combined model VTT + SARD (the shipped v0.1 model)
    from .study import CANON as VTT_CANON, TASKS, pose_windows
    vrows = [(u, VTT_CANON[k], x) for u in range(1, 14) for k in TASKS for _, x, _ in pose_windows(u, k)]
    Xc = np.vstack([np.stack([x for _, _, x in vrows]), X])
    yc = np.array([c for _, c, _ in vrows] + list(y))
    gc = np.array([f'vtt{u}' for u, _, _ in vrows] + [f'sard:{c}' for c in g])
    cls_c = sorted(set(yc))
    is_sard = np.array([x.startswith('sard') for x in gc])
    # each data source carries the same total weight (VTT has ~17x more windows; unweighted, real footage is drowned)
    wsrc = np.where(is_sard, (~is_sard).sum() / max(is_sard.sum(), 1), 1.0)
    Pc = loso(Xc, yc, gc, cls_c, F.feature_names(), n_splits=10, weight=wsrc)
    predc = np.array(cls_c)[Pc.argmax(1)]
    S['3_combined_model'] = {'classes': cls_c, 'source_weighting': 'VTT and SARD weighted equally in training', 'all': scores(yc, predc, cls_c),
                             'on_sard_windows': {'accuracy': round(float(accuracy_score(yc[is_sard], predc[is_sard])), 3),
                                                 'macro_f1': round(float(f1_score(yc[is_sard], predc[is_sard], average='macro')), 3)},
                             'on_vtt_windows': {'accuracy': round(float(accuracy_score(yc[~is_sard], predc[~is_sard])), 3),
                                                'macro_f1': round(float(f1_score(yc[~is_sard], predc[~is_sard], average='macro')), 3)}}
    print('3', S['3_combined_model']['all']['accuracy'], S['3_combined_model']['all']['macro_f1'])
    card = {'name': 'activity-pose-vtt-sard-0.1', 'classes': cls_c, 'windows': len(yc),
            'trained_on': 'VTT-ConIoT keypoints (CC BY 4.0) + SARD sample through RTMPose (CC BY 4.0)', 'fps': 'VTT 10, SARD 8', 'window_s': 2.0,
            'grouped_10fold_macro_f1': S['3_combined_model']['all']['macro_f1'],
            'real_footage_macro_f1': S['3_combined_model']['on_sard_windows']['macro_f1'], 'source_weighting': 'equal',
            'mapping': {c: c for c in cls_c}, 'limits': 'no idle/operate-machine classes yet; SARD clips are public videos (varied, moving cameras)'}
    Classifier.train(Xc, yc, cls_c, F.feature_names(), card=card, weight=wsrc).save('activity-pose')
    S['seconds'] = round(time.time() - t0)
    res['results']['F_sard_real_footage'] = S
    OUT.write_text(json.dumps(res, indent=1))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
