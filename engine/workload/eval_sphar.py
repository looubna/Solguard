"""Test the shipped activity model on walking and standing/sitting (idle), which the construction data does not
cover, with surveillance-camera footage (SPHAR: CCTV, angled surveillance and drone views). Nothing here is used for
training. Two steps, in separate processes (PyTorch and the classifier must not share one):
  python -m workload.eval_sphar perceive   # detection, tracking, X-CLIP for each clip's main person (PyTorch)
  python -m workload.eval_sphar score      # shipped model -> per-activity accuracy (no PyTorch)
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'workload'
SPHAR = ROOT / 'datasets' / 'sphar'
CACHE = ROOT / 'cache' / 'sphar'
TRUTH = {'walking': 'walk', 'neutral': 'idle', 'sitting': 'idle'}


def perceive():
    from . import agent, perceive as P
    CACHE.mkdir(parents=True, exist_ok=True)
    det, pose = P.UltralyticsDetector(), P.RTMPoseEstimator()
    for p in sorted(SPHAR.glob('*/*.mp4')):
        out = CACHE / f'{p.parent.name}__{p.stem}.npz'
        if out.exists():
            continue
        det.reset()
        try:
            tracks, info = agent.perceive_video(str(p), 10.0, max_seconds=20, detector=det, pose_model=pose)
        except Exception as e:  # noqa: BLE001
            print('skip', p.name, e)
            continue
        app = info.get('appearance') or {}
        if not app:
            np.savez(out, emb=np.zeros((0, 512), np.float32), zs=np.zeros((0, 11), np.float32))
            continue
        tid = max(app, key=lambda k: len(tracks[k].frames))  # the clip's main person
        np.savez(out, emb=np.stack([a[1] for a in app[tid]]), zs=np.stack([a[2] for a in app[tid]]))
        print(p.parent.name, p.stem, len(app[tid]), flush=True)


def score():
    from .agent import load_appearance
    from .appearance import PROMPTS, combine
    probe = load_appearance()
    classes = list(PROMPTS)
    per = {}
    rows = []
    for c in sorted(CACHE.glob('*.npz')):
        folder, stem = c.stem.split('__', 1)
        d = np.load(c, allow_pickle=False)
        if len(d['emb']) == 0:
            continue
        preds = [max(p := combine(probe, e, z, classes), key=p.get) for e, z in zip(d['emb'], d['zs'])]
        clip_pred = Counter(preds).most_common(1)[0][0]  # the clip's activity = most frequent window label
        rows.append({'truth': TRUTH[folder], 'folder': folder, 'source': stem.split('_')[0], 'windows': preds, 'clip': clip_pred})
    res = {'note': 'SPHAR surveillance clips (CCTV, angled surveillance, drone); not used for training; main person per clip; '
                   'walking = SPHAR walking, idle = SPHAR neutral (standing) + sitting', 'clips': len(rows)}
    for truth in ('walk', 'idle'):
        rs = [r for r in rows if r['truth'] == truth]
        win = [w for r in rs for w in r['windows']]
        res[truth] = {'clips': len(rs), 'clip_accuracy': round(float(np.mean([r['clip'] == truth for r in rs])), 3),
                      'window_accuracy': round(float(np.mean([w == truth for w in win])), 3),
                      'predicted_as': {k: round(v / len(win), 3) for k, v in Counter(win).most_common(6)},
                      'by_source': {s: round(float(np.mean([r['clip'] == truth for r in rs if r['source'] == s])), 3)
                                    for s in sorted({r['source'] for r in rs})}}
        print(truth, res[truth])
    out = Path(__file__).resolve().parents[2] / 'docs' / 'agents' / 'agent1-results.json'
    r = json.loads(out.read_text())
    r['results']['J_sphar_walk_idle'] = res
    out.write_text(json.dumps(r, indent=1))


if __name__ == '__main__':
    {'perceive': perceive, 'score': score}[sys.argv[1]]()
