"""Data for comparing X-CLIP with a site-adapted video-language model (DA-VLF: InternVL3 + LoRA, Chen et al. 2026)
on exactly the same worker crops, windows and folds.

Each window = 2 s of one worker, 8 crops (224 px) stored as one strip image. Classes: SARD's five (carry, climb,
dig_shovel, hand_tool, overhead_work) + SPHAR walking -> walk, standing/sitting -> idle. Folds are grouped by source
(SARD: source video; SPHAR: the camera dataset it comes from), so a test window never comes from a source seen in
training. Steps (PyTorch only in the first two; separate processes from the classifier, as everywhere in Agent 1):
  python -m workload.vlm_bundle sard     # crops from the cached SARD tracks (no new detection)
  python -m workload.vlm_bundle sphar    # detect + track the main person in SPHAR clips, crops + X-CLIP features
  python -m workload.vlm_bundle pack     # index.csv with labels, groups, folds; zip for upload
  python -m workload.vlm_bundle xclip    # X-CLIP probe on the same folds -> docs/agents/vlm_comparison.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'workload'
OUT = ROOT / 'vlm_bundle'
IMG = OUT / 'images'
FPS, MAX_S = 8.0, 12.0
SPHAR_MAP = {'walking': 'walk', 'neutral': 'idle', 'sitting': 'idle'}
DOC = Path(__file__).resolve().parents[2] / 'docs' / 'agents' / 'vlm_comparison.json'


def _strip(crops) -> 'np.ndarray':
    return np.concatenate(list(crops), axis=1)  # 8 x 224 px side by side (RGB)


def _save(name: str, crops):
    import cv2
    IMG.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(IMG / f'{name}.jpg'), cv2.cvtColor(_strip(crops), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def sard():
    """The same windows X-CLIP was scored on (appearance.sard_embeddings): same frames, boxes and window loop."""
    from . import video
    from .appearance import N_FRAMES, crop
    from .sard import CACHE, SARD
    n = 0
    for c in sorted(CACHE.glob('*.npz')):
        d = np.load(c, allow_pickle=False)
        cls, stem = c.stem.split('__', 1)
        src = next((p for p in (SARD / cls).glob(stem + '.*')), None)
        if len(d['kp']) == 0 or src is None:
            continue
        if (IMG / f'sard__{c.stem}__0.jpg').exists():
            continue
        frames = {i: img for i, img in video.frames(str(src), FPS, MAX_S, max_side=960)}
        fidx, boxes = d['frames'], d['boxes']
        win, step, w = int(2 * FPS), int(FPS), 0
        for s in range(0, len(fidx) - win + 1, step):
            pick = np.linspace(s, s + win - 1, N_FRAMES).round().astype(int)
            cl = [crop(frames[int(fidx[k])], boxes[k]) for k in pick if int(fidx[k]) in frames]
            if len(cl) == N_FRAMES:
                _save(f'sard__{c.stem}__{w}', cl)
                w += 1
        n += 1
    print('sard clips', n)


def sphar():
    from . import video
    from .appearance import N_FRAMES, XClip, crop
    from .perceive import UltralyticsDetector
    det, xc = UltralyticsDetector(), XClip()
    feats = OUT / 'sphar_xclip'
    feats.mkdir(parents=True, exist_ok=True)
    for p in sorted((ROOT / 'datasets' / 'sphar').glob('*/*.mp4')):
        name = f'{p.parent.name}__{p.stem}'
        if (feats / f'{name}.npz').exists():
            continue
        det.reset()
        frames, tracks = {}, {}
        try:
            for i, img in video.frames(str(p), FPS, MAX_S, max_side=960):
                frames[i] = img
                for tid, box, _ in det(img)[0]:
                    tracks.setdefault(tid, []).append((i, box))
        except Exception as e:  # noqa: BLE001
            print('skip', name, e)
            continue
        clips = []
        if tracks:
            tr = max(tracks.values(), key=len)  # the clip's main person
            win = int(2 * FPS)
            for s in range(0, len(tr) - win + 1, int(FPS)):
                pick = np.linspace(s, s + win - 1, N_FRAMES).round().astype(int)
                clips.append([crop(frames[tr[k][0]], tr[k][1]) for k in pick])
        E, Z = [], []
        for i in range(0, len(clips), 16):
            e, z = xc.run(clips[i:i + 16])
            E.append(e), Z.append(z)
        for w, cl in enumerate(clips):
            _save(f'sphar__{name}__{w}', cl)
        np.savez_compressed(feats / f'{name}.npz', emb=np.vstack(E) if E else np.zeros((0, 512), np.float32),
                            zs=np.vstack(Z) if Z else np.zeros((0, 11), np.float32))
        print(name, len(clips), flush=True)


def _rows():
    """(id, dataset, clip, label, group, emb, zs) for every window that has both an image and X-CLIP features."""
    from .datasets import CACHE as C, SARD_MAP, sard_group
    z = np.load(C / 'xclip_sard.npz', allow_pickle=False)
    rows = []
    for clip, lab, w, e, s in zip(z['clip'], z['label'], z['win'], z['emb'], z['zs']):
        i = f'sard__{clip}__{int(w)}'
        if str(lab) in SARD_MAP and (IMG / f'{i}.jpg').exists():
            rows.append((i, 'sard', str(clip), SARD_MAP[str(lab)], 'sard:' + sard_group(str(clip).split('__', 1)[1]), e, s))
    for f in sorted((OUT / 'sphar_xclip').glob('*.npz')):
        d = np.load(f, allow_pickle=False)
        folder, stem = f.stem.split('__', 1)
        for w, (e, s) in enumerate(zip(d['emb'], d['zs'])):
            i = f'sphar__{f.stem}__{w}'
            if (IMG / f'{i}.jpg').exists():
                rows.append((i, 'sphar', f.stem, SPHAR_MAP[folder], 'sphar:' + stem.split('_')[0], e, s))
    return rows


def pack():
    import zipfile
    from .train import folds
    rows = _rows()
    g = np.array([r[4] for r in rows])
    fold = np.zeros(len(rows), int)
    for k, te in enumerate(folds(g)):
        fold[te] = k
    with open(OUT / 'index.csv', 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['id', 'dataset', 'clip', 'label', 'group', 'fold'])
        for r, f in zip(rows, fold):
            wr.writerow([r[0], r[1], r[2], r[3], r[4], int(f)])
    with zipfile.ZipFile(OUT.parent / 'solguard_vlm_bundle.zip', 'w', zipfile.ZIP_STORED) as zf:
        zf.write(OUT / 'index.csv', 'index.csv')
        for r in rows:
            zf.write(IMG / f'{r[0]}.jpg', f'images/{r[0]}.jpg')
    labs, cnt = np.unique([r[3] for r in rows], return_counts=True)
    print(len(rows), 'windows', dict(zip(labs, cnt.tolist())), 'groups', len(set(g)))


def xclip():
    """The X-CLIP probe (logistic regression on [embedding, zero-shot scores]) on the same windows and folds."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    rows = _rows()
    idx = {r['id']: int(r['fold']) for r in csv.DictReader(open(OUT / 'index.csv'))}
    rows = [r for r in rows if r[0] in idx]
    X = np.stack([np.r_[r[5], r[6]] for r in rows])
    y = np.array([r[3] for r in rows])
    fold = np.array([idx[r[0]] for r in rows])
    pred = np.empty(len(y), dtype=object)
    for k in range(5):
        te = fold == k
        m = LogisticRegression(C=2.0, max_iter=3000, class_weight='balanced').fit(X[~te], y[~te])
        pred[te] = m.predict(X[te])
    labels = sorted(set(y))
    res = {'model': 'X-CLIP (frozen) + logistic regression probe', 'windows': len(y),
           'accuracy': round(float(accuracy_score(y, pred)), 3), 'macro_f1': round(float(f1_score(y, pred, labels=labels, average='macro')), 3),
           'per_class_f1': dict(zip(labels, [round(float(v), 3) for v in f1_score(y, pred, labels=labels, average=None)])),
           'per_class_n': {l: int((y == l).sum()) for l in labels}}
    out = json.loads(DOC.read_text()) if DOC.exists() else {}
    out['xclip'] = res
    out['predictions_xclip'] = {r[0]: p for r, p in zip(rows, pred)}
    DOC.write_text(json.dumps(out, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'sard': sard, 'sphar': sphar, 'pack': pack, 'xclip': xclip}[sys.argv[1]]()
