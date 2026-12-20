"""Appearance path: what a worker is doing from how the scene looks (tools, materials, ladders), not only from the
pose. A video-language model pretrained on large video collections (X-CLIP, Microsoft, MIT licence) embeds
8 frames of the worker's crop; activities are matched to short text descriptions (zero-shot: works on a new site
with no training), and the embedding also feeds the trained classifier.

Runs where PyTorch runs (the perception worker process), never in the engine process (OpenMP clash with XGBoost).
"""
from pathlib import Path

import numpy as np

MODEL = 'microsoft/xclip-base-patch32'   # 8 frames, 224 px
N_FRAMES = 8
PROMPTS = {  # several phrasings per activity, averaged (prompt ensembling)
    'carry': ['a construction worker carrying materials', 'a person carrying a heavy load on a building site',
              'a worker carrying bricks or boards'],
    'climb': ['a construction worker climbing a ladder', 'a person climbing up a ladder or scaffold', 'a worker climbing stairs'],
    'dig_shovel': ['a construction worker shoveling', 'a person digging with a shovel', 'a worker mixing concrete with a shovel'],
    'hand_tool': ['a construction worker using a hand tool', 'a worker hammering nails', 'a worker sawing wood',
                  'a bricklayer laying bricks with a trowel', 'a worker welding metal'],
    'overhead_work': ['a worker working above the head', 'a worker installing scaffolding', 'a person working with arms raised overhead'],
    'walk': ['a construction worker walking', 'a person walking across a building site'],
    'idle': ['a construction worker standing still', 'a person standing and talking', 'a worker resting'],
    'lift_lower': ['a construction worker lifting a heavy object from the ground', 'a person bending down to pick something up'],
    'push_pull': ['a construction worker pushing a wheelbarrow', 'a person pushing a cart'],
    'floor_work': ['a construction worker kneeling on the floor', 'a worker crouching to work on the ground', 'a worker laying tiles'],
    'operate_machine': ['a worker operating an excavator', 'a person driving construction machinery'],
}


class XClip:
    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoProcessor, XCLIPModel
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        if self.device != 'cuda':
            torch.set_num_threads(1)
        self.proc = AutoProcessor.from_pretrained(MODEL)
        self.model = XCLIPModel.from_pretrained(MODEL).to(self.device).eval()
        self.classes = list(PROMPTS)
        self.prompts = [p for c in self.classes for p in PROMPTS[c]]
        self.owner = np.array([i for i, c in enumerate(self.classes) for _ in PROMPTS[c]])
        self.text_in = self.proc.tokenizer(self.prompts, return_tensors='pt', padding=True).to(self.device)

    def run(self, clips: list[list[np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
        """clips: lists of N_FRAMES RGB crops -> (video embeddings (n, 512), zero-shot probabilities (n, classes)).
        X-CLIP adapts the text prompts to each video before matching; class score = mean over its prompts."""
        torch = self.torch
        with torch.no_grad():
            px = torch.cat([self.proc.image_processor(images=list(c), return_tensors='pt')['pixel_values'] for c in clips]).to(self.device)
            out = self.model(input_ids=self.text_in['input_ids'], attention_mask=self.text_in['attention_mask'], pixel_values=px, return_dict=True)
            v = out.video_embeds
            v = (v / v.norm(dim=-1, keepdim=True)).float().cpu().numpy()
            lg = out.logits_per_video.float().cpu().numpy()  # (n, prompts)
        cl = np.stack([lg[:, self.owner == i].mean(1) for i in range(len(self.classes))], axis=1)
        cl -= cl.max(1, keepdims=True)
        p = np.exp(cl)
        return v, p / p.sum(1, keepdims=True)


def crop(img: np.ndarray, box, pad: float = 0.35, size: int = 224) -> np.ndarray:
    """Square crop around a person (with context around them: tools, materials), RGB, size x size."""
    import cv2
    x1, y1, x2, y2 = box
    cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * (1 + pad)
    h, w = img.shape[:2]
    a, b = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0))
    c, d = int(min(cx + s / 2, w)), int(min(cy + s / 2, h))
    roi = img[b:d, a:c]
    if roi.size == 0:
        roi = img
    return cv2.cvtColor(cv2.resize(roi, (size, size)), cv2.COLOR_BGR2RGB)


def sard_embeddings(out: Path, fps: float = 8.0, max_s: float = 12.0):
    """X-CLIP embeddings of every SARD clip's main track, one per 2-s window (step 1 s). Each clip is cached on its
    own (data/workload/cache/xclip_sard/), so new clips only add work; all are then gathered into `out`."""
    from . import video
    from .sard import CACHE, SARD
    per = out.parent / 'xclip_sard'
    per.mkdir(parents=True, exist_ok=True)
    xc = None
    for c in sorted(CACHE.glob('*.npz')):
        dst = per / c.name
        if dst.exists():
            continue
        d = np.load(c, allow_pickle=False)
        cls, stem = c.stem.split('__', 1)
        src = next((p for p in (SARD / cls).glob(stem + '.*')), None)
        if len(d['kp']) == 0 or src is None:
            np.savez_compressed(dst, emb=np.zeros((0, 512), np.float32), zs=np.zeros((0, len(PROMPTS)), np.float32), win=np.zeros(0, int))
            continue
        xc = xc or XClip()
        frames = {i: img for i, img in video.frames(str(src), fps, max_s, max_side=960)}
        fidx, boxes = d['frames'], d['boxes']
        win, step = int(2 * fps), int(fps)
        clips, starts = [], []
        for s in range(0, len(fidx) - win + 1, step):
            pick = np.linspace(s, s + win - 1, N_FRAMES).round().astype(int)
            cl = [crop(frames[int(fidx[k])], boxes[k]) for k in pick if int(fidx[k]) in frames]
            if len(cl) == N_FRAMES:
                clips.append(cl)
                starts.append(len(starts))
        E, Z = [], []
        for i in range(0, len(clips), 16):
            e, z = xc.run(clips[i:i + 16])
            E.append(e), Z.append(z)
        np.savez_compressed(dst, emb=np.vstack(E) if E else np.zeros((0, 512), np.float32),
                            zs=np.vstack(Z) if Z else np.zeros((0, len(PROMPTS)), np.float32), win=np.arange(len(clips)))
        print(c.stem, len(clips), flush=True)
    rows = []
    for p in sorted(per.glob('*.npz')):
        d = np.load(p, allow_pickle=False)
        cls = p.stem.split('__', 1)[0]
        rows += [(p.stem, cls, int(w), e, z) for w, e, z in zip(d['win'], d['emb'], d['zs'])]
    np.savez_compressed(out, clip=np.array([r[0] for r in rows]), label=np.array([r[1] for r in rows]),
                        win=np.array([r[2] for r in rows]), emb=np.stack([r[3] for r in rows]),
                        zs=np.stack([r[4] for r in rows]), classes=np.array(list(PROMPTS)))
    print('gathered', len(rows), 'windows')


if __name__ == '__main__':
    from .datasets import CACHE as C
    sard_embeddings(C / 'xclip_sard.npz')


def track_appearance(source: str, tracks: dict, fps: float, step_s: float = 2.0, xc: 'XClip | None' = None,
                     max_side: int = 1280) -> dict:
    """X-CLIP for every tracked person, one 2-s window every step_s: {track id: [[start s, embedding, zero-shot], ...]}.
    Reads the video a second time and keeps only the frames it needs (no full-video buffer)."""
    from . import video
    xc = xc or XClip()
    win = int(2 * fps)
    need, plan = set(), []
    for tid, tr in tracks.items():
        fr = np.array(tr.frames)
        for s in range(0, len(fr) - win + 1, int(step_s * fps)):
            pick = np.linspace(s, s + win - 1, N_FRAMES).round().astype(int)
            plan.append((tid, float(fr[s]) / fps, [(int(fr[k]), tr.boxes[k]) for k in pick]))
            need.update(int(fr[k]) for k in pick)
    if not plan:
        return {}
    frames = {i: img for i, img in video.frames(source, fps, max_side=max_side) if i in need}
    out: dict = {}
    for i in range(0, len(plan), 16):
        batch = [(tid, t, [crop(frames[f], b) for f, b in fb]) for tid, t, fb in plan[i:i + 16]
                 if all(f in frames for f, _ in fb)]
        if not batch:
            continue
        emb, zs = xc.run([c for _, _, c in batch])
        for (tid, t, _), e, z in zip(batch, emb, zs):
            out.setdefault(tid, []).append([round(t, 2), e.astype(np.float32), z.astype(np.float32)])
    return out


def combine(probe, emb: np.ndarray, zs: np.ndarray, zs_classes: list[str]) -> dict:
    """Activity probabilities from appearance: the trained probe decides among the activities it has real examples
    of; zero-shot decides how much belongs to the others and splits it among them.
    p(c in probe) = (1 - m) * probe(c); p(c not in probe) = zs(c), where m = zero-shot mass outside the probe."""
    pc = list(probe['classes'])
    zs = np.asarray(zs, float)
    out_idx = [i for i, c in enumerate(zs_classes) if c not in pc]
    m = float(zs[out_idx].sum())
    p_probe = probe['model'].predict_proba(np.r_[emb, zs][None])[0]
    res = {str(c): (1 - m) * float(p) for c, p in zip(probe['model'].classes_, p_probe)}
    res.update({zs_classes[i]: float(zs[i]) for i in out_idx})
    s = sum(res.values())
    return {c: round(v / s, 4) for c, v in res.items() if v / s >= 0.001}
