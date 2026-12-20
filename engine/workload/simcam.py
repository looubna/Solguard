"""Simulated site cameras (testing without a camera on site): a reel of real construction clips (SARD, CC BY 4.0) that
the live process reads like a camera stream, in real time and in a loop. Agent 1 sees it exactly as a real camera.

The reel: up to PER clips for each chosen activity, each cut to at most CLIP_S seconds, scaled to 1280 x 720 at 10
frames per second, no sound, joined in a shuffled order. A sidecar file says which clip (and its true activity) plays
at each second, so the live view can show the clip's label next to Agent 1's guess.
Honesty: SARD clips were used to train Agent 1's activity layer; on these clips it looks better than on a new site.
The figure to trust is the held-out test (docs/agents/agent1-workload.md: 90.8 % on unseen source videos).

Files: <analysis>/workload/simcams/<camera>.mp4 and <camera>.json {"segments": [{start, end, folder, activity, source}]}
"""
import json
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

from .datasets import SARD_MAP

SARD = Path(__file__).resolve().parents[1] / 'data' / 'workload' / 'datasets' / 'sard' / 'CoreSet'
PER, CLIP_S, W, H, FPS = 4, 12, 1280, 720, 10
SCREEN = Path(__file__).resolve().parents[1] / 'data' / 'workload' / 'simcam_screen.json'
# scene check (X-CLIP, the video model Agent 1 already uses): a clip is kept when "construction site" wins over every
# other kind of place. Many public clips are filmed in streets, markets, gardens, homes or workshops.
SITE = ['a video of a construction site', 'a video of workers on a building construction site',
        'a video of a construction site with scaffolding, rebar and concrete']
OTHER = ['a video of a city street with people', 'a video of a market', 'a video of a garden or a backyard',
         'a video inside a house', 'a video of a workshop or a garage', 'a video of a farm or a field', 'a video of a road']
SITE_MIN = 0.7   # share of the scene probability on the construction-site prompts
VIDEO = ('.mp4', '.webm', '.mov', '.mkv', '.avi')


def _frames(p: Path, n: int = 8) -> list:
    """n frames spread over the first CLIP_S seconds (what the reel would show), RGB 224 x 224."""
    import cv2
    cap = cv2.VideoCapture(str(p))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(min(cap.get(cv2.CAP_PROP_FRAME_COUNT) or fps * CLIP_S, fps * CLIP_S))
    out = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k * max(total - 1, 1) / max(n - 1, 1)))
        ok, img = cap.read()
        if ok:
            out.append(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (224, 224)))
    cap.release()
    return out


def screen(progress=print) -> dict:
    """Score every SARD clip for "construction site" (once; kept in simcam_screen.json)."""
    import numpy as np
    import torch
    from transformers import AutoProcessor, XCLIPModel
    from .appearance import MODEL
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    proc = AutoProcessor.from_pretrained(MODEL)
    model = XCLIPModel.from_pretrained(MODEL).to(dev).eval()
    prompts = SITE + OTHER
    txt = proc.tokenizer(prompts, return_tensors='pt', padding=True).to(dev)
    res = json.loads(SCREEN.read_text()) if SCREEN.exists() else {}
    clips = [c for d in sorted(SARD.iterdir()) if d.is_dir() for c in sorted(d.iterdir()) if c.suffix.lower() in VIDEO]
    for k, c in enumerate(clips):
        key = f'{c.parent.name}/{c.name}'
        if key in res:
            continue
        fr = _frames(c)
        if len(fr) < 8:
            res[key] = {'site': 0.0, 'best': 'unreadable'}
            continue
        px = proc.image_processor(images=list(fr), return_tensors='pt')['pixel_values'].to(dev)   # as Agent 1 does (appearance.py)
        with torch.no_grad():
            lg = model(input_ids=txt['input_ids'], attention_mask=txt['attention_mask'], pixel_values=px).logits_per_video[0].float().cpu().numpy()
        pr = np.exp(lg - lg.max()); pr /= pr.sum()
        res[key] = {'site': round(float(pr[:len(SITE)].sum()), 3), 'best': prompts[int(pr.argmax())]}
        if k % 25 == 0:
            progress(f'{k + 1} of {len(clips)} clips checked')
            SCREEN.write_text(json.dumps(res))
    SCREEN.write_text(json.dumps(res))
    return res


def _site_ok(fo: str, c: Path) -> bool:
    """A construction-site clip (screened); before screening, every clip counts."""
    if not SCREEN.exists():
        return True
    r = json.loads(SCREEN.read_text()).get(f'{fo}/{c.name}')
    return bool(r) and r['site'] >= SITE_MIN


def options() -> list[dict]:
    """The activities a simulated camera can show: SARD folders, their Agent 1 activity and how many construction-site
    clips (screened)."""
    if not SARD.exists():
        return []
    out = []
    for d in sorted(p for p in SARD.iterdir() if p.is_dir()):
        n = sum(1 for x in d.iterdir() if x.suffix.lower() in VIDEO and _site_ok(d.name, x))
        if n:
            out.append({'folder': d.name, 'activity': SARD_MAP.get(d.name), 'clips': n})
    return out


def _duration(p: Path) -> float:
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=nw=1:nk=1', str(p)],
                       capture_output=True, text=True, timeout=60)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def build(wdir: Path, camera: str, folders: list[str], seed: int = 1) -> dict:
    """Make the reel for one simulated camera. Returns the sidecar (segments)."""
    known = {o['folder'] for o in options()}
    folders = [x for x in folders if x in known]
    if not folders:
        raise ValueError('Choose at least one activity.')
    rng = random.Random(f'{camera}:{seed}')
    per = PER if len(folders) <= 4 else 2   # every activity: 2 clips each keeps the reel short (about 4 min)
    picks = []
    for fo in folders:
        clips = sorted(x for x in (SARD / fo).iterdir() if x.suffix.lower() in VIDEO and _site_ok(fo, x))
        picks += [(fo, c) for c in rng.sample(clips, min(per, len(clips)))]
    rng.shuffle(picks)
    out_dir = Path(wdir) / 'simcams'
    out_dir.mkdir(parents=True, exist_ok=True)
    segs, t = [], 0.0
    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        for k, (fo, c) in enumerate(picks):
            seg = Path(tmp) / f'{k:03d}.mp4'
            vf = f'scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},format=yuv420p'
            r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-t', str(CLIP_S), '-i', str(c), '-vf', vf, '-an', '-c:v', 'libx264',
                                '-preset', 'veryfast', '-crf', '28', str(seg)], capture_output=True, timeout=300)
            if r.returncode or not seg.exists():
                continue
            d = _duration(seg)
            if d < 1:
                continue
            parts.append(seg)
            segs.append({'start': round(t, 2), 'end': round(t + d, 2), 'folder': fo, 'activity': SARD_MAP.get(fo), 'source': c.name})
            t += d
        if not parts:
            raise ValueError('No clip could be prepared.')
        lst = Path(tmp) / 'list.txt'
        lst.write_text(''.join(f"file '{p}'\n" for p in parts))
        reel = Path(tmp) / 'reel.mp4'
        r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(lst), '-c', 'copy', str(reel)],
                           capture_output=True, timeout=600)
        if r.returncode or not reel.exists():
            raise ValueError('The clips could not be joined.')
        shutil.move(str(reel), out_dir / f'{camera}.mp4')
    side = {'segments': segs, 'seconds': round(t, 2), 'folders': folders,
            'note': 'SARD clips (CC BY 4.0); used in training: looks better than on a new site'}
    (out_dir / f'{camera}.json').write_text(json.dumps(side))
    return side


def label_at(wdir: Path, camera: str, pos_s: float | None) -> dict | None:
    """The clip playing at reel second pos_s (the true activity), for the live view."""
    p = Path(wdir) / 'simcams' / f'{camera}.json'
    if pos_s is None or not p.exists():
        return None
    side = json.loads(p.read_text())
    total = side.get('seconds') or 0
    if total <= 0:
        return None
    x = pos_s % total
    return next(({'folder': s['folder'], 'activity': s['activity'], 'source': s['source']} for s in side['segments'] if s['start'] <= x < s['end']), None)


def remove(wdir: Path, camera: str):
    for ext in ('.mp4', '.json'):
        (Path(wdir) / 'simcams' / f'{camera}{ext}').unlink(missing_ok=True)
