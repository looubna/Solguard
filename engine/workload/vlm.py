"""Slow path: a site-adapted video-language model checks each worker about every 30 s (DA-VLF method, Chen et al. 2026).

Model: InternVL3-1B (OpenGVLab, MIT; language part Qwen2.5-0.5B, Apache-2.0) + our LoRA add-on (rank 16 on the language
layers), trained on Kaggle (workload/kaggle/final) on 3,157 worker clips. The same recipe scored 83.8 % (macro F1 0.81)
on video sources it never saw, against 75.3 % for X-CLIP + probe; the gain is in walking and standing still, which
decide whether a worker is resting (docs/agents/agent1-workflow.md, section 6.3).

Input per check: 4 of 8 crops over 2 s of one worker (frames 0, 2, 5, 7) as a 2 x 2 grid (448 px) and a multiple-choice
question; the 7 answer letters' scores give probabilities. Runs where PyTorch runs (the perception process,
run_clip.py), never in the engine process.

Between checks the fast path (X-CLIP appearance, else pose) keeps updating every second; agent.analyse_track blends the
latest check in with weight VLM_WEIGHT (combine_slow).
"""
import json
from pathlib import Path

import numpy as np

DIR = Path(__file__).with_name('vlm_models')
EVERY_S = 30.0
VLM_WEIGHT = 0.7    # share of the slow check in the activity near it (83.8 % vs 75.3 % accuracy on unseen sources)
HOLD_S = 30.0       # a check stands for the windows up to this far from it


def available() -> bool:
    return (DIR / 'lora_final' / 'adapter_config.json').exists() and (DIR / 'solguard_vlm_config.json').exists()


class SiteVLM:
    def __init__(self, device: str | None = None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.cfg = json.loads((DIR / 'solguard_vlm_config.json').read_text())
        self.classes = self.cfg['classes']
        self.device = device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        self.dtype = torch.float16 if self.device in ('cuda', 'mps') else torch.float32
        self.proc = AutoProcessor.from_pretrained(self.cfg['model'])
        self.proc.tokenizer.padding_side = 'left'
        if hasattr(self.proc.image_processor, 'crop_to_patches'):
            self.proc.image_processor.crop_to_patches = False  # one 448 px tile per check, as in training
        base = AutoModelForImageTextToText.from_pretrained(self.cfg['model'], dtype=self.dtype)
        self.model = PeftModel.from_pretrained(base, str(DIR / 'lora_final')).to(self.device).eval()
        self.letter_ids = [self.proc.tokenizer.encode(x, add_special_tokens=False)[0] for x in self.cfg['letters']]
        self.chat = self.proc.apply_chat_template(
            [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': self.cfg['prompt']}]}], add_generation_prompt=True)

    @staticmethod
    def grid(crops: list[np.ndarray]):
        """4 RGB crops (224 px) -> one 2 x 2 image, 448 px (top-left, top-right, bottom-left, bottom-right in time)."""
        from PIL import Image
        g = Image.new('RGB', (448, 448))
        for n, c in enumerate(crops[:4]):
            g.paste(Image.fromarray(c).resize((224, 224)), ((n % 2) * 224, (n // 2) * 224))
        return g

    def run(self, crop_sets: list[list[np.ndarray]], bs: int = 8) -> np.ndarray:
        """Lists of 4 crops -> probabilities over self.classes, shape (n, 7)."""
        torch = self.torch
        out = []
        with torch.no_grad():
            for s in range(0, len(crop_sets), bs):
                ims = [self.grid(c) for c in crop_sets[s:s + bs]]
                x = self.proc(images=ims, text=[self.chat] * len(ims), return_tensors='pt', padding=True)
                x = {k: (v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device)) for k, v in x.items()}
                lg = self.model(**x).logits[:, -1, :]
                out.append(torch.softmax(lg[:, self.letter_ids].float(), -1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes)))


def track_vlm(source: str, tracks: dict, fps: float, every_s: float = EVERY_S, model: 'SiteVLM | None' = None,
              max_side: int = 1280) -> dict:
    """One check per tracked person every every_s (the first at the track's start):
    {track id: [[start s, {activity: p}], ...]}. Reads the video once more, keeping only the frames it needs."""
    from . import video
    from .appearance import crop
    win = int(2 * fps)
    plan, need = [], set()
    for tid, tr in tracks.items():
        fr = np.array(tr.frames)
        for s in range(0, max(len(fr) - win + 1, 0), max(int(every_s * fps), 1)):
            eight = np.linspace(s, s + win - 1, 8).round().astype(int)
            four = eight[[0, 2, 5, 7]]  # the frames the model was trained on
            plan.append((tid, float(fr[s]) / fps, [(int(fr[k]), tr.boxes[k]) for k in four]))
            need.update(int(fr[k]) for k in four)
    if not plan:
        return {}
    model = model or SiteVLM()
    frames = {i: img for i, img in video.frames(source, fps, max_side=max_side) if i in need}
    ok = [(tid, t, [crop(frames[f], b) for f, b in fb]) for tid, t, fb in plan if all(f in frames for f, _ in fb)]
    probs = model.run([c for _, _, c in ok])
    out: dict = {}
    for (tid, t, _), p in zip(ok, probs):
        out.setdefault(tid, []).append([round(t, 2), {c: round(float(v), 4) for c, v in zip(model.classes, p)}])
    return out


def combine_slow(fast: dict, slow: dict, weight: float = VLM_WEIGHT) -> dict:
    """Blend the slow check into the fast path's probabilities. The slow model knows 7 activities; the fast path's mass
    on the others (lift/lower, floor work, push/pull, operate machine) is kept, and the rest is shared:
    p(c in slow) = (1 - m) [w slow(c) + (1 - w) fast(c | slow classes)];  p(c not in slow) = fast(c)."""
    sc = set(slow)
    m = sum(v for c, v in fast.items() if c not in sc)
    inside = {c: v for c, v in fast.items() if c in sc}
    tot = sum(inside.values())
    res = {c: v for c, v in fast.items() if c not in sc}
    for c in sc:
        f = inside.get(c, 0.0) / tot if tot > 0 else 0.0
        res[c] = (1 - m) * (weight * slow[c] + (1 - weight) * f)
    s = sum(res.values())
    return {c: round(v / s, 4) for c, v in res.items() if v / s >= 0.001}
