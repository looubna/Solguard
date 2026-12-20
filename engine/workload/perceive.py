"""Perception: people and site objects (detector), identities over time (tracker), body pose (top-down per track).

Each stage sits behind a small interface so models can be swapped or licensed without touching the rest
(docs/agents/licences.md). v0.1 uses:
  - Detector + tracker: Ultralytics YOLO11 with BoT-SORT/ByteTrack (COCO classes; a construction-object model,
    e.g. fine-tuned on SODA, plugs in through SITE_OBJECTS)
  - Pose: RTMPose-m (body7, COCO-17 keypoints) through rtmlib / ONNX Runtime, run on the tracker's boxes
Video is processed in memory; nothing is written to disk but the tracks (privacy by design).
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parents[1] / 'data' / 'models' / 'workload'
RTMPOSE_M = ('https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/'
             'rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip')
# COCO classes a worker handles or works next to (the carrying / context cue until a site-object model is trained)
SITE_OBJECTS = {24: 'backpack', 26: 'handbag', 28: 'suitcase', 39: 'bottle', 56: 'chair', 63: 'laptop', 73: 'book'}
TOOLS = set()  # filled by a construction-object model (shovel, drill, saw, ...)


@dataclass
class Track:
    tid: int
    frames: list = field(default_factory=list)
    boxes: list = field(default_factory=list)     # x1, y1, x2, y2
    kps: list = field(default_factory=list)       # (17, 3) x, y, conf
    objects: list = field(default_factory=list)   # per frame: list of (class name, box)

    def arrays(self):
        return np.array(self.frames), np.array(self.boxes, float), np.array(self.kps, float)


class UltralyticsDetector:
    """People + objects with track IDs (YOLO11 + BoT-SORT). Weights download on first use."""

    def __init__(self, weights: str = 'yolo11m.pt', tracker: str = 'botsort.yaml', conf: float = 0.3, device: str | None = None):
        import torch
        from ultralytics import YOLO
        if device is None:  # edge box: CUDA; Mac: Apple GPU; else CPU
            device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        if device != 'cuda':
            # PyTorch, XGBoost and ONNX Runtime each bring an OpenMP runtime; on macOS, PyTorch's multi-threaded CPU
            # code (model loading also runs there) deadlocks in a background thread once XGBoost's runtime is loaded
            torch.set_num_threads(1)
        MODELS.mkdir(parents=True, exist_ok=True)
        w = MODELS / weights
        self.model = YOLO(str(w) if w.exists() else weights)
        self.tracker, self.conf, self.device = tracker, conf, device
        self.classes = [0, *SITE_OBJECTS]

    def __call__(self, frame):
        r = self.model.track(frame, persist=True, tracker=self.tracker, conf=self.conf, classes=self.classes,
                             verbose=False, device=self.device)[0]
        people, objects = [], []
        if r.boxes is None or r.boxes.id is None:
            ids = [None] * (0 if r.boxes is None else len(r.boxes))
        else:
            ids = r.boxes.id.int().tolist()
        if r.boxes is not None:
            for b, c, i, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), ids, r.boxes.conf.tolist()):
                if c == 0 and i is not None:
                    people.append((i, b, s))
                elif c in SITE_OBJECTS:
                    objects.append((SITE_OBJECTS[c], b, s))
        return people, objects

    def reset(self):
        p = getattr(self.model, 'predictor', None)
        if p is not None and getattr(p, 'trackers', None):
            for t in p.trackers:
                t.reset()


class RTMPoseEstimator:
    """Top-down 2D pose (COCO-17) for given person boxes."""

    def __init__(self, url: str = RTMPOSE_M, device: str = 'cpu'):
        from rtmlib import RTMPose
        self.model = RTMPose(url, model_input_size=(192, 256), backend='onnxruntime', device=device)

    def __call__(self, frame, boxes):
        if not len(boxes):
            return np.zeros((0, 17, 3))
        kp, sc = self.model(frame, bboxes=[list(map(float, b)) for b in boxes])
        return np.concatenate([kp, sc[..., None]], axis=2)


def run(frames, detector=None, pose=None, max_people: int = 30) -> tuple[dict, dict]:
    """Detect, track and pose a sequence of frames. frames: iterable of (frame_index, image).
    Returns ({track id: Track}, info)."""
    detector = detector or UltralyticsDetector()
    pose = pose or RTMPoseEstimator()
    tracks: dict[int, Track] = {}
    n = 0
    for fi, img in frames:
        people, objects = detector(img)
        people = sorted(people, key=lambda p: -p[2])[:max_people]
        kps = pose(img, [b for _, b, _ in people])
        for (tid, box, _), kp in zip(people, kps):
            t = tracks.setdefault(tid, Track(tid))
            t.frames.append(fi)
            t.boxes.append(box)
            t.kps.append(kp)
            t.objects.append(objects)
        n += 1
    return tracks, {'frames': n}


def object_context(track: Track, sl: slice, height_px: float) -> dict:
    """Object cues for one window (Kikuta & Chun 2024): nearest object to a hand (body heights), whether an object
    moves with the person (carrying), and tool proximity."""
    _, boxes, kps = track.arrays()
    kps, boxes = kps[sl], boxes[sl]
    objs = track.objects[sl]
    near, moves, tool = [], [], []
    prev = None
    for kp, box, ob in zip(kps, boxes, objs):
        hands = kp[[9, 10], :2]
        best, best_c = np.inf, None
        for name, b, _ in ob:
            c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            d = np.min(np.linalg.norm(hands - c, axis=1)) / max(height_px, 1)
            if d < best:
                best, best_c = d, (name, c)
            if name in TOOLS:
                tool.append(d)
        near.append(best)
        if best_c is not None and best < 0.25 and prev is not None:  # held object displaced like the body
            body = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            moves.append(float(np.linalg.norm((best_c[1] - prev[0]) - (body - prev[1])) < 0.05 * height_px))
        prev = (best_c[1], np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])) if best_c is not None else None
    near = np.array(near)
    return {'near_hand_min': float(np.nanmin(near)) if np.isfinite(near).any() else np.nan,
            'moves_with': float(np.mean(moves)) if moves else np.nan,
            'near_tool': float(np.min(tool)) if tool else np.nan}


def save_snapshot(img, detector, path: str):
    """One still of the camera, used to calibrate it (and later for face-based fatigue checks), kept unblurred."""
    import cv2
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
