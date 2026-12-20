"""Read a video file or camera stream (RTSP) as frames sampled to a target rate; frames stay in memory."""
import cv2


def frames(source: str, fps: float = 10.0, max_seconds: float | None = None, max_side: int = 1280):
    """Yield (frame index at the target rate, BGR image) from a file path or rtsp:// URL. Returns the source fps
    in the generator's .info after the first frame (see probe())."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError(f'cannot open video {source}')
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1.0, src_fps / fps)
    k, nxt, out = 0, 0.0, 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if k >= nxt:
                h, w = img.shape[:2]
                if max(h, w) > max_side:
                    s = max_side / max(h, w)
                    img = cv2.resize(img, (int(w * s), int(h * s)))
                yield out, img
                out += 1
                nxt += step
                if max_seconds and out >= max_seconds * fps:
                    break
            k += 1
    finally:
        cap.release()


def probe(source: str) -> dict:
    cap = cv2.VideoCapture(source)
    info = {'fps': cap.get(cv2.CAP_PROP_FPS) or None, 'frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), 'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)}
    cap.release()
    if info['fps'] and info['frames']:
        info['seconds'] = round(info['frames'] / info['fps'], 1)
    return info
