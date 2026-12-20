"""Agent 1 on live camera streams: one process per site reads every stream camera, runs the fast path all the time and
calls the slow path when it matters. The engine (heatsim/analysis_api.live_loop) starts it, reads its minute chunks and
turns them into Agent 1 messages with the same code as uploaded clips (agent.analyse_tracks).

  python -m workload.live SITE_WORKLOAD_DIR
reads   SITE_WORKLOAD_DIR/streams.json        {camera: {"url": "rtsp://...", "fps": 5}}  (re-read every few seconds)
        SITE_WORKLOAD_DIR/stream/hints.json   {"tracks": ["cam1-17", ...]}  workers near their NIOSH limit (engine)
writes  SITE_WORKLOAD_DIR/stream/chunks/<camera>__<UTC start>.pkl   one minute of tracks, X-CLIP windows, slow checks
        SITE_WORKLOAD_DIR/stream/status.json  per camera: online/offline, frames per second, people, slow checks

Fast path (every worker, every 2 s): detection + tracking + pose on each frame, X-CLIP on 8 crops of the last 2 s.
Slow path (InternVL3-1B + LoRA, about 0.4 s per check): a priority queue (SlowScheduler), one model for all cameras.
Privacy: no video is written. Crops of the last 2 s per worker stay in memory only; one still per camera is saved once,
for calibration.
"""
import datetime as dt
import json
import os
import pickle
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from heatsim.fileio import save_json

WINDOW_S = 2.0          # one fast window (X-CLIP: 8 crops over 2 s; slow path: 4 of them)
CHUNK_S = 60            # one chunk = one wall-clock minute, the engine's report step
# slow-path rules (docs/agents/live-streams.md)
ROUTINE_S = 30.0        # routine check of every worker
STABLE_ROUTINE_S = 60.0 # ... stretched when the fast path has been sure of the same activity for STABLE_AFTER_S
STABLE_AFTER_S = 180.0
UNSURE_P = 0.6          # fast top answer below this, or
UNSURE_GAP = 0.15       # top two answers closer than this: the fast path is unsure
MIN_GAP_S = 10.0        # never check the same worker more often than this (change: 5 s)
CHANGE_GAP_S = 5.0
QUEUE_MAX_AGE_S = 8.0   # crops older than this are dropped from the queue: the moment has passed
REASONS = ('near_limit', 'unsure', 'changed', 'new', 'routine')  # priority order, 1 = most urgent
SLOW_FRAMES = [0, 2, 5, 7]  # of 8 crops over 2 s, as in training (vlm.track_vlm)
MIN_CROPS = 4           # fewest distinct crops in a 2 s window (a camera read at 2 pictures/s or more)


def rate_used(ch: dict, target: float) -> float:
    """The analysis counts pictures (a 2 s window = 2 x fps of them): when this minute was read slower than set (a
    busy computer), its tracks are put on the real rate's time grid so windows still last 2 s. Returns that rate."""
    span = (ch['last'] or 0) - (ch['first'] or 0)
    real = (ch['frames'] - 1) / span if span > 0 and ch['frames'] > 1 else target
    if real >= 0.85 * target:
        return target
    real = max(round(real, 2), 1.0)
    for tr in ch['tracks'].values():
        keep, last = [], -1
        for k, f in enumerate(tr.frames):
            g = int(round(f * real / target))
            if g > last:
                keep.append((k, g))
                last = g
        idx = [k for k, _ in keep]
        tr.frames = [g for _, g in keep]
        tr.boxes, tr.kps, tr.objects = [tr.boxes[k] for k in idx], [tr.kps[k] for k in idx], [tr.objects[k] for k in idx]
    return real


class SlowScheduler:
    """Decides which worker the slow model checks next, and why. Pure logic (no model): unit-tested.
    Each worker's fast-path answers come in with note_fast(); pick() returns the most urgent due checks."""

    def __init__(self):
        self.s: dict = {}

    def note_fast(self, key, t: float, probs: dict):
        st = self.s.setdefault(key, {'first': t, 'last_check': None, 'top': None, 'since': t, 'unsure': False, 'changed_at': None})
        ranked = sorted(probs.items(), key=lambda kv: -kv[1])
        top, p1 = ranked[0] if ranked else (None, 0.0)
        p2 = ranked[1][1] if len(ranked) > 1 else 0.0
        st['unsure'] = p1 < UNSURE_P or p1 - p2 < UNSURE_GAP
        if top != st['top']:
            if st['top'] is not None:
                st['changed_at'] = t
            st['top'], st['since'] = top, t
        st['seen'] = t

    def forget(self, key):
        self.s.pop(key, None)

    def reason(self, key, t: float, near_limit: bool = False):
        """Why this worker needs a slow check now, or None."""
        st = self.s.get(key)
        if st is None:
            return None
        last = st['last_check']
        since = t - last if last is not None else np.inf
        if last is None:
            return 'near_limit' if near_limit else 'new'
        if near_limit and since >= MIN_GAP_S:
            return 'near_limit'
        if st['unsure'] and since >= MIN_GAP_S:
            return 'unsure'
        if st['changed_at'] is not None and st['changed_at'] > last and since >= CHANGE_GAP_S:
            return 'changed'
        stable = not st['unsure'] and t - st['since'] >= STABLE_AFTER_S
        if since >= (STABLE_ROUTINE_S if stable else ROUTINE_S):
            return 'routine'
        return None

    def pick(self, t: float, near: set, budget: int) -> list:
        """Up to budget (key, reason) pairs, most urgent first; ties: the longest-unchecked worker first."""
        due = []
        for k, st in self.s.items():
            r = self.reason(k, t, k in near)
            if r:
                due.append((REASONS.index(r), st['last_check'] if st['last_check'] is not None else -np.inf, k, r))
        due.sort(key=lambda d: (d[0], d[1]))
        return [(k, r) for _, _, k, r in due[:budget]]

    def checked(self, key, t: float):
        if key in self.s:
            self.s[key]['last_check'] = t


RESYNC_S = 10.0         # a stream time stamp this far from the clock (jump, stall, slow decode) restarts the pacing


class Pacer:
    """Releases each picture at its stream time stamp. Web streams (HLS, also relays such as rtsp.me) send 4-6 s of
    video at once: without pacing the reader would keep one picture per chunk (measured: 0.2 of 5 pictures/s on road
    cameras). RTSP pictures arrive at their own pace and pass straight through. Pure logic: unit-tested."""

    def __init__(self):
        self.offset = None

    def wait(self, pts: float, now: float) -> float:
        """Seconds to wait before releasing the picture with stream time pts (s)."""
        if not np.isfinite(pts):
            return 0.0
        if self.offset is None or abs(self.offset + pts - now) > RESYNC_S:
            self.offset = now - pts
        return max(self.offset + pts - now, 0.0)


class Reader(threading.Thread):
    """Keeps only the newest frame of one stream (a slow consumer never falls behind), paced at the stream's own speed;
    reconnects with back-off."""

    def __init__(self, url: str):
        super().__init__(daemon=True)
        self.url, self.lock, self.stop = url, threading.Lock(), threading.Event()
        self.frame, self.t, self.n = None, None, 0
        self.pos = None   # position in the stream (s): for a simulated camera, which clip of the reel is playing
        self.state, self.error, self.connects = 'connecting', None, 0

    def run(self):
        import cv2
        wait = 2.0
        while not self.stop.is_set():
            os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp')
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                self.state, self.error = 'offline', 'cannot open the stream'
                self.stop.wait(wait)
                wait = min(wait * 2, 30.0)
                continue
            self.state, self.error, wait = 'online', None, 2.0
            self.connects += 1
            pacer = Pacer()
            while not self.stop.is_set():
                ok, img = cap.read()
                if not ok:
                    self.state, self.error = 'offline', 'stream stopped'
                    break
                self.stop.wait(pacer.wait(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, time.time()))
                with self.lock:
                    self.frame, self.t = img, time.time()
                    self.pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    self.n += 1
            cap.release()
            self.stop.wait(1.0)

    def latest(self):
        with self.lock:
            return self.frame, self.t


class Camera:
    """One stream's tracker, this minute's tracks and the last 2 s of crops per worker."""

    def __init__(self, name: str, url: str, fps: float, detector, wdir: Path, simulated: bool = False):
        from . import perceive
        self.name, self.url, self.fps = name, url, float(fps)
        self.simulated = simulated   # a reel of public clips (simcam.py): its picture may be shown on the dashboard
        self.boxes: list = []        # the last frame's workers: (track id, box)
        self.act: dict = {}          # track id -> (activity, probability) of the last 2-s window
        self.img = None              # the last frame (simulated cameras only)
        self.size = (0, 0)
        self.pos = None
        self.overlay_t = 0.0
        self.detector = detector
        self.reader = Reader(url)
        self.reader.start()
        self.win = int(round(WINDOW_S * self.fps))
        self.buf: dict = {}          # track id -> deque of (t, crop)
        self.last_app: dict = {}     # track id -> time of the last X-CLIP window
        self.last_t = 0.0            # time of the last processed frame
        self.processed = deque(maxlen=200)
        self.people = 0
        self.snapshot = wdir / 'snapshots' / f'{name}.jpg'
        self.perceive = perceive
        self.new_chunk(time.time())

    def new_chunk(self, now: float):
        start = now - now % CHUNK_S
        self.chunk = {'t0': start, 'tracks': {}, 'app': {}, 'vlm': {}, 'frames': 0, 'slow_reasons': {}, 'first': None, 'last': None}

    def fi(self, t: float) -> int:
        return int(round((t - self.chunk['t0']) * self.fps))


class Live:
    def __init__(self, wdir: Path):
        self.wdir = Path(wdir)
        self.sdir = self.wdir / 'stream'
        (self.sdir / 'chunks').mkdir(parents=True, exist_ok=True)
        (self.wdir / 'snapshots').mkdir(exist_ok=True)
        self.cams: dict[str, Camera] = {}
        self.sched = SlowScheduler()
        self.pose = self.xclip = self.probe = None
        self.slow_q: deque = deque()
        self.slow_lock = threading.Lock()
        self.slow_done: deque = deque(maxlen=2000)  # (time, reason) of finished checks, for the per-minute counts
        self.slow_dropped = 0
        self.slow_ms = deque(maxlen=50)
        self.fast_ms = deque(maxlen=50)
        self.frame_ms = deque(maxlen=200)
        self.hints: set = set()
        self.slow_err = None

    # ------------------------------------------------------------------ models
    def load(self):
        from . import perceive
        from .activity import MODEL_DIR
        from .appearance import XClip
        import joblib
        self.pose = perceive.RTMPoseEstimator()
        self.xclip = XClip()
        p = MODEL_DIR / 'activity-appearance.joblib'
        self.probe = joblib.load(p) if p.exists() else None
        from . import vlm
        if vlm.available():
            self.vlm = vlm.SiteVLM()
            threading.Thread(target=self.slow_worker, daemon=True).start()
        else:
            self.vlm = None

    def config(self):
        p = self.wdir / 'streams.json'
        cfg = json.loads(p.read_text()) if p.exists() else {}
        for name in [c for c in self.cams if c not in cfg or cfg[c]['url'] != self.cams[c].url]:
            self.flush(self.cams[name], final=True)
            self.cams[name].reader.stop.set()
            for k in [k for k in self.sched.s if k[0] == name]:
                self.sched.forget(k)
            del self.cams[name]
        for name, c in cfg.items():
            if name not in self.cams:
                from . import perceive
                self.cams[name] = Camera(name, c['url'], c.get('fps', 5), perceive.UltralyticsDetector(), self.wdir, bool(c.get('simulated')))
        hp = self.sdir / 'hints.json'
        try:
            self.hints = set(json.loads(hp.read_text()).get('tracks', [])) if hp.exists() else set()
        except (OSError, ValueError):
            pass

    # ------------------------------------------------------------------ fast path
    def frame(self, cam: Camera, img, t: float):
        from .appearance import crop
        from .perceive import Track
        t_start = time.perf_counter()
        if not cam.snapshot.exists():
            self.perceive_snapshot(cam, img)
        people, objects = cam.detector(img)
        people = sorted(people, key=lambda p: -p[2])[:30]
        kps = self.pose(img, [b for _, b, _ in people])
        fi = cam.fi(t)
        for (tid, box, _), kp in zip(people, kps):
            tr = cam.chunk['tracks'].setdefault(tid, Track(tid))
            if tr.frames and tr.frames[-1] >= fi:
                continue
            tr.frames.append(fi), tr.boxes.append(box), tr.kps.append(kp), tr.objects.append(objects)
            cam.buf.setdefault(tid, deque(maxlen=max(cam.win, 8))).append((t, crop(img, box)))
        cam.boxes = [(tid, [float(v) for v in box]) for tid, box, _ in people]
        cam.size = (int(img.shape[1]), int(img.shape[0]))
        cam.pos = cam.reader.pos
        if cam.simulated:
            cam.img = img
        seen = {p[0] for p in people}
        for tid in [k for k in cam.buf if k not in seen and t - cam.buf[k][-1][0] > 5.0]:  # gone for 5 s
            cam.buf.pop(tid), cam.last_app.pop(tid, None)
            self.sched.forget((cam.name, tid))
        cam.people = len(people)
        cam.chunk['frames'] += 1
        cam.chunk['first'] = cam.chunk['first'] or t
        cam.chunk['last'] = t
        cam.processed.append(t)
        self.frame_ms.append((time.perf_counter() - t_start) * 1000)

    def perceive_snapshot(self, cam, img):
        import cv2
        tmp = cam.snapshot.with_suffix('.tmp.jpg')
        cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        tmp.replace(cam.snapshot)

    def windows(self, cam: Camera, t: float) -> list:
        """Workers with the last 2 s of crops and no X-CLIP window for 2 s: (track id, start time, 8 crops).
        Time-based, so a camera read slower than its set rate (many cameras on one computer) still gets windows:
        at least MIN_CROPS crops spread over at least 1.2 s; 8 are picked evenly in time (repeats allowed)."""
        out = []
        for tid, b in cam.buf.items():
            if not b or b[-1][0] < t - 1.0 or t - cam.last_app.get(tid, -np.inf) < WINDOW_S:
                continue
            last = [x for x in b if x[0] > b[-1][0] - WINDOW_S]
            if len(last) < MIN_CROPS or last[-1][0] - last[0][0] < 0.6 * WINDOW_S:
                continue
            ts = np.array([x[0] for x in last])
            pick = [int(np.argmin(np.abs(ts - g))) for g in np.linspace(ts[0], ts[-1], 8)]
            out.append((tid, last[0][0], [last[k][1] for k in pick]))
        return out

    def fast(self, t: float):
        from .appearance import combine
        jobs = [(cam, w) for cam in self.cams.values() for w in self.windows(cam, t)]
        for i in range(0, len(jobs), 16):
            part = jobs[i:i + 16]
            t0 = time.perf_counter()
            emb, zs = self.xclip.run([c for _, (_, _, c) in part])
            self.fast_ms.append((time.perf_counter() - t0) * 1000 / len(part))
            for (cam, (tid, ts, crops)), e, z in zip(part, emb, zs):
                cam.last_app[tid] = t
                rel = round(ts - cam.chunk['t0'], 2)
                cam.chunk['app'].setdefault(tid, []).append([rel, e.astype(np.float32), z.astype(np.float32)])
                p = (combine(self.probe, e, z, self.probe['zs_classes']) if self.probe is not None
                     else {c: float(v) for c, v in zip(self.xclip.classes, z)})
                key = (cam.name, tid)
                if p:
                    best = max(p, key=p.get)
                    cam.act[tid] = (best, round(float(p[best]), 2))
                self.sched.note_fast(key, t, p)
                self.queue_slow(cam, key, tid, ts, crops, t, p)

    # ------------------------------------------------------------------ slow path
    def queue_slow(self, cam, key, tid, ts, crops, t, fast_p: dict):
        if self.vlm is None:
            return
        near = {(c, int(x.split('-')[-1])) for x in self.hints for c in [x.rsplit('-', 1)[0]] if x.rsplit('-', 1)[-1].isdigit()}
        r = self.sched.reason(key, t, key in near)
        if r is None:
            return
        st = self.sched.s[key]
        ranked = sorted(fast_p.items(), key=lambda kv: -kv[1])
        why = {'reason': r, 'fast_top': ranked[0][0], 'fast_p': round(ranked[0][1], 3),
               'fast_gap': round(ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0.0), 3),
               'since_last_s': None if st['last_check'] is None else round(t - st['last_check'], 1)}
        with self.slow_lock:
            if any(q[1] == key for q in self.slow_q):
                return
            self.slow_q.append((REASONS.index(r), key, why, ts, [crops[k] for k in SLOW_FRAMES], t))
        self.sched.checked(key, t)  # queued: not queued again until the next rule fires

    def slow_worker(self):
        while True:
            with self.slow_lock:
                now = time.time()
                old = [q for q in self.slow_q if now - q[5] > QUEUE_MAX_AGE_S]
                for q in old:
                    self.slow_q.remove(q)
                self.slow_dropped += len(old)
                batch = sorted(self.slow_q, key=lambda q: (q[0], q[5]))[:4]
                for q in batch:
                    self.slow_q.remove(q)
            if not batch:
                time.sleep(0.1)
                continue
            try:
                t0 = time.perf_counter()
                probs = self.vlm.run([q[4] for q in batch])
                self.slow_ms.append((time.perf_counter() - t0) * 1000 / len(batch))
            except Exception as e:  # noqa: BLE001 - the fast path carries on
                self.slow_err = str(e)
                continue
            for (_, (cname, tid), why, ts, _, _), p in zip(batch, probs):
                reason = why['reason']
                cam = self.cams.get(cname)
                if cam is None:
                    continue
                ch = cam.chunk
                rel = round(ts - ch['t0'], 2)
                ch['vlm'].setdefault(tid, []).append([rel, {c: round(float(v), 4) for c, v in zip(self.vlm.classes, p)}, why])
                ch['slow_reasons'][reason] = ch['slow_reasons'].get(reason, 0) + 1
                self.slow_done.append((time.time(), reason))

    # ------------------------------------------------------------------ output
    def flush(self, cam: Camera, final: bool = False):
        ch = cam.chunk
        now = time.time()
        if ch['frames']:
            start = dt.datetime.fromtimestamp(ch['t0'], dt.timezone.utc)
            fps = rate_used(ch, cam.fps)
            info = {'fps_used': fps, 'fps': cam.fps, 'fps_target': cam.fps, 'seconds': round(ch['last'] - ch['first'] + 1 / cam.fps, 1),
                    'frames': ch['frames'], 'appearance': ch['app'], 'vlm': ch['vlm'], 'live': True,
                    'slowReasons': ch['slow_reasons']}
            name = f"{cam.name}__{start.strftime('%Y%m%dT%H%M%SZ')}.pkl"
            tmp = self.sdir / 'chunks' / (name + '.tmp')
            tmp.write_bytes(pickle.dumps({'camera': cam.name, 't0': start.isoformat(), 'tracks': ch['tracks'], 'info': info}))
            tmp.replace(self.sdir / 'chunks' / name)
        if not final:
            cam.new_chunk(now)

    def overlay(self, cam: Camera):
        """Once a second: where each worker is in the picture and what Agent 1's fast path thinks they are doing (for the
        live view on the dashboard). A real camera's picture is never written (privacy); a simulated one's is."""
        import cv2
        d = self.sdir / 'live'
        d.mkdir(exist_ok=True)
        w, h = cam.size
        out = {'at': time.time(), 'w': w, 'h': h, 'pos': cam.pos, 'simulated': cam.simulated,
               'people': [{'track': f'{cam.name}-{tid}', 'box': box, 'activity': (cam.act.get(tid) or (None, None))[0],
                           'p': (cam.act.get(tid) or (None, None))[1]} for tid, box in cam.boxes]}
        tmp = d / f'{cam.name}.json.tmp'
        save_json(tmp, out)
        tmp.replace(d / f'{cam.name}.json')
        if cam.simulated and cam.img is not None:
            small = cv2.resize(cam.img, (960, int(960 * h / max(w, 1)))) if w > 960 else cam.img
            tj = d / f'{cam.name}.tmp.jpg'
            cv2.imwrite(str(tj), small, [cv2.IMWRITE_JPEG_QUALITY, 75])
            tj.replace(d / f'{cam.name}.jpg')

    def status(self):
        now = time.time()
        cams = {}
        for name, c in self.cams.items():
            _, ft = c.reader.latest()
            fps = (len(c.processed) - 1) / (c.processed[-1] - c.processed[0]) if len(c.processed) > 2 and c.processed[-1] > c.processed[0] else 0.0
            recent = [x for x in c.processed if now - x <= 10]
            cams[name] = {'state': c.reader.state if (ft and now - ft < 10) or c.reader.state != 'online' else 'stalled',
                          'error': c.reader.error, 'lastFrame': ft, 'fpsTarget': c.fps,
                          'fps': round(len(recent) / 10, 1) if recent else round(fps, 1), 'people': c.people,
                          'reconnects': max(c.reader.connects - 1, 0)}
        minute = [r for t, r in self.slow_done if now - t <= 60]
        st = {'at': now, 'pid': os.getpid(), 'cameras': cams,
              'slow': {'available': self.vlm is not None, 'perMin': len(minute), 'reasons': {r: minute.count(r) for r in REASONS if r in minute},
                       'queue': len(self.slow_q), 'dropped': self.slow_dropped, 'msPerCheck': round(float(np.mean(self.slow_ms)), 0) if self.slow_ms else None,
                       'error': self.slow_err},
              'fast': {'msPerFrame': round(float(np.mean(self.frame_ms)), 0) if self.frame_ms else None,
                       'msPerWindow': round(float(np.mean(self.fast_ms)), 0) if self.fast_ms else None}}
        tmp = self.sdir / 'status.json.tmp'
        save_json(tmp, st)
        tmp.replace(self.sdir / 'status.json')

    # ------------------------------------------------------------------ loop
    def run(self):
        self.load()
        last_cfg = last_status = 0.0
        while True:
            now = time.time()
            if now - last_cfg > 3:
                self.config()
                last_cfg = now
                if not self.cams and not (self.wdir / 'streams.json').exists():
                    return
            busy = False
            for cam in list(self.cams.values()):
                if now - cam.chunk['t0'] >= CHUNK_S:
                    self.flush(cam)
                img, ft = cam.reader.latest()
                if img is None or ft <= cam.last_t or ft - cam.last_t < 1.0 / cam.fps * 0.9:
                    continue
                cam.last_t = ft
                self.frame(cam, img, ft)
                busy = True
            self.fast(time.time())
            for cam in list(self.cams.values()):
                if now - cam.overlay_t >= 1.0 and cam.size[0]:
                    cam.overlay_t = now
                    try:
                        self.overlay(cam)
                    except Exception:  # noqa: BLE001 - the live view must never stop the analysis
                        pass
            if now - last_status > 2:
                self.status()
                last_status = now
            if not busy:
                time.sleep(0.01)


def take_over(wdir: Path):
    """One live process per site: a reader left running by an earlier engine (the engine was restarted, its child kept
    going) is stopped, so two never read the same cameras or write the same files."""
    import signal
    pid_p = Path(wdir) / 'stream' / 'live.pid'
    pid_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        old = int(pid_p.read_text().strip())
    except (OSError, ValueError):
        old = None
    if old and old != os.getpid():
        try:
            os.kill(old, signal.SIGTERM)
            for _ in range(50):
                os.kill(old, 0)
                time.sleep(0.1)
        except (ProcessLookupError, PermissionError):
            pass
    pid_p.write_text(str(os.getpid()))


def main(argv=None):
    argv = argv or sys.argv[1:]
    import torch  # noqa: F401 - PyTorch before anything that brings its own OpenMP runtime
    take_over(Path(argv[0]))
    Live(Path(argv[0])).run()


if __name__ == '__main__':
    sys.exit(main())
