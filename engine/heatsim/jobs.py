"""Shared job queue: heavy work (3D model from photos, heat simulation, AI settings assistant) runs in worker processes
that may sit on other machines, so any number of users can submit work and each sees its place in line.

Storage: plain files under DATA/jobs, which every engine copy and worker mounts (a local folder here; an Azure Files
share in the cloud). Atomic renames make a job belong to exactly one worker:
  queue/<pool>/<time>-<jid>.json   waiting, oldest first        pools: photos (WebODM waits), heat (SOLWEIG), assistant
  running/<jid>.json               claimed by one worker
  state/<jid>.json                 what the dashboard reads: stage, detail, position, wait, error
  workers/<id>.json                each worker's heartbeat (a dead worker's jobs go back in line)
  durations.jsonl, usage.jsonl     average run times (waiting estimates) and per-user daily counts (limits)

Handlers are registered by kind (analysis_api registers its own); a handler may hand its job on to another pool
(photos -> heat) by returning {'next': pool}.

Configuration (environment):
  HEATSIM_WORKERS             in-engine workers, e.g. "photos=2,heat=2,assistant=1" (default); "" = none (cloud API)
  HEATSIM_LIMIT_RUNS_DAY      simulations per user per day (default 20)
  HEATSIM_LIMIT_ASSIST_DAY    AI settings assistant questions per user per day (default 3)
"""
import datetime as dt
import json
import re
import math
import os
import socket
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import HTTPException

from . import db

DIR = db.DATA / 'jobs'
POOLS = ('photos', 'heat', 'assistant')
BEAT_S, DEAD_S = 20, 120                # worker heartbeat; a worker silent this long is gone
MAX_ATTEMPTS = 3                        # a job is retried after a worker died at most this often
KEEP_DAYS = 7                           # finished job states kept this long
DEFAULT_S = {'photos': 3600, 'heat': 600, 'assistant': 300}
LIMITS = {'heat': int(os.environ.get('HEATSIM_LIMIT_RUNS_DAY', 20)), 'assistant': int(os.environ.get('HEATSIM_LIMIT_ASSIST_DAY', 3))}
HANDLERS: dict[str, callable] = {}
_local: dict[str, dict] = {}            # short in-process jobs (camera calibration, video clips): never queued
_lock = threading.Lock()


def _d(*p) -> Path:
    d = DIR.joinpath(*p)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write(p: Path, obj):
    tmp = p.with_name(f'.{p.name}.{uuid.uuid4().hex[:6]}')
    tmp.write_text(json.dumps(obj, default=str))
    os.replace(tmp, p)  # readers never see half a file


def _read(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def register(kind: str, fn):
    HANDLERS[kind] = fn


# ---------------------------------------------------------------- submit and follow

def submit(kind: str, pool: str, payload: dict, *, jid: str | None = None, analysis_id: str | None = None,
           user: str | None = None) -> str:
    jid = jid or uuid.uuid4().hex[:10]
    now = time.time()
    job = {'id': jid, 'kind': kind, 'pool': pool, 'payload': payload, 'analysisId': analysis_id, 'user': user,
           'created': now, 'attempts': 0}
    _write(_d('state') / f'{jid}.json', {**job, 'stage': 'queued', 'detail': '', 'queuedAt': now})
    _write(_d('queue', pool) / f'{now:017.6f}-{jid}.json', job)
    _log(jid, {}, {'stage': 'queued'})
    return jid


def finished(kind: str, analysis_id: str | None, result: dict) -> str:
    """A job that is already done (a reused result): the dashboard follows it like any other and gets 'done' at once."""
    jid = uuid.uuid4().hex[:10]
    _write(_d('state') / f'{jid}.json', {'id': jid, 'kind': kind, 'analysisId': analysis_id, 'stage': 'done', 'detail': '',
                                         'created': time.time(), **result})
    return jid


def update(jid: str, **kw):
    if jid in _local:
        _local[jid].update(kw)
        return
    p = _d('state') / f'{jid}.json'
    with _lock:
        old = _read(p) or {'id': jid}
        _write(p, {**old, **kw, 'beat': time.time()})
    if 'stage' in kw or 'error' in kw:
        _log(jid, old, kw)


class Cancelled(Exception):
    """A person stopped the job from the dashboard."""


def cancel(jid: str, by: str) -> str:
    """Stop a job: one still in line is taken out at once; a running one stops at its next progress step
    (within seconds; at most about 10 s while WebODM works). Returns 'stopped' or 'stopping'."""
    for q in _d('queue').glob(f'*/*-{jid}.json'):
        try:
            q.unlink()
        except FileNotFoundError:
            continue
        update(jid, stage='error', error=f'Stopped by {by}.', stopped=True)
        return 'stopped'
    s = state(jid)
    if not s or s.get('stage') in ('done', 'error'):
        return 'stopped'
    if jid not in _local and s.get('worker') and s['worker'] not in {w['id'] for w in live_workers()} \
            and time.time() - s.get('beat', 0) > DEAD_S:
        # its engine is gone (a restart): nobody will see the stop request, so settle it now
        (_d('running') / f'{jid}.json').unlink(missing_ok=True)
        update(jid, stage='error', error=f'Stopped by {by}.', stopped=True, cancel=by)
        return 'stopped'
    update(jid, cancel=by)
    return 'stopping'


def _log(jid: str, old: dict, kw: dict):
    """One line per change of step or message, for the dashboard's Logs window (repeats of the same line are skipped)."""
    stage, detail, err = kw.get('stage', old.get('stage')), kw.get('detail', ''), kw.get('error')
    line = f"{stage}: {detail}" if detail else f"{stage}"
    if err:
        line = f"error: {err}"
    f = _d('logs') / f'{jid}.log'
    try:
        prev = f.read_text().rstrip('\n').rsplit('\n', 1)[-1] if f.exists() else ''
        last, at = prev[20:], prev[:19]
        tpl = lambda x: re.sub(r'\d+', '#', x)
        # the same progress line with new numbers ("sending photos, 12 of 101", "… 57 % · 13 min"): once a minute
        repeat = last and tpl(line) == tpl(last) and at and time.time() - time.mktime(time.strptime(at, '%Y-%m-%d %H:%M:%S')) < 60
        if line != last and not repeat:
            with open(f, 'a') as fh:
                fh.write(time.strftime('%Y-%m-%d %H:%M:%S ') + line.replace('\n', ' ') + '\n')
    except OSError:
        pass


def log_lines(jid: str, limit: int = 400) -> list[str]:
    f = _d('logs') / f'{jid}.log'
    return f.read_text().splitlines()[-limit:] if f.exists() else []


def state(jid: str) -> dict | None:
    if jid in _local:
        return _local[jid]
    s = _read(_d('state') / f'{jid}.json')
    if s and s.get('stage') == 'queued':
        s.update(waiting(s))
    return s


def _queued(pool: str) -> list[Path]:
    return sorted(_d('queue', pool).glob('*.json'))


def waiting(s: dict) -> dict:
    """Place in line and estimated wait for a queued job."""
    names = [p.name.split('-', 1)[1][:-5] for p in _queued(s['pool'])]
    if s['id'] not in names:
        return {'position': 0, 'waitS': 0}
    pos = names.index(s['id']) + 1
    workers = max(1, sum(1 for w in live_workers() if w['pools'].get(s['pool'])))
    slots = max(1, sum(w['pools'].get(s['pool'], 0) for w in live_workers()))
    avg = average_seconds(s['pool'])
    return {'position': pos, 'waitS': round(math.ceil(pos / slots) * avg), 'workers': workers}


def average_seconds(pool: str) -> float:
    p = DIR / 'durations.jsonl'
    rows = [json.loads(l) for l in p.read_text().splitlines()[-200:]] if p.exists() else []
    xs = [r['s'] for r in rows if r.get('pool') == pool][-20:]
    return sum(xs) / len(xs) if xs else DEFAULT_S.get(pool, 600)


def load() -> dict:
    """Jobs waiting or running in each line (running ones count, so a busy worker is never scaled away)."""
    out = {p: len(_queued(p)) for p in POOLS}
    for p in _d('running').glob('*.json'):
        j = _read(p)
        if j and j.get('pool') in out:
            out[j['pool']] += 1
    return out


def active(analysis_id: str | None = None, kind: str | None = None) -> list[dict]:
    """Jobs not finished yet (optionally for one site / of one kind)."""
    out = [dict(j) for j in _local.values() if j.get('stage') not in ('done', 'error')]
    for p in _d('state').glob('*.json'):
        s = _read(p)
        if s and s.get('stage') not in ('done', 'error'):
            out.append(s)
    return [s for s in out if (analysis_id is None or s.get('analysisId') == analysis_id) and (kind is None or s.get('kind') == kind)]


def latest(kind: str, analysis_id: str) -> dict | None:
    best = None
    for p in _d('state').glob('*.json'):
        s = _read(p)
        if s and s.get('kind') == kind and s.get('analysisId') == analysis_id and (best is None or s.get('created', 0) > best.get('created', 0)):
            best = s
    if best and best.get('stage') == 'queued':
        best.update(waiting(best))
    return best


class Board:
    """Drop-in for the old in-memory JOBS dict: reads shared job states; in-process jobs (calibration, clips) stay local."""

    def __contains__(self, jid):
        return state(jid) is not None

    def __getitem__(self, jid):
        s = state(jid)
        if s is None:
            raise KeyError(jid)
        return s

    def __setitem__(self, jid, value):
        _local[jid] = value

    def get(self, jid, default=None):
        s = state(jid) if jid else None
        return default if s is None else s

    def values(self):
        return active()


# ---------------------------------------------------------------- limits

def check_limit(user: dict | None, pool: str):
    """Per-user daily limit for this kind of work (system runs and admins have none)."""
    if not user or user.get('admin') or pool not in LIMITS:
        return
    day = dt.date.today().isoformat()
    p = DIR / 'usage.jsonl'
    n = sum(1 for l in (p.read_text().splitlines() if p.exists() else []) if (r := json.loads(l)) and r['user'] == user['id']
            and r['pool'] == pool and r['day'] == day)
    if n >= LIMITS[pool]:
        what = 'AI settings assistant questions' if pool == 'assistant' else 'simulations'
        raise HTTPException(429, f'Daily limit reached: {LIMITS[pool]} {what} per user per day. It resets tomorrow.')
    _d()
    with open(p, 'a') as fh:
        fh.write(json.dumps({'user': user['id'], 'pool': pool, 'day': day}) + '\n')


# ---------------------------------------------------------------- workers

def live_workers() -> list[dict]:
    now = time.time()
    return [w for p in _d('workers').glob('*.json') if (w := _read(p)) and now - w.get('beat', 0) < DEAD_S]


def recover():
    """Jobs whose worker died (engine restart, crashed container) go back in line; finished states expire."""
    alive = {w['id'] for w in live_workers()}
    now = time.time()
    for p in _d('running').glob('*.json'):
        job = _read(p)
        if not job:
            continue
        s = _read(_d('state') / p.name) or {}
        try:
            claimed = p.stat().st_ctime  # the claim's rename sets it: a job just claimed is never taken back
        except FileNotFoundError:
            continue
        if s.get('worker') in alive or now - max(s.get('beat', 0), claimed) < DEAD_S:
            continue
        job['attempts'] = job.get('attempts', 0) + 1
        if job['attempts'] >= MAX_ATTEMPTS:
            update(job['id'], stage='error', error='The job stopped several times (the machine running it went away). Please run it again.')
            p.unlink(missing_ok=True)
            continue
        try:
            os.replace(p, _d('queue', job['pool']) / f"{job['created']:017.6f}-{job['id']}.json")
            update(job['id'], stage='queued', detail='', worker=None)
        except FileNotFoundError:
            pass
    for p in _d('state').glob('*.json'):
        s = _read(p) or {}
        if s.get('stage') in ('done', 'error') and now - s.get('beat', s.get('created', now)) > KEEP_DAYS * 86400:
            p.unlink(missing_ok=True)


def claim(pool: str, worker_id: str) -> dict | None:
    for p in _queued(pool):
        target = _d('running') / (p.name.split('-', 1)[1])
        try:
            os.replace(p, target)  # atomic: only one worker wins this job
        except FileNotFoundError:
            continue
        job = _read(target)
        if job:
            update(job['id'], stage='starting', detail='', worker=worker_id, startedAt=time.time(), position=0, waitS=0)
            return job
    return None


def _done(job: dict, worker_id: str, t0: float):
    (_d('running') / f"{job['id']}.json").unlink(missing_ok=True)
    with open(_d() / 'durations.jsonl', 'a') as fh:
        fh.write(json.dumps({'pool': job['pool'], 's': round(time.time() - t0)}) + '\n')


def run_one(job: dict, worker_id: str):
    t0 = time.time()
    jid = job['id']
    def say(stage, detail=''):
        if (_read(_d('state') / f'{jid}.json') or {}).get('cancel'):
            raise Cancelled()
        update(jid, stage=stage, detail=detail)
    try:
        res = HANDLERS[job['kind']](job, say) or {}
        if res.get('next'):  # e.g. 3D model built: the heat part waits in the heat line
            _done(job, worker_id, t0)
            job = {**job, 'pool': res['next'], 'payload': {**job['payload'], **res.get('payload', {})}, 'created': time.time()}
            _write(_d('queue', job['pool']) / f"{job['created']:017.6f}-{jid}.json", job)
            update(jid, stage='queued', detail='', pool=job['pool'], queuedAt=job['created'], worker=None)
            return
        _done(job, worker_id, t0)
        update(jid, **{'stage': 'done', 'detail': '', **{k: v for k, v in res.items() if k not in ('next', 'stage')}})
    except Cancelled:
        _done(job, worker_id, t0)
        by = (state(jid) or {}).get('cancel') or 'a user'
        update(jid, stage='error', error=f'Stopped by {by}.', stopped=True)
    except Exception as e:
        traceback.print_exc()
        _done(job, worker_id, t0)
        update(jid, stage='error', error=str(e)[-500:])


class Worker:
    """Takes jobs from its pools, `n` at a time per pool. One per engine (embedded) or one per container."""

    def __init__(self, pools: dict[str, int]):
        self.pools = {p: n for p, n in pools.items() if p in POOLS and n > 0}
        self.id = f'{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:4]}'
        self.stop = threading.Event()
        self.busy = 0  # jobs in hand: a stopping worker finishes them first

    def beat(self):
        while not self.stop.is_set():
            _write(_d('workers') / f'{self.id}.json', {'id': self.id, 'pools': self.pools, 'beat': time.time()})
            try:
                recover()
            except Exception:
                traceback.print_exc()
            self.stop.wait(BEAT_S)
        (_d('workers') / f'{self.id}.json').unlink(missing_ok=True)

    def loop(self, pool: str):
        while not self.stop.is_set():
            job = claim(pool, self.id)
            if job is None:
                self.stop.wait(2)
                continue
            self.busy += 1
            try:
                run_one(job, self.id)
            finally:
                self.busy -= 1

    def start(self) -> 'Worker':
        _write(_d('workers') / f'{self.id}.json', {'id': self.id, 'pools': self.pools, 'beat': time.time()})
        threading.Thread(target=self.beat, daemon=True, name='jobs-beat').start()
        for pool, n in self.pools.items():
            for i in range(n):
                threading.Thread(target=self.loop, args=(pool,), daemon=True, name=f'jobs-{pool}-{i}').start()
        return self


def parse_pools(spec: str) -> dict[str, int]:
    out = {}
    for part in filter(None, (s.strip() for s in spec.split(','))):
        k, _, v = part.partition('=')
        out[k.strip()] = int(v or 1)
    return out
