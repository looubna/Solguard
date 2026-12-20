"""Saved missions: a draft becomes approved by a named supervisor, after the checks run again (fresh weather) and show no
blocker, and after the supervisor confirms the airspace permission. An approved mission never changes: planning
again makes a new one. Each record keeps the inputs, the mission, the checks and who did what when.
"""
import datetime as dt
import json
import re
import threading
import time
import uuid
from pathlib import Path

from heatsim import db
from heatsim.fileio import save_json

DIR = db.DATA / 'missions'
_lock = threading.Lock()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def _path(mid: str) -> Path:
    if not re.fullmatch(r'm-[a-f0-9]{10}', mid):
        raise KeyError(mid)
    return DIR / f'{mid}.json'


def get(mid: str) -> dict:
    p = _path(mid)
    if not p.exists():
        raise KeyError(mid)
    return json.loads(p.read_text())


def _write(rec: dict):
    DIR.mkdir(parents=True, exist_ok=True)
    p = _path(rec['id'])
    tmp = p.with_suffix('.tmp')
    save_json(tmp, rec)
    tmp.replace(p)


def who(user: dict) -> dict:
    return {'id': user.get('id'), 'name': user.get('name') or user.get('email')}


def save(user: dict, request: dict, result: dict, repeat_of: str | None = None) -> dict:
    rec = {'id': 'm-' + uuid.uuid4().hex[:10], 'site': request.get('site'), 'name': result['mission']['name'],
           'objective': 'repeat' if repeat_of else request['objective'], 'drone': result['mission']['drone'],
           'droneName': result['mission']['droneName'], 'request': request, 'mission': result['mission'],
           'checks': result['checks'], 'verdict': result['verdict'], 'status': 'draft',
           'createdBy': who(user), 'createdAt': _now(), 'seq': time.time_ns(), 'repeatOf': repeat_of, 'flights': []}
    with _lock:
        _write(rec)
    return rec


def approve(rec: dict, user: dict, checks: list[dict], verdict: str, permit: str | None) -> dict:
    with _lock:
        cur = get(rec['id'])
        if cur['status'] == 'approved':
            return cur
        cur.update(status='approved', approvedBy=who(user), approvedAt=_now(), checks=checks, verdict=verdict,
                   permit=(permit or '').strip() or None)
        _write(cur)
    return cur


def link_flight(mid: str, entry: dict) -> dict:
    """After the flight: the photo upload checked against this mission and the analysis built from it."""
    with _lock:
        cur = get(mid)
        cur.setdefault('flights', []).append({**entry, 'at': _now()})
        _write(cur)
    return cur


def summary(rec: dict) -> dict:
    keep = ('id', 'site', 'name', 'objective', 'drone', 'droneName', 'status', 'verdict', 'createdBy', 'createdAt',
            'approvedBy', 'approvedAt', 'permit', 'repeatOf', 'flights')
    return {**{k: rec.get(k) for k in keep}, 'stats': rec['mission']['stats'], 'date': rec['request'].get('date')}


def all_records() -> list[dict]:
    if not DIR.exists():
        return []
    out = []
    for p in DIR.glob('m-*.json'):
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return sorted(out, key=lambda r: r.get('seq', 0), reverse=True)   # newest first
