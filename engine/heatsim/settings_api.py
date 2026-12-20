"""Company settings (Settings page): set once for the whole company, not per day.

  GET  /settings                  everything below, plus the licence counts (any signed-in user)
  PUT  /settings                  company, display and notifications (supervisors)
  PUT  /settings/retention        how long wristband readings and health values are kept (medical staff: health data)
  GET  /settings/privacy          consent records, access to health data, what retention removed (any signed-in user)

Retention is enforced, not just stored: once a day (and right after a change) every site's live_readings.csv loses the
rows older than `readingsDays`, the health columns (heart rate, skin temperature) are blanked in rows older than
`healthDays`, and final_levels.json loses the days older than `readingsDays`.
File: data/settings.json
"""
import json
import os
import threading
import time
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from . import auth
from .fileio import save_json

router = APIRouter()
DATA = Path(os.environ.get('HEATSIM_DATA', Path(__file__).resolve().parents[1] / 'data'))   # the cloud copy: /data
PATH = DATA / 'settings.json'
SITES = DATA / 'analyses'
HEALTH_COLS = ('hr', 'temp')
_lock = threading.Lock()

DEFAULT = {
    'company': {'name': '', 'country': ''},
    'display': {'language': 'en', 'theme': 'dark'},
    'notifications': {'contacts': []},
    'retention': {'readingsDays': None, 'healthDays': None, 'by': None, 'at': None, 'lastRun': None, 'removed': None},
}


def load() -> dict:
    d = json.loads(PATH.read_text()) if PATH.exists() else {}
    return {k: {**v, **(d.get(k) or {})} for k, v in DEFAULT.items()}


class Company(BaseModel):
    name: str = Field('', max_length=80)
    country: str = Field('', max_length=60)


class Display(BaseModel):
    language: Literal['en', 'ar', 'fr', 'es'] = 'en'
    theme: Literal['dark', 'light'] = 'dark'


class Contact(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    role: str = Field('', max_length=40)
    phone: str = Field('', max_length=30)
    email: str = Field('', max_length=120)
    what: Literal['emergency', 'all'] = 'emergency'


class Notifications(BaseModel):
    contacts: list[Contact] = Field(default_factory=list, max_length=30)


class SettingsIn(BaseModel):
    company: Company
    display: Display
    notifications: Notifications


class RetentionIn(BaseModel):
    readingsDays: int = Field(..., ge=7, le=3650)
    healthDays: int = Field(..., ge=1, le=3650)


def _counts() -> dict:
    users = auth.users()
    sites = [p for p in SITES.iterdir() if p.is_dir()] if SITES.exists() else []
    workers = 0
    for s in sites:
        try:
            workers += len(json.loads((s / 'crew.json').read_text())) if (s / 'crew.json').exists() else 0
        except (ValueError, OSError):
            pass
    return {'users': len(users), 'sites': len(sites), 'workers': workers}


@router.get('/settings')
def get_settings(user: dict = Depends(auth.require_user)):
    d = load()
    d['licence'] = {'plan': None, **_counts()}   # no licence system yet: counts only
    d['canEdit'] = bool(auth.caps_anywhere(user) & {'manage'})
    d['canRetention'] = 'health' in auth.caps_anywhere(user)
    return d


@router.put('/settings')
def put_settings(body: SettingsIn, user: dict = Depends(auth.require_user)):
    if 'manage' not in auth.caps_anywhere(user):
        raise HTTPException(403, 'Only supervisors change the company settings.')
    with _lock:
        d = load()
        d.update(body.model_dump())
        save_json(PATH, {k: d[k] for k in DEFAULT})
    auth.audit('settings_change', user, what='company, display and notifications')
    return get_settings(user)


@router.put('/settings/retention')
def put_retention(body: RetentionIn, user: dict = Depends(auth.require_user)):
    if 'health' not in auth.caps_anywhere(user):
        raise HTTPException(403, 'How long health data is kept is decided by medical staff.')
    if body.healthDays > body.readingsDays:
        raise HTTPException(400, 'Health values cannot be kept longer than the readings they belong to.')
    with _lock:
        d = load()
        d['retention'].update(body.model_dump(), by=user.get('email'), at=time.strftime('%Y-%m-%dT%H:%M:%S'))
        save_json(PATH, {k: d[k] for k in DEFAULT})
    auth.audit('retention_change', user, readingsDays=body.readingsDays, healthDays=body.healthDays)
    apply_retention()
    return get_settings(user)


@router.get('/settings/privacy')
def privacy(user: dict = Depends(auth.require_user)):
    """Per site the user may see: registered workers and whether they consented, and who opened health data lately."""
    out = []
    for s in sorted(p for p in SITES.iterdir() if p.is_dir()) if SITES.exists() else []:
        if not auth.may_see_site(user, s.name):
            continue
        try:
            members = json.loads((s / 'crew.json').read_text()) if (s / 'crew.json').exists() else []
        except (ValueError, OSError):
            members = []
        name = s.name
        try:
            name = json.loads((s / 'analysis.json').read_text()).get('name') or s.name
        except (ValueError, OSError):
            pass
        views = [x for x in auth.read_audit(s, 2000) if x.get('event') == 'health_view'][:50]
        out.append({'site': s.name, 'name': name,
                    'workers': [{'id': m.get('id'), 'name': m.get('name'), 'consent': bool(m.get('consent')), 'since': m.get('consentAt')} for m in members],
                    'healthViews': [{'at': v.get('at'), 'by': v.get('by'), 'worker': v.get('worker'), 'what': v.get('what')} for v in views]})
    return {'sites': out, 'retention': load()['retention']}


def apply_retention(today: date | None = None) -> dict:
    """Remove what is older than the kept periods on every site. Returns what was removed."""
    r = load()['retention']
    if not r.get('readingsDays') or not r.get('healthDays'):
        return {'readings': 0, 'healthValues': 0, 'days': 0}   # not set: nothing is deleted
    today = today or date.today()
    keep_from = (today - timedelta(days=int(r['readingsDays']))).isoformat()
    health_from = (today - timedelta(days=int(r['healthDays']))).isoformat()
    removed = {'readings': 0, 'healthValues': 0, 'days': 0}
    for s in SITES.iterdir() if SITES.exists() else []:
        raw = s / 'live_readings.csv'
        if raw.exists():
            try:
                d = pd.read_csv(raw)
            except pd.errors.EmptyDataError:
                d = pd.DataFrame()
            if not d.empty and 'time' in d:
                t = d['time'].astype(str)
                old = t < keep_from
                health_old = (t < health_from) & ~old
                cols = [c for c in HEALTH_COLS if c in d]
                n_h = int(d.loc[health_old, cols].notna().any(axis=1).sum()) if cols else 0
                if old.any() or n_h:
                    d = d[~old].copy()
                    for c in cols:
                        d.loc[d['time'].astype(str) < health_from, c] = None
                    tmp = raw.with_name(f'.{raw.name}.{uuid.uuid4().hex[:6]}')
                    d.to_csv(tmp, index=False)
                    tmp.replace(raw)
                    removed['readings'] += int(old.sum())
                    removed['healthValues'] += n_h
        fl = s / 'final_levels.json'
        if fl.exists():
            try:
                h = json.loads(fl.read_text())
            except ValueError:
                h = {}
            keep = {k: v for k, v in h.items() if k >= keep_from[:10]}
            if len(keep) < len(h):
                removed['days'] += len(h) - len(keep)
                save_json(fl, keep)
    with _lock:
        d = load()
        d['retention'].update(lastRun=time.strftime('%Y-%m-%dT%H:%M:%S'), removed=removed)
        save_json(PATH, {k: d[k] for k in DEFAULT})
    return removed


def retention_loop():
    """Once a day (and at start): apply the kept periods."""
    while True:
        try:
            apply_retention()
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
        time.sleep(24 * 3600)
