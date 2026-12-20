"""Logins and roles: who may see and change what, per site, checked by the engine on every request.

Two roles (docs/security/roles.md), a role per site ('*' = every site):
  supervisor  foreman, crew lead, site manager or safety officer: instructions, colours, positions, alerts, cameras;
              Done and symptoms; heat rules, cool places, first aider, cameras, stations, new analyses, wristband data,
              the register's non-medical fields; adds and removes supervisor accounts. Never individual health values.
  medical     licensed nurse, paramedic or occupational doctor (on site or remote): everything a supervisor sees + each
              worker's health view and the register's medical fields (resting heart rate, personal limits, "heart rate
              not reliable"); adds and removes medical accounts (so a supervisor can never give themselves health
              access); signs in with a 6-digit code from an authenticator app (TOTP, RFC 6238).

Capabilities: view, act (Done, symptoms), manage (site settings, register, uploads), health (individual health data),
users (supervisor accounts), medical_users (medical accounts). Every route has one requirement in ROUTES; a route missing from it is refused (and a test fails).
Devices and public station links keep their own keys (OPEN).

Storage (engine/data/auth): users.json (passwords as scrypt hashes, TOTP secrets), sessions.json (token hashes only),
audit.jsonl (logins, user changes; each site's own audit.jsonl holds health views and medical-field changes).
Medical staff ask for access themselves (dashboard: "Medical staff: request access", optionally through their national
digital identity, heatsim/national_id.py);
a licensed medical colleague approves after checking the licence on the authority's register. A company's first one is
approved by SOLGUARD: .venv/bin/python -m heatsim.auth requests | approve-request <id> <site>.
Run once: .venv/bin/python -m heatsim.auth create-user <email> "<name>" supervisor|medical  (every site; prints a
temporary password, to be changed
at the first sign-in).
"""
import os
import base64
import hashlib
import hmac
import json
import secrets
import struct
import sys
import threading
import time
from pathlib import Path

from fastapi import Depends, HTTPException
from starlette.requests import HTTPConnection
from heatsim.fileio import save_json, private

DIR = Path(os.environ.get('HEATSIM_DATA', Path(__file__).resolve().parents[1] / 'data')) / 'auth'  # shared by every engine copy
COOKIE = 'solguard_session'
ROLES = ('supervisor', 'medical')
CAPS = {'supervisor': {'view', 'act', 'manage', 'users'}, 'medical': {'view', 'act', 'health', 'medical_users'}}
GRANTS = {'users': 'supervisor', 'medical_users': 'medical'}  # who may give which role: each role adds its own kind
IDLE_S = {'medical': 30 * 60, 'other': 12 * 3600}   # medical: signed out after 30 min idle; others after a shift
MAX_FAILS, LOCK_S = 5, 15 * 60                       # 5 wrong passwords: the account waits 15 min
MIN_PASSWORD = 10
MEDICAL_FIELDS = ('hrRest', 'hrLow', 'hrHigh', 'tempLow', 'tempHigh', 'hrUnreliable', 'bloodType', 'bloodPressure')
_lock = threading.Lock()

# route (method, path template) -> what the user needs. 'open': no login (device keys, health check); 'login': any
# signed-in user; 'any:<cap>': that capability on at least one site; '<cap>': that capability on the route's site {aid};
# 'a|b': either.
ROUTES = {
    ('GET', '/health'): 'open',
    # company settings: everyone reads; supervisors change company/display/notifications; medical staff the health retention
    ('GET', '/settings'): 'login', ('PUT', '/settings'): 'any:manage', ('PUT', '/settings/retention'): 'any:health', ('GET', '/settings/privacy'): 'login',
    ('GET', '/analyses/{aid}/coverage'): 'view', ('GET', '/analyses/{aid}/coverage/layer/{name}'): 'view',
    ('PUT', '/analyses/{aid}/coverage/settings'): 'manage', ('POST', '/analyses/{aid}/coverage/run'): 'manage',
    ('POST', '/analyses/{aid}/coverage/evaluate'): 'view',
    # existing-camera inventory: everyone on the site sees it; supervisors who manage the site add, confirm and detect
    ('PUT', '/analyses/{aid}/coverage/inventory'): 'manage', ('DELETE', '/analyses/{aid}/coverage/inventory/{cid}'): 'manage',
    ('POST', '/analyses/{aid}/coverage/detect'): 'manage', ('POST', '/analyses/{aid}/coverage/detect-site'): 'manage',
    ('POST', '/analyses/{aid}/coverage/detect-resume'): 'manage', ('POST', '/analyses/{aid}/coverage/detect-discard'): 'manage',
    ('DELETE', '/analyses/{aid}/live/readings/{wid}'): 'manage',
    ('GET', '/analyses/{aid}/breaks'): 'view', ('PUT', '/analyses/{aid}/breaks/zones/{zid}'): 'manage', ('DELETE', '/analyses/{aid}/breaks/zones/{zid}'): 'manage',
    ('PUT', '/analyses/{aid}/breaks/lunch'): 'manage', ('DELETE', '/analyses/{aid}/breaks/lunch'): 'manage',
    ('GET', '/analyses/{aid}/workers/{wid}/messages'): 'view', ('GET', '/analyses/{aid}/live/messages'): 'open', ('GET', '/analyses/{aid}/workers/{wid}/log'): 'view',
    ('GET', '/analyses/{aid}/cameras-simulate'): 'manage', ('PUT', '/analyses/{aid}/cameras/{camera}/simulate'): 'manage',
    ('GET', '/analyses/{aid}/cameras/{camera}/live'): 'view', ('GET', '/analyses/{aid}/cameras/{camera}/live.jpg'): 'view',
    ('GET', '/analyses/{aid}/wristsim'): 'view', ('PUT', '/analyses/{aid}/wristsim/{wid}'): 'manage', ('DELETE', '/analyses/{aid}/wristsim'): 'manage',
    ('PUT', '/analyses/{aid}/coverage/areas'): 'manage', ('DELETE', '/analyses/{aid}/coverage/areas/{area_id}'): 'manage',
    ('POST', '/analyses/{aid}/coverage/areas/search'): 'manage', ('GET', '/analyses/{aid}/coverage/detections/{name}'): 'view',
    # Digital Twin validation (engine/twinval): anyone on the site reads results and evidence; supervisors run tests
    ('GET', '/analyses/{aid}/survey-area'): 'view', ('GET', '/analyses/{aid}/twin-layer/{name}'): 'view', ('GET', '/analyses/{aid}/twin-quality'): 'view', ('GET', '/analyses/{aid}/twin-validation'): 'view', ('GET', '/analyses/{aid}/twin-validation/runs/{test}/{rid}'): 'view',
    ('GET', '/analyses/{aid}/twin-validation/runs/{test}/{rid}/file/{name}'): 'view',
    ('GET', '/analyses/{aid}/twin-validation/synthetic/{test}/{case}'): 'view',
    ('GET', '/analyses/{aid}/twin-validation/synthetic/{test}/{case}/file/{name}'): 'view',
    ('POST', '/analyses/{aid}/twin-validation/b1'): 'manage', ('POST', '/analyses/{aid}/twin-validation/b2'): 'manage',
    ('POST', '/analyses/{aid}/twin-validation/b3'): 'manage', ('POST', '/analyses/{aid}/twin-validation/b4'): 'manage', ('GET', '/jobs/load'): 'open',  # queue sizes for automatic scaling (counts only)
    ('POST', '/analyses/{aid}/stations/{sid}/readings'): 'open', ('WS', '/analyses/{aid}/stations/{sid}/stream'): 'open',
    ('POST', '/s/{code}'): 'open', ('GET', '/s/{code}'): 'open', ('WS', '/s/{code}'): 'open',
    ('POST', '/analyses/{aid}/live/readings'): 'open',
    ('POST', '/auth/login'): 'open', ('POST', '/auth/logout'): 'open', ('GET', '/auth/me'): 'login',
    ('POST', '/auth/password'): 'login',
    ('GET', '/auth/users'): 'any:users|any:medical_users', ('POST', '/auth/users'): 'any:users|any:medical_users', ('PUT', '/auth/users/{uid}'): 'any:users|any:medical_users',
    ('DELETE', '/auth/users/{uid}'): 'any:users|any:medical_users', ('POST', '/auth/users/{uid}/reset'): 'any:users|any:medical_users',
    ('POST', '/auth/users/{uid}/totp'): 'any:users|any:medical_users', ('GET', '/auth/audit'): 'any:users|any:medical_users',
    ('GET', '/analyses/{aid}/audit'): 'view',
    # medical staff ask for access with their licence; a licensed medical colleague (or SOLGUARD) checks it first
    ('POST', '/auth/requests'): 'open', ('GET', '/auth/requests'): 'any:medical_users',
    ('POST', '/auth/requests/{rid}/approve'): 'any:medical_users', ('POST', '/auth/requests/{rid}/reject'): 'any:medical_users',
    ('GET', '/auth/national'): 'open', ('GET', '/auth/national/identity'): 'open',
    ('GET', '/auth/national/{key}/start'): 'open', ('GET', '/auth/national/{key}/callback'): 'open',
    ('GET', '/niosh'): 'login', ('GET', '/validation'): 'login', ('GET', '/models'): 'login',
    ('GET', '/webodm/tasks'): 'any:manage', ('GET', '/run-estimate'): 'login', ('GET', '/twin-estimate'): 'login', ('GET', '/public-url'): 'login',
    ('GET', '/analyses'): 'login', ('POST', '/analyses'): 'any:manage', ('GET', '/analysis-jobs/{jid}'): 'login', ('GET', '/analysis-jobs/{jid}/log'): 'login', ('POST', '/analysis-jobs/{jid}/stop'): 'any:manage',
    ('POST', '/photo-uploads'): 'any:manage', ('POST', '/photo-uploads/{uid}'): 'any:manage',
    ('POST', '/model-uploads'): 'any:manage', ('GET', '/photo-uploads/{uid}/photo/{name}'): 'any:manage',
    ('GET', '/webodm/photo/{project}/{task}/{name}'): 'any:manage',
    ('PUT', '/analyses/{aid}/daily'): 'manage',
    ('GET', '/analyses/{aid}/stations/log'): 'view', ('GET', '/analyses/{aid}/stations'): 'view',
    ('POST', '/analyses/{aid}/stations'): 'manage', ('POST', '/analyses/{aid}/stations/{sid}/key'): 'manage',
    ('PUT', '/analyses/{aid}/stations/{sid}'): 'manage', ('PUT', '/analyses/{aid}/stations'): 'manage',
    ('DELETE', '/analyses/{aid}/stations/{sid}'): 'manage', ('WS', '/analyses/{aid}/stations/live'): 'view',
    ('GET', '/analyses/{aid}/public-stations'): 'view', ('POST', '/analyses/{aid}/stations/public'): 'manage',
    ('POST', '/analyses/{aid}/stations/logger/test'): 'manage', ('POST', '/stations/logger/test'): 'any:manage', ('GET', '/weather/forecast'): 'login', ('GET', '/stations/public/near'): 'login', ('GET', '/stations/public/hours'): 'login', ('GET', '/analyses/{aid}/pointcloud.bin'): 'view', ('GET', '/analyses/{aid}/package'): 'manage', ('GET', '/analyses/{aid}/building'): 'view', ('PUT', '/analyses/{aid}/weather'): 'manage', ('POST', '/analyses/{aid}/resume'): 'manage', ('POST', '/analyses/{aid}/discard'): 'manage', ('DELETE', '/analyses/{aid}'): 'manage', ('POST', '/projects/import'): 'any:manage', ('GET', '/analyses/{aid}/contours.geojson'): 'view', ('GET', '/analyses/{aid}/contours.dxf'): 'view', ('PUT', '/analyses/{aid}/simsettings/value'): 'manage', ('POST', '/analyses/{aid}/stations/logger'): 'manage',
    ('PUT', '/analyses/{aid}/stations/{sid}/logger'): 'manage', ('POST', '/analyses/{aid}/stations/{sid}/logger/pull'): 'manage',
    ('GET', '/analyses/{aid}/stations/{sid}/events'): 'view', ('GET', '/analyses/{aid}/stations/{sid}/series'): 'view',
    ('GET', '/analyses/{aid}/now'): 'view', ('GET', '/analyses/{aid}/now/layer/{field}'): 'view',
    ('GET', '/analyses/{aid}/files'): 'view', ('GET', '/analyses/{aid}/files/{key}'): 'view',
    ('GET', '/analyses/{aid}'): 'view', ('GET', '/analyses/{aid}/layer/{field}/{hour}'): 'view',
    ('GET', '/analyses/{aid}/ortho'): 'view', ('GET', '/analyses/{aid}/ortho-bounds'): 'view',
    ('GET', '/analyses/{aid}/model.glb'): 'view', ('GET', '/analyses/{aid}/scene'): 'view',
    ('GET', '/analyses/{aid}/scene/{field}'): 'view', ('GET', '/analyses/{aid}/point'): 'view', ('GET', '/analyses/{aid}/tmrt-series'): 'view',
    ('POST', '/analyses/{aid}/shades'): 'manage', ('DELETE', '/analyses/{aid}/shades/{i}'): 'manage',
    ('GET', '/analyses/{aid}/simsettings'): 'view', ('POST', '/analyses/{aid}/simsettings/agent'): 'manage',
    ('POST', '/analyses/{aid}/simsettings/apply'): 'manage',
    ('GET', '/analyses/{aid}/crew'): 'view', ('PUT', '/analyses/{aid}/crew'): 'manage|health',
    ('DELETE', '/analyses/{aid}/crew/{wid}'): 'manage', ('PUT', '/analyses/{aid}/crew/{wid}/photo'): 'manage',
    ('GET', '/analyses/{aid}/crew/{wid}/photo'): 'view', ('DELETE', '/analyses/{aid}/crew/{wid}/photo'): 'manage',
    ('POST', '/analyses/{aid}/crew/import'): 'manage',
    ('POST', '/analyses/{aid}/workers'): 'manage', ('GET', '/analyses/{aid}/workers'): 'view',
    ('DELETE', '/analyses/{aid}/workers'): 'manage', ('POST', '/analyses/{aid}/workers/events'): 'act',
    ('GET', '/analyses/{aid}/workers/measures'): 'view',
    ('POST', '/analyses/{aid}/live/key'): 'manage', ('GET', '/analyses/{aid}/live'): 'view',
    ('DELETE', '/analyses/{aid}/live'): 'manage',
    ('GET', '/analyses/{aid}/cameras'): 'view', ('GET', '/analyses/{aid}/cameras-live'): 'view',
    ('PUT', '/analyses/{aid}/cameras/{camera}'): 'manage', ('POST', '/analyses/{aid}/cameras/{camera}/auto-calibrate'): 'manage',
    ('GET', '/analyses/{aid}/cameras/{camera}/auto-calibrate'): 'view', ('GET', '/analyses/{aid}/cameras/{camera}/auto-overlay'): 'view',
    ('PUT', '/analyses/{aid}/cameras/{camera}/auto-calibrate/confirm'): 'manage',
    ('DELETE', '/analyses/{aid}/cameras/{camera}'): 'manage', ('GET', '/analyses/{aid}/cameras/{camera}/snapshot'): 'view',
    ('PUT', '/analyses/{aid}/cameras/{camera}/stream'): 'manage', ('DELETE', '/analyses/{aid}/cameras/{camera}/stream'): 'manage',
    ('POST', '/analyses/{aid}/workload/video'): 'manage', ('GET', '/analyses/{aid}/workload'): 'view',
    ('PUT', '/analyses/{aid}/workload/link'): 'manage', ('DELETE', '/analyses/{aid}/workload/{run}'): 'manage',
    ('GET', '/analyses/{aid}/exposure'): 'view', ('GET', '/analyses/{aid}/heat-rules'): 'view',
    ('PUT', '/analyses/{aid}/heat-rules'): 'manage', ('GET', '/analyses/{aid}/acclimatization'): 'view', ('GET', '/analyses/{aid}/ban-break'): 'view', ('POST', '/analyses/{aid}/ban-break'): 'act',
    # Drone Operations: supervisors plan flights and download mission files; a site's mission reads that site's 3D model
    ('GET', '/flight/drones'): 'any:manage', ('POST', '/flight/plan'): 'any:manage', ('POST', '/flight/export/{fmt}'): 'any:manage',
    ('POST', '/analyses/{aid}/flight/plan'): 'manage',
    # saved missions: each route checks the mission's own site (or its author, for a new area) itself
    ('POST', '/flight/missions'): 'any:manage', ('GET', '/flight/missions'): 'any:manage', ('GET', '/flight/missions/{mid}'): 'any:manage',
    ('POST', '/flight/missions/{mid}/approve'): 'any:manage', ('POST', '/flight/missions/{mid}/repeat'): 'any:manage',
    ('GET', '/flight/missions/{mid}/export/{fmt}'): 'any:manage', ('POST', '/flight/missions/{mid}/built'): 'any:manage',
    ('GET', '/flight/missions/{mid}/flights'): 'any:manage', ('GET', '/flight/missions/{mid}/flights/{fid}'): 'any:manage',
    ('POST', '/flight/missions/{mid}/flights/{fid}/validate'): 'any:manage',
    ('POST', '/flight/missions/{mid}/gsd-checks'): 'any:manage', ('GET', '/flight/missions/{mid}/gsd-checks'): 'any:manage',
    ('GET', '/flight/missions/{mid}/gsd-checks/{cid}'): 'any:manage', ('GET', '/flight/missions/{mid}/gsd-checks/{cid}/image/{kind}'): 'any:manage',
    ('POST', '/photo-uploads/{uid}/quality'): 'any:manage', ('POST', '/photo-uploads/{uid}/leave-out'): 'any:manage',
    # live drone link (one per engine): status, connect, send an approved mission, flight commands
    ('GET', '/flight/link'): 'any:manage', ('POST', '/flight/link/connect'): 'any:manage', ('POST', '/flight/link/disconnect'): 'any:manage',
    ('POST', '/flight/link/mission'): 'any:manage', ('POST', '/flight/link/command'): 'any:manage',
    ('GET', '/flight/dji/status'): 'any:manage',
    # DJI Pilot 2 (engine/djicloud): paths fixed by DJI. 'open' here because Pilot 2 sends the SOLGUARD session token in
    # its x-auth-token header, which each route checks itself (supervisors only); mission files use signed short links.
    ('GET', '/pilot/'): 'open', ('GET', '/pilot/bootstrap'): 'open', ('POST', '/pilot/login'): 'open', ('GET', '/pilot/me'): 'open',
    ('WS', '/pilot/ws'): 'open', ('GET', '/pilot/files/{name}'): 'open',
    ('GET', '/wayline/api/v1/workspaces/{workspace_id}/waylines'): 'open', ('GET', '/wayline/api/v1/workspaces/{workspace_id}/waylines/{wid}/url'): 'open',
    ('GET', '/wayline/api/v1/workspaces/{workspace_id}/waylines/duplicate-names'): 'open',
    ('POST', '/wayline/api/v1/workspaces/{workspace_id}/upload-callback'): 'open',
    ('POST', '/wayline/api/v1/workspaces/{workspace_id}/favorites'): 'open', ('DELETE', '/wayline/api/v1/workspaces/{workspace_id}/favorites'): 'open',
    ('POST', '/storage/api/v1/workspaces/{workspace_id}/sts'): 'open',
    ('POST', '/media/api/v1/workspaces/{workspace_id}/files/tiny-fingerprints'): 'open',
    ('POST', '/media/api/v1/workspaces/{workspace_id}/fast-upload'): 'open', ('POST', '/media/api/v1/workspaces/{workspace_id}/upload-callback'): 'open',
}


# ---------------------------------------------------------------- storage
def _read(name: str, default):
    p = DIR / name
    return json.loads(p.read_text()) if p.exists() else default


def _write(name: str, data):
    DIR.mkdir(parents=True, exist_ok=True)
    p = DIR / name
    save_json(p, data, mode=0o600, indent=1)  # unique temporary name: two engine copies never collide


def users() -> list[dict]:
    """The accounts (earlier three-role accounts read as two roles: admin and safety lead -> supervisor)."""
    us = _read('users.json', [])
    for u in us:
        sites = {s: ('supervisor' if r in ('safety', 'supervisor') else r) for s, r in (u.get('sites') or {}).items()}
        if u.pop('admin', False) and not sites:
            sites = {'*': 'supervisor'}
        u['sites'] = sites
    return us


def save_users(us: list[dict]):
    _write('users.json', us)


def audit(event: str, who: dict | None, site: Path | None = None, **detail):
    """Append one line to the audit log (the site's own log for anything about its workers)."""
    line = {'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'event': event, 'by': (who or {}).get('email'), **detail}
    p = (site / 'audit.jsonl') if site else (DIR / 'audit.jsonl')
    p.parent.mkdir(parents=True, exist_ok=True)
    with _lock, p.open('a') as fh:
        fh.write(json.dumps(line) + '\n')
    private(p)  # owner only, like the user and session files (skipped on a network share)


def read_audit(site: Path | None = None, limit: int = 500) -> list[dict]:
    p = (site / 'audit.jsonl') if site else (DIR / 'audit.jsonl')
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines()[-limit:]][::-1]


# ---------------------------------------------------------------- access requests (medical staff)
AUTHORITIES = {  # who licenses health professionals where the sites are
    'DHA': 'Dubai Health Authority', 'DOH': 'Department of Health – Abu Dhabi', 'MOHAP': 'UAE Ministry of Health and Prevention',
    'DHP': 'Qatar Ministry of Public Health – Department of Healthcare Professions', 'SCFHS': 'Saudi Commission for Health Specialties',
    'NHRA': 'Bahrain National Health Regulatory Authority', 'MOH-KW': 'Kuwait Ministry of Health', 'MOH-OM': 'Oman Ministry of Health',
}


def requests() -> list[dict]:
    return _read('requests.json', [])


def save_requests(rs: list[dict]):
    _write('requests.json', rs)


def add_request(name: str, email: str, authority: str, licence: str, expiry: str | None, ident: dict | None) -> dict:
    """A medical person asks for access. Kept: name, email, licence authority/number/expiry and, when they came
    through a national digital identity (UAE PASS, eKey, Nafath...), its user id and verification level (no national ID
    number, no photo). Sees nothing until approved."""
    email = email.strip().lower()
    with _lock:
        rs = requests()
        if any(r['email'] == email for r in rs) or any(u['email'] == email for u in users()):
            raise ValueError('There is already an account or a request for this email.')
        r = {'id': secrets.token_hex(6), 'name': (ident or {}).get('name') or name.strip(), 'email': email, 'authority': authority,
             'licence': licence.strip(), 'expiry': expiry, 'created': time.strftime('%Y-%m-%dT%H:%M:%S')}
        if ident:
            r |= {'nationalId': {k: ident[k] for k in ('provider', 'id', 'level')}, 'nameFromId': ident['name']}
        rs.append(r)
        save_requests(rs)
    return r


# ---------------------------------------------------------------- passwords and codes
def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1)
    return f'scrypt${salt.hex()}${h.hex()}'


def check_password(pw: str, stored: str) -> bool:
    try:
        _, salt, h = stored.split('$')
        return hmac.compare_digest(hashlib.scrypt(pw.encode(), salt=bytes.fromhex(salt), n=2 ** 14, r=8, p=1).hex(), h)
    except (ValueError, AttributeError):
        return False


def new_totp_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode().rstrip('=')


def totp(secret: str, at: float | None = None, step: int = 30) -> str:
    key = base64.b32decode(secret + '=' * (-len(secret) % 8))
    msg = struct.pack('>Q', int((at if at is not None else time.time()) // step))
    d = hmac.new(key, msg, hashlib.sha1).digest()
    o = d[-1] & 0x0F
    return f'{(struct.unpack(">I", d[o:o + 4])[0] & 0x7FFFFFFF) % 1_000_000:06d}'


def check_totp(secret: str, code: str) -> bool:
    now = time.time()
    return any(hmac.compare_digest(totp(secret, now + k * 30), (code or '').strip()) for k in (-1, 0, 1))


def otpauth_uri(secret: str, email: str) -> str:
    return f'otpauth://totp/SOLGUARD:{email}?secret={secret}&issuer=SOLGUARD&digits=6&period=30'


def temp_password() -> str:
    return secrets.token_urlsafe(9)


# ---------------------------------------------------------------- users and roles
def public_user(u: dict) -> dict:
    return {k: u.get(k) for k in ('id', 'email', 'name', 'sites', 'disabled', 'mustChange', 'created')} | \
        {'totp': bool(u.get('totp')), 'needsCode': needs_code(u)}


def needs_code(u: dict) -> bool:
    return 'medical' in (u.get('sites') or {}).values()


def role(u: dict, site: str | None) -> str | None:
    s = u.get('sites') or {}
    return s.get(site) or s.get('*') if site else None


def caps(u: dict, site: str | None) -> set[str]:
    r = role(u, site)
    c = set(CAPS.get(r, set()))
    return c


def caps_anywhere(u: dict) -> set[str]:
    c = set()
    for r in (u.get('sites') or {}).values():
        c |= CAPS.get(r, set())
    return c


def may_see_site(u: dict, site: str) -> bool:
    return role(u, site) is not None


def grantable(actor: dict) -> set[str]:
    """The roles this person may give or take away: supervisors handle supervisors, medical staff handle medical staff."""
    return {GRANTS[c] for c in caps_anywhere(actor) if c in GRANTS}


def may_handle(actor: dict, target_sites: dict) -> bool:
    """May the actor give these site roles (or change the person holding them)? Only roles of their own kind, and only
    on sites where they hold that role themselves."""
    ok = grantable(actor)
    return all(r in ok and (role(actor, s) == r if s != '*' else (actor.get('sites') or {}).get('*') == r)
               for s, r in (target_sites or {}).items())


def create_user(email: str, name: str, sites: dict | None = None) -> tuple[dict, str]:
    email = email.strip().lower()
    with _lock:
        us = users()
        if any(x['email'] == email for x in us):
            raise ValueError('A user with this email already exists.')
        pw = temp_password()
        u = {'id': secrets.token_hex(6), 'email': email, 'name': name.strip(), 'sites': sites or {},
             'password': hash_password(pw), 'mustChange': True, 'created': time.strftime('%Y-%m-%dT%H:%M:%S')}
        us.append(u)
        save_users(us)
    return u, pw


# ---------------------------------------------------------------- sessions
def _token_hash(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


def start_session(u: dict) -> str:
    t = secrets.token_urlsafe(32)
    with _lock:
        ss = _read('sessions.json', {})
        now = time.time()
        ss = {k: v for k, v in ss.items() if now - v['seen'] < v['idle']}  # forget expired ones
        ss[_token_hash(t)] = {'user': u['id'], 'seen': now, 'idle': IDLE_S['medical' if needs_code(u) else 'other']}
        _write('sessions.json', ss)
    return t


def end_session(t: str | None):
    if not t:
        return
    with _lock:
        ss = _read('sessions.json', {})
        ss.pop(_token_hash(t), None)
        _write('sessions.json', ss)


def end_user_sessions(uid: str):
    with _lock:
        ss = _read('sessions.json', {})
        _write('sessions.json', {k: v for k, v in ss.items() if v['user'] != uid})


def session_user(t: str | None) -> dict | None:
    if not t:
        return None
    h = _token_hash(t)
    with _lock:
        ss = _read('sessions.json', {})
        s = ss.get(h)
        now = time.time()
        if not s or now - s['seen'] > s['idle']:
            if s:
                ss.pop(h)
                _write('sessions.json', ss)
            return None
        if now - s['seen'] > 60:  # keep the file quiet: note activity at most once a minute
            s['seen'] = now
            _write('sessions.json', ss)
    u = next((x for x in users() if x['id'] == s['user']), None)
    return None if not u or u.get('disabled') else u


_fails: dict[str, list[float]] = {}


def login(email: str, password: str, code: str | None) -> dict:
    """The user, or HTTPException: 401 wrong details, 423 locked for a while, 428 the 6-digit code is needed."""
    email = (email or '').strip().lower()
    now = time.time()
    recent = [t for t in _fails.get(email, []) if now - t < LOCK_S]
    if len(recent) >= MAX_FAILS:
        raise HTTPException(423, 'Too many wrong attempts: try again in 15 minutes.')
    u = next((x for x in users() if x['email'] == email), None)
    if not u or u.get('disabled') or not check_password(password or '', u.get('password', '')):
        _fails[email] = recent + [now]
        audit('login_failed', {'email': email})
        raise HTTPException(401, 'Wrong email or password.')
    if needs_code(u) and u.get('totp'):
        if not code:
            raise HTTPException(428, 'Enter the 6-digit code from your authenticator app.')
        if not check_totp(u['totp'], code):
            _fails[email] = recent + [now]
            audit('login_failed_code', u)
            raise HTTPException(401, 'Wrong code.')
    _fails.pop(email, None)
    audit('login', u)
    return u


# ---------------------------------------------------------------- the check on every request
def current_user(conn: HTTPConnection) -> dict | None:
    return session_user(conn.cookies.get(COOKIE))


def guard(conn: HTTPConnection, user: dict | None = Depends(current_user)):
    """Router-wide dependency: the route's requirement from ROUTES against the signed-in user and the route's site."""
    route = conn.scope.get('route')
    path = getattr(route, 'path', conn.url.path)
    method = 'WS' if conn.scope['type'] == 'websocket' else conn.scope['method']
    need = ROUTES.get((method, path))
    if need is None:
        raise HTTPException(403, 'This action has no access rule.')
    if need == 'open':
        return
    if user is None:
        raise HTTPException(401, 'Please sign in.')
    if user.get('mustChange') and path not in ('/auth/me', '/auth/password', '/auth/logout'):
        raise HTTPException(403, 'Please choose a new password first.')
    if need == 'login':
        return
    site = conn.path_params.get('aid')
    here, anywhere = caps(user, site), caps_anywhere(user)
    if not any(alt[4:] in anywhere if alt.startswith('any:') else alt in here for alt in need.split('|')):
        if site and not may_see_site(user, site):
            raise HTTPException(403, 'Not your site.')
        raise HTTPException(403, 'Your role does not allow this on this site.' if site else 'Your role does not allow this.')


def require_user(u: dict | None = Depends(current_user)) -> dict:
    if u is None:
        raise HTTPException(401, 'Please sign in.')
    return u


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == 'requests':  # SOLGUARD: the requests waiting for a licence check
        for r in requests():
            n = r.get('nationalId')
            print(r['id'], r['name'], r['email'], r['authority'], r['licence'], f"{n['provider']} {n['level']}" if n else 'no national ID')
        return
    if len(sys.argv) >= 4 and sys.argv[1] == 'approve-request':  # SOLGUARD approves a company's first medical person
        from .auth_api import approve
        print(approve(sys.argv[2], sys.argv[3], True, {'id': 'solguard', 'email': 'SOLGUARD (licence checked on the register)'}))
        return
    if len(sys.argv) >= 5 and sys.argv[1] == 'create-user' and sys.argv[4] in ROLES:
        u, pw = create_user(sys.argv[2], sys.argv[3], sites={'*': sys.argv[4]})
        print(f'{sys.argv[4].capitalize()} {u["email"]} created (every site). Temporary password (shown once; changed at the '
              f'first sign-in): {pw}')
        if sys.argv[4] == 'medical':
            us = users()
            x = next(v for v in us if v['id'] == u['id'])
            x['totp'] = new_totp_secret()
            save_users(us)
            print(f'Authenticator key (add it in the authenticator app): {x["totp"]}\n{otpauth_uri(x["totp"], x["email"])}')
    else:
        print(__doc__.split('Run once: ')[1])


if __name__ == '__main__':
    main()
