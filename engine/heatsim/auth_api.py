"""Sign-in and user management (heatsim/auth.py holds the rules).

  POST /auth/login            {email, password, code?} -> session cookie; 428 when the 6-digit code is needed
  POST /auth/logout
  GET  /auth/me               the user, their role per site and what they may do
  POST /auth/password         {current, new}: required at the first sign-in (temporary password)
  GET/POST/PUT/DELETE /auth/users[/{uid}]   accounts and roles per site: supervisors handle supervisor accounts,
                                            medical staff handle medical accounts (only on their own sites)
  POST /auth/users/{uid}/reset              a new temporary password (shown once)
  POST /auth/users/{uid}/totp               a new authenticator key for a medical user (shown once)
  GET  /auth/audit                          sign-ins and account changes
  POST /auth/requests                       a medical person asks for access with their licence (open; sees nothing yet)
  GET  /auth/requests                       medical staff: the requests waiting for a licence check
  POST /auth/requests/{rid}/approve|reject  medical staff, on their own sites, after checking the licence on the register
  GET  /auth/national                      the national digital identities (UAE PASS, eKey, Nafath...) and which are on
  GET  /auth/national/{key}/start?intent=login|request, /auth/national/{key}/callback, /auth/national/identity
                                            sign-in or identity proof through one of them (heatsim/national_id.py)
"""
import time
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from starlette.requests import HTTPConnection

from . import auth, national_id as nid

router = APIRouter()
Role = Literal['supervisor', 'medical']


class LoginIn(BaseModel):
    email: str = Field(..., max_length=120)
    password: str = Field(..., max_length=200)
    code: str | None = Field(None, max_length=10)


class PasswordIn(BaseModel):
    current: str = Field(..., max_length=200)
    new: str = Field(..., min_length=auth.MIN_PASSWORD, max_length=200)


class UserIn(BaseModel):
    email: str = Field(..., min_length=3, max_length=120, pattern=r'^[^@\s]+@[^@\s]+$')
    name: str = Field(..., min_length=1, max_length=80)
    sites: dict[str, Role] = Field(default_factory=dict, description="site id (or '*' for every site) -> role")


class UserUpdate(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=80)
    sites: dict[str, Role] | None = None
    disabled: bool | None = None


def _cookie(resp: Response, token: str | None):
    if token is None:
        resp.delete_cookie(auth.COOKIE, path='/')
    else:  # httpOnly: page scripts cannot read it; SameSite=Strict: other websites cannot use it
        resp.set_cookie(auth.COOKIE, token, httponly=True, samesite='strict', secure=False, path='/', max_age=12 * 3600)


def _me(u: dict) -> dict:
    from .analysis_api import ROOT
    sites = [p.name for p in ROOT.iterdir() if p.is_dir()] if ROOT.exists() else []
    per_site = {s: sorted(auth.caps(u, s)) for s in sites if auth.may_see_site(u, s)}
    return {**auth.public_user(u), 'roles': {s: auth.role(u, s) for s in per_site}, 'caps': per_site,
            'capsAnywhere': sorted(auth.caps_anywhere(u)), 'grants': sorted(auth.grantable(u))}


@router.post('/auth/login')
def login(body: LoginIn, response: Response):
    u = auth.login(body.email, body.password, body.code)
    _cookie(response, auth.start_session(u))
    return _me(u)


@router.post('/auth/logout')
def logout(conn: HTTPConnection, response: Response, u: dict | None = Depends(auth.current_user)):
    auth.end_session(conn.cookies.get(auth.COOKIE))
    if u:
        auth.audit('logout', u)
    _cookie(response, None)
    return {'ok': True}


@router.get('/auth/me')
def me(u: dict = Depends(auth.require_user)):
    return _me(u)


@router.post('/auth/password')
def change_password(body: PasswordIn, u: dict = Depends(auth.require_user)):
    if not auth.check_password(body.current, u['password']):
        raise HTTPException(400, 'The current password is wrong.')
    if body.new == body.current:
        raise HTTPException(400, 'Choose a password different from the current one.')
    us = auth.users()
    for x in us:
        if x['id'] == u['id']:
            x['password'], x['mustChange'] = auth.hash_password(body.new), False
    auth.save_users(us)
    auth.audit('password_changed', u)
    return {'ok': True}


def _find(us: list[dict], uid: str, actor: dict | None = None) -> dict:
    """The account; with an actor, only one they may handle (a supervisor: supervisors; medical staff: medical staff)."""
    x = next((x for x in us if x['id'] == uid), None)
    if x is None:
        raise HTTPException(404, 'No such user.')
    if actor is not None and not auth.may_handle(actor, x.get('sites') or {}):
        raise HTTPException(403, 'Supervisors manage supervisor accounts; medical staff manage medical accounts.')
    return x


def _allowed(actor: dict, sites: dict):
    if not sites:
        raise HTTPException(400, 'Give the person a role on at least one site.')
    if not auth.may_handle(actor, sites):
        raise HTTPException(403, 'You can give only your own role, on your own sites: supervisors add supervisors, '
                                 'medical staff add medical staff.')


def _medical_key(x: dict) -> dict:
    """A medical user signs in with a 6-digit code: give them a key when they first become medical."""
    if auth.needs_code(x) and not x.get('totp'):
        x['totp'] = auth.new_totp_secret()
        return {'totpKey': x['totp'], 'totpUri': auth.otpauth_uri(x['totp'], x['email'])}
    return {}


@router.get('/auth/users')
def list_users():
    return [auth.public_user(u) for u in auth.users()]


@router.post('/auth/users')
def add_user(body: UserIn, actor: dict = Depends(auth.require_user)):
    _allowed(actor, body.sites)
    try:
        u, pw = auth.create_user(body.email, body.name, body.sites)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    us = auth.users()
    x = _find(us, u['id'])
    key = _medical_key(x)
    auth.save_users(us)
    auth.audit('user_added', actor, user=x['email'], roles=x['sites'])
    return {**auth.public_user(x), 'tempPassword': pw, **key}


@router.put('/auth/users/{uid}')
def update_user(uid: str, body: UserUpdate, actor: dict = Depends(auth.require_user)):
    us = auth.users()
    x = _find(us, uid, actor)
    if body.sites is not None:
        _allowed(actor, body.sites)
    if x['id'] == actor['id'] and (body.disabled or (body.sites is not None and body.sites != x.get('sites'))):
        raise HTTPException(400, 'You cannot change your own access: ask a colleague with the same role.')
    for k in ('name', 'sites', 'disabled'):
        v = getattr(body, k)
        if v is not None:
            x[k] = v
    key = _medical_key(x)
    auth.save_users(us)
    if body.disabled or body.sites is not None:
        auth.end_user_sessions(uid)  # new roles apply at the next sign-in
    auth.audit('user_changed', actor, user=x['email'], roles=x['sites'], disabled=bool(x.get('disabled')))
    return {**auth.public_user(x), **key}


@router.delete('/auth/users/{uid}')
def delete_user(uid: str, actor: dict = Depends(auth.require_user)):
    if uid == actor['id']:
        raise HTTPException(400, 'You cannot delete your own account.')
    us = auth.users()
    x = _find(us, uid, actor)
    auth.save_users([u for u in us if u['id'] != uid])
    auth.end_user_sessions(uid)
    auth.audit('user_deleted', actor, user=x['email'])
    return {'ok': True}


@router.post('/auth/users/{uid}/reset')
def reset_password(uid: str, actor: dict = Depends(auth.require_user)):
    us = auth.users()
    x = _find(us, uid, actor)
    pw = auth.temp_password()
    x['password'], x['mustChange'] = auth.hash_password(pw), True
    auth.save_users(us)
    auth.end_user_sessions(uid)
    auth.audit('password_reset', actor, user=x['email'])
    return {'tempPassword': pw}


@router.post('/auth/users/{uid}/totp')
def new_totp(uid: str, actor: dict = Depends(auth.require_user)):
    us = auth.users()
    x = _find(us, uid, actor)
    if not auth.needs_code(x):
        raise HTTPException(400, 'Only medical users sign in with a code.')
    x.pop('totp', None)
    key = _medical_key(x)
    auth.save_users(us)
    auth.end_user_sessions(uid)
    auth.audit('totp_reset', actor, user=x['email'])
    return key


@router.get('/auth/audit')
def global_audit():
    return auth.read_audit()


# ---------------------------------------------------------------- access requests (medical staff) and UAE PASS
IDENT_COOKIE = 'solguard_national_id'


class RequestIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    email: str = Field(..., min_length=3, max_length=120, pattern=r'^[^@\s]+@[^@\s]+$')
    authority: str = Field(..., max_length=10)
    licence: str = Field(..., min_length=3, max_length=40)
    expiry: str | None = Field(None, pattern=r'^\d{4}-\d{2}-\d{2}$')
    privacy: bool = Field(False, description='the person read how their data is used')


class ApproveIn(BaseModel):
    site: str = Field(..., max_length=80)
    checked: bool = Field(False, description='the licence was checked on the authority register')


@router.post('/auth/requests')
def request_access(body: RequestIn, conn: HTTPConnection, response: Response):
    if body.authority not in auth.AUTHORITIES:
        raise HTTPException(400, 'Choose the health authority that issued the licence.')
    if not body.privacy:
        raise HTTPException(400, 'Please read how your data is used and tick the box.')
    ident = nid.identity(conn.cookies.get(IDENT_COOKIE), take=True)
    try:
        r = auth.add_request(body.name, body.email, body.authority, body.licence, body.expiry, ident)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    response.delete_cookie(IDENT_COOKIE, path='/')
    auth.audit('access_requested', {'email': r['email']}, authority=r['authority'], national_id=ident['provider'] if ident else None)
    return {'ok': True, 'verifiedBy': nid.PROVIDERS[ident['provider']]['name'] if ident else None}


def _public_request(r: dict) -> dict:
    n = r.get('nationalId')
    return {k: r.get(k) for k in ('id', 'name', 'email', 'authority', 'licence', 'expiry', 'created', 'nameFromId')} | \
        {'authorityName': auth.AUTHORITIES.get(r['authority']),
         'verifiedBy': {'name': nid.PROVIDERS[n['provider']]['name'], 'level': nid.level_text(n['provider'], n['level'])} if n else None}


@router.get('/auth/requests')
def list_requests():
    return [_public_request(r) for r in auth.requests()]


def approve(rid: str, site: str, checked: bool, actor: dict) -> dict:
    """Create the medical account (shared by the endpoint and SOLGUARD's command line for a company's first one)."""
    if not checked:
        raise HTTPException(400, 'Check the licence on the health authority register first, then tick the box.')
    rs = auth.requests()
    r = next((x for x in rs if x['id'] == rid), None)
    if r is None:
        raise HTTPException(404, 'No such request.')
    if actor.get('id') != 'solguard' and not auth.may_handle(actor, {site: 'medical'}):
        raise HTTPException(403, 'You can approve medical staff only on sites where you are medical staff yourself.')
    u, pw = auth.create_user(r['email'], r['name'], {site: 'medical'})
    us = auth.users()
    x = next(v for v in us if v['id'] == u['id'])
    x['licence'] = {'authority': r['authority'], 'number': r['licence'], 'expiry': r.get('expiry'), 'checkedBy': actor.get('email'),
                    'checkedAt': time.strftime('%Y-%m-%dT%H:%M:%S')}
    out = {}
    if r.get('nationalId'):  # signs in with their national digital identity: no password or code to hand over
        x['nationalId'], x['mustChange'] = r['nationalId'], False
        x['password'] = auth.hash_password(auth.secrets.token_urlsafe(32))
    else:
        x['totp'] = auth.new_totp_secret()
        out = {'tempPassword': pw, 'totpKey': x['totp'], 'totpUri': auth.otpauth_uri(x['totp'], x['email'])}
    auth.save_users(us)
    auth.save_requests([v for v in rs if v['id'] != rid])
    auth.audit('access_approved', actor, user=r['email'], on_site=site, authority=r['authority'], licence_checked=True)
    return {**auth.public_user(x), **out}


@router.post('/auth/requests/{rid}/approve')
def approve_request(rid: str, body: ApproveIn, actor: dict = Depends(auth.require_user)):
    return approve(rid, body.site, body.checked, actor)


@router.post('/auth/requests/{rid}/reject')
def reject_request(rid: str, actor: dict = Depends(auth.require_user)):
    rs = auth.requests()
    r = next((x for x in rs if x['id'] == rid), None)
    if r is None:
        raise HTTPException(404, 'No such request.')
    auth.save_requests([v for v in rs if v['id'] != rid])  # nothing kept about a refused request but this line
    auth.audit('access_refused', actor, user=r['email'])
    return {'ok': True}


@router.get('/auth/national')
def national_ids():
    return nid.listing()


@router.get('/auth/national/{key}/start')
def national_start(key: str, intent: str = 'login'):
    if not nid.available(key):
        raise HTTPException(503, 'This national digital identity is not switched on for SOLGUARD yet.')
    return RedirectResponse(nid.authorize_url(key, 'request' if intent == 'request' else 'login'))


@router.get('/auth/national/{key}/callback')
def national_callback(key: str, state: str = '', code: str = '', error: str = ''):
    intent = nid.take_state(key, state)
    back = lambda q: RedirectResponse(f'{nid.WEB}/?{q}&via={key}')  # noqa: E731
    if not intent:
        return back('national=expired')
    if error or not code:
        return back('national=cancelled')
    try:
        ident = nid.minimal(key, nid.userinfo(key, nid.exchange_code(key, code)))
    except Exception:  # noqa: BLE001 - the identity service unreachable or refused: tell the person, keep nothing
        return back('national=failed')
    if not nid.accepted(key, ident):
        return back('national=basic')
    if intent == 'request':
        resp = back('request=1')
        resp.set_cookie(IDENT_COOKIE, nid.hold_identity(ident), httponly=True, samesite='lax', path='/', max_age=nid.IDENTITY_S)
        return resp
    u = next((x for x in auth.users() if (x.get('nationalId') or {}).get('provider') == key
              and x['nationalId'].get('id') == ident['id'] and not x.get('disabled')), None)
    if u is None:
        return back('national=unknown')
    auth.audit('login', u, via=nid.PROVIDERS[key]['name'], level=ident['level'])
    resp = back('signed=1')
    _cookie(resp, auth.start_session(u))
    return resp


@router.get('/auth/national/identity')
def national_identity(conn: HTTPConnection):
    """The verified name and email for the request form (no national id number goes to the page)."""
    ident = nid.identity(conn.cookies.get(IDENT_COOKIE))
    if not ident:
        return {'verified': False}
    return {'verified': True, 'provider': nid.PROVIDERS[ident['provider']]['name'], 'name': ident['name'], 'email': ident['email'],
            'level': nid.level_text(ident['provider'], ident['level'])}
