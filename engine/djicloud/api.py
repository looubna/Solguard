"""Routes DJI Pilot 2 calls (paths fixed by the DJI Cloud API) and the dashboard's view of the DJI link.

Pilot 2's calls carry the SOLGUARD session token in the x-auth-token header (made when the pilot signs in on
pilot.html); each route checks it itself and needs a supervisor ('manage' on some site). Answers use DJI's envelope
{code, message, data}. Mission files are served from a short-lived signed address.
"""
import hashlib
import hmac
import secrets
import time
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel

from flight import drones, export, missions
from heatsim import auth
from . import config, media, mqtt

router = APIRouter()
PAGE = Path(__file__).with_name('pilot.html')
URL_TTL_S = 600


def ok(data=None) -> dict:
    return {'code': 0, 'message': 'success', 'data': {} if data is None else data}


def _pilot(token: str | None) -> dict:
    u = auth.session_user(token)
    if not u or 'manage' not in auth.caps_anywhere(u):
        raise HTTPException(401, 'Sign in to SOLGUARD again in DJI Pilot 2.')
    return u


def _ws(workspace_id: str):
    if workspace_id != config.workspace():
        raise HTTPException(404, 'Unknown workspace')


def _secret() -> bytes:
    cfg = config.load()
    if not cfg.get('url_secret'):
        cfg['url_secret'] = secrets.token_hex(32)
        config.save(cfg)
    return cfg['url_secret'].encode()


def _sign(name: str, exp: int) -> str:
    return hmac.new(_secret(), f'{name}:{exp}'.encode(), hashlib.sha256).hexdigest()


# ---------------------------------------------------------------- the page Pilot 2 opens, and sign-in

@router.get('/pilot/', response_class=HTMLResponse)
def pilot_page():
    return HTMLResponse(PAGE.read_text())


@router.get('/pilot/bootstrap')
def pilot_bootstrap(request: Request):
    """What the page needs before sign-in: the DJI licence (Pilot 2 checks it first) and SOLGUARD's addresses."""
    cfg = config.load()
    if config.missing():
        raise HTTPException(503, 'The DJI link is not set up on this SOLGUARD engine yet.')
    base = cfg['public_url'].rstrip('/')
    return {'appId': cfg['app_id'], 'appKey': cfg['app_key'], 'license': cfg['app_license'], 'workspace': config.workspace(),
            'apiHost': base, 'wsHost': base.replace('http', 'ws', 1) + '/pilot/ws'}


class PilotLogin(BaseModel):
    email: str
    password: str
    code: str | None = None


@router.post('/pilot/login')
def pilot_login(b: PilotLogin):
    u = auth.login(b.email, b.password, b.code)
    if 'manage' not in auth.caps_anywhere(u):
        raise HTTPException(403, 'Only supervisors can connect a drone.')
    auth.audit('pilot_login', u)
    m = config.load().get('mqtt') or {}
    return {'token': auth.start_session(u), 'name': u.get('name') or u['email'],
            'mqtt': {'host': m.get('host'), 'username': m.get('username'), 'password': m.get('password')}}


@router.get('/pilot/me')
def pilot_me(x_auth_token: str | None = Header(None)):
    u = _pilot(x_auth_token)
    m = config.load().get('mqtt') or {}
    return {'name': u.get('name') or u['email'], 'mqtt': {'host': m.get('host'), 'username': m.get('username'), 'password': m.get('password')}}


@router.websocket('/pilot/ws')
async def pilot_ws(ws: WebSocket):
    """Pilot 2's WebSocket (needed by its mission module). SOLGUARD pushes nothing yet; it stays open until either side leaves."""
    if not auth.session_user(ws.query_params.get('x-auth-token')):
        await ws.close(code=4401)
        return
    await ws.accept()
    try:
        while True:
            await ws.receive_text()
    except (WebSocketDisconnect, RuntimeError):
        pass


# ---------------------------------------------------------------- missions in Pilot 2's route library

def _routes(user: dict) -> list[dict]:
    """Approved missions for a Pilot 2 drone, one route per battery, that this supervisor may see."""
    out = []
    from flight.api import flight_gate          # approved, flight day not over, still safe with today's forecast (Test A5)
    for r in missions.all_records():
        if r['status'] != 'approved' or (r.get('site') and 'manage' not in auth.caps(user, r['site'])):
            continue
        if flight_gate(r):
            continue
        if not r.get('site') and (r.get('createdBy') or {}).get('id') != user.get('id'):
            continue
        d = drones.DRONES.get(r['drone'])
        if not d or 'pilot2' not in d.apps or not d.dji_enum:
            continue
        n = len(r['mission']['sorties'])
        for s in r['mission']['sorties']:
            first = r['mission']['photos'][s['first']]
            out.append({'id': f"{r['id']}~{s['index']}", 'name': r['name'] + (f' ({s["index"] + 1}/{n})' if n > 1 else ''),
                        'drone_model_key': f'0-{d.dji_enum[0]}-{d.dji_enum[1]}', 'payload_model_keys': [f'1-{d.dji_enum[2]}-0'],
                        'template_types': [0], 'action_type': 0, 'favorited': False, 'user_name': (r.get('approvedBy') or {}).get('name') or '',
                        'update_time': int(time.mktime(time.strptime(r['approvedAt'][:19], '%Y-%m-%dT%H:%M:%S')) * 1000) if r.get('approvedAt') else 0,
                        'start_wayline_point': {'start_latitude': first['lat'], 'start_lontitude': first['lon']}})
    return out


@router.get('/wayline/api/v1/workspaces/{workspace_id}/waylines')
def waylines(workspace_id: str, page: int = 1, page_size: int = 10, x_auth_token: str | None = Header(None)):
    _ws(workspace_id)
    rows = _routes(_pilot(x_auth_token))
    page, page_size = max(1, page), max(1, min(100, page_size))
    return ok({'list': rows[(page - 1) * page_size: page * page_size], 'pagination': {'page': page, 'page_size': page_size, 'total': len(rows)}})


@router.get('/wayline/api/v1/workspaces/{workspace_id}/waylines/{wid}/url')
def wayline_url(workspace_id: str, wid: str, x_auth_token: str | None = Header(None)):
    _ws(workspace_id)
    user = _pilot(x_auth_token)
    if wid not in {r['id'] for r in _routes(user)}:
        raise HTTPException(404, 'Unknown route')
    exp = int(time.time()) + URL_TTL_S
    base = config.load()['public_url'].rstrip('/')
    return RedirectResponse(f'{base}/pilot/files/{wid}.kmz?exp={exp}&sig={_sign(wid, exp)}', status_code=302)


@router.get('/pilot/files/{name}')
def wayline_file(name: str, exp: int = Query(...), sig: str = Query(...)):
    wid = name.removesuffix('.kmz')
    if exp < time.time() or not hmac.compare_digest(sig, _sign(wid, exp)):
        raise HTTPException(403, 'This download link has expired.')
    mid, _, idx = wid.partition('~')
    try:
        r = missions.get(mid)
    except KeyError:
        raise HTTPException(404, 'Unknown route')
    s = next((x for x in r['mission']['sorties'] if str(x['index']) == idx), None)
    if r['status'] != 'approved' or s is None:
        raise HTTPException(404, 'Unknown route')
    tpl, way = export._wpml(r['mission'], drones.DRONES[r['drone']], s, fly=False)
    return Response(export._kmz(tpl, way), media_type='application/vnd.google-earth.kmz', headers={'Content-Disposition': f'attachment; filename="{wid}.kmz"'})


@router.get('/wayline/api/v1/workspaces/{workspace_id}/waylines/duplicate-names')
def wayline_duplicates(workspace_id: str, name: list[str] = Query([]), x_auth_token: str | None = Header(None)):
    _ws(workspace_id)
    have = {r['name'] for r in _routes(_pilot(x_auth_token))}
    return ok([n for n in name if n in have])


@router.post('/wayline/api/v1/workspaces/{workspace_id}/upload-callback')
def wayline_uploaded(workspace_id: str, x_auth_token: str | None = Header(None)):
    """A route the pilot made in Pilot 2: SOLGUARD plans and approves its own missions, so it is not imported."""
    _ws(workspace_id)
    _pilot(x_auth_token)
    return ok()


@router.post('/wayline/api/v1/workspaces/{workspace_id}/favorites')
def wayline_favorite(workspace_id: str, x_auth_token: str | None = Header(None)):
    _ws(workspace_id)
    _pilot(x_auth_token)
    return ok()


@router.delete('/wayline/api/v1/workspaces/{workspace_id}/favorites')
def wayline_unfavorite(workspace_id: str, x_auth_token: str | None = Header(None)):
    _ws(workspace_id)
    _pilot(x_auth_token)
    return ok()


# ---------------------------------------------------------------- photos from Pilot 2

@router.post('/storage/api/v1/workspaces/{workspace_id}/sts')
def storage_sts(workspace_id: str, x_auth_token: str | None = Header(None)):
    _ws(workspace_id)
    _pilot(x_auth_token)
    try:
        return ok(media.sts(config.load(), workspace_id))
    except Exception:
        raise HTTPException(503, 'The photo store is not running (make djicloud).')


class Fingerprints(BaseModel):
    tiny_fingerprints: list[str] = []


@router.post('/media/api/v1/workspaces/{workspace_id}/files/tiny-fingerprints')
def media_tiny(workspace_id: str, b: Fingerprints, x_auth_token: str | None = Header(None)):
    _ws(workspace_id)
    _pilot(x_auth_token)
    return ok({'tiny_fingerprints': media.known(b.tiny_fingerprints)})


@router.post('/media/api/v1/workspaces/{workspace_id}/fast-upload')
def media_fast(workspace_id: str, b: dict, x_auth_token: str | None = Header(None)):
    """'Already here?' Only a photo SOLGUARD already has is skipped; anything else Pilot 2 uploads."""
    _ws(workspace_id)
    _pilot(x_auth_token)
    if b.get('fingerprint') and media.known([b['fingerprint']], tiny=False):
        return ok()
    return {'code': 1, 'message': 'not uploaded yet', 'data': {}}


@router.post('/media/api/v1/workspaces/{workspace_id}/upload-callback')
def media_uploaded(workspace_id: str, b: dict, x_auth_token: str | None = Header(None)):
    _ws(workspace_id)
    _pilot(x_auth_token)
    if b.get('result', 0) != 0 or not b.get('object_key') or not b.get('name'):
        return ok()
    if not str(b['object_key']).startswith(f'{workspace_id}/'):
        raise HTTPException(400, 'The photo is outside this workspace.')
    return ok(media.reported(config.load(), b))


# ---------------------------------------------------------------- the dashboard's view

@router.get('/flight/dji/status')
def dji_status():
    br = mqtt.bridge()
    return {'setup': config.summary(), 'messageServer': {'connected': bool(br and br.connected), 'error': br.error if br else None},
            'devices': mqtt.snapshot(), 'photoSets': media.sets()}
