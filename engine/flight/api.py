"""Drone Operations routes: the drone catalogue, planning a mission (with its options and checks), saving and
approving it, its files, and after the flight the photo checks against it.

A mission for an existing site uses that site's 3D model (ground and tallest object) and is checked against the site's
access rule; a new area drawn on the map is planned on flat ground, with a warning. Nothing here talks to a drone.
"""
import datetime as dt
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from shapely.geometry import shape

from heatsim import analysis_api, auth, db
from . import checks, drones, export, flightlog, gsdcheck, link, missions, photos, planner, sitl, validate

router = APIRouter()
_weather: dict[tuple, tuple[float, dict]] = {}
MAX_AREA_M2 = 4_000_000        # 400 ha: a construction site, not a city
# Legal flying height: set for the deployment (the authority's limit, e.g. 120 m in the UAE), never raised by a request;
# a request may only ask for a lower ceiling (Test A5).
LEGAL_MAX_M = float(os.environ.get('SOLGUARD_LEGAL_MAX_M', '120'))
RESERVE_PCT = 20               # battery left on landing that start-of-flight keeps in hand (the drone's own return-home level)


def _legal(asked: float | None) -> float:
    return min(asked or LEGAL_MAX_M, LEGAL_MAX_M)
MAX_PHOTOS = 20_000

OBJECTIVES = [
    {'id': 'heat', 'passes': ['nadir', 'oblique']},
    {'id': 'mapping', 'passes': ['nadir']},
    {'id': '3d', 'passes': ['nadir', 'oblique']},
    {'id': 'progress', 'passes': ['nadir']},
    {'id': 'inspection', 'passes': ['oblique', 'oblique-cross']},
    {'id': 'repeat', 'passes': []},
]


class CustomDrone(BaseModel):
    name: str = Field('', max_length=80)
    width_px: int = Field(gt=100, lt=20000)
    height_px: int = Field(gt=100, lt=20000)
    diag_fov_deg: float | None = Field(None, gt=10, lt=170)
    sensor_w_mm: float | None = Field(None, gt=1, lt=100)
    focal_mm: float | None = Field(None, gt=1, lt=500)
    mechanical: bool = False
    min_interval_s: float = Field(2.0, gt=0.1, lt=60)
    max_speed: float = Field(10.0, gt=1, lt=30)
    max_wind: float = Field(10.0, gt=1, lt=30)
    flight_min: float = Field(25.0, gt=3, lt=120)
    temp_min: float = Field(0.0, ge=-40, le=20)
    temp_max: float = Field(40.0, ge=20, le=60)
    apps: list[Literal['mavlink', 'litchi']] = ['mavlink', 'litchi']


class PlanIn(BaseModel):
    boundary: dict
    objective: Literal['heat', 'mapping', '3d', 'progress', 'inspection'] = 'heat'
    drone: str
    custom: CustomDrone | None = None
    app: str | None = None
    gsdCm: float | None = Field(None, gt=0.2, lt=30)
    front: float | None = Field(None, ge=0.5, le=0.95)
    side: float | None = Field(None, ge=0.4, le=0.9)
    angle: float | None = Field(None, ge=0, lt=360)
    oblique: Literal['auto', 'on', 'off'] = 'auto'
    pitch: float | None = Field(None, ge=-75, le=-30)
    legalMax: float = Field(120.0, gt=10, le=500)
    takeoff: tuple[float, float] | None = None
    inspect: list[dict] = []
    restricted: list[dict] = []
    date: str | None = Field(None, pattern=r'^\d{4}-\d{2}-\d{2}$')
    start: str | None = Field(None, pattern=r'^\d{2}:\d{2}$')
    permit: str | None = Field(None, max_length=120)
    name: str | None = Field(None, max_length=120)
    site: str | None = Field(None, pattern=r'^[a-z0-9-]{1,64}$')


class ExportIn(BaseModel):
    mission: dict
    custom: CustomDrone | None = None


def _drone(drone_id: str, custom: CustomDrone | None) -> drones.Drone:
    try:
        spec = custom.model_dump() if custom else None
        if spec:
            spec['apps'] = tuple(spec['apps'])
        return drones.get(drone_id, spec)
    except KeyError:
        raise HTTPException(400, 'Unknown drone')
    except (TypeError, ValueError) as e:
        raise HTTPException(400, str(e))


def _forecast(lat: float, lon: float, date: str) -> dict:
    key = (round(lat, 2), round(lon, 2), date)
    hit = _weather.get(key)
    if hit and time.time() - hit[0] < 1800:
        return hit[1]
    w = checks.fetch_weather(lat, lon, date)
    _weather[key] = (time.time(), w)
    return w


def _plan(q: PlanIn, aid: str | None) -> dict:
    d = _drone(q.drone, q.custom)
    try:
        site = shape(q.boundary.get('geometry', q.boundary))
    except Exception:
        raise HTTPException(400, 'The site boundary is not a valid area')
    if site.geom_type != 'Polygon' or not site.is_valid:
        raise HTTPException(400, 'The site boundary is not a valid area')
    fwd, _ = planner._local(site)
    from shapely.ops import transform as T
    if T(fwd, site).area > MAX_AREA_M2:
        raise HTTPException(400, 'The area is larger than 400 ha: split the site into parts')
    terrain = None
    if aid:
        terrain = planner.Terrain.for_site(analysis_api._folder(aid), q.boundary)
        terrain = terrain if terrain.ok else None
    weather, werr = None, None
    if q.date:
        c = site.centroid
        try:
            weather = _forecast(c.y, c.x, q.date)
        except Exception as e:   # the plan still works; the check says the forecast is missing
            werr = str(e)[:200]
    hrs = [h for h in (weather or {}).get('hours', []) if q.start and h['time'][11:13] == q.start[:2]]
    wind = None if not hrs else max(checks.wind_at(hrs[0], 120), hrs[0].get('gust') or 0)
    temp = None if not hrs else hrs[0]['ta']
    kw = dict(gsd_cm=q.gsdCm, front=q.front, side=q.side, angle_deg=q.angle, legal_max_m=_legal(q.legalMax), terrain=terrain,
              takeoff=q.takeoff, inspect_zones=q.inspect, wind_ms=wind, temp_c=temp, app=q.app,
              oblique=q.oblique, pitch_deg=q.pitch)
    try:
        m = planner.plan(q.boundary, q.objective, d, **kw)
        options = planner.compare(q.boundary, q.objective, d, **kw)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if m['stats']['photos'] > MAX_PHOTOS:
        raise HTTPException(400, 'More than 20,000 photos: choose coarser photos or split the site')
    m['name'] = q.name or 'solguard-mission'
    m['site'] = aid
    m['restricted'] = q.restricted
    m['formats'] = export.available(d)
    cs = checks.check(m, d, restricted=q.restricted, legal_max_m=_legal(q.legalMax), weather=weather, start=q.start, permit=q.permit)
    if werr:   # the day was chosen but the forecast service did not answer: say that, not "pick a day"
        cs = [{**c, 'code': 'weather.unavailable'} if c['code'] == 'weather.none' else c for c in cs]
    return {'mission': m, 'options': options, 'checks': cs, 'verdict': checks.verdict(cs),
            'weather': None if weather is None else {'source': weather['source'], 'hours': weather['hours']}, 'weatherError': werr}


@router.get('/flight/drones')
def list_drones():
    lk = link.current()
    return {'drones': [{**d.public(), 'formats': export.available(d)} for d in drones.DRONES.values()], 'objectives': OBJECTIVES,
            'link': lk.status() if lk else {'connected': False, 'reason': 'no_link'}}


@router.post('/flight/plan')
def plan_new_area(q: PlanIn):
    return _plan(q, None)


@router.post('/analyses/{aid}/flight/plan')
def plan_site(aid: str, q: PlanIn):
    analysis_api._folder(aid)
    return _plan(q, aid)


KINDS = {'kmz': 'application/vnd.google-earth.kmz', 'kml': 'application/vnd.google-earth.kml+xml', 'zip': 'application/zip',
         'csv': 'text/csv', 'plan': 'application/json', 'geojson': 'application/geo+json'}
FLYING = ('dji_pilot2', 'dji_fly', 'qgc', 'litchi')


def _file(mission: dict, d: drones.Drone, fmt: str) -> Response:
    if fmt not in export.FORMATS:
        raise HTTPException(404, 'Unknown format')
    try:
        name, data = export.bundle(export.files(mission, d, fmt))
    except (KeyError, TypeError, IndexError):
        raise HTTPException(400, 'The mission is incomplete: plan it again')
    except ValueError as e:
        raise HTTPException(400, str(e))
    return Response(data, media_type=KINDS[name.rsplit('.', 1)[1]], headers={'Content-Disposition': f'attachment; filename="{name}"'})


@router.post('/flight/export/{fmt}')
def export_files(fmt: str, q: ExportIn):
    """The area and lines of a mission not saved yet; the files a drone flies come only from an approved mission."""
    if fmt in FLYING:
        raise HTTPException(409, 'Approve the mission first: flight files come from an approved mission.')
    return _file(q.mission, _drone(q.mission.get('drone', ''), q.custom), fmt)


# ---------------------------------------------------------------- saved missions

def _may(user: dict, site: str | None, rec: dict | None = None) -> bool:
    """A site's missions: its supervisors. A mission for a new area (no site yet): the person who planned it."""
    if site:
        return 'manage' in auth.caps(user, site)
    return rec is None or (rec.get('createdBy') or {}).get('id') == user.get('id')


def _rec(mid: str, user: dict) -> dict:
    try:
        rec = missions.get(mid)
    except KeyError:
        raise HTTPException(404, 'Unknown mission')
    if not _may(user, rec.get('site'), rec):
        raise HTTPException(403, 'Your role does not allow this on this site.')
    return rec


def _custom(rec: dict) -> CustomDrone | None:
    c = rec['request'].get('custom')
    return CustomDrone(**c) if c else None


def _recheck(rec: dict, permit: str | None) -> tuple[list[dict], str]:
    """The checks again, now: fresh weather for the flight day, the permit as entered at approval."""
    q = rec['request']
    d = _drone(rec['drone'], _custom(rec))
    weather = None
    if q.get('date'):
        c = shape(rec['mission']['boundary']).centroid
        try:
            weather = _forecast(c.y, c.x, q['date'])
        except Exception:
            weather = None
    cs = checks.check(rec['mission'], d, restricted=q.get('restricted') or [], legal_max_m=_legal(q.get('legalMax')),
                      weather=weather, start=q.get('start'), permit=permit)
    if q.get('date') and weather is None:
        cs = [{**c, 'code': 'weather.unavailable'} if c['code'] == 'weather.none' else c for c in cs]
    return cs, checks.verdict(cs)


@router.post('/flight/missions')
def save_mission(q: PlanIn, user: dict = Depends(auth.require_user)):
    """Plan again on the engine from the inputs (never trust a mission sent back) and keep it as a draft."""
    if q.site and not _may(user, q.site):
        raise HTTPException(403, 'Your role does not allow this on this site.')
    res = _plan(q, q.site)
    rec = missions.save(user, q.model_dump(), res)
    return {**res, 'record': missions.summary(rec)}


@router.get('/flight/missions')
def list_missions(site: str | None = None, user: dict = Depends(auth.require_user)):
    return [missions.summary(r) for r in missions.all_records()
            if (site is None or r.get('site') == site) and _may(user, r.get('site'), r)]


@router.get('/flight/missions/{mid}')
def get_mission(mid: str, user: dict = Depends(auth.require_user)):
    rec = _rec(mid, user)
    return {'mission': rec['mission'], 'checks': rec['checks'], 'verdict': rec['verdict'], 'options': [],
            'weather': None, 'weatherError': None, 'record': missions.summary(rec), 'request': rec['request']}


class ApproveIn(BaseModel):
    confirm: bool
    permit: str | None = Field(None, max_length=120)


@router.post('/flight/missions/{mid}/approve')
def approve_mission(mid: str, a: ApproveIn, user: dict = Depends(auth.require_user)):
    rec = _rec(mid, user)
    if rec['status'] == 'approved':
        return {'record': missions.summary(rec), 'checks': rec['checks'], 'verdict': rec['verdict']}
    if not a.confirm:
        raise HTTPException(400, 'Confirm that you have the airspace permission and have checked the site.')
    if not rec['request'].get('date') or not rec['request'].get('start'):
        raise HTTPException(409, 'Choose the flight day and start time first: the wind, rain and battery checks need the forecast for that time.')
    if _day_over(rec):
        raise HTTPException(409, 'That flight day is over: choose a new day and plan again.')
    cs, verdict = _recheck(rec, a.permit or rec['request'].get('permit'))
    if verdict == 'block':
        raise HTTPException(409, 'A check is red now (for example the forecast changed): look at the checks and plan again.')
    if any(c['code'] in ('weather.none', 'weather.unavailable') for c in cs):
        raise HTTPException(409, 'The forecast for the flight time is not available now, so the wind cannot be checked: try again later.')
    rec = missions.approve(rec, user, cs, verdict, a.permit or rec['request'].get('permit'))
    return {'record': missions.summary(rec), 'checks': cs, 'verdict': verdict}


class RepeatIn(BaseModel):
    date: str | None = Field(None, pattern=r'^\d{4}-\d{2}-\d{2}$')
    start: str | None = Field(None, pattern=r'^\d{2}:\d{2}$')


@router.post('/flight/missions/{mid}/repeat')
def repeat_mission(mid: str, r: RepeatIn, user: dict = Depends(auth.require_user)):
    """Repeat survey: the same heights, lines and photo positions as an approved mission, on a new day."""
    prev = _rec(mid, user)
    if prev['status'] != 'approved':
        raise HTTPException(409, 'Only an approved mission can be repeated.')
    q = {**prev['request'], 'date': r.date or prev['request'].get('date'), 'start': r.start or prev['request'].get('start'), 'permit': None}
    m = {**planner.repeat({**prev['mission'], 'id': prev['id']}), 'name': prev['mission']['name']}
    tmp = {'request': q, 'drone': prev['drone'], 'mission': m}
    cs, verdict = _recheck(tmp, None)
    rec = missions.save(user, q, {'mission': m, 'checks': cs, 'verdict': verdict}, repeat_of=prev['id'])
    return {'mission': m, 'checks': cs, 'verdict': verdict, 'options': [], 'weather': None, 'weatherError': None,
            'record': missions.summary(rec), 'request': q}


def _day_over(rec: dict) -> bool:
    """True once the mission's flight day has ended at the site (local time from the site's longitude)."""
    day = rec['request'].get('date')
    if not day:
        return True
    lon = shape(rec['mission']['boundary']).centroid.x
    local = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=round(lon / 15))
    return local.date() > dt.date.fromisoformat(day)


def flight_gate(rec: dict) -> str | None:
    """Why this mission may not go to a drone now (None = it may): approved, its flight day not over, and every check
    passing again with the current forecast (wind, rain, temperature, battery). Used by flight-file download, upload,
    start and the DJI Pilot 2 library (Test A5)."""
    if rec['status'] != 'approved':
        return 'Approve the mission first: flight files come from an approved mission.'
    if _day_over(rec):
        return 'This approval was for a day that is over: repeat the mission for a new day.'
    cs, verdict = _recheck(rec, rec.get('permit'))
    if any(c['code'] in ('weather.none', 'weather.unavailable') for c in cs):
        return 'The forecast for the flight time cannot be read now, so the wind cannot be checked again: try again later.'
    if verdict == 'block':
        red = ', '.join(sorted({c['code'] for c in cs if c['status'] == 'block'}))
        return f'Not safe to fly as approved any more ({red}): look at the checks and plan again.'
    return None


@router.get('/flight/missions/{mid}/export/{fmt}')
def export_mission(mid: str, fmt: str, user: dict = Depends(auth.require_user)):
    rec = _rec(mid, user)
    if fmt in FLYING:
        why = flight_gate(rec)
        if why:
            raise HTTPException(409, why)
    return _file(rec['mission'], _drone(rec['drone'], _custom(rec)), fmt)


# ---------------------------------------------------------------- after the flight: the photos

class QualityIn(BaseModel):
    mission: str | None = None
    boundary: dict | None = None


@router.post('/photo-uploads/{uid}/quality')
def photo_quality(uid: str, q: QualityIn, user: dict = Depends(auth.require_user)):
    d = analysis_api._upload_dir(uid)
    rec = _rec(q.mission, user) if q.mission else None
    out = photos.assess(d, rec['mission'] if rec else None, q.boundary)
    if rec and not any(f.get('upload') == uid for f in rec.get('flights', [])):
        missions.link_flight(rec['id'], {'upload': uid, 'photos': out['summary']['photos'], 'by': missions.who(user)})
    return out


class LeaveOutIn(BaseModel):
    names: list[str] = Field(max_length=5000)
    back: bool = False


@router.post('/photo-uploads/{uid}/leave-out')
def photo_leave_out(uid: str, q: LeaveOutIn):
    photos.leave_out(analysis_api._upload_dir(uid), q.names, q.back)
    return {'ok': True}


class BuiltIn(BaseModel):
    upload: str = Field(pattern=r'^[a-f0-9]{12}$')
    analysis: str = Field(pattern=r'^[a-z0-9-]{1,64}$')


@router.post('/flight/missions/{mid}/built')
def mission_built(mid: str, b: BuiltIn, user: dict = Depends(auth.require_user)):
    """The Digital Twin (analysis) started from this mission's photos: kept with the mission."""
    _rec(mid, user)
    rec = missions.link_flight(mid, {'upload': b.upload, 'analysis': b.analysis, 'by': missions.who(user)})
    return missions.summary(rec)


# ---------------------------------------------------------------- live link (MAVLink: ArduPilot / PX4, ArduPilot simulator)

SITL = 'tcp:127.0.0.1:5760'


class ConnectIn(BaseModel):
    kind: Literal['sitl', 'mavlink']
    address: str | None = Field(None, max_length=120)
    site: str | None = Field(None, max_length=80, pattern=r'^[A-Za-z0-9_.-]+$')  # the simulator starts at this site (cloud)


@router.get('/flight/link')
def link_status():
    lk = link.current()
    return lk.status() if lk else {'connected': False, 'kind': None}


@router.post('/flight/link/connect')
def link_connect(c: ConnectIn, user: dict = Depends(auth.require_user)):
    """The simulator is always at tcp:127.0.0.1:5760: started here on demand where the engine can run it (cloud,
    flight/sitl.py), else by make sitl; a real drone at the address of its telemetry link."""
    address = SITL if c.kind == 'sitl' else (c.address or '').strip()
    if c.kind == 'sitl':
        sitl.ensure(c.site)
    try:
        lk = link.connect(address, c.kind, missions.who(user))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception:
        if c.kind == 'sitl':
            if sitl.can_start():
                raise HTTPException(502, 'The simulator did not start in time. Wait a few seconds and connect again.')
            raise HTTPException(502, 'The simulator is not running: in the terminal, run "make sitl" in the project folder, wait about 30 s, then connect.')
        raise HTTPException(502, f'Nothing answers at {address}: check the telemetry radio or the network address.')
    return lk.status()


@router.post('/flight/link/disconnect')
def link_disconnect(user: dict = Depends(auth.require_user)):
    link.disconnect(missions.who(user))
    if sitl.started_here():  # a simulator the engine started on demand (cloud): stop it, it uses CPU
        sitl.stop()
    return {'connected': False, 'kind': None}


class SendIn(BaseModel):
    mission: str
    sortie: int = Field(0, ge=0)


@router.post('/flight/link/mission')
def link_mission(q: SendIn, user: dict = Depends(auth.require_user)):
    """One battery of an approved mission onto the connected drone. A real drone only gets a mission planned for it
    (a MAVLink drone); the simulator flies any approved mission, for testing."""
    lk = link.current()
    if not lk or not lk.status()['connected']:
        raise HTTPException(409, 'No drone connected.')
    rec = _rec(q.mission, user)
    why = flight_gate(rec)
    if why:
        raise HTTPException(409, why)
    d = _drone(rec['drone'], _custom(rec))
    if lk.kind == 'mavlink' and 'mavlink' not in d.apps:
        raise HTTPException(409, f'This mission was planned for {d.name}, not for this drone.')
    if q.sortie >= len(rec['mission']['sorties']):
        raise HTTPException(400, 'Unknown battery number.')
    items = export.mav_items(rec['mission'], rec['mission']['sorties'][q.sortie])
    try:
        lk.upload(items, tuple(rec['mission']['takeoff']), rec['id'], q.sortie)
    except RuntimeError as e:
        raise HTTPException(502, str(e))
    return lk.status()


def _start_gate(lk, user: dict):
    """Before take-off: the mission on the drone still passes the gate, and the drone's charge covers this battery's
    leg plus the reserve kept for its own return home."""
    m = (lk.status().get('mission') or {})
    if not m.get('id'):
        raise HTTPException(409, 'Send an approved mission to the drone first.')
    rec = _rec(m['id'], user)
    why = flight_gate(rec)
    if why:
        raise HTTPException(409, why)
    charge = lk.status().get('battery')
    if charge is None:
        raise HTTPException(409, 'The drone does not report its battery charge: check it before starting.')
    d = _drone(rec['drone'], _custom(rec))
    need = 100 * planner.mission_leg_seconds(rec['mission'], m.get('sortie', 0)) / (d.flight_min * 60) + RESERVE_PCT
    if charge < need:
        raise HTTPException(409, f'Battery at {charge:.0f} %: this battery leg needs about {min(100, need):.0f} % '
                                 f'(including {RESERVE_PCT} % kept for the return home). Fit a charged battery.')


class CommandIn(BaseModel):
    do: Literal['start', 'pause', 'resume', 'rth', 'land']
    confirm: bool = False


@router.post('/flight/link/command')
def link_command(c: CommandIn, user: dict = Depends(auth.require_user)):
    lk = link.current()
    if not lk or not lk.status()['connected']:
        raise HTTPException(409, 'No drone connected.')
    if c.do == 'start' and lk.kind == 'mavlink' and not c.confirm:
        raise HTTPException(400, 'Confirm that the area is clear and the pilot is ready to take over.')
    if c.do == 'start':
        _start_gate(lk, user)
    lk.user = missions.who(user)
    try:
        return lk.command(c.do)
    except RuntimeError as e:
        raise HTTPException(502, str(e))


# ---------------------------------------------------------------- after a flight: did the drone fly the approved mission?

FID = re.compile(r'^\d{8}T\d{6}-b\d{1,3}$')


def _flight_dir(mid: str, fid: str) -> Path:
    if not FID.match(fid) or not re.match(r'^m-[0-9a-f]{10}$', mid):
        raise HTTPException(404, 'Unknown flight')
    d = link.FLIGHTS / mid / fid
    if not (d / 'flight.json').exists():
        raise HTTPException(404, 'Unknown flight')
    return d


def _flying(fid: str) -> bool:
    lk = link.current()
    st = lk.status() if lk else {}
    return bool(st.get('connected') and (st.get('flight') or {}).get('id') == fid and st.get('armed'))


def _flight_summary(d: Path) -> dict:
    info = json.loads((d / 'flight.json').read_text())
    v = json.loads((d / 'validation.json').read_text()) if (d / 'validation.json').exists() else None
    done = next((c['status'] for c in (v or {}).get('checks', []) if c['id'] == 'mission.complete'), None)
    state = ('executing' if _flying(info['id']) else 'validated' if v and v['overall'] == 'PASS' else 'failed' if v
             else 'uploaded')
    return {'id': info['id'], 'sortie': info['sortie'], 'kind': info['kind'], 'uploadedAt': info['uploadedAt'], 'items': info['items'],
            'readback': (d / 'readback.json').exists(), 'state': state, 'completed': done,
            'check': None if v is None else {'overall': v['overall'], 'counts': v['counts'], 'deviation': v['deviation'],
                                              'checkedAt': v.get('checkedAt')}}


@router.get('/flight/missions/{mid}/flights')
def list_flights(mid: str, user: dict = Depends(auth.require_user)):
    """The flights of a mission (one per battery sent to a drone or the simulator), newest first, with their check."""
    _rec(mid, user)
    base = link.FLIGHTS / mid
    if not base.exists():
        return []
    return [_flight_summary(d) for d in sorted(base.iterdir(), reverse=True) if FID.match(d.name) and (d / 'flight.json').exists()]


def _onboard_log(d: Path, info: dict) -> Path | None:
    """The simulator's own flight log for this flight: the newest .BIN written after the upload (make sitl or the
    engine's simulator). A real drone's on-board log is not downloaded over the link (too slow): telemetry only."""
    own = d / 'onboard.BIN'
    if info.get('kind') != 'sitl':
        return own if own.exists() else None
    found = [f for folder in (db.DATA / 'sitl' / 'run' / 'logs', sitl.RUN / 'logs') if folder.exists()
             for f in folder.glob('*.BIN') if f.stat().st_mtime >= info['uploadedAt']]
    if not found:
        return own if own.exists() else None
    src = min(found, key=lambda f: f.stat().st_mtime)   # the first log after this upload (later ones are later flights)
    end = time.time() + 30   # the simulator closes its log a few seconds after disarming: wait until untouched for 5 s
    while time.time() < end and time.time() - src.stat().st_mtime < 5:
        time.sleep(1)
    if not own.exists() or own.stat().st_size != src.stat().st_size:   # copied too early before: copy again
        shutil.copy(src, own)
    return own


@router.post('/flight/missions/{mid}/flights/{fid}/validate')
def validate_flight(mid: str, fid: str, user: dict = Depends(auth.require_user)):
    """Independent check of a landed flight against the approved mission (flight/validate.py): what the drone holds,
    the waypoints it reached, the photos it triggered and where. Rules and geometry only."""
    rec = _rec(mid, user)
    d = _flight_dir(mid, fid)
    if _flying(fid):
        raise HTTPException(409, 'The drone is still flying: check the flight after it has landed.')
    lk = link.current()
    if lk and (lk.flight or {}).get('id') == fid and getattr(lk.conn, 'logfile', None):
        lk.conn.logfile.flush()
    info = json.loads((d / 'flight.json').read_text())
    read = lambda n: json.loads((d / n).read_text()) if (d / n).exists() else None   # noqa: E731
    bin_path = _onboard_log(d, info)
    v = validate.validate(rec['mission'], info['sortie'], sent=read('sent.json'), readback=read('readback.json'),
                          tlog=flightlog.read_tlog(d / 'telemetry.tlog'), bin_=flightlog.read_bin(bin_path) if bin_path else None,
                          require_bin=info.get("kind") == "sitl")
    v['checkedAt'] = time.time()
    v['checkedBy'] = missions.who(user)
    v['simulated'] = info.get('kind') == 'sitl'
    (d / 'validation.json').write_text(json.dumps(v))
    return {**_flight_summary(d), 'result': v}


@router.get('/flight/missions/{mid}/flights/{fid}')
def get_flight(mid: str, fid: str, user: dict = Depends(auth.require_user)):
    _rec(mid, user)
    d = _flight_dir(mid, fid)
    v = json.loads((d / 'validation.json').read_text()) if (d / 'validation.json').exists() else None
    return {**_flight_summary(d), 'result': v}


# ---------------------------------------------------------------- ground-target GSD check (Test A2)

GSD_DIR = missions.DIR / 'gsd'
CID = re.compile(r'^g-\d{8}T\d{6}-[0-9a-f]{4}$')
PHOTO_EXT = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.dng'}


def _gsd_dir(mid: str, cid: str | None = None) -> Path:
    if not re.match(r'^m-[0-9a-f]{10}$', mid) or (cid is not None and not CID.match(cid)):
        raise HTTPException(404, 'Unknown check')
    return GSD_DIR / mid if cid is None else GSD_DIR / mid / cid


def _gsd_summary(d: Path) -> dict:
    r = json.loads((d / 'result.json').read_text())
    return {'id': d.name, 'status': r['status'], 'plannedGsdCm': r['inputs']['planned']['gsdCm'], 'achievedGsdCm': r.get('achievedGsdCm'),
            'errorPct': r.get('errorPct'), 'reasons': r['reasons'], 'photo': r.get('photoName'), 'at': r.get('at')}


@router.post('/flight/missions/{mid}/gsd-checks')
def gsd_check(mid: str, file: UploadFile = File(...), widthM: float = Form(1.0), heightM: float = Form(1.0),
              squaresX: int = Form(4), squaresY: int = Form(4), targetElevationM: float | None = Form(None),
              corners: str | None = Form(None), user: dict = Depends(auth.require_user)):
    """Measure a known ground target in a photo and compare the achieved GSD with this mission's planned GSD."""
    rec = _rec(mid, user)
    ext = Path(file.filename or 'photo.jpg').suffix.lower()
    if ext not in PHOTO_EXT:
        raise HTTPException(400, 'Send a photo (JPEG, PNG or TIFF).')
    cid = 'g-' + time.strftime('%Y%m%dT%H%M%S', time.gmtime()) + '-' + __import__('secrets').token_hex(2)
    d = _gsd_dir(mid, cid)
    d.mkdir(parents=True, exist_ok=True)
    photo = d / ('photo' + ext)
    with open(photo, 'wb') as f:
        shutil.copyfileobj(file.file, f, 1 << 20)
    try:
        cam = gsdcheck.camera_of(_drone(rec['drone'], _custom(rec)))
        pts = json.loads(corners) if corners else None
        st = rec['mission']['settings']
        meta = photos._xmp(photo)
        res = gsdcheck.run(photo, {'widthM': widthM, 'heightM': heightM, 'squares': [squaresX, squaresY]}, cam,
                           {'gsdCm': st['gsdCm'], 'heightM': st['heightM']}, corners=pts,
                           photo_meta={'relAlt': meta.get('RelativeAltitude'), 'pitch': meta.get('GimbalPitchDegree')},
                           target_elevation_m=targetElevationM)
    except (gsdcheck.GsdInputError, ValueError) as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, str(e))
    res.update(id=cid, mission=mid, drone=rec['drone'], photoName=file.filename, at=time.time(), by=missions.who(user),
               )
    (d / 'result.json').write_text(json.dumps(res, indent=1))
    gsdcheck.pictures(photo, res, d)
    return res


@router.get('/flight/missions/{mid}/gsd-checks')
def gsd_checks(mid: str, user: dict = Depends(auth.require_user)):
    _rec(mid, user)
    base = _gsd_dir(mid)
    if not base.exists():
        return []
    return [_gsd_summary(d) for d in sorted(base.iterdir(), reverse=True) if CID.match(d.name) and (d / 'result.json').exists()]


@router.get('/flight/missions/{mid}/gsd-checks/{cid}')
def gsd_check_result(mid: str, cid: str, user: dict = Depends(auth.require_user)):
    _rec(mid, user)
    d = _gsd_dir(mid, cid)
    if not (d / 'result.json').exists():
        raise HTTPException(404, 'Unknown check')
    return json.loads((d / 'result.json').read_text())


@router.get('/flight/missions/{mid}/gsd-checks/{cid}/image/{kind}')
def gsd_check_image(mid: str, cid: str, kind: Literal['overview', 'zoom'], user: dict = Depends(auth.require_user)):
    _rec(mid, user)
    f = _gsd_dir(mid, cid) / f'{kind}.jpg'
    if not f.exists():
        raise HTTPException(404, 'No picture')
    return FileResponse(f, media_type='image/jpeg')
