"""Analyses API for the dashboard: drone photos (or a WebODM task / existing model) + boundary + day -> heat-risk result.

  POST /photo-uploads                        new upload; POST /photo-uploads/{uid} adds photos, returns count + GPS extent
  GET  /webodm/tasks                         finished WebODM tasks
  GET  /models                               existing drone models on this machine (earlier flights)
  GET  /analyses                             analyses with their summary
  POST /analyses                             start one (background job: [photos -> WebODM ->] download -> materials ->
                                             QGIS + UMEP -> risk)
  GET  /analysis-jobs/{jid}                  progress
  GET  /analyses/{aid}                       result (zones, alerts, controls, series, hours) + map bounds
  GET  /analyses/{aid}/layer/{field}/{hour}  heat map image (PNG, Web Mercator) for one hour; field wbgt | utci | tmrt | shade
  GET  /analyses/{aid}/ortho                 orthophoto image;  GET /analyses/{aid}/model.glb  textured 3D model (WebODM)
  GET  /analyses/{aid}/point                 values at a point and hour
  GET  /analyses/{aid}/files                 downloadable outputs;  GET /analyses/{aid}/files/{key}  one of them
  POST /analyses/{aid}/workers               wristband readings (with consent) -> crew heat-strain levels; GET (detail=1 for
                                             medical staff; forecast=1 for the strain chart), DELETE
  POST /analyses/{aid}/live/key               live wristbands: device key (consent); POST .../live/readings (X-Device-Key),
                                             GET .../live status, DELETE .../live stops and deletes
  POST /analyses/{aid}/shades                add a shade sail and re-run SOLWEIG with it; DELETE .../shades/{i} removes one
"""
import base64
import datetime as dt
import io
import json
import os
import re
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
import pandas as pd
import rasterio
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from PIL import ExifTags, Image
from pyproj import Transformer
from rasterio.enums import Resampling

from . import auth, clock, db, jobs, materials, met, niosh, outputs, scene3d, webodm
from heatsim.fileio import private

router = APIRouter()
ROOT = db.DATA / 'analyses'
UPLOADS = db.DATA / 'uploads'  # photos waiting to be sent to WebODM; removed once WebODM has them
PHOTO_GPS = db.DATA / 'webodm_photos'  # {task}.json: where each photo of a WebODM task was taken (outline before the model exists)
MIN_PHOTOS = 5
# a site's model (what another day reuses): WebODM outputs, material map and its derived rasters
SITE_FILES = ('dsm.tif', 'dtm.tif', 'dtm_odm.tif', 'ortho.tif', 'ndsm.tif', 'ndsm_sim.tif', 'ndsm_sim.json',
              'materials.tif', 'materials_auto.tif', 'materials.json', 'materials_auto.json', 'preview_materials.png',
              'model.glb', 'model.zip', 'pointcloud.laz', 'report.pdf', 'buildings.geojson',
              'preview_ortho.png', 'preview_dsm.png', 'preview_dtm.png', 'preview_ndsm.png')
MIN_FREE_GB = 5  # WebODM's working files for a typical flight (photos resized to 2048 px) plus the heat model
JOBS = jobs.Board()  # shared job states (heatsim/jobs.py); calibration/clip jobs stay in this process
LOCK = threading.Lock()
FIELDS = {'wbgt': ('risk', 'WBGT'), 'utci': ('risk', 'UTCI'), 'twl': ('risk', 'TWL'), 'tmrt': ('solweig', 'Tmrt'), 'shade': ('solweig', 'Shadow'), 'sun': ('solweig', 'Kdown')}
# WBGT colours anchored on the NIOSH category bounds (same as the dashboard legend)
WBGT_RAMP = [(20, (43, 131, 186)), (25.6, (134, 201, 122)), (27.8, (242, 211, 58)), (29.5, (242, 140, 40)),
             (31.1, (215, 48, 31)), (32.2, (142, 26, 122)), (34, (63, 10, 69))]
UTCI_RAMP = [(18, (43, 131, 186)), (26, (134, 201, 122)), (32, (242, 211, 58)), (38, (215, 48, 31)), (46, (142, 26, 122)), (50, (63, 10, 69))]
TMRT_RAMP = [(30, (30, 63, 216)), (38, (31, 142, 240)), (45, (34, 195, 166)), (52, (126, 211, 33)), (58, (245, 214, 35)), (64, (247, 147, 30)), (70, (224, 32, 32))]  # 30-70+ °C, blue to red as the reference design
# sun on the ground (SOLWEIG incoming shortwave, W/m²): dark (shade) to bright yellow (full sun)
# TWL (W/m², Abu Dhabi ADOSH-SF): LOW is dangerous. Colours step at the zone limits 115 and 140 (high / medium / low)
TWL_RAMP = [(60, (91, 22, 96)), (100, (215, 48, 31)), (114.9, (215, 48, 31)), (115, (242, 140, 40)), (139.9, (242, 140, 40)),
            (140, (134, 201, 122)), (300, (134, 201, 122))]   # every low-risk value green, as the legend
SUN_RAMP = [(0, (38, 42, 60)), (150, (70, 80, 125)), (400, (150, 120, 150)), (650, (235, 140, 70)), (900, (252, 210, 60)), (1050, (255, 245, 170))]


def _folder(aid: str) -> Path:
    if not re.fullmatch(r'[a-z0-9-]{1,64}', aid) or not (ROOT / aid).is_dir():
        raise HTTPException(404, 'Unknown analysis')
    return ROOT / aid


def _local_tz():
    """This computer's time zone (times with an offset or in UTC are shown in it)."""
    import datetime
    return datetime.datetime.now().astimezone().tzinfo


def _save(p: Path, obj, **kw):
    """Write JSON so readers never see half a file (several users and workers read and write the same files)."""
    p = Path(p)
    tmp = p.with_name(f'.{p.name}.{uuid.uuid4().hex[:6]}')
    tmp.write_text(json.dumps(obj, **kw))
    os.replace(tmp, p)


def _meta(f: Path) -> dict:
    p = f / 'analysis.json'
    return json.loads(p.read_text()) if p.exists() else {'id': f.name, 'name': f.name}


def _gps(path: Path) -> tuple[float, float] | None:
    """(lat, lon) from a photo's EXIF, or None."""
    try:
        g = Image.open(path).getexif().get_ifd(ExifTags.IFD.GPSInfo)
        dms = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        lat, lon = dms(g[2]) * (-1 if g.get(1) == 'S' else 1), dms(g[4]) * (-1 if g.get(3) == 'W' else 1)
        return (lat, lon) if lat or lon else None
    except Exception:
        return None


def _upload_dir(uid: str) -> Path:
    if not re.fullmatch(r'[a-f0-9]{12}', uid) or not (UPLOADS / uid).is_dir():
        raise HTTPException(404, 'Unknown upload')
    return UPLOADS / uid


def _upload_info(d: Path) -> dict:
    pts = json.loads((d / 'gps.json').read_text()) if (d / 'gps.json').exists() else {}
    ll = [v for v in pts.values() if v]  # [lat, lon]
    ext = [min(p[1] for p in ll), min(p[0] for p in ll), max(p[1] for p in ll), max(p[0] for p in ll)] if ll else None
    return {'uploadId': d.name, 'count': len(pts), 'withGps': len(ll), 'extent': ext,
            'points': [[round(v[0], 6), round(v[1], 6), k] for k, v in sorted(pts.items()) if v]}  # [lat, lon, photo name]


EXPIRE_DAYS = int(os.environ.get('HEATSIM_UPLOAD_EXPIRE_DAYS', '2'))


def _needed_uploads() -> set:
    """Photo/model sets an unfinished build still needs."""
    needed = set()
    for r in ROOT.glob('*/request.json') if ROOT.exists() else []:
        try:
            rq = json.loads(r.read_text())
        except json.JSONDecodeError:
            continue
        if (rq.get('paused') or not (rq.get('done') or rq.get('error'))) and isinstance(rq.get('request'), dict):
            needed |= {rq['request'].get('photoUpload'), rq['request'].get('modelUpload')}
    return needed


def clean_uploads(min_age_s: float = 600, keep: set | None = None) -> tuple[int, int]:
    """Delete every photo/model set no unfinished build needs and not touched for `min_age_s` (one being uploaded or
    checked right now stays). Run when a project is deleted (New analysis) and when the disk is short. Returns (sets, bytes)."""
    now, needed, n, size = time.time(), _needed_uploads() | (keep or set()), 0, 0
    for d in UPLOADS.iterdir() if UPLOADS.exists() else []:
        if not d.is_dir() or d.name in needed:
            continue
        files = [x for x in d.rglob('*') if x.is_file()]
        newest = max((x.stat().st_mtime for x in files), default=d.stat().st_mtime)
        if now - newest < min_age_s:
            continue
        size += sum(x.stat().st_size for x in files)
        shutil.rmtree(d, ignore_errors=True)
        n += 1
    pk = db.DATA / 'packages'   # project ZIPs already handed to the browser
    for z in pk.glob('*.zip') if pk.exists() else []:
        if now - z.stat().st_mtime > 3600:
            size += z.stat().st_size
            z.unlink(missing_ok=True)
    if n:
        print(f'removed {n} unused photo sets ({size / 2 ** 30:.1f} GB)', flush=True)
    return n, size


def expire_uploads(now: float | None = None) -> list[str]:
    """Remove photo/model uploads that were never used in an analysis within EXPIRE_DAYS (the dashboard says so where
    photos are added). Only uploads made since this rule existed (they carry '.expires'); never one an unfinished
    analysis still needs."""
    now = now or time.time()
    needed = set()
    for r in ROOT.glob('*/request.json') if ROOT.exists() else []:
        try:
            rq = json.loads(r.read_text())
        except json.JSONDecodeError:
            continue
        if not (rq.get('done') or rq.get('error')):
            needed |= {rq['request'].get('photoUpload'), rq['request'].get('modelUpload')}
    gone = []
    for d in UPLOADS.iterdir() if UPLOADS.exists() else []:
        mark = d / '.expires'
        if d.is_dir() and mark.exists() and d.name not in needed:
            days = int(mark.read_text() or EXPIRE_DAYS)
            newest = max((p.stat().st_mtime for p in d.iterdir()), default=d.stat().st_mtime)
            if now - newest > days * 86400:
                shutil.rmtree(d, ignore_errors=True)
                gone.append(d.name)
    return gone


def expire_loop():
    while True:
        try:
            gone = expire_uploads()
            clean_uploads(EXPIRE_DAYS * 86400)   # also sets from before the .expires mark
            if gone:
                print(f'removed {len(gone)} unused uploads older than {EXPIRE_DAYS} days', flush=True)
        except Exception:
            traceback.print_exc()
        time.sleep(3600)


RESERVE_BYTES = int(float(os.environ.get('DISK_RESERVE_GB', '2')) * 2 ** 30)  # left free for the 3D model and heat runs


def _need_space(nbytes: int, what: str):
    """Refuse an upload the disk cannot hold, with a message a supervisor can act on (instead of failing halfway)."""
    UPLOADS.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(UPLOADS).free
    if free - nbytes >= RESERVE_BYTES:
        return
    clean_uploads(3600)   # photo sets no build needs (older than an hour) go first
    free = shutil.disk_usage(UPLOADS).free
    if free - nbytes >= RESERVE_BYTES:
        return
    unused = sorted((d for d in UPLOADS.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)
    old = sum(f.stat().st_size for d in unused for f in d.iterdir() if f.is_file()) if unused else 0
    raise HTTPException(507, f'Not enough disk space for {what}: {nbytes / 2 ** 30:.1f} GB needed plus '
                             f'{RESERVE_BYTES / 2 ** 30:.0f} GB kept free for processing, {free / 2 ** 30:.1f} GB free. '
                             f'Free space on the engine computer'
                             + (f' ({len(unused)} photo sets not yet used in an analysis take {old / 2 ** 30:.1f} GB in engine/data/uploads).' if unused else '.'))


@router.post('/photo-uploads')
def new_upload(bytes: int = 0):
    """`bytes`: total size of the photos about to be sent; checked against the free disk space first."""
    _need_space(max(bytes, 0), 'these photos')
    d = UPLOADS / uuid.uuid4().hex[:12]
    d.mkdir(parents=True)
    (d / '.expires').write_text(str(EXPIRE_DAYS))  # unused photo sets are removed after EXPIRE_DAYS (expire_uploads)
    return _upload_info(d)


@router.post('/photo-uploads/{uid}')
def add_photos(uid: str, files: list[UploadFile] = File(...)):
    d = _upload_dir(uid)
    gps_file = d / 'gps.json'
    for up in files:
        name = Path(up.filename or '').name
        if not re.fullmatch(r'[\w .()-]{1,120}\.(jpe?g|JPE?G|tiff?|TIFF?)', name):
            raise HTTPException(400, f'{name or "file"}: drone photos must be JPG or TIFF.')
        up.file.seek(0, 2)
        size = up.file.tell()
        up.file.seek(0)
        _need_space(size, name)
        try:
            with open(d / name, 'wb') as out:
                shutil.copyfileobj(up.file, out, 2 ** 20)
        except OSError as e:  # disk filled during the write: no half photo left behind
            (d / name).unlink(missing_ok=True)
            raise HTTPException(507, f'{name}: could not be saved ({e.strerror}). Free disk space and send the photos again.')
        with LOCK:
            pts = json.loads(gps_file.read_text()) if gps_file.exists() else {}
            pts[name] = _gps(d / name)
            _save(gps_file, pts)
    return _upload_info(d)


@router.post('/model-uploads')
def upload_model(files: list[UploadFile] = File(...)):
    """A surface model + orthophoto exported from the drone's own software (DJI Terra, Pix4D, DroneDeploy, Metashape...):
    the site is ready in seconds, no photogrammetry here. Georeferenced GeoTIFFs, picked together; which is which is
    worked out here: colour bands = orthophoto; of the height rasters the higher one (or the name) = DSM, the other = DTM."""
    from rasterio.warp import transform_bounds
    sizes = []
    for f in files:
        f.file.seek(0, 2)
        sizes.append(f.file.tell())
        f.file.seek(0)
    _need_space(sum(sizes), 'this model')
    d = UPLOADS / uuid.uuid4().hex[:12]
    d.mkdir(parents=True)
    (d / '.expires').write_text(str(EXPIRE_DAYS))
    try:
        ortho, heights = None, []
        for i, up in enumerate(files):
            p = d / f'in{i}.tif'
            with open(p, 'wb') as out:
                shutil.copyfileobj(up.file, out, 2 ** 20)
            try:
                with rasterio.open(p) as src:
                    if not src.crs:
                        raise HTTPException(400, f'{up.filename}: no coordinate system; export it as a georeferenced GeoTIFF.')
                    if src.count >= 3:
                        ortho = p
                    else:
                        z = src.read(1, out_shape=(min(src.height, 200), min(src.width, 200)), masked=True)
                        heights.append((p, (up.filename or '').lower(), float(z.mean()), list(transform_bounds(src.crs, 'EPSG:4326', *src.bounds))))
            except rasterio.errors.RasterioIOError:
                raise HTTPException(400, f'{up.filename}: not a GeoTIFF.')
        if not ortho or not heights:
            raise HTTPException(400, 'Pick the surface model (DSM) and the orthophoto (RGB) GeoTIFFs together; a terrain model (DTM) is optional.')
        named = lambda k: next((h for h in heights if k in h[1]), None)
        dsm = named('dsm') or named('surface') or max(heights, key=lambda h: h[2])
        dtm = named('dtm') or named('terrain') or next((h for h in heights if h is not dsm), None)
        ortho.rename(d / 'ortho.tif')
        dsm[0].rename(d / 'dsm.tif')
        if dtm and dtm is not dsm:
            dtm[0].rename(d / 'dtm.tif')
        for extra in d.glob('in*.tif'):
            extra.unlink()
    except HTTPException:
        shutil.rmtree(d)
        raise
    (d / 'kind').write_text('model')
    return {'uploadId': d.name, 'extent': dsm[3], 'hasDtm': (d / 'dtm.tif').exists()}


@router.get('/photo-uploads/{uid}/photo/{name}')
def photo_preview(uid: str, name: str):
    """A small copy of one uploaded photo (cached next to it), so users can see what each photo shows."""
    d = _upload_dir(uid)
    src = d / Path(name).name
    if not src.is_file() or src.name == 'gps.json':
        raise HTTPException(404, 'Unknown photo')
    small = d / 'preview' / (src.stem + '.jpg')
    if not small.exists():
        small.parent.mkdir(exist_ok=True)
        im = Image.open(src)
        im.draft('RGB', (640, 640))  # fast JPEG downscale while decoding
        im.convert('RGB').resize((640, round(640 * im.height / im.width))).save(small, quality=80)
    return FileResponse(small, media_type='image/jpeg')


@router.get('/webodm/photo/{project}/{task}/{name}')
def webodm_photo(project: int, task: str, name: str):
    """A photo of a WebODM task (after the upload copy is gone), cached on disk."""
    if not re.fullmatch(r'[a-f0-9-]{36}', task) or not re.fullmatch(r'[\w .()-]{1,120}', name):
        raise HTTPException(404, 'Unknown photo')
    cache = PHOTO_GPS / task / (Path(name).stem + '.jpg')
    if not cache.exists():
        try:
            data = webodm.WebODM().thumbnail(project, task, name)
        except Exception as e:
            raise HTTPException(503, f'WebODM: {e}')
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
    return FileResponse(cache, media_type='image/jpeg')


@router.get('/webodm/tasks')
def webodm_tasks():
    try:
        out = [t for t in webodm.WebODM().tasks() if t['status'] not in (webodm.FAILED, webodm.CANCELED)]
    except Exception as e:
        raise HTTPException(503, f'WebODM: {e}')
    for t in out:  # photo positions, so the site shows on the map while the 3D model is still building
        g = PHOTO_GPS / f"{t['task']}.json"
        if g.exists():
            pts = [[v[0], v[1], k] for k, v in sorted(json.loads(g.read_text()).items()) if v]
            t['points'] = pts
            if not t['extent'] and pts:
                t['extent'] = [min(p[1] for p in pts), min(p[0] for p in pts), max(p[1] for p in pts), max(p[0] for p in pts)]
    return out


@router.get('/models')
def models():
    """Drone models already on this machine (flights processed before WebODM), usable as analysis input."""
    with db.connect() as c:
        rows = c.execute("SELECT id, name, survey_date, approved_job FROM surveys WHERE approved_job IS NOT NULL ORDER BY created_at DESC").fetchall()
    out = []
    for r in rows:
        ext = None
        try:
            with rasterio.open(db.approved_dir(r['id']) / 'dsm.tif') as s:
                from rasterio.warp import transform_bounds
                ext = list(transform_bounds(s.crs, 'EPSG:4326', *s.bounds))
        except Exception:
            pass
        out.append({'id': r['id'], 'name': r['name'], 'date': r['survey_date'], 'extent': ext})
    return out


@router.get('/analyses')
def list_analyses(user: dict = Depends(auth.require_user)):
    """The sites this user belongs to (admin: all)."""
    out = []
    for f in sorted(ROOT.glob('*'), key=lambda p: p.stat().st_mtime, reverse=True) if ROOT.exists() else []:
        r = f / 'risk' / 'result.json'
        if f.is_dir() and auth.may_see_site(user, f.name):
            m = _meta(f)
            job = None
            rq = f / 'request.json'
            if rq.exists():
                rqd = json.loads(rq.read_text())
                jid = rqd.get('job')
                j = JOBS.get(jid, {})
                photos = bool((rqd.get('request') or {}).get('photoUpload') or (rqd.get('request') or {}).get('webodmTask'))
                if j and j['stage'] not in ('done', 'error'):   # running now: shown in the top bar with a bar and its log
                    job = {'id': jid, 'stage': j['stage'], 'detail': j.get('detail', ''), 'stopping': bool(j.get('cancel')), 'percent': 82 if photos and j['stage'] == 'queued' and j.get('pool') == 'heat' else job_percent(j['stage'], j.get('detail', ''), photos)}
                    if photos and j.get('pool') == 'photos' and j.get('startedAt'):   # time left: from progress once it says enough, else the estimate
                        el, pc = time.time() - j['startedAt'], job['percent']
                        n = _photo_count(f) or _upload_count((rqd.get('request') or {}).get('photoUpload'))
                        left = el * (100 - pc) / pc if pc and pc >= 15 else build_estimate(n)['seconds'] - el
                        job['leftS'] = round(max(left, 60))
                elif rqd.get('paused'):   # paused by a person: Resume or Discard in the top bar
                    job = {'id': jid, 'stage': 'paused', 'detail': '', 'paused': True, 'percent': rqd.get('pausedPercent')}
                elif rqd.get('discarded'):
                    job = None
                elif j and j['stage'] == 'error' and not r.exists() and time.time() - (j.get('beat') or 0) < 86400:
                    job = {'id': jid, 'stage': 'error', 'detail': '', 'error': j.get('error', ''), 'percent': None, 'stopped': bool(j.get('stopped'))}   # failed or stopped today: say so
            if m.get('name') in (None, f.name) and rq.exists():   # a first build not finished yet: its name is in the request
                m = {**m, 'id': f.name, 'name': (json.loads(rq.read_text()).get('request') or {}).get('name') or f.name}
            out.append({**m, 'ready': r.exists() or bool(m.get('heatPending')), 'noHeat': not r.exists() and bool(m.get('heatPending')),
                        'summary': json.loads(r.read_text()).get('summary') if r.exists() else None, 'job': job, 'search': _detect_state(f.name)})
    return out


class AnalysisIn(BaseModel):
    name: str
    boundary: dict
    date: str
    photoUpload: str | None = None   # photos uploaded from the dashboard (/photo-uploads), processed by WebODM first
    resumeFrom: str | None = None    # a paused build: the ODM stage WebODM starts again from
    modelUpload: str | None = None   # DSM + orthophoto exported from drone software (/model-uploads)
    fromSite: str | None = None      # another day on a site already set up (an analysis id): heat part only
    daily: bool = False              # older clients: every morning at the engine's default time (HEATSIM_DAILY_AT)
    dailyAt: str | None = Field(None, pattern=r'^([01]\d|2[0-3]):[0-5]\d$|^off$')  # 'HH:MM' every morning, 'off'; None = unchanged
    webodmTask: dict | None = None   # {"project": id, "task": uuid}
    modelId: str | None = None       # an earlier flight's approved model (engine data)
    analysisId: str | None = None    # re-run an existing analysis (same model), e.g. another day
    stationCsv: str | None = None
    workAreas: list[dict] = []
    logger: dict | None = None       # an on-site logger tested in the hand-off (LoggerIn fields): connected when the site is made
    publicStation: dict | None = None   # an open station near the site chosen with the forecast ({source, ref, name})
    twinOnly: bool = False           # build the digital twin only: the heat simulation is run later from Digital Twin → Simulation


def _slug(s: str) -> str:
    return (re.sub(r'[^a-z0-9]+', '-', s.lower()).strip('-')[:40] or 'site') + '-' + uuid.uuid4().hex[:4]


@router.post('/analyses')
def start(q: AnalysisIn, user: dict | None = Depends(auth.require_user)):
    """Also called by the engine itself (morning run, re-run after shade changes): no user then."""
    aid = q.analysisId or _slug(q.name)
    try:
        return _start(q, user, aid)
    except Exception:
        f = ROOT / aid   # a new site refused before its build started (e.g. a check failed): no empty folder left behind
        if not q.analysisId and f.is_dir() and not (f / 'request.json').exists() and not (f / 'analysis.json').exists():
            shutil.rmtree(f, ignore_errors=True)
        raise


def _start(q: AnalysisIn, user: dict | None, aid: str):
    user = user if isinstance(user, dict) else None
    f = ROOT / aid
    if q.analysisId and not f.is_dir():
        raise HTTPException(404, 'Unknown analysis')
    if q.logger and not q.analysisId:   # the station chosen before the build: attached to the new site at once
        f.mkdir(parents=True, exist_ok=True)
        try:
            add_logger(aid, LoggerIn(**q.logger))
        except HTTPException as e:
            raise HTTPException(400, f'Weather station: {e.detail}')
        q = q.model_copy(update={'logger': None})
    if q.publicStation and not q.analysisId:   # an open station near the site: its measurements start at once
        f.mkdir(parents=True, exist_ok=True)
        try:
            add_public_station(aid, PublicStationIn(**q.publicStation))
        except HTTPException as e:
            raise HTTPException(400, f'Open station: {e.detail}')
        q = q.model_copy(update={'publicStation': None})
    for s_ in (q.analysisId, q.fromSite):  # re-running or copying a site: the user must manage that site
        if user and s_ and 'manage' not in auth.caps(user, s_):
            raise HTTPException(403, 'Your role does not allow this on this site.')
    if user and not q.analysisId and auth.role(user, aid) is None:  # the creator becomes a supervisor of the new site
        us = auth.users()
        for x in us:
            if x['id'] == user['id']:
                x.setdefault('sites', {})[aid] = 'supervisor'
        auth.save_users(us)
    if q.fromSite:
        _folder(q.fromSite)
    if q.modelUpload:
        _upload_dir(q.modelUpload)
    if not (q.photoUpload or q.modelUpload or q.fromSite or q.webodmTask or q.modelId or q.analysisId):
        raise HTTPException(400, 'Add drone photos or choose a model processed before.')
    if (q.photoUpload or q.webodmTask) and os.environ.get('HEATSIM_PHOTO_PROCESSING', '1') == '0':
        raise HTTPException(400, 'Building 3D models from photos is not switched on for this server yet. Upload a model '
                                 'exported from your drone software (DSM + orthophoto), or use a site set up before.')
    if q.photoUpload:
        up = _upload_dir(q.photoUpload)
        if _upload_info(up)['count'] < MIN_PHOTOS:
            raise HTTPException(400, f'Add at least {MIN_PHOTOS} overlapping drone photos.')
        free = shutil.disk_usage(db.DATA).free / 2 ** 30
        need = MIN_FREE_GB + 1.2 * sum(p.stat().st_size for p in up.iterdir() if p.is_file()) / 2 ** 30  # WebODM's copy (resized to 2048 px after upload)
        if free < need:   # first delete the photo sets no build needs (older than an hour), then check again
            clean_uploads(3600, keep={q.photoUpload})
            free = shutil.disk_usage(db.DATA).free / 2 ** 30
        if free < need:
            raise HTTPException(400, f'Not enough free disk to build the 3D model: {free:.1f} GB free, about {need:.0f} GB needed. Free some space and run again.')
    if q.analysisId and not q.stationCsv and (ROOT / aid / 'station.csv').exists() and _meta(ROOT / aid).get('date') == q.date:
        q.stationCsv = (ROOT / aid / 'station.csv').read_text()  # a re-run (e.g. with a shade) keeps the analysis' measured weather
    if q.stationCsv:
        try:  # checked now, not after WebODM's hour of processing
            met.parse_station_csv(q.stationCsv, q.date)
        except (ValueError, KeyError) as e:
            raise HTTPException(400, f'Weather station file: {e}')
    # one run per site at a time: a second identical request follows the first; a different one waits
    running = jobs.active(aid, 'analysis') if q.analysisId else []
    if running and q.stationCsv == (running[0].get('payload') or {}).get('q', {}).get('stationCsv') \
            and _run_key(f, q) == _run_key(f, AnalysisIn(**running[0]['payload']['q'])):
        return {'jobId': running[0]['id'], 'analysisId': aid, 'joined': True}  # the same run is already going: follow it
    if running:
        raise HTTPException(409, 'This site is being simulated right now with other settings. Try again when it has finished.')
    jid = uuid.uuid4().hex[:10]
    f.mkdir(parents=True, exist_ok=True)
    if q.stationCsv:
        (f / 'station.csv').write_text(q.stationCsv)  # kept with the analysis: re-runs use the same measured weather
    elif not q.analysisId:
        (f / 'station.csv').unlink(missing_ok=True)
    if q.analysisId and (f / 'risk' / 'result.json').exists() and _meta(f).get('runKey') == _run_key(f, q):
        return {'jobId': jobs.finished('analysis', aid, {'reused': True}), 'analysisId': aid, 'reused': True}  # same inputs: saved result
    jobs.check_limit(user, 'heat')
    _save((f / 'request.json'), {'job': jid, 'request': q.model_dump()})  # lets a restarted engine resume it
    _launch(jid, aid, q, user)
    return {'jobId': jid, 'analysisId': aid}


def _webodm(say, tries: int = 60, every: float = 10) -> webodm.WebODM:
    """Log in to WebODM, waiting up to 10 minutes if it is restarting (e.g. Docker Desktop starting)."""
    for i in range(tries):
        try:
            return webodm.WebODM()
        except (httpx.TransportError, RuntimeError) as e:
            if i == tries - 1:
                raise RuntimeError(f'WebODM is not reachable ({e}). Start Docker Desktop, then run again.')
            if i == 0:
                say('webodm', 'WebODM is not running: starting it')
                _start_webodm(say)
            else:
                say('webodm', f'waiting for WebODM to start ({i * every // 60:.0f} of {tries * every // 60:.0f} min)')
            time.sleep(every)


def _start_webodm(say):
    """Photo processing switched off on this computer (to save memory): start it, as `make webodm` does. Only where
    the local WebODM copy exists (not in the cloud, where WebODM runs as its own service)."""
    import shutil
    import subprocess
    root = Path(__file__).resolve().parents[2]
    script = root / 'tools' / 'WebODM' / 'webodm.sh'
    if not script.exists() or not shutil.which('docker'):
        return
    try:
        subprocess.run(['docker', 'start', 'heatsim-nodeodm'], capture_output=True, timeout=60)
        subprocess.Popen([str(script), 'start', '--default-nodes', '0', '--port', '8080', '--detached'], cwd=script.parent,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:   # the wait loop still reports that WebODM is not reachable
        say('webodm', f'could not start WebODM: {e}')


def _launch(jid: str, aid: str, q: AnalysisIn, user: dict | None = None):
    """Queue one analysis (heatsim/jobs.py): photos first wait in the photo line (WebODM), the heat part in the heat
    line. Progress is in the shared job state, the outcome also in request.json."""
    if jobs.state(jid) and jobs.state(jid).get('stage') not in ('done', 'error'):
        return  # already queued or running (e.g. resumed by another engine copy)
    pool = 'photos' if (q.photoUpload or q.webodmTask) else 'heat'
    jobs.submit('analysis', pool, {'aid': aid, 'q': q.model_dump()}, jid=jid, analysis_id=aid, user=(user or {}).get('id'))


def _analysis_job(job: dict, say) -> dict | None:
    """Worker side of an analysis. Photo line: WebODM builds the model, outputs downloaded, material map; then the job
    moves to the heat line. Heat line: model files from the other sources, then the QGIS/UMEP heat run."""
    aid, q = job['payload']['aid'], AnalysisIn(**job['payload']['q'])
    f = ROOT / aid

    def finish(**kw):
        r = f / 'request.json'
        if r.exists():
            _save(r, {**json.loads(r.read_text()), **kw})
    try:
        f.mkdir(parents=True, exist_ok=True)
        old = _meta(f)
        rq0 = _json(f / 'request.json', {}) or {}
        if (f / 'risk' / 'result.json').exists() and 'prevMeta' not in rq0:   # a re-run: the site as it was, for Discard
            finish(prevMeta=old)
        daily_at = q.dailyAt if q.dailyAt is not None else ('05:00' if q.daily else old.get('dailyAt'))
        meta = {**old, 'id': aid, 'name': q.name, 'date': q.date, 'workAreas': q.workAreas,
                'dailyAt': None if daily_at == 'off' else daily_at}
        meta.pop('daily', None)
        if job['pool'] == 'photos':
            task = q.webodmTask
            if q.photoUpload:
                up = _upload_dir(q.photoUpload)
                photos = sorted(p for p in up.iterdir() if p.is_file() and p.name != 'gps.json' and not p.name.startswith('.'))
                pid, tid = _webodm(say).process(photos, f'{q.name} · {q.date}', progress=lambda m: say('webodm', m))
                task = {'project': pid, 'task': tid}
                meta['source'] = {'webodm': task}
                _save((f / 'analysis.json'), meta)  # before anything slow: a resume continues from here
                PHOTO_GPS.mkdir(parents=True, exist_ok=True)
                shutil.copy(up / 'gps.json', PHOTO_GPS / f'{tid}.json')
                shutil.rmtree(up)  # WebODM keeps the photos
            w = _webodm(say)
            if q.resumeFrom is not None:   # a paused build: WebODM goes on from the step it was in
                say('webodm', f'resuming the 3D model from: {webodm.STAGES.get(q.resumeFrom, q.resumeFrom or "the start")}')
                w.resume(task['project'], task['task'], q.resumeFrom or None)
            w.wait(task['project'], task['task'], progress=lambda m: say('webodm', m))  # returns at once if finished
            say('download', 'WebODM outputs')
            w.download(task['project'], task['task'], f, progress=lambda m: say('download', m))
            meta['source'] = {'webodm': task}
            say('materials', 'material map from the orthophoto')
            materials.prepare(f, [])
            _save((f / 'analysis.json'), meta)
            return {'next': 'heat', 'payload': {'q': {**q.model_dump(), 'photoUpload': None, 'webodmTask': None}}}
        if q.modelUpload:
            up = _upload_dir(q.modelUpload)
            for n in ('dsm.tif', 'ortho.tif', 'dtm.tif'):
                if (up / n).exists():
                    shutil.move(up / n, f / n)
            shutil.rmtree(up)
            if not (f / 'dtm.tif').exists():
                say('materials', 'ground estimated from the surface model (no terrain model given)')
                outputs.estimate_dtm(f)
            meta['source'] = {'upload': 'drone software export'}
        elif q.fromSite:
            src = ROOT / q.fromSite
            for n in SITE_FILES:  # the site's model, linked (no copy): only the heat part runs again
                if (src / n).exists() and not (f / n).exists():
                    try:
                        (f / n).hardlink_to(src / n)
                    except OSError:
                        shutil.copy(src / n, f / n)
            meta['source'] = {**_meta(src).get('source', {}), 'site': q.fromSite}
        elif q.modelId:
            src = db.approved_dir(q.modelId)
            for n in ('dsm.tif', 'dtm.tif', 'ortho.tif', 'model.zip'):
                if (src / n).exists():
                    shutil.copy(src / n, f / n)
            meta['source'] = {'model': q.modelId}
        if q.modelId or q.modelUpload or not (f / 'materials.tif').exists():
            say('materials', 'material map from the orthophoto')
            materials.prepare(f, [])
        _save((f / 'analysis.json'), meta)
        # automatic quality check of the twin (engine/twinval/quality.py): only a critical problem stops the heat run
        say('materials', 'checking the digital twin')
        from twinval import quality
        qc = quality.assess(f)
        quality.save(f, qc)
        crit = [i for i in qc['items'] if i['critical']]
        if crit:
            raise RuntimeError(crit[0]['text'])
        from pipeline import run
        if q.twinOnly and not (f / 'risk' / 'result.json').exists():   # the digital twin only: no heat yet
            run.prepare(f, q.boundary, q.date, q.stationCsv, progress=say)
            _save((f / 'analysis.json'), {**_meta(f), 'heatPending': True})
            if job['pool'] == 'photos' and job.get('startedAt'):
                _log_build(_photo_count(f), time.time() - job['startedAt'])
            finish(done=True)
            return None
        t0 = time.monotonic()
        _snapshot(f)   # a re-run overwrites the maps as it goes: keep the previous ones until it has finished
        run.run(f, q.boundary, q.date, q.stationCsv, q.workAreas, progress=say)
        shutil.rmtree(f / '.prev', ignore_errors=True)
        m_ = _meta(f)
        m_.pop('heatPending', None)
        _save((f / 'analysis.json'), m_)
        # how long the heat part took: the estimate shown for this site's morning run
        _save((f / 'analysis.json'), {**_meta(f), 'heatSeconds': round(time.monotonic() - t0), 'runKey': _run_key(f, q),
                                                     'lastRun': clock.now().isoformat(timespec='minutes')})
        finish(done=True)
        return None
    except Exception as e:  # reported to the dashboard by the worker
        from . import jobs as _jobs
        if isinstance(e, _jobs.Cancelled):   # stopped by a person: stop WebODM's work on it too
            rq = _json(f / 'request.json', {}) or {}
            pause = rq.get('stopMode') == 'pause'
            finish(error='stopped', paused=pause, pausedPercent=job_percent((_jobs.state(job['id']) or {}).get('stage', ''), (_jobs.state(job['id']) or {}).get('detail', ''), job['pool'] == 'photos') if pause else None)
            src = (_meta(f).get('source') or {}).get('webodm')
            if src and job['pool'] == 'photos':
                try:
                    w = webodm.WebODM()
                    w._post(f"/api/projects/{src['project']}/tasks/{src['task']}/cancel/")
                except Exception:
                    pass
            if not pause:
                _discard_run(aid)
        else:
            finish(error=str(e))
        raise


HEAT_MODEL_VERSION = 4   # 2: each material's own SOLWEIG values (heatsim/materials.solweig_classes); 3: re-runs keep the site's last settings; 4: tall green objects solid, wind at globe height. A new version re-runs instead of reusing


def _run_key(f: Path, q: AnalysisIn) -> str:
    """What a heat run depends on: same key = same result, so a repeat request reuses the saved result."""
    import hashlib
    # only what the heat run reads: where the model came from is covered by the model files, the weather by station.csv
    parts = [json.dumps({k: q.model_dump()[k] for k in ('boundary', 'date', 'workAreas')}, sort_keys=True),
             json.dumps(_meta(f).get('simSettings'), sort_keys=True, default=str), f'model:{HEAT_MODEL_VERSION}']
    for n in ('dsm.tif', 'dtm.tif', 'materials.tif'):
        p = f / n
        parts.append(f'{n}:{p.stat().st_size}:{int(p.stat().st_mtime)}' if p.exists() else f'{n}:-')
    st = f / 'station.csv'
    parts.append(hashlib.sha256(st.read_bytes()).hexdigest() if st.exists() else 'station:-')
    return hashlib.sha256('|'.join(parts).encode()).hexdigest()[:20]


jobs.register('analysis', _analysis_job)


DEFAULT_HEAT_S = 180  # heat part of a run (QGIS/UMEP + SOLWEIG + risk) when nothing was measured yet


def _heat_seconds(f: Path) -> int | None:
    """Measured length of a site's last heat run; older analyses: from when analysis.json was last written before the
    run until the result (only when that looks like one run)."""
    m = _meta(f)
    if m.get('heatSeconds'):
        return int(m['heatSeconds'])
    a, r = f / 'analysis.json', f / 'risk' / 'result.json'
    if a.exists() and r.exists():
        d = r.stat().st_mtime - a.stat().st_mtime
        if 30 <= d <= 3600:
            return int(d)
    return None


@router.get('/run-estimate')
def run_estimate(site: str | None = None):
    """How long a morning (heat-only) run takes: this site's last run, else the median of the other sites here."""
    if site:
        s = _heat_seconds(_folder(site))
        if s:
            return {'seconds': s, 'basis': 'this site'}
    other = sorted(x for x in (_heat_seconds(p.parent) for p in ROOT.glob('*/analysis.json')) if x) if ROOT.exists() else []
    if other:
        return {'seconds': other[len(other) // 2], 'basis': 'other sites'}
    return {'seconds': DEFAULT_HEAT_S, 'basis': 'default'}


class DailyIn(BaseModel):
    at: str | None = Field(None, pattern=r'^([01]\d|2[0-3]):[0-5]\d$')  # None = no morning run


@router.put('/analyses/{aid}/daily')
def set_daily(aid: str, d: DailyIn):
    """Switch this site's morning run on (at HH:MM, engine local time) or off."""
    f = _folder(aid)
    m = _meta(f)
    if not m.get('heatSeconds') and _heat_seconds(f):
        m['heatSeconds'] = _heat_seconds(f)
    m['dailyAt'] = d.at
    m.pop('daily', None)
    _save((f / 'analysis.json'), m)
    return {'dailyAt': d.at, **run_estimate(aid)}


def _due(m: dict, now) -> bool:
    at = m.get('dailyAt') or ('05:00' if m.get('daily') else None)  # older sites marked "daily": the default time
    return bool(at) and now.strftime('%H:%M') >= at and m.get('dailyDone') != now.date().isoformat()


# ---------------------------------------------------------------- live weather stations of a site
# A site can have several stations (e.g. one at each end): each has its own name and device key and streams its
# readings over a WebSocket (or posts them over HTTP). The site's weather for the heat model is the average of the
# stations marked "use"; when they differ by more than DISAGREE_C in an hour the dashboard warns (a sensor in the sun or
# near a hot wall reads high). stations.json = {"hourly": bool, "stations": [{id, name, hash, created, use}]}.

STATION_KEEP_D = 7    # days of readings kept (today's analysis and its hourly updates need today only)
DISAGREE_C = 2.0      # stations further apart than this in an hour's air temperature: a warning
FRESH_MIN = 30        # a station's last reading counts as "now" for this long
_subs: dict[str, set] = {}  # site -> dashboard live feeds (event loop, queue)


class StationReading(BaseModel):
    time: str
    ta: float = Field(..., gt=-40, lt=60)              # air temperature °C
    rh: float = Field(..., ge=0, le=100)               # relative humidity %
    ghi: float | None = Field(None, ge=0, le=1500)     # global solar radiation W/m² (if the station measures it)
    ws: float | None = Field(None, ge=0, le=60)        # wind speed m/s
    tg: float | None = Field(None, gt=-40, lt=100)     # black-globe temperature °C (150 mm globe), optional: checks radiant heat


class StationBatch(BaseModel):
    readings: list[StationReading] = Field(..., max_length=5000)


class MeasuredRow(StationReading):
    """A logger record (heatsim/campbell.py): air temperature or humidity may be missing (e.g. recorded only as a
    maximum), and loggers add direct/diffuse radiation, battery voltage, maxima and their record number."""
    ta: float | None = Field(None, gt=-40, lt=60)
    rh: float | None = Field(None, ge=0, le=100)
    dif: float | None = Field(None, ge=0, le=1000)      # diffuse horizontal radiation W/m²
    dni: float | None = Field(None, ge=0, le=1200)      # direct normal radiation W/m²
    batt: float | None = Field(None, ge=0, le=30)       # logger battery V (maintenance only)
    ta_max: float | None = None                          # recorded only as a maximum: shown, not used for heat
    rh_max: float | None = None
    ws_max: float | None = None
    ghi_max: float | None = None
    rec: int | None = None                               # the logger's record number


STATION_COLS = ['time', 'ta', 'rh', 'ghi', 'ws', 'tg', 'dif', 'dni', 'batt', 'ta_max', 'rh_max', 'ws_max', 'ghi_max', 'rec']
HEAT_COLS = ['ta', 'rh', 'ghi', 'ws', 'dif', 'dni']      # what the heat model takes from stations (hourly means)


def _stations(f: Path) -> dict:
    p = f / 'stations.json'
    if p.exists():
        return json.loads(p.read_text())
    old = f / 'station_key.json'  # one station, before several were possible
    if old.exists():
        o = json.loads(old.read_text())
        st = {'hourly': o.get('hourly', True), 'stations': [{'id': 's1', 'name': 'Station 1', 'hash': o['hash'], 'created': o['created'], 'use': True}]}
        raw = f / 'station_live.csv'
        if raw.exists():
            d = pd.read_csv(raw)
            if 'station' not in d:
                d.insert(0, 'station', 's1')
                d.to_csv(raw, index=False)
        _save(p, st)
        old.unlink()
        return st
    return {'hourly': True, 'stations': []}


def _save_stations(f: Path, st: dict):
    _save((f / 'stations.json'), st)


def _station(f: Path, sid: str) -> dict:
    s = next((x for x in _stations(f)['stations'] if x['id'] == sid), None)
    if s is None:
        raise HTTPException(404, 'No such weather station on this site.')
    return s


def _station_auth(f: Path, sid: str, key: str | None) -> dict:
    import hmac
    s = _station(f, sid)
    if not key or not s.get('hash') or not hmac.compare_digest(_key_hash(key), s['hash']):
        raise HTTPException(401, 'Wrong or missing device key.')
    return s


def _broadcast(aid: str, msg: dict):
    for loop, q in list(_subs.get(aid, ())):
        loop.call_soon_threadsafe(q.put_nowait, msg)


def _store_readings(f: Path, sid: str, readings: list[StationReading], via: str = 'http') -> int:
    """Keep a station's readings (with when and how they arrived, for the log) and push them to the dashboards."""
    rows = pd.DataFrame([r.model_dump() for r in readings]).reindex(columns=STATION_COLS)
    if pd.to_datetime(rows.time, errors='coerce', format='ISO8601').isna().any():
        raise ValueError('Every reading needs an ISO 8601 time, e.g. 2026-11-02T10:05:00.')
    received = clock.now().isoformat(timespec='seconds')
    rows.insert(0, 'station', sid)
    rows['received'], rows['via'] = received, via
    raw = f / 'station_live.csv'
    with _live_lock.setdefault(f.name + ':station', threading.Lock()):
        old = pd.read_csv(raw) if raw.exists() else rows.iloc[:0]
        n0 = len(old)
        d = pd.concat([old, rows]).drop_duplicates(['station', 'time'], keep='last')
        t = pd.to_datetime(d.time, format='ISO8601')
        keep = t >= clock.now() - pd.Timedelta(days=STATION_KEEP_D)
        if (~keep).any():   # older readings are kept in monthly archive files, not deleted
            arch = f / 'station_archive'
            arch.mkdir(exist_ok=True)
            for month, g in d[~keep].groupby(t[~keep].dt.strftime('%Y-%m')):
                ap = arch / f'{month}.csv'
                g = pd.concat([pd.read_csv(ap), g]).drop_duplicates(['station', 'time'], keep='last') if ap.exists() else g
                g.sort_values(['time', 'station']).to_csv(ap, index=False)
        d[keep].sort_values(['time', 'station']).to_csv(raw, index=False)
        added = len(d[keep]) - min(n0, len(d[keep]))
    clean = lambda v: None if pd.isna(v) else round(float(v), 1)
    if pd.to_datetime(rows.time, format='ISO8601').max() >= clock.now() - pd.Timedelta(minutes=60):
        _schedule_now(f)  # a fresh measurement: simulate the site again for it
    _broadcast(f.name, {'type': 'readings', 'station': sid, 'received': received, 'via': via,
                        'rows': [{'time': r.time, **{c: clean(getattr(r, c)) for c in STATION_COLS[1:-1]}} for r in rows.tail(50).itertuples()]})
    return max(added, 0) if via in ('cr1000x', 'loggernet') else len(rows)   # loggers: new readings only (duplicates are normal after an outage)


@router.get('/analyses/{aid}/stations/log')
def stations_log(aid: str, limit: int = 100):
    """The latest readings of the site's stations, newest first: measured, received, how, values."""
    f = _folder(aid)
    raw = f / 'station_live.csv'
    if not raw.exists():
        return []
    names = {s['id']: s['name'] for s in _stations(f)['stations']}
    d = pd.read_csv(raw)
    d = d[d.station.isin(names)].sort_values(['time', 'station'], ascending=False).head(max(1, min(limit, 500)))
    val = lambda v: None if pd.isna(v) else round(float(v), 1)
    txt = lambda v: None if pd.isna(v) else str(v)
    return [{'station': r.station, 'name': names[r.station], 'time': r.time, 'received': txt(getattr(r, 'received', None)),
             'via': txt(getattr(r, 'via', None)), **{c: val(getattr(r, c, None)) for c in ('ta', 'rh', 'ghi', 'ws', 'tg')}} for r in d.itertuples()]


def _hourly(d: pd.DataFrame) -> pd.DataFrame:
    """Readings -> hourly means per station, labelled by the hour they end (10:10..11:00 -> 11:00)."""
    t = pd.to_datetime(d.time, format='ISO8601')
    d = d.assign(hour=t.dt.ceil('h'))
    return d.reindex(columns=[*d.columns, *[c for c in HEAT_COLS if c not in d.columns]]).groupby(['hour', 'station'])[HEAT_COLS].mean().reset_index()


def _used_readings(f: Path) -> pd.DataFrame | None:
    raw = f / 'station_live.csv'
    used = {s['id'] for s in _stations(f)['stations'] if s.get('use', True)}
    if not used or not raw.exists():
        return None
    d = pd.read_csv(raw)
    d = d[d.station.isin(used)].reindex(columns=['station', *STATION_COLS, *[c for c in d.columns if c not in STATION_COLS and c != 'station']])
    return d if len(d) else None


@router.get('/analyses/{aid}/stations')
def stations_status(aid: str):
    """Each station's latest reading, the site's weather now (average of the stations in use) and disagreements."""
    f = _folder(aid)
    st = _stations(f)
    raw = f / 'station_live.csv'
    d = pd.read_csv(raw) if raw.exists() else pd.DataFrame(columns=['station', 'time', 'ta', 'rh', 'ghi', 'ws'])
    now = clock.now()
    val = lambda r, c: None if pd.isna(r[c]) else round(float(r[c]), 1)
    out = []
    for s in st['stations']:
        x = d[d.station == s['id']]
        last = None
        if len(x):
            r = x.iloc[-1]
            last = {'time': str(r.time), **{c: val(r, c) for c in ('ta', 'rh', 'ghi', 'ws')}}
        row = {'id': s['id'], 'name': s['name'], 'use': s.get('use', True), 'since': s['created'], 'readings': len(x), 'last': last,
               'source': s.get('source'), 'ref': s.get('ref')}
        if s.get('source') == 'cr1000x' or s.get('format') == 'toa5':   # a data logger: what each value is, connection health
            if len(x):
                r = x.iloc[-1]
                last['extra'] = {c: val(r, c) for c in ('dif', 'dni', 'batt', 'tg', 'ta_max', 'rh_max', 'ws_max', 'ghi_max') if c in x.columns}
            row['logger'] = {**{k: s.get(k) for k in ('url', 'table', 'everyS', 'intervalS', 'model', 'os', 'program', 'lastOk', 'lastTry',
                                                         'lastError', 'failures', 'paused', 'allowMax', 'mapNotes', 'utcOffset', 'format', 'clockProblem')},
                             'map': {v: {k: m[k] for k in ('field', 'units', 'kind', 'forHeat')} for v, m in (s.get('map') or {}).items()},
                             **_logger_state(s, last['time'] if last else None)}
        out.append(row)
    fresh = [o for o in out if o['use'] and o['last'] and now - pd.Timestamp(o['last']['time']) <= pd.Timedelta(minutes=FRESH_MIN)]
    site = None
    if fresh:
        site = {c: (round(float(np.mean(v)), 1) if (v := [o['last'][c] for o in fresh if o['last'][c] is not None]) else None)
                for c in ('ta', 'rh', 'ghi', 'ws')}
        site['stations'] = len(fresh)
    warnings = []
    u = _used_readings(f)
    if u is not None:
        h = _hourly(u[pd.to_datetime(u.time, format='ISO8601').dt.date == now.date()])
        for hour, g in h.groupby('hour'):
            if len(g) > 1 and g.ta.max() - g.ta.min() > DISAGREE_C:
                hi, lo = g.loc[g.ta.idxmax()], g.loc[g.ta.idxmin()]
                names = {s['id']: s['name'] for s in st['stations']}
                warnings.append({'hour': hour.strftime('%H:%M'), 'spreadC': round(float(g.ta.max() - g.ta.min()), 1),
                                 'warmer': names.get(hi.station, hi.station), 'cooler': names.get(lo.station, lo.station)})
    return {'hourly': st.get('hourly', True), 'liveEveryMin': st.get('liveEveryMin') or LIVE_EVERY_MIN, 'stations': out, 'site': site, 'warnings': warnings[-1:], 'warningHours': len(warnings),
            'disagreeC': DISAGREE_C}


class StationIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)


@router.post('/analyses/{aid}/stations')
def add_station(aid: str, s: StationIn):
    """Add a station: its device key is shown once (only its hash is kept)."""
    f = _folder(aid)
    st = _stations(f)
    n = 1 + max([int(x['id'][1:]) for x in st['stations'] if x['id'][1:].isdigit()] or [0])
    key = _short_code()
    st['stations'].append({'id': f's{n}', 'name': s.name.strip(), 'hash': _key_hash(key),
                           'created': clock.now().isoformat(timespec='seconds'), 'use': True})
    _save_stations(f, st)
    return {'id': f's{n}', **_station_access(aid, f's{n}', key)}


def _short_code() -> str:
    """The station's secret, short enough to type into a station platform: 10 letters/digits without look-alikes (~50 bits)."""
    import secrets
    return ''.join(secrets.choice('ABCDEFGHJKMNPQRSTUVWXYZ23456789') for _ in range(10))


def public_url() -> str | None:
    """The internet address of the station gateway (HEATSIM_PUBLIC_URL, or the file data/public_url written by
    tools/station_link.sh when it opens a tunnel); None = this computer only."""
    u = os.environ.get('HEATSIM_PUBLIC_URL') or ((db.DATA / 'public_url').read_text().strip() if (db.DATA / 'public_url').exists() else '')
    return u.rstrip('/') or None


def _station_access(aid: str, sid: str, key: str) -> dict:
    """What the device needs: one short link (/s/<code>) that takes POST, GET with query values, or a WebSocket."""
    pub = public_url()
    return {'key': key, 'link': f'/s/{key}', 'url': f'{pub}/s/{key}' if pub else None}


@router.get('/public-url')
def get_public_url():
    return {'url': public_url()}


@router.post('/analyses/{aid}/stations/{sid}/key')
def station_new_key(aid: str, sid: str):
    f = _folder(aid)
    st = _stations(f)
    _station(f, sid)
    key = _short_code()
    for x in st['stations']:
        if x['id'] == sid:
            x['hash'] = _key_hash(key)
    _save_stations(f, st)
    return {'id': sid, **_station_access(aid, sid, key)}


class StationEdit(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=60)
    use: bool | None = None


@router.put('/analyses/{aid}/stations/{sid}')
def edit_station(aid: str, sid: str, e: StationEdit):
    f = _folder(aid)
    st = _stations(f)
    _station(f, sid)
    for x in st['stations']:
        if x['id'] == sid:
            if e.name is not None:
                x['name'] = e.name.strip()
            if e.use is not None:
                x['use'] = e.use
    _save_stations(f, st)
    return stations_status(aid)


class StationsSettings(BaseModel):
    hourly: bool | None = None
    liveEveryMin: int | None = Field(None, ge=5, le=60)   # live heat map: at most every N minutes (5-60)


@router.put('/analyses/{aid}/stations')
def stations_settings(aid: str, s: StationsSettings):
    """Whether today's analysis is updated every hour of the shift with the stations' measurements."""
    f = _folder(aid)
    st = _stations(f)
    if s.hourly is not None:
        st['hourly'] = s.hourly
    if s.liveEveryMin is not None:
        st['liveEveryMin'] = s.liveEveryMin
    _save_stations(f, st)
    return stations_status(aid)


@router.delete('/analyses/{aid}/stations/{sid}')
def remove_station(aid: str, sid: str):
    """Remove a station and delete its readings."""
    f = _folder(aid)
    st = _stations(f)
    _station(f, sid)
    st['stations'] = [x for x in st['stations'] if x['id'] != sid]
    _save_stations(f, st)
    sec = _secrets(f)
    if sid in sec:   # a logger's login goes with it
        sec.pop(sid)
        _save_secrets(f, sec)
    (f / f'station_{sid}_events.jsonl').unlink(missing_ok=True)
    raw = f / 'station_live.csv'
    if raw.exists():
        d = pd.read_csv(raw)
        d[d.station != sid].to_csv(raw, index=False)
    return stations_status(aid)


@router.post('/analyses/{aid}/stations/{sid}/readings', status_code=202)
def station_readings(aid: str, sid: str, batch: StationBatch, x_device_key: str | None = Header(None)):
    """Readings posted over HTTP (a logger uploading every few minutes) instead of the WebSocket stream."""
    f = _folder(aid)
    _station_auth(f, sid, x_device_key)
    try:
        return {'accepted': _store_readings(f, sid, batch.readings, 'http')}
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.websocket('/analyses/{aid}/stations/{sid}/stream')
async def station_stream(ws: WebSocket, aid: str, sid: str):
    """A station streams its readings: authenticate with the X-Device-Key header or a first message {"key": ...},
    then send {"time", "ta", "rh", "ghi"?, "ws"?, "tg"?} (or {"readings": [...]}) as often as measured; each is acknowledged."""
    from starlette.concurrency import run_in_threadpool
    await ws.accept()
    try:
        f = _folder(aid)
        key = ws.headers.get('x-device-key') or (await ws.receive_json()).get('key')
        s = _station_auth(f, sid, key)
    except HTTPException as e:
        await ws.send_json({'error': e.detail})
        await ws.close(code=4401 if e.status_code == 401 else 4404)
        return
    await ws.send_json({'ok': True, 'station': s['name']})
    try:
        while True:
            msg = await ws.receive_json()
            try:
                rows = [StationReading(**r) for r in (msg['readings'] if 'readings' in msg else [msg])]
                await ws.send_json({'accepted': await run_in_threadpool(_store_readings, f, sid, rows, 'websocket')})
            except (ValueError, TypeError, KeyError) as e:
                await ws.send_json({'error': f'Reading not accepted: {e}'})
    except WebSocketDisconnect:
        pass


@router.websocket('/analyses/{aid}/stations/live')
async def stations_live(ws: WebSocket, aid: str):
    """The dashboard's live feed: each new station reading as it arrives (read-only)."""
    import asyncio
    await ws.accept()
    q: asyncio.Queue = asyncio.Queue()
    entry = (asyncio.get_running_loop(), q)
    _subs.setdefault(aid, set()).add(entry)
    recv = asyncio.ensure_future(ws.receive())   # ends when the browser leaves or the engine stops: a feed never holds a restart
    try:
        while True:
            get = asyncio.ensure_future(q.get())
            done, _ = await asyncio.wait({get, recv}, return_when=asyncio.FIRST_COMPLETED)
            if get in done:
                await ws.send_json(get.result())
            else:
                get.cancel()
            if recv in done:
                if recv.result().get('type') == 'websocket.disconnect':
                    break
                recv = asyncio.ensure_future(ws.receive())   # the dashboard sends nothing; ignore anything it does
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        recv.cancel()
        _subs.get(aid, set()).discard(entry)


def _by_code(code: str) -> tuple[Path, str]:
    """The site and station a short code belongs to (only the hashes are stored)."""
    h = _key_hash(code.strip().upper())
    for p in ROOT.glob('*/stations.json') if ROOT.exists() else []:
        for x in json.loads(p.read_text())['stations']:
            if x['hash'] == h:
                return p.parent, x['id']
    raise HTTPException(404, 'Unknown station link.')


F2C = lambda f: (f - 32) * 5 / 9
ALIASES = {  # what station platforms send -> (field, conversion)
    'ta': ('ta', None), 'temperature': ('ta', None), 'temp': ('ta', None), 'temp_c': ('ta', None), 'air_temperature': ('ta', None),
    'tempf': ('ta', F2C), 'temp_f': ('ta', F2C),
    'rh': ('rh', None), 'humidity': ('rh', None), 'hum': ('rh', None), 'relative_humidity': ('rh', None),
    'ghi': ('ghi', None), 'solarradiation': ('ghi', None), 'solar_radiation': ('ghi', None), 'radiation': ('ghi', None), 'solar': ('ghi', None),
    'ws': ('ws', None), 'wind': ('ws', None), 'wind_speed': ('ws', None), 'windspeed': ('ws', None), 'windspeed_ms': ('ws', None),
    'windspeedmph': ('ws', lambda v: v * 0.44704), 'windspeed_kmh': ('ws', lambda v: v / 3.6), 'windspeedkmh': ('ws', lambda v: v / 3.6),
}


def _normalize(d: dict) -> StationReading:
    """One reading from the names and units stations use (JSON, or Weather Underground / Ecowitt "custom server" fields);
    no time = now; dateutc (UTC) is turned into the site's local time."""
    out, low = {}, {str(k).strip().lower(): v for k, v in d.items()}
    for k, v in low.items():
        if k in ALIASES and v not in (None, ''):
            field, conv = ALIASES[k]
            out[field] = conv(float(v)) if conv else float(v)
    t = low.get('time') or low.get('timestamp')
    if t is None and low.get('dateutc') not in (None, '', 'now'):
        t = pd.Timestamp(str(low['dateutc']).replace('+', ' '), tz='UTC').tz_convert(_local_tz()).tz_localize(None).isoformat()
    elif isinstance(t, (int, float)) or (isinstance(t, str) and t.isdigit()):
        t = pd.Timestamp(int(t), unit='s', tz='UTC').tz_convert(_local_tz()).tz_localize(None).isoformat()
    out['time'] = str(t) if t else clock.now().isoformat(timespec='seconds')
    return StationReading(**out)


def _from_link(code: str, payload: dict) -> dict:
    f, sid = _by_code(code)
    try:
        rows = [_normalize(r) for r in (payload['readings'] if isinstance(payload.get('readings'), list) else [payload])]
        return {'accepted': _store_readings(f, sid, rows, 'link')}
    except (ValueError, TypeError) as e:
        raise HTTPException(400, f'Reading not accepted: {e}. Send at least air temperature and humidity.')


@router.post('/s/{code}', status_code=202)
async def link_post(code: str, request: Request):
    """The station's short link: POST JSON ({"ta":…,"rh":…} or {"readings": […]}) or a form (custom-server uploads)."""
    from starlette.concurrency import run_in_threadpool
    ctype = request.headers.get('content-type', '')
    if 'csv' in ctype or 'text/plain' in ctype:   # a LoggerNet data file (TOA5) from tools/stations/toa5_push.py
        return await run_in_threadpool(_from_toa5, code, (await request.body()).decode('utf-8', 'replace'))
    payload = await request.json() if 'json' in ctype else dict(await request.form()) if ctype else dict(request.query_params)
    return await run_in_threadpool(_from_link, code, {**dict(request.query_params), **payload})


@router.get('/s/{code}')
def link_get(code: str, request: Request):
    """The same link with the values in the address (Weather Underground protocol: ?tempf=…&humidity=…&dateutc=now)."""
    q = dict(request.query_params)
    if not set(q) & set(ALIASES):
        _by_code(code)
        return {'ok': True, 'note': 'Station link works. Send readings to it.'}
    return _from_link(code, q)


@router.websocket('/s/{code}')
async def link_stream(ws: WebSocket, code: str):
    """The same link as a WebSocket: one JSON reading per message, each acknowledged."""
    from starlette.concurrency import run_in_threadpool
    await ws.accept()
    try:
        f, sid = _by_code(code)
    except HTTPException as e:
        await ws.send_json({'error': e.detail})
        await ws.close(code=4404)
        return
    await ws.send_json({'ok': True})
    try:
        while True:
            msg = await ws.receive_json()
            try:
                rows = [_normalize(r) for r in (msg['readings'] if isinstance(msg.get('readings'), list) else [msg])]
                await ws.send_json({'accepted': await run_in_threadpool(_store_readings, f, sid, rows, 'websocket')})
            except (ValueError, TypeError) as e:
                await ws.send_json({'error': f'Reading not accepted: {e}'})
    except WebSocketDisconnect:
        pass


# ---------------------------------------------------------------- public live stations (testing without hardware)
# MeteoSwiss open data: every SwissMetNet station's 10-min values of today, free and without a key. The engine fetches
# new readings every PUBLIC_EVERY_S and stores them like a station of the site (live feed, morning run, hourly updates).

MS_BASE = 'https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn'
PUBLIC_EVERY_S = 300
_ms_meta: dict = {'at': 0.0, 'rows': []}


def _meteoswiss_list() -> list[dict]:
    """All MeteoSwiss automatic stations (code, name, position), cached for a day."""
    if time.time() - _ms_meta['at'] > 86400 or not _ms_meta['rows']:
        raw = httpx.get(f'{MS_BASE}/ogd-smn_meta_stations.csv', timeout=30).content
        text = raw.decode('utf-8') if raw.startswith(b'\xef\xbb\xbf') or b'\xc3' in raw else raw.decode('latin-1')
        d = pd.read_csv(io.StringIO(text.lstrip('\ufeff')), sep=';')
        _ms_meta.update(at=time.time(), rows=[{'ref': r.station_abbr, 'name': r.station_name, 'lat': r.station_coordinates_wgs84_lat,
                                               'lon': r.station_coordinates_wgs84_lon} for r in d.itertuples()])
    return _ms_meta['rows']


METAR = 'https://aviationweather.gov/api/data'   # airport weather reports (NOAA Aviation Weather Center), worldwide, no key
NEAR_KM = 60


def _km(lat1, lon1, lat2, lon2) -> float:
    return float(6371 * 2 * np.arcsin(np.sqrt(np.sin(np.radians(lat2 - lat1) / 2) ** 2 + np.cos(np.radians(lat1)) *
                                         np.cos(np.radians(lat2)) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)))


def _metar_near(lat: float, lon: float) -> list[dict]:
    """Airports with hourly weather reports (METAR) near a place: air temperature, dew point (-> humidity) and wind
    at 10 m. No sunlight: that stays the forecast's."""
    d = NEAR_KM / 111.0
    dx = d / max(np.cos(np.radians(lat)), 0.2)
    r = httpx.get(f'{METAR}/stationinfo', params={'bbox': f'{lat - d:.2f},{lon - dx:.2f},{lat + d:.2f},{lon + dx:.2f}', 'format': 'json'}, timeout=20)
    r.raise_for_status()
    seen, out = set(), []
    for x in sorted(r.json() or [], key=lambda x: (not x.get('iataId'), not x.get('wmoId'))):   # one per airport
        if 'METAR' not in (x.get('siteType') or []) or not x.get('icaoId'):
            continue
        key = (round(x['lat'], 3), round(x['lon'], 3))
        if key in seen:
            continue
        seen.add(key)
        out.append({'source': 'metar', 'ref': x['icaoId'], 'name': f"{x.get('site') or x['icaoId']} (airport)", 'km': round(_km(lat, lon, x['lat'], x['lon']), 1),
                    'measures': ['ta', 'rh', 'ws']})
    return [o for o in out if o['km'] <= NEAR_KM]


@router.get('/stations/public/near')
def public_near(lat: float, lon: float):
    """Open stations measuring near a place, closest first: MeteoSwiss (Switzerland: air, humidity, sun, wind) and airport
    weather reports worldwide (air, humidity, wind). Each answer source that fails is skipped, not an error."""
    out = []
    try:
        out += [{'source': 'meteoswiss', 'ref': r['ref'], 'name': r['name'], 'km': round(_km(lat, lon, r['lat'], r['lon']), 1),
                 'measures': ['ta', 'rh', 'ghi', 'ws']} for r in _meteoswiss_list()]
    except Exception:
        pass
    try:
        out += _metar_near(lat, lon)
    except Exception:
        pass
    return sorted([o for o in out if o['km'] <= NEAR_KM], key=lambda o: o['km'])[:5]


def _public_hours(source: str, ref: str) -> pd.DataFrame:
    """Recent readings of an open station (UTC): columns time, ta, rh, ws, ghi (NaN where not measured)."""
    if source == 'metar':
        r = httpx.get(f'{METAR}/metar', params={'ids': ref, 'format': 'json', 'hours': 48}, timeout=30)
        r.raise_for_status()
        rows = []
        for x in r.json() or []:
            try:
                ta, td = float(x['temp']), float(x['dewp'])
            except (TypeError, ValueError, KeyError):
                continue
            rh = 100 * float(np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * ta / (243.04 + ta)))
            ws = float(x['wspd']) * 0.514444 if isinstance(x.get('wspd'), (int, float)) else np.nan
            rows.append({'time': pd.Timestamp(int(x['obsTime']), unit='s'), 'ta': ta, 'rh': min(max(rh, 1.0), 100.0), 'ws': ws, 'ghi': np.nan})
        return pd.DataFrame(rows, columns=['time', 'ta', 'rh', 'ws', 'ghi'])
    r = httpx.get(f"{MS_BASE}/{ref.lower()}/ogd-smn_{ref.lower()}_t_now.csv", timeout=30)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), sep=';')
    t = pd.to_datetime(d.reference_timestamp, format='%d.%m.%Y %H:%M', utc=True).dt.tz_localize(None)
    return pd.DataFrame({'time': t, 'ta': d.tre200s0, 'rh': d.ure200s0, 'ws': d.fu3010z0 / 3.6, 'ghi': d.gre000z0})


@router.get('/stations/public/hours')
def public_hours(source: Literal['meteoswiss', 'metar'], ref: str, date: str, utcOffset: float = 0):
    """An open station's measured hourly means for one local day (hours ending at the label, as the forecast), to show
    next to the forecast before the build. Only the hours it has measured so far."""
    if not re.fullmatch(r'[A-Z0-9]{2,5}', ref) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', date):
        raise HTTPException(400, 'Bad station or day.')
    try:
        d = _public_hours(source, ref)
    except Exception as e:
        raise HTTPException(502, f'The station service did not answer ({e.__class__.__name__}).')
    if not len(d):
        return {'hours': []}
    d = d.assign(time=d.time + pd.Timedelta(hours=utcOffset))   # station UTC -> the site's local time
    d = d[d.time.dt.strftime('%Y-%m-%d') == date]
    h = d.assign(hour=d.time.dt.ceil('h')).groupby('hour')[['ta', 'rh', 'ws', 'ghi']].mean()
    val = lambda v: None if pd.isna(v) else round(float(v), 1)
    return {'hours': [{'time': i.strftime('%Y-%m-%dT%H:00'), **{k: val(r[k]) for k in ('ta', 'rh', 'ws', 'ghi')}} for i, r in h.iterrows()]}


@router.get('/analyses/{aid}/public-stations')
def public_stations(aid: str):
    """The public live stations nearest the site (MeteoSwiss), closest first."""
    from shapely.geometry import shape
    f = _folder(aid)
    b = json.loads((f / 'boundary.geojson').read_text())
    c = shape(b.get('geometry', b)).centroid
    try:
        rows = _meteoswiss_list()
    except httpx.HTTPError as e:
        raise HTTPException(503, f'MeteoSwiss is not reachable ({e}).')
    km = lambda r: 6371 * 2 * np.arcsin(np.sqrt(np.sin(np.radians(r['lat'] - c.y) / 2) ** 2 + np.cos(np.radians(c.y)) *
                                              np.cos(np.radians(r['lat'])) * np.sin(np.radians(r['lon'] - c.x) / 2) ** 2))
    near = sorted(({**r, 'km': round(float(km(r)), 1)} for r in rows), key=lambda r: r['km'])[:6]
    return [{'source': 'meteoswiss', 'ref': r['ref'], 'name': r['name'], 'km': r['km']} for r in near]


class PublicStationIn(BaseModel):
    source: Literal['meteoswiss', 'metar'] = 'meteoswiss'
    ref: str = Field(..., pattern=r'^[A-Z0-9]{2,5}$')
    name: str = Field(..., min_length=1, max_length=60)


@router.post('/analyses/{aid}/stations/public')
def add_public_station(aid: str, p: PublicStationIn):
    """Connect a public live station to the site (to test without hardware); its readings start at once."""
    f = _folder(aid)
    st = _stations(f)
    if any(x.get('source') == p.source and x.get('ref') == p.ref for x in st['stations']):
        raise HTTPException(400, f'{p.name} is already connected.')
    n = 1 + max([int(x['id'][1:]) for x in st['stations'] if x['id'][1:].isdigit()] or [0])
    st['stations'].append({'id': f's{n}', 'name': p.name, 'source': p.source, 'ref': p.ref, 'hash': None,
                           'created': clock.now().isoformat(timespec='seconds'), 'use': True})
    _save_stations(f, st)
    try:
        _pull_public(f, st['stations'][-1])
    except Exception:
        traceback.print_exc()  # the next round of the loop tries again
    return stations_status(aid)


def _pull_metar(f: Path, s: dict) -> int:
    """New hourly airport reports (UTC -> this engine's local time; dew point -> humidity; knots -> m/s)."""
    r = httpx.get(f'{METAR}/metar', params={'ids': s['ref'], 'format': 'json', 'hours': 24}, timeout=30)
    r.raise_for_status()
    raw = f / 'station_live.csv'
    last = None
    if raw.exists():
        old = pd.read_csv(raw)
        old = old[old.station == s['id']]
        if len(old):
            last = pd.to_datetime(old.time, format='ISO8601').max()
    rows = []
    for x in r.json() or []:
        if x.get('temp') is None or x.get('dewp') is None or not x.get('obsTime'):
            continue
        t = pd.Timestamp(int(x['obsTime']), unit='s', tz='UTC').tz_convert(_local_tz()).tz_localize(None)
        if last is not None and t <= last:
            continue
        try:
            ta, td = float(x['temp']), float(x['dewp'])
        except (TypeError, ValueError):   # a malformed report: skipped, the next ones still count
            continue
        rh = 100 * float(np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * ta / (243.04 + ta)))
        ws = float(x['wspd']) * 0.514444 if isinstance(x.get('wspd'), (int, float)) else None   # 'VRB' and gusts: no value
        rows.append(StationReading(time=t.isoformat(), ta=ta, rh=round(min(max(rh, 1.0), 100.0), 1), ws=ws))
    return _store_readings(f, s['id'], sorted(rows, key=lambda r: r.time), 'metar') if rows else 0


def _pull_public(f: Path, s: dict) -> int:
    """New 10-min readings of a MeteoSwiss station (times in UTC -> this engine's local time; wind km/h -> m/s)."""
    if s.get('source') == 'metar':
        return _pull_metar(f, s)
    r = httpx.get(f"{MS_BASE}/{s['ref'].lower()}/ogd-smn_{s['ref'].lower()}_t_now.csv", timeout=30)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), sep=';')
    t = pd.to_datetime(d.reference_timestamp, format='%d.%m.%Y %H:%M', utc=True).dt.tz_convert(_local_tz()).dt.tz_localize(None)
    d = d.assign(time=t)
    raw = f / 'station_live.csv'
    if raw.exists():
        old = pd.read_csv(raw)
        old = old[old.station == s['id']]
        if len(old):
            d = d[d.time > pd.to_datetime(old.time, format='ISO8601').max()]
    d = d.dropna(subset=['tre200s0', 'ure200s0'])
    if not len(d):
        return 0
    num = lambda v: None if pd.isna(v) else float(v)
    rows = [StationReading(time=x.time.isoformat(), ta=x.tre200s0, rh=x.ure200s0, ghi=num(x.gre000z0),
                           ws=None if pd.isna(x.fu3010z0) else float(x.fu3010z0) / 3.6) for x in d.itertuples()]
    return _store_readings(f, s['id'], rows, s['source'])


def public_loop():
    """Every few minutes: fetch the new readings of every public station connected to a site."""
    while True:
        for p in sorted(ROOT.glob('*/stations.json')) if ROOT.exists() else []:
            for s in json.loads(p.read_text())['stations']:
                if s.get('source'):
                    try:
                        _pull_public(p.parent, s)
                    except Exception as e:
                        print(f'public station {s.get("ref")}: {e}', flush=True)
        time.sleep(PUBLIC_EVERY_S)


# ---------------------------------------------------------------- Campbell Scientific loggers (heatsim/campbell.py)
# A CR1000X (or another CRBasic logger) read through its own web server, read-only: SolGuard pulls the records after the
# last record number it has, every `everyS` seconds. Its password stays in the site folder's station_secrets.json
# (owner-only file), never in stations.json, the dashboard or a log. A failed pull waits longer each time (up to 15 min).

LOGGER_MIN_S, LOGGER_MAX_S, LOGGER_BACKOFF_MAX_S = 15, 3600, 900
LOGGER_FUTURE_S = 600       # a record more than 10 min ahead of this computer's clock: the logger clock is wrong
_logger_lock = threading.Lock()


def _secrets(f: Path) -> dict:
    p = f / 'station_secrets.json'
    return json.loads(p.read_text()) if p.exists() else {}


def _save_secrets(f: Path, d: dict):
    p = f / 'station_secrets.json'
    p.write_text(json.dumps(d))
    os.chmod(p, 0o600)


def _logger_event(f: Path, s: dict, level: str, text: str):
    """The station's own log (shown on the Weather tab), newest last, 200 lines."""
    p = f / f"station_{s['id']}_events.jsonl"
    line = json.dumps({'time': clock.now().isoformat(timespec='seconds'), 'level': level, 'text': text[:300]})
    old = p.read_text().splitlines()[-199:] if p.exists() else []
    p.write_text('\n'.join(old + [line]) + '\n')


def _logger_client(f: Path, s: dict):
    from . import campbell
    sec = _secrets(f).get(s['id'], {})
    return campbell.Logger(s['url'], sec.get('username'), sec.get('password'), verify=s.get('verifyTls', True))


def _logger_times(records: list[dict], offset_h: float | None) -> list[dict]:
    """Logger clock time (the station's local time, utcOffset hours) -> this computer's local time, as other stations."""
    out = []
    for r in records:
        t = pd.Timestamp(str(r['time'])[:19])
        if offset_h is not None:
            t = (t - pd.Timedelta(hours=offset_h)).tz_localize('UTC').tz_convert(_local_tz()).tz_localize(None)
        out.append({**r, 'time': t.isoformat()})
    return out


def _ingest_logger(f: Path, s: dict, data: dict, via: str) -> dict:
    """Records of the logger's table -> stored readings. Checks units (campbell.auto_map), ranges, future timestamps
    (logger clock) and duplicates (record number + time); returns what happened."""
    from . import campbell
    mapping = s.get('map') or campbell.auto_map(data['fields'])['map']
    if data['fields'] and [x['name'] for x in data['fields']] != s.get('fieldNames'):   # the program changed: map again
        auto = campbell.auto_map(data['fields'])
        mapping = auto['map']
        s.update(map=mapping, fieldNames=[x['name'] for x in data['fields']], mapNotes=auto['notes'])
        _logger_event(f, s, 'info', 'Table fields read: ' + ', '.join(f"{v}={m['field']} ({m['kind']})" for v, m in mapping.items()))
    recs = _logger_times(data['records'], s.get('utcOffset'))
    now = clock.now()
    future = [r for r in recs if pd.Timestamp(r['time']) > now + pd.Timedelta(seconds=LOGGER_FUTURE_S)]
    s['clockProblem'] = None
    if future:
        msg = (f'{len(future)} records are dated in the future (first {future[0]["time"]} here): the logger clock, or its time zone '
               f'(UTC{s.get("utcOffset") or 0:+g} h), is wrong. They are kept on the logger and fetched again once it is fixed.')
        _logger_event(f, s, 'error', msg)
        s['clockProblem'] = msg
        bad = {id(r) for r in future}
        first_bad = min((r['no'] for r in recs if id(r) in bad and r.get('no') is not None), default=None)
        recs = [r for r in recs if id(r) not in bad]
        if first_bad is not None:   # never step past them: the next pull asks for them again
            data = {**data, 'records': [r for r in data['records'] if r.get('no') is None or r['no'] < first_bad]}
    rows, problems = campbell.to_rows(recs, mapping, s.get('allowMax'))
    for pr in problems[:5]:
        _logger_event(f, s, 'warn', pr)
    good = [MeasuredRow(**{k: v for k, v in r.items() if v is not None}) for r in rows]
    n = _store_readings(f, s['id'], good, via) if good else 0
    last_no = max([r['no'] for r in data['records'] if r.get('no') is not None], default=s.get('lastRecord'))
    iv = campbell.interval_s(data['records'])
    s.update(lastRecord=last_no, table=data.get('table') or s.get('table'), intervalS=iv or s.get('intervalS'),
             program=(data.get('environment') or {}).get('prog_name') or s.get('program'),
             os=(data.get('environment') or {}).get('os_version') or s.get('os'),
             model=(data.get('environment') or {}).get('model') or s.get('model'))
    if data.get('restarted'):
        _logger_event(f, s, 'info', 'Record numbers restarted (program reloaded): the last day was fetched again; duplicates removed by time.')
    return {'records': len(data['records']), 'stored': n, 'problems': len(problems)}


def _pull_logger(f: Path, sid: str) -> dict:
    """One pull of a logger station (also the "Check now" button). Updates its state in stations.json."""
    from . import campbell
    with _logger_lock:
        st = _stations(f)
        s = next(x for x in st['stations'] if x['id'] == sid)
        s['lastTry'] = clock.now().isoformat(timespec='seconds')
        try:
            data = _logger_client(f, s).since(s['table'], s.get('lastRecord'))
            res = _ingest_logger(f, s, data, 'cr1000x')
            if s.get('failures'):
                _logger_event(f, s, 'info', f"Connection back after {s['failures']} failed tries; {res['stored']} new readings fetched.")
            s.update(lastOk=s['lastTry'], failures=0, lastError=None)
        except campbell.LoggerError as e:
            s['failures'] = s.get('failures', 0) + 1
            s['lastError'] = str(e)
            _logger_event(f, s, 'error', str(e))
            res = {'error': str(e)}
        except Exception as e:   # anything unexpected: logged, the loop keeps going
            traceback.print_exc()
            s['failures'] = s.get('failures', 0) + 1
            s['lastError'] = f'Unexpected error: {e}'
            _logger_event(f, s, 'error', s['lastError'])
            res = {'error': s['lastError']}
        _save_stations(f, st)
        return res


def logger_loop():
    """Pull every logger station when it is due: its interval, or longer after failures (30 s, 1, 2, 4 ... 15 min)."""
    while True:
        now = clock.now()
        for p in sorted(ROOT.glob('*/stations.json')) if ROOT.exists() else []:
            for s in json.loads(p.read_text())['stations']:
                if s.get('source') != 'cr1000x' or s.get('paused'):
                    continue
                wait = s.get('everyS', 60) if not s.get('failures') else min(LOGGER_BACKOFF_MAX_S, 30 * 2 ** (s['failures'] - 1))
                last = pd.Timestamp(s['lastTry']) if s.get('lastTry') else None
                if last is None or (now - last).total_seconds() >= wait:
                    _pull_logger(p.parent, s['id'])
        time.sleep(5)


class LoggerIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    url: str = Field(..., pattern=r'^https?://[^\s/]+(:\d+)?/?$', max_length=200)    # the logger's web address
    username: str | None = Field(None, max_length=60)
    password: str | None = Field(None, max_length=120)
    table: str | None = Field(None, max_length=40)
    everyS: int = Field(60, ge=LOGGER_MIN_S, le=LOGGER_MAX_S)
    utcOffset: float | None = Field(None, ge=-14, le=14)   # the logger clock's offset from UTC (hours); None = the site's


def _site_offset(f: Path) -> float | None:
    w = f / 'weather.json'
    return json.loads(w.read_text()).get('utcOffset') if w.exists() else None


@router.post('/stations/logger/test')
def logger_probe(q: LoggerIn):
    """The same test before any site exists (Site & Drone hand-off)."""
    return _logger_test(q)


@router.get('/weather/forecast')
def weather_forecast(lat: float, lon: float, date: str):
    """The hourly forecast (or archive) of a place and day, as the heat run would use it (pipeline/run.weather)."""
    from pipeline import run as prun
    try:
        return prun.weather(lat, lon, date)
    except Exception as e:
        raise HTTPException(502, f'Weather service: {e}')


@router.post('/analyses/{aid}/stations/logger/test')
def logger_test(aid: str, q: LoggerIn):
    _folder(aid)
    return _logger_test(q)


def _logger_test(q: LoggerIn):
    """Try a logger's address and login before saving: its model, OS, program, tables and, for the chosen table,
    which field gives which measurement (and as what: average, sample, maximum). Reads only."""
    from . import campbell
    lg = campbell.Logger(q.url, q.username, q.password)
    try:
        tables = lg.tables()
        table = q.table or next((t for t in tables if re.search(r'min|hour|5s|sec|raw', t, re.I)), tables[0] if tables else None)
        if not table:
            raise campbell.LoggerError('The logger has no data tables.')
        d = lg.query(table, 'most-recent', 3)
    except campbell.LoggerError as e:
        raise HTTPException(400, str(e))
    auto = campbell.auto_map(d['fields'])
    env = d['environment']
    return {'tables': tables, 'table': table, 'model': env.get('model'), 'os': env.get('os_version'), 'program': env.get('prog_name'),
            'station': env.get('station_name'), 'intervalS': campbell.interval_s(d['records']), 'fields': d['fields'],
            'map': auto['map'], 'notes': auto['notes'], 'latest': d['records'][-1] if d['records'] else None}


@router.post('/analyses/{aid}/stations/logger')
def add_logger(aid: str, q: LoggerIn):
    """Connect a logger (after a successful test): the first pull fetches the last day; then every `everyS` seconds."""
    f = _folder(aid)
    info = logger_test(aid, q)
    st = _stations(f)
    n = 1 + max([int(x['id'][1:]) for x in st['stations'] if x['id'][1:].isdigit()] or [0])
    sid = f's{n}'
    st['stations'].append({'id': sid, 'name': q.name.strip(), 'source': 'cr1000x', 'url': q.url.rstrip('/'), 'table': info['table'],
                           'everyS': q.everyS, 'utcOffset': q.utcOffset if q.utcOffset is not None else _site_offset(f),
                           'map': info['map'], 'fieldNames': [x['name'] for x in info['fields']], 'mapNotes': info['notes'],
                           'model': info['model'], 'os': info['os'], 'program': info['program'], 'hash': None,
                           'created': clock.now().isoformat(timespec='seconds'), 'use': True})
    _save_stations(f, st)
    sec = _secrets(f)
    sec[sid] = {'username': q.username, 'password': q.password}
    _save_secrets(f, sec)
    _logger_event(f, st['stations'][-1], 'info', f"Connected to {info['model'] or 'logger'} (OS {info['os'] or '?'}, program {info['program'] or '?'}), table {info['table']}.")
    _pull_logger(f, sid)
    return stations_status(aid)


class LoggerEdit(BaseModel):
    everyS: int | None = Field(None, ge=LOGGER_MIN_S, le=LOGGER_MAX_S)
    paused: bool | None = None
    allowMax: dict[str, bool] | None = None    # e.g. {"ta": true}: use the maximum for heat (a supervisor's choice)
    table: str | None = Field(None, max_length=40)


@router.put('/analyses/{aid}/stations/{sid}/logger')
def edit_logger(aid: str, sid: str, q: LoggerEdit):
    f = _folder(aid)
    st = _stations(f)
    s = next((x for x in st['stations'] if x['id'] == sid and x.get('source') == 'cr1000x'), None)
    if s is None:
        raise HTTPException(404, 'No such logger on this site.')
    for k, v in q.model_dump(exclude_none=True).items():
        if k == 'allowMax':
            s['allowMax'] = {var: bool(x) for var, x in v.items() if var in ('ta', 'rh', 'ws', 'ghi')}
            _logger_event(f, s, 'warn' if any(s['allowMax'].values()) else 'info',
                          'Maxima used for heat: ' + (', '.join(k for k, x in s['allowMax'].items() if x) or 'none'))
        elif k == 'table' and v != s.get('table'):
            s.update(table=v, lastRecord=None, map=None, fieldNames=None)
        else:
            s[k] = v
    _save_stations(f, st)
    return stations_status(aid)


@router.post('/analyses/{aid}/stations/{sid}/logger/pull')
def logger_pull_now(aid: str, sid: str):
    f = _folder(aid)
    if not any(x['id'] == sid and x.get('source') == 'cr1000x' for x in _stations(f)['stations']):
        raise HTTPException(404, 'No such logger on this site.')
    return _pull_logger(f, sid)


@router.get('/analyses/{aid}/stations/{sid}/events')
def station_events(aid: str, sid: str, limit: int = 100):
    f = _folder(aid)
    p = f / f'station_{sid}_events.jsonl'
    return [json.loads(x) for x in (p.read_text().splitlines()[-max(1, min(limit, 200)):] if p.exists() else [])][::-1]


@router.get('/analyses/{aid}/stations/{sid}/series')
def station_series(aid: str, sid: str, hours: float = 24):
    """A station's measurements over the last `hours` (at most about 600 points: means over equal steps)."""
    f = _folder(aid)
    raw = f / 'station_live.csv'
    if not raw.exists():
        return {'rows': [], 'stepS': None}
    d = pd.read_csv(raw)
    d = d[d.station == sid].reindex(columns=['station', *STATION_COLS])
    t = pd.to_datetime(d.time, format='ISO8601')
    d = d.assign(time=t)[t >= clock.now() - pd.Timedelta(hours=max(1, min(hours, 24 * STATION_KEEP_D)))]
    if not len(d):
        return {'rows': [], 'stepS': None}
    span = (d.time.max() - d.time.min()).total_seconds()
    step = max(1, int(span / 600))
    g = d.set_index('time')[STATION_COLS[1:-1]].resample(f'{step}s').mean().dropna(how='all') if step > 1 else d.set_index('time')[STATION_COLS[1:-1]]
    val = lambda v: None if pd.isna(v) else round(float(v), 2)
    return {'stepS': step, 'rows': [{'time': i.isoformat(), **{c: val(r[c]) for c in g.columns}} for i, r in g.iterrows()]}


def _from_toa5(code: str, text: str) -> dict:
    """New lines of a LoggerNet data file (TOA5, with its 4 header lines), sent by tools/stations/toa5_push.py."""
    from . import campbell
    f, sid = _by_code(code)
    try:
        data = campbell.parse_toa5(text)
    except campbell.LoggerError as e:
        raise HTTPException(400, str(e))
    with _logger_lock:
        st = _stations(f)
        s = next(x for x in st['stations'] if x['id'] == sid)
        if s.get('utcOffset') is None:
            s['utcOffset'] = _site_offset(f)
        s.setdefault('source', None)
        s['format'] = 'toa5'
        res = _ingest_logger(f, s, data, 'loggernet')
        s.update(lastOk=clock.now().isoformat(timespec='seconds'), failures=0, lastError=None)
        _save_stations(f, st)
    return {'accepted': res['stored'], 'records': res['records']}


def _logger_state(s: dict, last_time: str | None) -> dict:
    """Live / stale / offline / waiting, from the last successful contact and the last measurement's age."""
    now = clock.now()
    every = s.get('everyS') or 60
    iv = s.get('intervalS') or every
    stale_after = max(3 * max(every, iv), 600)   # 10 min at least: a few missed pulls on a weak 4G link are normal
    age = (now - pd.Timestamp(last_time)).total_seconds() if last_time else None
    ok_age = (now - pd.Timestamp(s['lastOk'])).total_seconds() if s.get('lastOk') else None
    if s.get('paused'):
        state = 'paused'
    elif age is None:
        state = 'waiting'    # never contacted, or contacted but no usable record yet (see clockProblem / the log)
    elif age is not None and age <= stale_after and (ok_age is None or ok_age <= stale_after):
        state = 'live'
    elif ok_age is not None and ok_age <= stale_after:
        state = 'stale'      # the logger answers, but its newest record is old (sensor or program problem)
    else:
        state = 'offline'    # no contact
    return {'state': state, 'ageS': None if age is None else round(age), 'staleAfterS': stale_after}


# ---------------------------------------------------------------- live simulation (pipeline/nowcast.py)
# Each new station measurement starts SOLWEIG again for that moment (one run per site at a time; readings that arrive
# meanwhile start one more run when it ends), so the risk map shows the real conditions within minutes.

NOW_WINDOW_H = 4                      # station readings used (spin-up hours + the latest)
_now: dict[str, dict] = {}            # site -> {'running': bool, 'again': bool}


def _live_possible(f: Path) -> bool:
    return (f / 'model' / 'svf' / 'svfs.zip').exists() and (f / 'risk' / 'result.json').exists() and _stations(f).get('live', True)


LIVE_EVERY_MIN = 10   # the live heat map is simulated again at most this often (site setting liveEveryMin); readings still arrive every pull


def _live_every_s(f: Path) -> float:
    return 60 * float(_stations(f).get('liveEveryMin') or LIVE_EVERY_MIN)


def _schedule_now(f: Path):
    """A fresh reading: simulate the site again for it, but at most every liveEveryMin minutes (SOLWEIG takes a minute
    or two; the heat picture changes slowly). Readings arriving in between are all used by the next run."""
    if not _live_possible(f):
        return
    st = _now.setdefault(f.name, {'running': False, 'again': False, 'lastStart': 0.0, 'timer': None})
    if st['running']:
        st['again'] = True  # one more run with everything that arrived meanwhile
        return
    wait = st.get('lastStart', 0.0) + _live_every_s(f) - time.time()
    if wait > 0:   # too soon after the last run: one run when the interval is over (not one per reading)
        if st.get('timer') is None:
            def later():
                st['timer'] = None
                _schedule_now(f)
            st['timer'] = threading.Timer(wait, later)
            st['timer'].daemon = True
            st['timer'].start()
        return
    st['running'] = True

    def work():
        try:
            while True:
                if st['again'] and time.time() - st.get('lastStart', 0.0) < _live_every_s(f):
                    break   # readings came during the run: the timer below picks them up when the interval is over
                st['again'] = False
                st['lastStart'] = time.time()
                _broadcast(f.name, {'type': 'now-running'})
                try:
                    res = _run_now(f)
                    if res:
                        _broadcast(f.name, {'type': 'now', **res})
                except Exception as e:
                    traceback.print_exc()
                    (f / 'now').mkdir(exist_ok=True)
                    (f / 'now' / 'error.txt').write_text(str(e)[-500:])
                    _broadcast(f.name, {'type': 'now-error', 'error': str(e)[-200:]})
                if not st['again']:
                    break
        finally:
            st['running'] = False
            if st['again']:
                st['again'] = False
                _schedule_now(f)

    threading.Thread(target=work, daemon=True).start()


def _run_now(f: Path) -> dict | None:
    from pipeline import nowcast
    d = _used_readings(f)
    if d is None:
        return None
    t = pd.to_datetime(d.time, format='ISO8601')
    d = d.assign(time=t)[t >= t.max() - pd.Timedelta(hours=NOW_WINDOW_H)]
    d['time'] = d.time.dt.tz_localize(_local_tz()).dt.tz_convert('UTC').dt.tz_localize(None)  # stored in this computer's time
    res = nowcast.run_now(f, json.loads((f / 'boundary.geojson').read_text()), d, int(d.station.nunique()))
    (f / 'now' / 'error.txt').unlink(missing_ok=True)
    for old in (f / 'png').glob('now_*') if (f / 'png').exists() else []:
        old.unlink()  # the live map images belong to the previous run
    return res


@router.get('/analyses/{aid}/now')
def now_status(aid: str):
    """The latest live simulation of the site (or of the site an analysis is the morning forecast of)."""
    f = _folder(aid)
    f = ROOT / _meta(f).get('forecastOf', aid) if _meta(f).get('forecastOf') else f
    p = f / 'now' / 'now.json'
    err = f / 'now' / 'error.txt'
    return {'site': f.name, 'running': _now.get(f.name, {}).get('running', False), 'possible': _live_possible(f),
            'result': json.loads(p.read_text()) if p.exists() else None, 'error': err.read_text() if err.exists() else None}


@router.get('/analyses/{aid}/now/layer/{field}')
def now_layer(aid: str, field: str, v: str = ''):
    f = _folder(aid)
    f = ROOT / _meta(f)['forecastOf'] if _meta(f).get('forecastOf') else f
    src = {k: v[1] for k, v in FIELDS.items()}.get(field)
    if not src or not (f / 'now' / f'{src}.tif').exists():
        raise HTTPException(404, 'No live simulation yet.')
    return _layer_png(f / 'now' / f'{src}.tif', field, f / 'png' / f'now_{field}.png')


def _station_csv(f: Path, day: str, until: pd.Timestamp) -> str | None:
    """The site's measured weather of `day` before `until` (finished hours only, so no hour is half measured): hourly
    means of each station in use, averaged over the stations, as a station CSV for the heat model."""
    d = _used_readings(f)
    if d is None:
        return None
    t = pd.to_datetime(d.time, format='ISO8601')
    d = d[(t.dt.date.astype(str) == day) & (t < until.floor('h'))]
    if not len(d):
        return None
    h = _hourly(d).groupby('hour')[HEAT_COLS].mean()  # average over the stations (NaN = not measured)
    h = h[h.index.strftime('%Y-%m-%d') == day]
    h = h[h.ta.notna() & h.rh.notna()]   # an hour without measured air temperature and humidity stays the forecast's
    cols = ['time', 'ta', 'rh', 'ghi', 'ws'] + [c for c in ('dif', 'dni') if h[c].notna().all() and len(h)]   # measured split only if every hour has it
    out = h.reset_index().assign(time=lambda x: x.hour.dt.strftime('%Y-%m-%dT%H:%M'))[cols]
    return out.to_csv(index=False, float_format='%.2f') if len(out) else None


# ---------------------------------------------------------------- morning run

def _morning_run(f: Path, m: dict, today: str, update: bool = False, now: pd.Timestamp | None = None):
    """Today's analysis for site f in its companion entry "<site> · morning forecast" (made the first time, reused every
    day): weather = the site station's measured hours + the forecast for the rest; same model, boundary, work areas and
    shade sails; every map, zone, alert and action of the day. update=True: an hourly update during the shift with the
    hours measured since. The site's own analysis (another day, maybe with station weather) is never overwritten."""
    tid = m.get('forecastId') or f'{f.name}-forecast'
    t = ROOT / tid
    t.mkdir(exist_ok=True)
    now = now if now is not None else clock.now()
    _save((t / 'analysis.json'), {**_meta(t), 'id': tid, 'name': f"{m['name']} · morning forecast", 'forecastOf': f.name,
                                                 'shades': m.get('shades', []), 'workAreas': m.get('workAreas', []),
                                                 'updatedAt': now.isoformat(timespec='minutes')})
    if not update:
        _save((f / 'analysis.json'), {**m, 'forecastId': tid, 'dailyDone': today})  # once a day, also across restarts
    return start(AnalysisIn(name=f"{m['name']} · morning forecast", date=today, analysisId=tid, fromSite=f.name,
                            workAreas=m.get('workAreas', []), boundary=json.loads((f / 'boundary.geojson').read_text()),
                            stationCsv=_station_csv(f, today, now)))


SHIFT_END = '19:00'  # hourly updates with station data stop after this (engine local time)


def _update_due(f: Path, m: dict, now) -> bool:
    """An hourly update of today's forecast: the morning run was today, the station is connected with hourly updates,
    within the shift, and the last update was in an earlier hour."""
    st = _stations(f)
    if m.get('dailyDone') != now.date().isoformat() or not st['stations']:
        return False
    if not st.get('hourly', True) or now.strftime('%H:%M') > SHIFT_END:
        return False
    last = _meta(ROOT / (m.get('forecastId') or f'{f.name}-forecast')).get('updatedAt', '')
    return last[:13] < now.strftime('%Y-%m-%dT%H') and now.minute >= 5  # a few minutes past the hour: the hour is measured


def daily_loop(default_at: str = '05:00'):
    """Each minute: start today's analysis for every site whose morning-run time has come (once a day), so it is ready
    before the shift; then, with a connected station, update it each hour of the shift with the measured weather."""
    import datetime as dt
    while True:
        now = clock.now_naive()
        for a in sorted(ROOT.glob('*/analysis.json')) if ROOT.exists() else []:
            f = a.parent
            try:
                m = json.loads(a.read_text())
                if m.get('forecastOf') or not (f / 'risk' / 'result.json').exists():
                    continue
                due, upd = _due(m, now), _update_due(f, m, now)
                if not (due or upd):
                    continue
                rq = ROOT / (m.get('forecastId') or f'{f.name}-forecast') / 'request.json'
                job = JOBS.get(json.loads(rq.read_text()).get('job'), {}) if rq.exists() else {}
                if job and job.get('stage') not in ('done', 'error'):
                    continue  # still running: try again next minute
                _morning_run(f, m, now.date().isoformat(), update=not due)
            except Exception:
                traceback.print_exc()
        time.sleep(60)


def resume_unfinished():
    """At engine start: carry on with analyses a restart interrupted (same job id, so the dashboard keeps following)."""
    for f in sorted(ROOT.glob('*/request.json')) if ROOT.exists() else []:
        r = json.loads(f.read_text())
        if r.get('done') or r.get('error') or (f.parent / 'risk' / 'result.json').exists():
            continue
        q = AnalysisIn(**r['request'])
        src = _meta(f.parent).get('source', {}).get('webodm')
        if src:  # the photos are already in WebODM
            q.photoUpload, q.webodmTask = None, src
        elif q.photoUpload and not (UPLOADS / q.photoUpload).is_dir():
            _save(f, {**r, 'error': 'The uploaded photos are gone; add them again.'})
            continue
        if jobs.state(r['job']) is None:  # jobs queued before the shared queue existed
            _launch(r['job'], f.parent.name, q)


# Share of the whole build each step takes (photos: WebODM is most of it; a model export starts at the materials)
_SPANS_PHOTOS = {'queued': (0, 0), 'webodm': (0, 70), 'download': (70, 76), 'materials': (76, 82), 'weather': (82, 85), 'qgis': (85, 96), 'risk': (96, 99)}
_SPANS_MODEL = {'queued': (0, 0), 'materials': (0, 15), 'weather': (15, 20), 'qgis': (20, 92), 'risk': (92, 99)}


def job_percent(stage: str, detail: str, photos: bool) -> int | None:
    """An estimate of how far a build is (0-100) from its step and the step's own numbers; None while it waits
    for something outside it (WebODM not started yet)."""
    import re
    if 'waiting for WebODM to start' in detail or 'not answering' in detail:
        return None
    a, b = (_SPANS_PHOTOS if photos else _SPANS_MODEL).get(stage, (None, None))
    if a is None:
        return None
    frac = 0.0
    m = re.search(r'(\d+) of (\d+)', detail)
    p = re.search(r'(\d+(?:\.\d+)?) ?%', detail)
    if stage == 'webodm':   # sending photos 0-5 %, handing over 5-8 %, processing 8-100 % of WebODM's own percentage
        if m and detail.startswith('sending'):
            frac = 0.05 * int(m[1]) / max(int(m[2]), 1)
        elif 'handing' in detail:
            frac = 0.05 + 0.03 * (float(p[1]) / 100 if p else 0)
        elif p:
            frac = 0.08 + 0.92 * float(p[1]) / 100
    elif p:
        frac = float(p[1]) / 100
    elif m:
        frac = int(m[1]) / max(int(m[2]), 1)
    return int(round(a + (b - a) * min(max(frac, 0.0), 1.0)))


@router.post('/analysis-jobs/{jid}/stop')
def job_stop(jid: str, mode: str = 'discard', user: dict = Depends(auth.require_user)):
    """Stop a run (supervisor). mode=pause: everything done so far is kept and it can be resumed; mode=discard: the
    run is thrown away (a first build: its new site, photos and WebODM task; a re-run: the earlier results stay)."""
    from . import jobs as _jobs
    if jid not in JOBS:
        raise HTTPException(404, 'Unknown job')
    if mode not in ('pause', 'discard'):
        raise HTTPException(400, 'mode: pause or discard')
    aid = JOBS[jid].get('analysisId')
    if aid and not auth.may_see_site(user, aid):
        raise HTTPException(403, 'Not your site')
    build = JOBS[jid].get('kind') in (None, 'analysis')   # other jobs of the site (camera search, coverage) only stop
    if JOBS[jid].get('kind') == 'camdetect' and aid and mode == 'pause':   # the search keeps its photos and progress
        _save(_folder(aid) / 'coverage' / 'detect_paused.json', {'job': jid, 'payload': JOBS[jid].get('payload') or {}})
    r = ROOT / aid / 'request.json' if aid and build else None
    if r and r.exists():
        _save(r, {**json.loads(r.read_text()), 'stopMode': mode})
    state = _jobs.cancel(jid, user.get('name') or user.get('email') or 'a user')
    if JOBS[jid].get('kind') == 'camdetect' and aid and mode == 'discard' and state == 'stopped':
        _detect_cleanup(_folder(aid), JOBS[jid].get('payload') or {})   # it was not running: nothing else will clear it
    if build and state == 'stopped' and aid and (ROOT / aid).is_dir():   # it was still waiting in line: nothing ran, settle it here
        rq = json.loads(r.read_text()) if r and r.exists() else {}
        if mode == 'pause':
            _save(r, {**rq, 'error': 'stopped', 'paused': True})
        else:
            _discard_run(aid)
    return {'state': state}


def _snapshot(f: Path):
    """The previous heat results, kept in .prev/ while a re-run works: SOLWEIG maps as hard links (SOLWEIG deletes
    its old files before writing, so the links keep them at no extra disk), the risk results as a copy."""
    prev = f / '.prev'
    if prev.exists() or not (f / 'risk' / 'result.json').exists():
        return   # already kept (a paused re-run resumed) or nothing to keep
    (prev / 'solweig').mkdir(parents=True)
    for x in (f / 'solweig').glob('*') if (f / 'solweig').is_dir() else []:
        if x.is_file():
            os.link(x, prev / 'solweig' / x.name)
    shutil.copytree(f / 'risk', prev / 'risk')


def _restore(f: Path):
    """Put the previous heat results back (a discarded re-run)."""
    prev = f / '.prev'
    if not prev.exists():
        return
    for d in ('solweig', 'risk'):
        if (prev / d).exists():
            shutil.rmtree(f / d, ignore_errors=True)
            os.replace(prev / d, f / d)
    shutil.rmtree(prev, ignore_errors=True)


def _discard_run(aid: str):
    """Throw a stopped run away. A first build (no twin or heat result yet): the new site, its photos and its WebODM
    task go. A re-run: only the run; the site keeps its earlier results."""
    f = ROOT / aid
    if not f.is_dir():
        return
    rq = _json(f / 'request.json', {}) or {}
    q = rq.get('request') if isinstance(rq.get('request'), dict) else {}
    built = (f / 'risk' / 'result.json').exists() or bool(_meta(f).get('heatPending'))
    if built:
        _restore(f)
        if isinstance(rq.get('prevMeta'), dict):   # the day and settings of the previous run
            _save(f / 'analysis.json', rq['prevMeta'], indent=1)
        _save(f / 'request.json', {**rq, 'paused': False, 'discarded': True})
        return
    src = (_meta(f).get('source') or {}).get('webodm')
    if src:
        try:
            webodm.WebODM().remove(src['project'], src['task'])
        except Exception:
            pass
    if q.get('photoUpload'):
        shutil.rmtree(UPLOADS / q['photoUpload'], ignore_errors=True)
    for m in _site_missions(aid):
        m.unlink(missing_ok=True)
    shutil.rmtree(f, ignore_errors=True)


@router.post('/analyses/{aid}/resume')
def resume_run(aid: str, user: dict = Depends(auth.require_user)):
    """Go on with a paused run: a 3D-model build from the WebODM step it was in, a heat run from its start."""
    f = _folder(aid)
    rq = _json(f / 'request.json', {}) or {}
    if not rq.get('paused') or not isinstance(rq.get('request'), dict):
        raise HTTPException(400, 'Nothing paused on this site.')
    if jobs.active(aid, 'analysis'):
        raise HTTPException(409, 'This site is already running.')
    q = AnalysisIn(**rq['request'])
    src = (_meta(f).get('source') or {}).get('webodm')
    if src and (q.photoUpload or q.webodmTask):   # WebODM already has the photos: go on from its last step
        q = q.model_copy(update={'webodmTask': src, 'photoUpload': None, 'resumeFrom': _last_odm_stage(rq.get('job')) or ''})
    elif q.photoUpload and not (UPLOADS / q.photoUpload).is_dir():
        raise HTTPException(400, 'The photos of this build are gone: start it again from Site & Drone.')
    jid = uuid.uuid4().hex[:10]
    _save(f / 'request.json', {'job': jid, 'request': q.model_dump(), **({'prevMeta': rq['prevMeta']} if 'prevMeta' in rq else {})})
    _launch(jid, aid, q, user)
    return {'jobId': jid, 'analysisId': aid}


@router.post('/analyses/{aid}/discard')
def discard_run(aid: str, user: dict = Depends(auth.require_user)):
    """Throw a paused run away (see _discard_run)."""
    f = _folder(aid)
    if jobs.active(aid, 'analysis'):
        raise HTTPException(409, 'Stop the run first.')
    _discard_run(aid)
    return {'discarded': aid}


def _last_odm_stage(jid: str | None) -> str | None:
    """The ODM stage a stopped build was in, from its log ("webodm: Texturing the 3D model (step 6 of 11) ...")."""
    from . import jobs as _jobs
    if not jid:
        return None
    for line in reversed(_jobs.log_lines(jid)):
        for key, text in webodm.STAGES.items():
            if f'webodm: {text} (step' in line:
                return key
    return None


@router.get('/analysis-jobs/{jid}/log')
def job_log(jid: str):
    """What the build did, step by step (the dashboard's Logs window)."""
    from . import jobs as _jobs
    lines = _jobs.log_lines(jid)
    if not lines and jid not in JOBS:
        raise HTTPException(404, 'Unknown job')
    return {'lines': lines}


@router.get('/analysis-jobs/{jid}')
def job(jid: str):
    if jid not in JOBS:
        raise HTTPException(404, 'Unknown job')
    return JOBS[jid]


# Outputs users can download from the dashboard: key -> (group, label, file or folder glob(s), zip name if several)
FILES = {
    'ortho': ('Drone model (WebODM)', 'Orthomosaic (GeoTIFF)', ['ortho.tif'], None),
    'dsm': ('Drone model (WebODM)', 'Surface model, DSM (GeoTIFF)', ['dsm.tif'], None),
    'dtm': ('Drone model (WebODM)', 'Terrain model, DTM (GeoTIFF)', ['dtm.tif'], None),
    'pointcloud': ('Drone model (WebODM)', 'Point cloud (LAZ)', ['pointcloud.laz'], None),
    'model': ('Drone model (WebODM)', '3D model (GLB)', ['model.glb'], None),
    'report': ('Drone model (WebODM)', 'Processing report (PDF)', ['report.pdf'], None),
    'materials': ('Site model', 'Surface material map (GeoTIFF)', ['materials.tif'], None),
    'ndsm': ('Site model', 'Object height (GeoTIFF)', ['ndsm.tif'], None),
    'svf': ('Site model', 'Sky view factor (GeoTIFF)', ['model/svf.tif'], None),
    'walls': ('Site model', 'Wall height and aspect (GeoTIFF)', ['model/wall_height.tif', 'model/wall_aspect.tif'], 'walls.zip'),
    'landcover': ('Site model', 'Land cover for SOLWEIG (GeoTIFF)', ['model/landcover.tif'], None),
    'contours': ('Site model', 'CAD contour lines, every 1 m (DXF)', ['dtm.tif'], None),
    'heat': ('Heat results', 'WBGT and UTCI maps per hour (GeoTIFF)', ['risk/*.tif'], 'heat-maps.zip'),
    'solweig': ('Heat results', 'Radiant temperature, shade and radiation per hour (SOLWEIG, GeoTIFF)',
                ['solweig/Tmrt_*.tif', 'solweig/Shadow_*.tif', 'solweig/Kdown_*.tif', 'solweig/Kup_*.tif', 'solweig/Lup_*.tif'], 'solweig.zip'),
    'zones': ('Heat results', 'Zones, alerts, controls and cool areas (CSV)', [], 'zones.csv'),
    'qgis': ('Heat results', 'QGIS project with every layer', ['site_model.qgz', 'model/*.tif', 'solweig/*.tif', 'risk/*.tif', 'boundary.geojson'], 'qgis-project.zip'),
}


def _matches(f: Path, globs: list[str]) -> list[Path]:
    return sorted({p for g in globs for p in f.glob(g) if p.is_file() and p.suffix != '.xml'})


def _zones_csv(f: Path) -> str:
    import csv
    import io
    r = json.loads((f / 'risk' / 'result.json').read_text())
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(['type', 'name', 'category', 'peak_wbgt_c', 'peak_time', 'hours_at_risk', 'area_m2', 'lat', 'lng', 'action'])
    for z in r['zones']:
        w.writerow(['zone', z['label'], z['category'], z['peakWbgt'], z['peakTime'], z['hoursAtRisk'], z['areaM2'],
                    z['centroid']['lat'], z['centroid']['lng'], f"hard work {z['advice']['hard']['workRest']}"])
    for a in r['alerts']:
        w.writerow(['alert', ' '.join(a['zones']), a['category'], a['wbgt'], a['time'], '', '', '', '', a['action']])
    for c in r['controls']:
        where = c.get('where') or {}
        w.writerow(['control', c['title'], '', c.get('gainWbgt', ''), '', '', '', where.get('lat', ''), where.get('lng', ''), c['effect']])
    for c in r.get('coolAreas', []):
        w.writerow(['cool area', f"Cool area {c['id'] + 1}", '', c['wbgt'], '', '', c['areaM2'], c['centroid']['lat'], c['centroid']['lng'],
                    f"shaded {c['shadePct']} % of the hot hours ({', '.join(r.get('coolHours', []))})"])
    return out.getvalue()


@router.get('/analyses/{aid}/files')
def files(aid: str):
    f = _folder(aid)
    out = []
    for key, (group, label, globs, name) in FILES.items():
        if key == 'zones':
            ok, size = (f / 'risk' / 'result.json').exists(), None
        else:
            found = _matches(f, globs)
            if key == 'qgis' and not (f / 'site_model.qgz').exists():
                found = []
            ok, size = bool(found), sum(p.stat().st_size for p in found)
        if ok:
            out.append({'key': key, 'group': group, 'label': label, 'size': size})
    return out


@router.get('/analyses/{aid}/files/{key}')
def file(aid: str, key: str):
    f = _folder(aid)
    if key not in FILES:
        raise HTTPException(404, 'Unknown file')
    _, _, globs, name = FILES[key]
    if key == 'contours':
        return contours_dxf(aid, 1.0)
    if key == 'zones':
        from fastapi.responses import Response
        return Response(_zones_csv(f), media_type='text/csv', headers={'Content-Disposition': f'attachment; filename="{aid}-zones.csv"'})
    found = _matches(f, globs)
    if not found:
        raise HTTPException(404, 'Not available for this analysis')
    if not name:
        return FileResponse(found[0], filename=f'{aid}-{found[0].name}')
    import zipfile
    z = f / 'exports' / name
    if not z.exists() or z.stat().st_mtime < max(p.stat().st_mtime for p in found):
        z.parent.mkdir(exist_ok=True)
        tmp = z.with_suffix('.part')
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zf:
            for p in found:
                zf.write(p, p.relative_to(f))
        tmp.replace(z)
    return FileResponse(z, filename=f'{aid}-{name}')


def _bounds(f: Path) -> list:
    with rasterio.open(f / 'model' / 'dsm.tif') as s:
        from rasterio.warp import transform_bounds
        w, so, e, n = transform_bounds(s.crs, 'EPSG:4326', *s.bounds)
    return [[so, w], [n, e]]


@router.get('/analyses/{aid}')
def get(aid: str):
    f = _folder(aid)
    r = f / 'risk' / 'result.json'
    if not r.exists():
        if not _meta(f).get('heatPending'):
            raise HTTPException(409, 'Analysis not finished')
        # the digital twin is built, the heat simulation not run yet: the twin's data, no heat results
        res = {'noHeat': True, 'times': [], 'hours': [], 'zones': [], 'alerts': [], 'controls': [], 'coolAreas': [], 'coolHours': [],
               'summary': None, 'series': [], 'weatherSource': (_json(f / 'weather.json', {}) or {}).get('source', '')}
    else:
        res = json.loads(r.read_text())
    return {**res, **{k: v for k, v in _meta(f).items() if k != 'summary'}, 'id': aid, 'bounds': _bounds(f),
            'boundary': json.loads((f / 'boundary.geojson').read_text()), 'has3d': (f / 'model.glb').exists() or (f / 'model.zip').exists(),
            'qgisProject': str(f / 'site_model.qgz'), 'niosh': niosh.table()}


def _hour_file(f: Path, field: str, hour: str) -> Path:
    sub, kind = FIELDS[field]
    hh = hour.replace(':', '')[:4]
    if sub == 'risk':
        p = next((f / 'risk').glob(f'{kind}_*T{hh[:2]}.tif'), None)
    else:
        p = next((x for x in (f / 'solweig').glob(f'{kind}_*_{hh}*.tif') if x.suffix == '.tif'), None)
    if p is None:
        raise HTTPException(404, f'No {field} for {hour}')
    return p


@router.get('/analyses/{aid}/layer/{field}/{hour}')
def layer(aid: str, field: str, hour: str):
    f = _folder(aid)
    if field not in FIELDS or not re.fullmatch(r'\d{2}:?\d{2}', hour):
        raise HTTPException(400)
    cache = f / 'png' / f'{field}_{hour.replace(":", "")}.png'
    return _layer_png(_hour_file(f, field, hour) if not cache.exists() else None, field, cache)


def _layer_png(src: Path | None, field: str, cache: Path):
    """A raster field coloured as on the map (cached as PNG with its Web Mercator bounds)."""
    if not cache.exists():
        a, b = outputs._to_mercator(src, [1], Resampling.nearest)
        v = a[0]
        ok = np.isfinite(v)
        if field == 'shade':
            rgb = np.stack([np.where(v > 0.5, 250, 30)] * 3, -1).astype(np.uint8)
            alpha = np.where(ok & (v <= 0.5), 150, 0)
        else:
            stops = {'wbgt': WBGT_RAMP, 'utci': UTCI_RAMP, 'twl': TWL_RAMP, 'tmrt': TMRT_RAMP, 'sun': SUN_RAMP}[field]
            lo, hi = stops[0][0], stops[-1][0]
            rgb = outputs._ramp(np.nan_to_num((v - lo) / (hi - lo)).clip(0, 1), [((t - lo) / (hi - lo), c) for t, c in stops])
            alpha = ok * 200
        cache.parent.mkdir(exist_ok=True)
        outputs._png(rgb, alpha, cache)
        _save((cache.with_suffix('.json')), b)
    return FileResponse(cache, media_type='image/png', headers={'Cache-Control': 'max-age=600', 'X-Bounds': cache.with_suffix('.json').read_text(),
                                                                'Access-Control-Expose-Headers': 'X-Bounds'})


@router.get('/analyses/{aid}/ortho')
def ortho(aid: str):
    f = _folder(aid)
    p = f / 'preview_ortho.png'
    if not p.exists():
        outputs.previews(f)
    return FileResponse(p, media_type='image/png', headers={'Cache-Control': 'max-age=3600'})


TWIN_LAYERS = ('ortho', 'dsm', 'dtm', 'ndsm', 'materials', 'svf')
# sky view factor (0 = sky hidden by walls/trees, 1 = open sky): dark blue to white, as UMEP's SVF maps
SVF_RAMP = [(0.0, (20, 30, 80)), (0.3, (40, 90, 170)), (0.6, (120, 170, 220)), (0.85, (210, 230, 245)), (1.0, (255, 255, 255))]


def _svf_preview(f: Path) -> tuple[Path, dict] | None:
    """The sky view factor of the last heat run (model/svf.tif, UMEP) as a map image, cached next to it."""
    src = _model_folder(f) / 'model' / 'svf.tif'
    if not src.exists():
        return None
    png, meta = f / 'preview_svf.png', f / 'preview_svf.json'
    stamp = int(src.stat().st_mtime)
    info = _json(meta, {})
    if not png.exists() or info.get('stamp') != stamp:
        a, b = outputs._to_mercator(src, [1], Resampling.bilinear)
        v = a[0]
        ok = np.isfinite(v)
        rgb = outputs._ramp(np.nan_to_num(v).clip(0, 1), SVF_RAMP)
        outputs._png(rgb, ok * 230, png)
        info = {'stamp': stamp, 'bounds': b, 'range': [round(float(np.nanmin(v)), 2), round(float(np.nanmax(v)), 2)] if ok.any() else None}
        _save(meta, info)
    return png, info


@router.get('/analyses/{aid}/twin-layer/{name}')
def twin_layer(aid: str, name: str):
    """A layer of the digital twin as a Web-Mercator PNG for the map: the orthophoto, surface height (DSM), ground (DTM),
    object height (DSM - DTM) or the material map. Bounds (and value range) in the X-Bounds / X-Range headers."""
    f = _folder(aid)
    if name not in TWIN_LAYERS:
        raise HTTPException(404, 'Unknown layer')
    if name == 'materials':
        m = _json(f / 'materials.json', {})
        p, info = f / 'preview_materials.png', (m.get('preview') or {})
    elif name == 'svf':
        got = _svf_preview(f)
        if got is None:
            raise HTTPException(404, 'No sky view factor yet: it is made by the heat run.')
        p, info = got
    else:
        src = {'ortho': 'ortho.tif', 'dsm': 'dsm.tif', 'dtm': 'dtm.tif', 'ndsm': 'dsm.tif'}[name]
        if not (f / src).exists() or (name == 'ndsm' and not (f / 'dtm.tif').exists()):
            raise HTTPException(404, 'This site has no such layer.')
        cache = f / 'previews.json'
        pv = _json(cache, None)
        stamp = int((f / src).stat().st_mtime)
        if not pv or pv.get('stamp') != stamp or name not in pv:
            pv = {**outputs.previews(f), 'stamp': stamp}
            _save(cache, pv)
        p, info = f / f'preview_{name}.png', pv.get(name) or {}
    if not p.exists() or not info.get('bounds'):
        raise HTTPException(404, 'This site has no such layer.')
    return FileResponse(p, media_type='image/png', headers={'Cache-Control': 'no-cache', 'X-Bounds': json.dumps(info['bounds']),
                                                            'X-Range': json.dumps(info.get('range')),
                                                            'Access-Control-Expose-Headers': 'X-Bounds, X-Range'})


class WeatherIn(BaseModel):
    date: str
    mode: str = 'forecast'            # forecast | file | station
    stationCsv: str | None = None     # mode file
    publicStation: dict | None = None  # mode forecast: an open station near the site ({source, ref, name})
    logger: dict | None = None        # mode station: a tested CR1000X web connection


@router.put('/analyses/{aid}/weather')
def set_weather(aid: str, q: WeatherIn):
    """The weather the heat simulation of a built digital twin uses (chosen in Site & Drone after the build)."""
    import datetime as _dt
    f = _folder(aid)
    try:
        _dt.date.fromisoformat(q.date)
    except ValueError:
        raise HTTPException(400, 'Day: use YYYY-MM-DD.')
    if q.mode not in ('forecast', 'file', 'station'):
        raise HTTPException(400, 'Unknown weather choice.')
    if q.mode == 'file':
        if not q.stationCsv:
            raise HTTPException(400, 'Choose the weather file first.')
        try:
            met.parse_station_csv(q.stationCsv, q.date)
        except (ValueError, KeyError) as e:
            raise HTTPException(400, f'Weather station file: {e}')
        (f / 'station.csv').write_text(q.stationCsv)
    else:
        (f / 'station.csv').unlink(missing_ok=True)
    if q.mode == 'forecast' and q.publicStation:
        try:
            add_public_station(aid, PublicStationIn(**q.publicStation))
        except HTTPException as e:
            if 'already connected' not in str(e.detail):
                raise HTTPException(400, f'Open station: {e.detail}')
    if q.mode == 'station' and q.logger:
        try:
            add_logger(aid, LoggerIn(**q.logger))
        except HTTPException as e:
            raise HTTPException(400, f'Weather station: {e.detail}')
    meta = _meta(f)
    meta['date'] = q.date
    meta['weatherChoice'] = {'mode': q.mode, 'station': (q.publicStation or {}).get('name') or (q.logger or {}).get('name'), 'saved': clock.now().isoformat(timespec='seconds')}
    _save(f / 'analysis.json', meta, indent=1)
    return {'ok': True, 'date': q.date, 'mode': q.mode}


BUILD_TIMES = db.DATA / 'build_times.jsonl'   # one line per finished photo build: photos, seconds, settings version
BUILD_SETTINGS = 2                            # webodm.options_for (high quality); older builds are not used
DEFAULT_S_PER_PHOTO, BUILD_FIXED_S = 55.0, 600.0   # first guess until builds are measured on this computer


def _upload_count(uid: str | None) -> int:
    try:
        g = _upload_dir(uid) / 'gps.json' if uid else None
        return len(json.loads(g.read_text())) if g and g.exists() else 0
    except HTTPException:
        return 0


def _photo_count(f: Path) -> int:
    task = ((_meta(f).get('source') or {}).get('webodm') or {}).get('task')
    g = PHOTO_GPS / f'{task}.json' if task else None
    return len(json.loads(g.read_text())) if g and g.exists() else 0


def _log_build(photos: int, seconds: float):
    if photos > 0 and seconds > 60:
        with open(BUILD_TIMES, 'a') as fh:
            fh.write(json.dumps({'photos': photos, 'seconds': round(seconds), 'settings': BUILD_SETTINGS,
                                 'at': clock.now().isoformat(timespec='minutes')}) + '\n')


def build_estimate(photos: int) -> dict:
    """How long building a digital twin from `photos` photos takes on this computer: the median time per photo of
    the last builds with today's settings (a first guess until one is measured)."""
    rows = []
    if BUILD_TIMES.exists():
        for line in BUILD_TIMES.read_text().splitlines()[-30:]:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get('settings') == BUILD_SETTINGS and r.get('photos'):
                rows.append(max(r['seconds'] - BUILD_FIXED_S, 0) / r['photos'])
    per = float(np.median(rows)) if rows else DEFAULT_S_PER_PHOTO
    return {'seconds': round(BUILD_FIXED_S + per * max(photos, 0)), 'measured': len(rows)}


@router.get('/twin-estimate')
def twin_estimate(photos: int = 0):
    return build_estimate(min(max(photos, 0), 20000))


@router.get('/analyses/{aid}/building')
def building_preview(aid: str):
    """A digital twin being built: its boundary and where each photo was taken (Site & Drone shows them meanwhile)."""
    f = _folder(aid)
    rq = json.loads((f / 'request.json').read_text()) if (f / 'request.json').exists() else {}
    q = rq.get('request') or {}
    if isinstance(q, str):
        q = {}
    task = ((_meta(f).get('source') or {}).get('webodm') or {}).get('task') or (q.get('webodmTask') or {}).get('task')
    pts = []
    if task and (PHOTO_GPS / f'{task}.json').exists():
        pts = [[v[0], v[1], k] for k, v in sorted(json.loads((PHOTO_GPS / f'{task}.json').read_text()).items()) if v]
    elif q.get('photoUpload'):
        try:
            g = _upload_dir(q['photoUpload']) / 'gps.json'
            pts = [[v[0], v[1], k] for k, v in sorted(json.loads(g.read_text()).items()) if v] if g.exists() else []
        except HTTPException:
            pass
    return {'name': _meta(f).get('name') or aid, 'boundary': q.get('boundary'), 'points': pts}


# ---- Projects: save a site as one ZIP, delete it, open it again from the ZIP ----
PACKAGE_FORMAT = 1
_PACKAGE_SKIP = {'exports', 'pointcloud_view.bin', '.prev'}   # rebuilt on demand


def _site_missions(aid: str) -> list[Path]:
    from flight import missions
    out = []
    for p in sorted(missions.DIR.glob('m-*.json')):
        try:
            if json.loads(p.read_text()).get('site') == aid:
                out.append(p)
        except (OSError, ValueError):
            pass
    return out


@router.get('/analyses/{aid}/package')
def project_package(aid: str):
    """The whole project (digital twin, heat results, settings, stations, crew, missions) as one ZIP that
    'Open a saved project' can load again. Files that are already compressed are stored, not re-compressed."""
    import zipfile
    f = _folder(aid)
    tmpdir = db.DATA / 'packages'
    tmpdir.mkdir(exist_ok=True)
    for old in tmpdir.glob('*.zip'):   # leftovers of earlier saves
        if time.time() - old.stat().st_mtime > 3600:
            old.unlink(missing_ok=True)
    out = tmpdir / f'{aid}-{uuid.uuid4().hex[:6]}.zip'
    packed = {'.zip', '.laz', '.glb', '.png', '.jpg', '.jpeg', '.pdf', '.qgz'}
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        z.writestr('solguard-project.json', json.dumps({'format': PACKAGE_FORMAT, 'id': aid, 'name': _meta(f).get('name') or aid,
                                                        'saved': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}))
        for p in sorted(f.rglob('*')):
            rel = p.relative_to(f)
            if not p.is_file() or rel.parts[0] in _PACKAGE_SKIP or p.name.startswith('.'):
                continue
            z.write(p, f'site/{rel.as_posix()}', compress_type=zipfile.ZIP_STORED if p.suffix.lower() in packed else zipfile.ZIP_DEFLATED)
        for m in _site_missions(aid):
            z.write(m, f'missions/{m.name}')
    name = re.sub(r'[^A-Za-z0-9_-]+', '_', _meta(f).get('name') or aid).strip('_') or aid
    return FileResponse(out, media_type='application/zip', filename=f'SOLGUARD_{name}_{dt.date.today().isoformat()}.zip',
                        headers={'X-Content-Length': str(out.stat().st_size)})


@router.delete('/analyses/{aid}')
def delete_project(aid: str, user: dict = Depends(auth.require_user)):
    """Delete a project for good (after it was saved): its folder and its drone missions. Refused while it runs."""
    f = _folder(aid)
    if jobs.active(aid):
        raise HTTPException(409, 'This project is being processed right now. Stop the run first.')
    for m in _site_missions(aid):
        m.unlink(missing_ok=True)
    shutil.rmtree(f)
    clean_uploads()   # its photo sets and any other set no build needs
    auth.audit('project.delete', user, project=aid)
    return {'deleted': aid}


@router.post('/projects/import')
def project_import(file: UploadFile = File(...), user: dict = Depends(auth.require_user)):
    """Open a project saved with 'Save': checks the ZIP, unpacks it as a site (a new id if that one exists) and its missions."""
    import zipfile
    tmp = db.DATA / 'packages' / f'in-{uuid.uuid4().hex[:8]}.zip'
    tmp.parent.mkdir(exist_ok=True)
    with open(tmp, 'wb') as fh:
        shutil.copyfileobj(file.file, fh, 1 << 20)
    try:
        try:
            z = zipfile.ZipFile(tmp)
        except zipfile.BadZipFile:
            raise HTTPException(400, 'This is not a SOLGUARD project file (not a ZIP).')
        with z:
            try:
                man = json.loads(z.read('solguard-project.json'))
            except (KeyError, ValueError):
                raise HTTPException(400, 'This ZIP is not a SOLGUARD project (made with "Save the project").')
            if man.get('format') != PACKAGE_FORMAT:
                raise HTTPException(400, 'This project file was made by another SOLGUARD version.')
            infos = z.infolist()
            if sum(i.file_size for i in infos) > 20e9:
                raise HTTPException(400, 'This project file is too large.')
            base = re.sub(r'[^a-z0-9-]+', '-', str(man.get('id') or 'project').lower()).strip('-')[:56] or 'project'
            aid = base
            while (ROOT / aid).exists():
                aid = f'{base[:51]}-{uuid.uuid4().hex[:4]}'
            dest = ROOT / f'.import-{aid}'
            from flight import missions
            mis = []
            for i in infos:
                parts = Path(i.filename).parts
                if i.is_dir() or not parts or '..' in parts or i.filename.startswith('/'):
                    continue
                if parts[0] == 'site' and len(parts) > 1:
                    target = dest.joinpath(*parts[1:])
                elif parts[0] == 'missions' and len(parts) == 2 and re.fullmatch(r'm-[a-f0-9]{10}\.json', parts[1]):
                    mis.append(i); continue
                else:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(i) as src, open(target, 'wb') as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
            if not (dest / 'analysis.json').exists():
                shutil.rmtree(dest, ignore_errors=True)
                raise HTTPException(400, 'This project file has no site in it.')
            meta = json.loads((dest / 'analysis.json').read_text())
            meta['id'] = aid
            meta.pop('heatJob', None)
            _save(dest / 'analysis.json', meta, indent=1)
            os.replace(dest, ROOT / aid)
            missions.DIR.mkdir(exist_ok=True)
            for i in mis:
                rec = json.loads(z.read(i))
                rec['site'] = aid
                target = missions.DIR / Path(i.filename).name
                if target.exists():
                    rec['id'] = 'm-' + uuid.uuid4().hex[:10]
                    target = missions.DIR / f"{rec['id']}.json"
                target.write_text(json.dumps(rec, indent=1))
        return {'analysisId': aid, 'name': meta.get('name') or aid}
    finally:
        tmp.unlink(missing_ok=True)


@router.get('/analyses/{aid}/pointcloud.bin')
def pointcloud_bin(aid: str):
    """WebODM's point cloud (pointcloud.laz) for the 3D viewer: at most 1.5 million points, centred on the site, as
    [uint32 n][float32 x,y,z * n][uint8 r,g,b * n] (z up). Cached next to the file."""
    import laspy
    f = _folder(aid)
    src = f / 'pointcloud.laz'
    if not src.exists():
        raise HTTPException(404, 'No point cloud for this site (WebODM did not make one, or it was not downloaded).')
    out = f / 'pointcloud_view.bin'
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        las = laspy.read(src)
        n = len(las.points)
        keep = np.arange(n) if n <= 1_500_000 else np.sort(np.random.default_rng(0).choice(n, 1_500_000, replace=False))
        xyz = np.stack([np.asarray(las.x)[keep], np.asarray(las.y)[keep], np.asarray(las.z)[keep]], 1)
        xyz = (xyz - xyz.mean(0)).astype('<f4')
        if all(hasattr(las, c) for c in ('red', 'green', 'blue')):
            rgb = np.stack([np.asarray(getattr(las, c))[keep] for c in ('red', 'green', 'blue')], 1).astype('float64')
            rgb = (rgb / (256.0 if rgb.max() > 255 else 1.0)).clip(0, 255).astype('u1')
        else:   # no colours: by height
            z = xyz[:, 2]
            t = ((z - z.min()) / max(float(np.ptp(z)), 1e-6))
            rgb = np.stack([t * 255, 180 - t * 80, 255 - t * 255], 1).astype('u1')
        with open(out, 'wb') as fh:
            fh.write(np.uint32(len(keep)).tobytes()); fh.write(xyz.tobytes()); fh.write(rgb.tobytes())
    return FileResponse(out, media_type='application/octet-stream', headers={'Cache-Control': 'max-age=3600'})


def _contours(f: Path, step: float) -> list[tuple[float, np.ndarray]]:
    """Contour lines of the drone terrain model (dtm.tif) every `step` m: [(height, xy array in the DTM's CRS)]."""
    import contourpy
    from rasterio.enums import Resampling
    src = f / 'dtm.tif'
    if not src.exists():
        raise HTTPException(404, 'No terrain model for this site.')
    with rasterio.open(src) as s_:
        k = max(1, int(round(1.0 / abs(s_.res[0]))))   # read at about 1 m
        a = s_.read(1, out_shape=(max(1, s_.height // k), max(1, s_.width // k)), resampling=Resampling.average, masked=True).filled(np.nan)
        tr = s_.transform * s_.transform.scale(s_.width / a.shape[1], s_.height / a.shape[0])
        crs = s_.crs
    from scipy import ndimage
    a = np.where(np.isfinite(a), ndimage.gaussian_filter(np.nan_to_num(a, nan=float(np.nanmedian(a))), 1.0), np.nan)
    lo, hi = np.nanmin(a), np.nanmax(a)
    gen = contourpy.contour_generator(z=a, name='serial')
    out = []
    for lev in np.arange(np.ceil(lo / step) * step, hi, step):
        for line in gen.lines(lev):
            if len(line) < 4:
                continue
            cols, rows = line[:, 0] + 0.5, line[:, 1] + 0.5
            xs, ys = rasterio.transform.xy(tr, rows, cols, offset='ul')
            out.append((round(float(lev), 2), np.column_stack([xs, ys])))
    return out, crs


@router.get('/analyses/{aid}/contours.geojson')
def contours_geojson(aid: str, step: float = 1.0):
    """Contour lines of the terrain (CAD layer) for the map, in WGS 84."""
    f = _folder(aid)
    step = min(max(step, 0.25), 10.0)
    cache = f / f'contours_{step:g}.geojson'
    if not cache.exists() or ((f / 'dtm.tif').exists() and cache.stat().st_mtime < (f / 'dtm.tif').stat().st_mtime):
        lines, crs = _contours(f, step)
        to = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
        feats = []
        for h, xy in lines:
            lon, lat = to.transform(xy[:, 0], xy[:, 1])
            feats.append({'type': 'Feature', 'properties': {'h': h, 'major': abs(h / (step * 5) - round(h / (step * 5))) < 1e-6},
                          'geometry': {'type': 'LineString', 'coordinates': [[round(x, 7), round(y, 7)] for x, y in zip(lon, lat)]}})
        cache.write_text(json.dumps({'type': 'FeatureCollection', 'step': step, 'features': feats}))
    return FileResponse(cache, media_type='application/geo+json')


@router.get('/analyses/{aid}/contours.dxf')
def contours_dxf(aid: str, step: float = 1.0):
    """The same contour lines as a CAD file (DXF, the terrain model's coordinates, each line at its height)."""
    import ezdxf
    f = _folder(aid)
    step = min(max(step, 0.25), 10.0)
    lines, crs = _contours(f, step)
    doc = ezdxf.new('R2010')
    doc.layers.add('CONTOUR_MINOR', color=8)
    doc.layers.add('CONTOUR_MAJOR', color=1)
    msp = doc.modelspace()
    for h, xy in lines:
        major = abs(h / (step * 5) - round(h / (step * 5))) < 1e-6
        msp.add_lwpolyline([(float(x), float(y)) for x, y in xy], dxfattribs={'layer': 'CONTOUR_MAJOR' if major else 'CONTOUR_MINOR', 'elevation': float(h)})
    out = f / f'contours_{step:g}.dxf'
    doc.saveas(out)
    name = re.sub(r'[^A-Za-z0-9_-]+', '_', _meta(f).get('name') or aid)
    return FileResponse(out, media_type='application/dxf', filename=f'{name}_contours_{step:g}m_{(crs.to_epsg() or "crs")}.dxf')


@router.get('/analyses/{aid}/ortho-bounds')
def ortho_bounds(aid: str):
    f = _folder(aid)
    p = f / 'ortho.tif'
    key = (str(p.resolve()), p.stat().st_mtime, p.stat().st_size)  # reprojecting the 5 cm orthophoto takes ~2 s: once per file
    if key not in _ORTHO_BOUNDS:
        _, _ORTHO_BOUNDS[key] = outputs._to_mercator(p, [1], Resampling.nearest)
    return _ORTHO_BOUNDS[key]


_ORTHO_BOUNDS: dict[tuple, object] = {}


@router.get('/analyses/{aid}/model.glb')
def model_glb(aid: str):
    f = _folder(aid)
    if not (f / 'model.glb').exists():
        raise HTTPException(404, 'No 3D model (WebODM textured_model.glb)')
    return FileResponse(f / 'model.glb', media_type='model/gltf-binary', headers={'Cache-Control': 'max-age=3600'})


def _model_folder(f: Path) -> Path:
    """The folder holding the site model (a morning forecast reuses its site's)."""
    return f if (f / 'model' / 'dsm.tif').exists() or not _meta(f).get('forecastOf') else ROOT / _meta(f)['forecastOf']


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype='<f4').tobytes()).decode()


@router.get('/analyses/{aid}/scene')
def scene(aid: str):
    """The 3D heat scene's site model (heatsim/scene3d.py): ground, extruded buildings, trees, bar positions."""
    f = _model_folder(_folder(aid))
    if not (f / 'model' / 'dsm.tif').exists():
        raise HTTPException(404, 'No site model for this analysis')
    sc = scene3d.model(f)['scene']
    return {**sc, 'ground': _b64(sc['ground'])}


@router.get('/analyses/{aid}/scene/{field}')
def scene_values(aid: str, field: str, hour: str = '', live: bool = False):
    """One moment on the 3D scene: an hour of the day (hour=HH:MM) or the latest live simulation (live=1)."""
    f = _folder(aid)
    if field not in FIELDS:
        raise HTTPException(400)
    mf = _model_folder(f)
    if live:
        g = ROOT / _meta(f)['forecastOf'] if _meta(f).get('forecastOf') else f
        src = g / 'now' / f"{FIELDS[field][1]}.tif"
        if not src.exists():
            raise HTTPException(404, 'No live simulation yet.')
        lups = sorted((g / 'solweig_now').glob('Lup_*.tif'), key=lambda p: tuple(int(x) for x in re.findall(r'\d+', p.stem)))
        lup = lups[-1] if lups else None
    elif re.fullmatch(r'\d{2}:?\d{2}', hour):
        src = _hour_file(f, field, hour)
        lup = next((f / 'solweig').glob(f"Lup_*_{hour.replace(':', '')[:4]}*.tif"), None)
    else:
        raise HTTPException(400)
    v = scene3d.values(mf, field, src, lup)
    return {k: (_b64(x) if isinstance(x, np.ndarray) else x) for k, x in v.items()}


@router.get('/analyses/{aid}/point')
def point(aid: str, lat: float, lng: float, hour: str):
    f = _folder(aid)
    out = {}
    for field in FIELDS:
        try:
            p = _hour_file(f, field, hour)
        except HTTPException:
            continue
        with rasterio.open(p) as s:
            x, y = Transformer.from_crs('EPSG:4326', s.crs, always_xy=True).transform(lng, lat)
            v = float(next(s.sample([(x, y)]))[0])
        out[field] = round(v, 2) if np.isfinite(v) else None
    if out.get('wbgt') is not None:
        out['category'] = int(niosh.category(out['wbgt']))
    return out


@router.get('/analyses/{aid}/tmrt-series')
def tmrt_series(aid: str):
    """Radiant temperature (SOLWEIG Tmrt) over the day on the open ground inside the site boundary (no roofs, like the
    WBGT series): mean and maximum per hour, for the Overview. Cached next to the risk result it belongs to."""
    from rasterio.features import geometry_mask
    from shapely.geometry import shape
    from shapely.ops import transform as stx
    f = _folder(aid)
    res = f / 'risk' / 'result.json'
    if not res.exists():
        raise HTTPException(409, 'Analysis not finished')
    cache = f / 'risk' / 'tmrt_series.json'
    if cache.exists() and cache.stat().st_mtime >= res.stat().st_mtime:
        return json.loads(cache.read_text())
    mf = _model_folder(f) / 'model'
    with rasterio.open(mf / 'dsm.tif') as a_, rasterio.open(mf / 'dem.tif') as b_:
        ground = (a_.read(1) - b_.read(1)) < 1.0
        tr, crs = a_.transform, a_.crs
    to_utm = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    b = json.loads((f / 'boundary.geojson').read_text())
    inside = geometry_mask([stx(lambda x, y, z=None: to_utm.transform(x, y), shape(b.get('geometry', b)))], ground.shape, tr, invert=True)
    keep = inside & ground
    out = []
    for t in json.loads(res.read_text())['times']:
        try:
            p = _hour_file(f, 'tmrt', t[11:16])
        except HTTPException:
            continue
        with rasterio.open(p) as s:
            v = s.read(1).astype(float)
        v = v[keep[:v.shape[0], :v.shape[1]]] if v.shape == keep.shape else v.ravel()
        v = v[np.isfinite(v) & (v > -50)]
        if v.size:
            out.append({'time': t[11:16], 'mean': round(float(v.mean()), 1), 'max': round(float(v.max()), 1)})
    _save(cache, out)
    return out


class ShadeIn(BaseModel):
    lat: float
    lng: float
    sizeM: float = 10
    heightM: float = 4


@router.post('/analyses/{aid}/shades')
def add_shade(aid: str, q: ShadeIn):
    """Add a shade sail (square, at height) and re-run SOLWEIG with it, so the map shows its real effect."""
    f = _folder(aid)
    meta = _meta(f)
    near = lambda s: abs(s['lat'] - q.lat) < 2e-5 and abs(s['lng'] - q.lng) < 2e-5  # ~2 m
    if any(near(s) for s in meta.get('shades', [])):
        raise HTTPException(400, 'This shade sail is already on the site.')
    meta.setdefault('shades', []).append(q.model_dump())
    _save((f / 'analysis.json'), meta)
    return _rerun(f, meta)


@router.delete('/analyses/{aid}/shades/{i}')
def remove_shade(aid: str, i: int):
    """Take an added shade sail off the site and re-run SOLWEIG without it."""
    f = _folder(aid)
    meta = _meta(f)
    if not 0 <= i < len(meta.get('shades', [])):
        raise HTTPException(404, 'No such shade sail')
    meta['shades'].pop(i)
    _save((f / 'analysis.json'), meta)
    return _rerun(f, meta)


# ---------------------------------------------------------------- Agent 5: SOLWEIG settings (engine/simsettings)
def _assistant_run(aid: str) -> dict:
    """The AI settings assistant's latest job for this site, as the Simulation tab shows it."""
    j = jobs.latest('assistant', aid)
    if not j:
        return {'running': False}
    running = j.get('stage') not in ('done', 'error')
    out = {'running': running, 'stage': j.get('detail') or j.get('stage'), 'error': j.get('error') if not running else None,
           'jobId': j.get('id'), 'startedAt': j.get('startedAt')}   # the Simulation tab shows every step from the job's log
    if j.get('stage') == 'queued':
        out.update(queued=True, position=j.get('position'), waitS=j.get('waitS'))
    return out


def _assistant_job(job: dict, say) -> None:
    from simsettings import llm_agent
    f = _folder(job['analysisId'])
    if not (f / 'solweig').exists():   # twin built, heat not run yet: one SOLWEIG run with the rule settings is the reference
        from simsettings import agent as _agent, trial
        say('assistant', 'Running SOLWEIG once with the standard settings (reference for the tests)…')
        base = json.loads((f / 'job.json').read_text())
        hot = llm_agent.Session.__new__(llm_agent.Session); hot.folder = f   # only its weather-cutting helper
        trial.solweig_only(f, base['settings'], out='solweig', extra={**{k: base[k] for k in ('pois', 'person', 'landcover') if k in base},
                                                                       'met': str(hot._hot_met())})   # the hottest hours: what the tests compare
        (f / 'solweig' / '.hot_hours').write_text('reference on the hottest hours only; the heat simulation replaces it')
        used = f / 'simsettings_used.json'
        if not used.exists():
            _save(used, {**{c['key']: c['value'] for c in _agent.suggest(f)['settings']}, 'SOURCE': 'rules'})
    res = llm_agent.Session(f, lambda stage, detail='': say('assistant', detail or stage)).run()
    if not res.get('proposal'):
        raise RuntimeError('The assistant stopped without a proposal' + (f" ({res.get('stop')})" if res.get('stop') else '') + '.')


jobs.register('assistant', _assistant_job)


@router.get('/analyses/{aid}/simsettings')
def simsettings(aid: str):
    """Agent 5's settings for this site: every SOLWEIG choice, who chose it and why, checks, the reasoning agent's
    proposal and evidence, comfort at points of interest, and whether the agent is running now."""
    from simsettings import agent
    f = _folder(aid)
    out = agent.suggest(f)
    out['pointResults'] = agent.poi_results(f)
    out['applied'] = _meta(f).get('simSettings') is not None
    out['heatDone'] = (f / 'risk' / 'result.json').exists()
    out['run'] = _assistant_run(aid)
    from simsettings import llm_agent
    out['agentAvailable'] = llm_agent.available()
    out['agentModel'] = llm_agent.config()['AGENT5_MODEL']
    out['agentBudget'] = {'usedThisMonth': llm_agent.month_usage(), 'monthLimit': llm_agent.config()['AGENT5_MONTH_TOKENS']}
    return out


@router.post('/analyses/{aid}/simsettings/agent', status_code=202)
def simsettings_agent(aid: str, user: dict | None = Depends(auth.require_user)):
    """Start the reasoning agent (open-source model, SearXNG web search, SOLWEIG sandbox trials); the result appears on
    GET simsettings."""
    from simsettings import llm_agent
    f = _folder(aid)
    if not (f / 'solweig').exists() and not (f / 'model' / 'svf' / 'svfs.zip').exists():
        raise HTTPException(400, 'Build the digital twin first: the assistant tests settings on its site model.')
    if not llm_agent.available():
        raise HTTPException(400, 'The Simulation settings agent needs its model endpoint: put AGENT5_BASE_URL and AGENT5_API_KEY in engine/.env.')
    if llm_agent.budget_left() < 50_000:
        raise HTTPException(429, "The Simulation settings agent's monthly budget is used up; its last proposal stays available.")
    if jobs.active(aid, 'assistant'):
        return {'running': True}
    jobs.check_limit(user if isinstance(user, dict) else None, 'assistant')
    jobs.submit('assistant', 'assistant', {}, analysis_id=aid, user=user.get('id') if isinstance(user, dict) else None)
    return {'running': True}


# ---------------------------------------------------------------- camera coverage optimization (engine/camcoverage)

class CoverageSettings(BaseModel):
    mounts: list[dict] = []      # spots the supervisor adds: {id, name, lat, lon, heightM, kind, power, network, access}
    zones: list[dict] = []       # {geometry (lon/lat polygon), class: high | medium | keepout}
    points: list[dict] = []      # points of interest {lat, lon, sigma?}
    obstacles: list[dict] = []   # what the drone model misses: {lat, lon, w, l, h} (crane mast, containers)
    config: dict = {}            # overrides of coverage/config.py DEFAULTS


@router.get('/analyses/{aid}/survey-area')
def survey_area(aid: str, margin: float = 0.0):
    """The site boundary widened by margin metres (e.g. what a drone survey must cover for long shadows), as GeoJSON."""
    from pyproj import Transformer
    from shapely.geometry import mapping, shape
    from shapely.ops import transform
    f = _folder(aid)
    if not (0 <= margin <= 500):
        raise HTTPException(400, 'margin: 0 to 500 m')
    p = f / 'boundary.geojson'
    if not p.exists():
        raise HTTPException(404, 'This site has no boundary.')
    g = json.loads(p.read_text())
    g = g.get('features', [g])[0] if g.get('type') == 'FeatureCollection' else g
    poly = shape(g.get('geometry', g))
    c = poly.centroid
    utm = 32600 + int((c.x + 180) // 6) + 1 if c.y >= 0 else 32700 + int((c.x + 180) // 6) + 1
    fwd = Transformer.from_crs('EPSG:4326', f'EPSG:{utm}', always_xy=True).transform
    back = Transformer.from_crs(f'EPSG:{utm}', 'EPSG:4326', always_xy=True).transform
    wide = transform(back, transform(fwd, poly).buffer(margin, join_style=2)).simplify(1e-6)
    return {'type': 'Feature', 'properties': {'marginM': margin, 'site': aid}, 'geometry': mapping(wide)}


@router.get('/analyses/{aid}/coverage')
def coverage_get(aid: str):
    from camcoverage import config as cc, run as cr
    f = _folder(aid)
    p = f / 'coverage' / 'result.json'
    from camcoverage import inventory as ci
    return {'result': _json(p, None), 'settings': cr.settings(f), 'lenses': cc.LENSES, 'defaults': cc.DEFAULTS,
            'inventory': ci.load(f), 'priceNote': cc.PRICE_NOTE,
            'sitePhotos': {'count': len((sp := _site_photos(f))['names']), 'source': sp['source'], 'lastSearch': _json(f / 'coverage' / 'detect_site.json', None)},
            'running': [j for j in jobs.active(aid, 'coverage')], 'detecting': [j for j in jobs.active(aid, 'camdetect')],
            'detectPaused': (_detect_state(aid) or {}).get('paused', False),
            'areas': _areas().load(f), 'areaSearch': _areas().last_search(f), 'areaSearching': [j for j in jobs.active(aid, 'areadetect')]}


def _areas():
    from camcoverage import areas
    return areas


class AreaIn(BaseModel):
    id: str | None = Field(None, pattern=r'^A\d{2,4}$')
    type: str = Field(pattern=r'^(excavation|storage|loading|work|road)$')
    status: str = Field('confirmed', pattern=r'^(candidate|confirmed|rejected)$')
    geometry: dict


@router.put('/analyses/{aid}/coverage/areas')
def coverage_area_put(aid: str, q: AreaIn, user: dict | None = Depends(auth.require_user)):
    """Draw a work area (no id), or confirm / correct / reject a found one."""
    try:
        return _areas().upsert(_folder(aid), q.model_dump(), user.get('id') if isinstance(user, dict) else None)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.delete('/analyses/{aid}/coverage/areas/{area_id}')
def coverage_area_delete(aid: str, area_id: str, user: dict | None = Depends(auth.require_user)):
    if not _areas().remove(_folder(aid), area_id):
        raise HTTPException(404, 'Unknown area')
    return {'deleted': area_id}


@router.post('/analyses/{aid}/coverage/areas/search', status_code=202)
def coverage_area_search(aid: str, user: dict | None = Depends(auth.require_user)):
    """Look for work areas in the drone survey of the site (a job; a few minutes at most)."""
    f = _folder(aid)
    if not ((f / 'ortho.tif').exists() and (f / 'dsm.tif').exists()):
        raise HTTPException(400, 'This site has no drone photo and 3D model yet.')
    if jobs.active(aid, 'areadetect'):
        raise HTTPException(409, 'Work areas are already being looked for on this site.')
    return {'jobId': jobs.submit('areadetect', 'heat', {}, analysis_id=aid, user=user.get('id') if isinstance(user, dict) else None), 'analysisId': aid}


def _areadetect_job(job: dict, say) -> dict:
    r = _areas().search(_folder(job['analysisId']), progress=lambda m: say('areadetect', m))
    return {'detail': f"{r['candidates']} work areas found", **r}


jobs.register('areadetect', _areadetect_job)


class InventoryIn(BaseModel):
    id: str | None = Field(None, pattern=r'^(EC-\d{3,5}|CAL-[\w-]{1,40})$')
    status: str = Field('confirmed', pattern=r'^(candidate|confirmed|rejected)$')
    name: str = ''
    lat: float | None = None
    lon: float | None = None
    heightM: float | None = None
    type: str | None = None
    widthPx: int | None = None
    heightPx: int | None = None
    hfov: float | None = None
    vfov: float | None = None
    zoom: float | None = None
    pan: float | None = None
    tilt: float | None = None
    adjustable: str | None = None
    panMin: float | None = None
    panMax: float | None = None
    tiltMin: float | None = None
    tiltMax: float | None = None
    nightVision: str | None = None
    power: str | None = None
    network: str | None = None
    constraints: str = ''


@router.put('/analyses/{aid}/coverage/inventory')
def coverage_inventory_put(aid: str, q: InventoryIn, user: dict | None = Depends(auth.require_user)):
    """Add an existing camera (no id) or change one: its data, or confirm / reject a detected candidate."""
    from camcoverage import inventory as ci
    f = _folder(aid)
    rec = q.model_dump()
    if rec['id'] is None and rec['status'] == 'confirmed' and (rec['lat'] is None or rec['lon'] is None):
        raise HTTPException(400, 'Click the camera position on the map first.')
    try:
        return ci.upsert(f, {**rec, 'source': 'manual'} if rec['id'] is None else rec, user.get('id') if isinstance(user, dict) else None)
    except KeyError:
        raise HTTPException(404, 'Unknown camera')
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.delete('/analyses/{aid}/coverage/inventory/{cid}')
def coverage_inventory_delete(aid: str, cid: str):
    from camcoverage import inventory as ci
    if cid.startswith('CAL-'):
        raise HTTPException(400, 'A calibrated camera belongs to the Workload & Activity agent: remove it on the Workload & Activity page.')
    if not ci.remove(_folder(aid), cid):
        raise HTTPException(404, 'Unknown camera')
    return {'deleted': cid}


DETECT_MAX_PHOTOS = 60


def _site_photos(f: Path) -> dict:
    """The drone photos this site was built from (Site & Drone), without asking for them again: the upload copy on
    disk when it is still there, otherwise the originals kept by WebODM. {'names', 'source', 'dir'?, 'webodm'?}"""
    meta = _meta(f)
    req = (_json(f / 'request.json', {}) or {}).get('request', {}) or {}
    wo = (meta.get('source') or {}).get('webodm') or {}
    wt = req.get('webodmTask') if isinstance(req.get('webodmTask'), dict) else {}
    task = wo.get('task') or wt.get('task')
    wo = wo or wt
    names = []
    if task and (PHOTO_GPS / f'{task}.json').exists():
        names = sorted(json.loads((PHOTO_GPS / f'{task}.json').read_text()))
    dirs = []
    if req.get('photoUpload'):
        dirs.append(UPLOADS / str(req['photoUpload']))
    if UPLOADS.exists():
        dirs += [d for d in UPLOADS.iterdir() if d.is_dir() and d not in dirs]
    for d in dirs:
        if not d.is_dir():
            continue
        have = {p.name for p in d.iterdir() if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg')}
        have |= {p.name for p in (d / 'left_out').glob('*') if p.suffix.lower() in ('.jpg', '.jpeg')} if (d / 'left_out').is_dir() else set()
        if have and (not names and d.name == str(req.get('photoUpload')) or names and len(have & set(names)) >= 0.9 * len(names)):
            return {'names': sorted(have & set(names)) if names else sorted(have), 'source': 'upload', 'dir': str(d)}
    if names and wo.get('project'):
        return {'names': names, 'source': 'webodm', 'webodm': {'project': int(wo['project']), 'task': task}}
    return {'names': [], 'source': None}


def _photo_loader(sp: dict, name: str):
    if sp['source'] == 'upload':
        d = Path(sp['dir'])
        p = d / name if (d / name).exists() else d / 'left_out' / name
        return lambda: p.read_bytes()
    w = sp['webodm']
    return lambda: webodm.WebODM().original(w['project'], w['task'], name)


@router.post('/analyses/{aid}/coverage/detect', status_code=202)
def coverage_detect(aid: str, files: list[UploadFile] = File(...), user: dict | None = Depends(auth.require_user)):
    """Look for existing cameras in drone photos (a job): every hit becomes a candidate to confirm or reject."""
    f = _folder(aid)
    if not ((f / 'model' / 'dsm.tif').exists() or (f / 'dsm.tif').exists()):
        raise HTTPException(400, 'This site has no drone model yet.')
    if not 0 < len(files) <= DETECT_MAX_PHOTOS:
        raise HTTPException(400, f'Between 1 and {DETECT_MAX_PHOTOS} photos.')
    if jobs.active(aid, 'camdetect'):
        raise HTTPException(409, 'Photos are already being checked for cameras on this site.')
    _detect_paused_gone(f)
    jid = uuid.uuid4().hex[:10]
    d = f / 'coverage' / '_detect_in' / jid
    d.mkdir(parents=True)
    for k, up in enumerate(files):
        name = re.sub(r'[^\w.-]', '_', Path(up.filename or f'photo{k}.jpg').name)[:80]
        if not name.lower().endswith(('.jpg', '.jpeg')):
            shutil.rmtree(d, ignore_errors=True)
            raise HTTPException(400, f'{name}: only JPG drone photos (they carry the GPS and gimbal data).')
        with open(d / f'{k:03d}_{name}', 'wb') as out:
            shutil.copyfileobj(up.file, out)
    return {'jobId': jobs.submit('camdetect', 'heat', {'dir': jid}, jid=jid, analysis_id=aid,
                                 user=user.get('id') if isinstance(user, dict) else None), 'analysisId': aid}


@router.post('/analyses/{aid}/coverage/detect-site', status_code=202)
def coverage_detect_site(aid: str, user: dict | None = Depends(auth.require_user)):
    """Look for existing cameras in the drone photos already given for this site (Site & Drone): nothing to upload."""
    f = _folder(aid)
    if not ((f / 'model' / 'dsm.tif').exists() or (f / 'dsm.tif').exists()):
        raise HTTPException(400, 'This site has no drone model yet.')
    sp = _site_photos(f)
    if not sp['names']:
        raise HTTPException(404, 'The drone photos of this site are no longer available: upload them here.')
    if jobs.active(aid, 'camdetect'):
        raise HTTPException(409, 'Photos are already being checked for cameras on this site.')
    _detect_paused_gone(f)
    return {'jobId': jobs.submit('camdetect', 'heat', {'site': True}, analysis_id=aid,
                                 user=user.get('id') if isinstance(user, dict) else None), 'analysisId': aid, 'photos': len(sp['names'])}


def _detect_ck(f: Path) -> Path:
    return f / 'coverage' / 'detect_checkpoint.json'


def _detect_cleanup(f: Path, payload: dict):
    """Throw a stopped camera search away: its progress, its uploaded photos and the crops it saved."""
    ck = _json(_detect_ck(f), None) or {}
    for c in {v.get('crop') for v in ck.get('views') or []} - {None}:
        (f / 'coverage' / 'detections' / c).unlink(missing_ok=True)
    _detect_ck(f).unlink(missing_ok=True)
    (f / 'coverage' / 'detect_paused.json').unlink(missing_ok=True)
    if payload.get('dir'):
        shutil.rmtree(f / 'coverage' / '_detect_in' / payload['dir'], ignore_errors=True)


def _detect_paused_gone(f: Path):
    """A new search replaces a paused one."""
    p = _json(f / 'coverage' / 'detect_paused.json', None)
    if p:
        _detect_cleanup(f, p.get('payload') or {})
    _detect_ck(f).unlink(missing_ok=True)


def _detect_state(aid: str) -> dict | None:
    """The camera search of a site for the top bar: running (with its photo count) or paused."""
    import re
    for j in jobs.active(aid, 'camdetect'):
        m = re.search(r'photo (\d+) of (\d+)', j.get('detail') or '')
        return {'id': j['id'], 'kind': 'camdetect', 'stage': j['stage'], 'detail': j.get('detail', ''), 'stopping': bool(j.get('cancel')),
                'percent': round(100 * (int(m[1]) - 1) / max(int(m[2]), 1)) if m else None}
    for j in jobs.active(aid, 'areadetect'):
        return {'id': j['id'], 'kind': 'areadetect', 'stage': j['stage'], 'detail': j.get('detail', ''), 'stopping': bool(j.get('cancel')),
                'percent': None, 'noPause': True}
    f = ROOT / aid
    p = _json(f / 'coverage' / 'detect_paused.json', None)
    if p:
        ck, n = _json(_detect_ck(f), None) or {}, None
        n = ck.get('total')
        return {'id': p.get('job'), 'kind': 'camdetect', 'stage': 'paused', 'detail': '', 'paused': True,
                'percent': round(100 * ck.get('next', 0) / n) if n else 0}
    j = max([x for x in (jobs.latest('camdetect', aid), jobs.latest('areadetect', aid)) if x], key=lambda x: x.get('beat') or 0, default=None)
    if j and j.get('stage') == 'error' and time.time() - (j.get('beat') or 0) < 86400:   # stopped or failed today: say so
        return {'id': j['id'], 'kind': j.get('kind'), 'stage': 'error', 'detail': '', 'error': j.get('error', ''), 'percent': None, 'stopped': bool(j.get('stopped'))}
    return None


@router.post('/analyses/{aid}/coverage/detect-resume', status_code=202)
def coverage_detect_resume(aid: str, user: dict | None = Depends(auth.require_user)):
    """Go on with a paused camera search from the photo it stopped at."""
    f = _folder(aid)
    p = _json(f / 'coverage' / 'detect_paused.json', None)
    if not p:
        raise HTTPException(400, 'No paused camera search on this site.')
    if jobs.active(aid, 'camdetect'):
        raise HTTPException(409, 'Photos are already being checked for cameras on this site.')
    (f / 'coverage' / 'detect_paused.json').unlink(missing_ok=True)
    return {'jobId': jobs.submit('camdetect', 'heat', {**(p.get('payload') or {}), 'resume': True}, analysis_id=aid,
                                 user=user.get('id') if isinstance(user, dict) else None), 'analysisId': aid}


@router.post('/analyses/{aid}/coverage/detect-discard')
def coverage_detect_discard(aid: str, user: dict | None = Depends(auth.require_user)):
    """Throw a paused camera search away."""
    f = _folder(aid)
    if jobs.active(aid, 'camdetect'):
        raise HTTPException(409, 'Stop the camera search first.')
    p = _json(f / 'coverage' / 'detect_paused.json', None) or {}
    _detect_cleanup(f, p.get('payload') or {})
    return {'discarded': aid}


def _camdetect_job(job: dict, say) -> dict:
    from camcoverage import detect as cd
    f = _folder(job['analysisId'])
    pl = job['payload']
    ck = (_json(_detect_ck(f), None) or {}) if pl.get('resume') else {}
    if not pl.get('resume'):
        _detect_ck(f).unlink(missing_ok=True)
    try:
        return _camdetect_run(job, say, cd, f, pl, ck)
    except jobs.Cancelled:
        if not (f / 'coverage' / 'detect_paused.json').exists():   # discarded, not paused
            _detect_cleanup(f, pl)
        raise


def _camdetect_run(job: dict, say, cd, f: Path, pl: dict, ck: dict) -> dict:
    def keep(total):
        return lambda k, views: _save(_detect_ck(f), {'next': k, 'total': total, 'views': views})
    resume = {'start': ck.get('next', 0), 'views': ck.get('views')}
    if job['payload'].get('site'):
        sp = _site_photos(f)
        r = cd.run(f, [(n, _photo_loader(sp, n)) for n in sp['names']], progress=lambda m: say('camdetect', m),
                   checkpoint=keep(len(sp['names'])), **resume)
        _detect_ck(f).unlink(missing_ok=True)
        r['photoSource'] = sp['source']
        (f / 'coverage' / 'detect_site.json').write_text(json.dumps({'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'photos': r['photos'],
                                                                     'candidates': r['candidates'], 'source': sp['source']}))
        return {'detail': f"{r['candidates']} candidate cameras in {r['photos']} photos", **r}
    d = f / 'coverage' / '_detect_in' / job['payload']['dir']
    photos = [(p.name[4:], p.read_bytes()) for p in sorted(d.glob('*'))]
    r = cd.run(f, photos, progress=lambda m: say('camdetect', m), checkpoint=keep(len(photos)), **resume)
    shutil.rmtree(d, ignore_errors=True)   # the photos are not kept, only small crops of each detection (a pause keeps them)
    _detect_ck(f).unlink(missing_ok=True)
    return {'detail': f"{r['candidates']} candidate cameras in {r['photos']} photos", **r}


jobs.register('camdetect', _camdetect_job)


@router.get('/analyses/{aid}/coverage/detections/{name}')
def coverage_detection_crop(aid: str, name: str):
    if not re.fullmatch(r'[\w-]{1,60}\.jpg', name):
        raise HTTPException(404, 'Unknown image')
    p = _folder(aid) / 'coverage' / 'detections' / name
    if not p.exists():
        raise HTTPException(404, 'Unknown image')
    return FileResponse(p, media_type='image/jpeg')


@router.put('/analyses/{aid}/coverage/settings')
def coverage_settings(aid: str, q: CoverageSettings):
    f = _folder(aid)
    (f / 'coverage').mkdir(exist_ok=True)
    _save(f / 'coverage' / 'settings.json', q.model_dump())
    return q.model_dump()


@router.post('/analyses/{aid}/coverage/run', status_code=202)
def coverage_run(aid: str, over: dict | None = None, user: dict | None = Depends(auth.require_user)):
    """Optimize camera placement (a job in the heat line: line of sight from every spot, greedy + genetic algorithm)."""
    f = _folder(aid)
    if not ((f / 'model' / 'dsm.tif').exists() or (f / 'dsm.tif').exists()):
        raise HTTPException(400, 'This site has no drone model yet.')
    running = jobs.active(aid, 'coverage')
    if running:
        return {'jobId': running[0]['id'], 'analysisId': aid, 'joined': True}
    return {'jobId': jobs.submit('coverage', 'heat', {'over': over or {}}, analysis_id=aid,
                                 user=user.get('id') if isinstance(user, dict) else None), 'analysisId': aid}


def _coverage_job(job: dict, say) -> dict:
    from camcoverage import run as cr
    r = cr.run(_folder(job['analysisId']), job['payload'].get('over'), progress=lambda m: say('coverage', m))
    return {'detail': f"{r['recommended']['summary']['cameras']} cameras"}


jobs.register('coverage', _coverage_job)


class CoverageEval(BaseModel):
    cameras: list[dict]          # {id?, lat, lon, heightM, pan, tilt, lens?}
    config: dict = {}


@router.post('/analyses/{aid}/coverage/evaluate')
def coverage_evaluate(aid: str, q: CoverageEval):
    """Coverage of cameras placed or turned by hand (no optimization; a few seconds)."""
    from camcoverage import run as cr
    if not 0 < len(q.cameras) <= 30:
        raise HTTPException(400, 'Between 1 and 30 cameras.')
    return cr.evaluate(_folder(aid), q.cameras, q.config)


@router.get('/analyses/{aid}/coverage/layer/{name}')
def coverage_layer(aid: str, name: str):
    f = _folder(aid)
    if name not in ('coverage', 'priority') or not (f / 'coverage' / f'layer_{name}.png').exists():
        raise HTTPException(404, 'Run the coverage optimization first.')
    p = f / 'coverage' / f'layer_{name}.png'
    return FileResponse(p, media_type='image/png', headers={'Cache-Control': 'no-cache', 'X-Bounds': p.with_suffix('.json').read_text(),
                                                            'Access-Control-Expose-Headers': 'X-Bounds'})


class SimValueIn(BaseModel):
    key: str = Field(..., pattern=r'^[A-Z_]{2,20}$')
    value: float | bool | None = None   # None: back to the rule / AI value


@router.put('/analyses/{aid}/simsettings/value')
def simsettings_value(aid: str, q: SimValueIn):
    """A supervisor sets one simulation setting (kept as a draft until the simulation is run), within its physical range."""
    from simsettings.catalogue import BOOLEAN, RANGES
    f = _folder(aid)
    if q.key not in RANGES:
        raise HTTPException(400, 'This setting is fixed by the standard and cannot be changed.')
    meta = _meta(f)
    mine = dict(meta.get('simUser') or {})
    if q.value is None:
        mine.pop(q.key, None)
    else:
        lo, hi = RANGES[q.key]
        v = bool(q.value) if q.key in BOOLEAN else float(q.value)
        if q.key not in BOOLEAN and not lo <= v <= hi:
            raise HTTPException(400, f'Allowed range: {lo} to {hi}.')
        if q.key in ('LEAF_START', 'LEAF_END'):
            v = int(round(v))
        mine[q.key] = v
    meta['simUser'] = mine
    _save((f / 'analysis.json'), meta)
    return simsettings(aid)


class SimApplyIn(BaseModel):
    agent: bool = True   # include the reasoning agent's proposal (else the rules only)


@router.post('/analyses/{aid}/simsettings/apply')
def simsettings_apply(aid: str, q: SimApplyIn):
    """Use Agent 5's settings for this site from now on and re-run the analysis with them."""
    from simsettings import agent
    f = _folder(aid)
    meta = _meta(f)
    meta['simSettings'] = agent.values(agent.suggest(f), with_agent=q.agent)
    _save((f / 'analysis.json'), meta)
    return _rerun(f, meta)


def _rerun(f: Path, meta: dict):
    """Same site, day and weather (station file kept), new shades."""
    return start(AnalysisIn(name=meta['name'], boundary=json.loads((f / 'boundary.geojson').read_text()), date=meta['date'],
                            analysisId=f.name, workAreas=meta.get('workAreas', [])))


# ---------------------------------------------------------------- worker monitoring (engine/worker/monitor.py)

def _wbgt_at(f: Path):
    """WBGT at a worker's position and hour from this analysis' heat maps (same day only)."""
    day = _meta(f).get('date')
    cache = {}

    def at(lat, lon, t):
        if pd.isna(lat) or pd.isna(lon) or t.date().isoformat() != day:
            return None
        p = next((f / 'risk').glob(f'WBGT_*T{t.hour:02d}.tif'), None)
        if p is None:
            return None
        if p not in cache:
            cache[p] = rasterio.open(p)
        src = cache[p]
        x, y = Transformer.from_crs('EPSG:4326', src.crs, always_xy=True).transform(lon, lat)
        v = next(src.sample([(x, y)]))[0]
        return float(v) if np.isfinite(v) else None
    return at


def _site_hours(f: Path, impermeable: bool) -> dict:
    """The site's WBGT and sun for each hour of the analysis day (hourly values cover the hour ending at their time)."""
    r = f / 'risk' / 'result.json'
    if not r.exists():
        return {'impermeable': impermeable}
    res, day = json.loads(r.read_text()), _meta(f).get('date')
    wbgt = {s['time'][:2]: s['mean'] for s in res['series']}
    sun = {h['time'][11:13]: h['ghi'] > 200 for h in res['hours']}
    label = lambda t: f'{(t.hour + (1 if t.minute or t.second else 0)) % 24:02d}'
    return {'wbgt_hour': lambda t: wbgt.get(label(t)) if t.date().isoformat() == day else None,
            'sun_hour': lambda t: sun.get(label(t), True), 'impermeable': impermeable}


# Worker register: who wears which wristband, plus what the heat model and health staff use (resting heart rate,
# body size, work intensity, personal alert limits). Registered with the worker's consent; supervisors' views only get
# name, trade, crew, wristband and photo. Nothing about blood group or blood pressure (not used by the heat model).
class CrewMember(BaseModel):
    id: str = Field(..., min_length=1, max_length=40, description='worker code used in the readings, e.g. W01')
    name: str = Field(..., min_length=1, max_length=80)
    trade: str | None = Field(None, max_length=40)
    crew: str | None = Field(None, max_length=40)
    device: str | None = Field(None, max_length=40, description='wristband ID, if the readings name the device')
    deviceType: str | None = Field(None, max_length=60)
    lang: str | None = Field(None, max_length=5)
    sex: Literal['F', 'M', 'X'] | None = None
    birthYear: int | None = Field(None, ge=1940, le=2012)
    heightCm: float | None = Field(None, ge=120, le=230)
    weightKg: float | None = Field(None, ge=30, le=250)
    intensity: Literal['light', 'moderate', 'heavy', 'very heavy'] | None = None
    clothing: Literal['work_clothes', 'cloth_coveralls', 'double_layer_cloth', 'sms_coveralls', 'polyolefin_coveralls',
                      'vapour_barrier'] | None = Field(None, description='what the worker wears (NIOSH clothing adjustment)')
    hrRest: int | None = Field(None, ge=35, le=110, description='measured resting heart rate (PSI baseline)')
    bloodType: Literal['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-'] | None = Field(None, description='medical record (first aid); no agent uses it')
    bloodPressure: str | None = Field(None, pattern=r'^(?:[6-9]\d|1\d\d|2[0-5]\d)/(?:[3-9]\d|1[0-4]\d)$', description='resting, systolic/diastolic mmHg, e.g. 120/80 (medical record)')
    hrLow: int | None = Field(None, ge=30, le=120)
    hrHigh: int | None = Field(None, ge=80, le=220)
    tempLow: float | None = Field(None, ge=25, le=40)
    tempHigh: float | None = Field(None, ge=30, le=42)
    notes: str | None = Field(None, max_length=300)
    startDate: str | None = Field(None, pattern=r'^\d{4}-\d{2}-\d{2}$', description='first day of work on this site (acclimatization)')
    heatExperienced: bool | None = Field(None, description='worked in comparable heat in the last weeks (faster acclimatization schedule)')
    returnDate: str | None = Field(None, pattern=r'^\d{4}-\d{2}-\d{2}$', description='back on site after an absence on this day')
    heatHoldBack: bool | None = Field(None, description='supervisor: treat as not used to the heat (stricter limit) whatever the days say')
    hrUnreliable: bool | None = Field(None, description='health staff: heart rate is not a heat sign for this worker (e.g. a medicine); '
                                                        'no heart-rate alerts, the site rules protect them (never shown to supervisors)')
    photo: bool = False
    consent: bool = False


CREW_PUBLIC = ('name', 'trade', 'crew', 'device', 'deviceType', 'intensity', 'clothing', 'photo')  # what supervisors see with the levels


def _crew(f: Path) -> list[dict]:
    p = f / 'crew.json'
    return json.loads(p.read_text()) if p.exists() else []


def _devices(f: Path) -> dict:
    return {m['device']: m['id'] for m in _crew(f) if m.get('device')}


def _maps_updating(f: Path) -> bool:
    """The site's heat maps are being simulated again (e.g. after a shade sail was added): until it ends, Agent 2 still
    judges rest with the previous maps."""
    sites = {f.name, *([_meta(f)['forecastOf']] if _meta(f).get('forecastOf') else [])}
    return any(j.get('analysisId') in sites and j.get('stage') not in ('done', 'error') for j in list(JOBS.values()))


def _with_crew(f: Path, r: dict, detail: bool = False) -> dict:
    """Names and trades from the register on each worker row; registered workers without readings listed as not connected.
    Each row also gets Agent 4 (acclimatization), the central engine's assessment and Agent 6's plan; the level shown is
    the engine's (never below the heat-strain model's). detail=False (supervisors): no full body measurements; the optional
    strain chart contains only estimated core temperature and its 15-minute forecast."""
    reg = {m['id']: m for m in _crew(f)}
    rows = [{**w, **{k: reg[w['id']].get(k) for k in CREW_PUBLIC}, 'lang': w.get('lang') or reg[w['id']].get('lang'),
             'registered': True} if w['id'] in reg
            else {**w, 'registered': False} for w in r['workers']]
    seen = {w['id'] for w in r['workers']}
    wl = _wl_for_workers(f)  # Agent 1: workload from cameras when linked and fresh, else the register default
    ex = _exposure_brief(f, wl)  # Agent 2: heat exposure and recovery (with Agent 1's effort)
    rows = [{**w, 'workload': wl.get(w['id']), 'exposure': ex.get(w['id'])} for w in rows]
    nc = [{**{k: m.get(k) for k in ('id', 'lang', *CREW_PUBLIC)}, 'workload': wl.get(i), 'exposure': ex.get(i)} for i, m in reg.items() if i not in seen]
    try:
        rows, nc = _central(f, rows, nc, reg, detail)
    except Exception:  # noqa: BLE001 - the crew view must not fail because of the engine
        traceback.print_exc()
    clean = lambda x: {**x, 'exposure': _strip_private(x.get('exposure')), 'workload': _strip_private(x.get('workload'))}
    return {**r, 'workers': [clean(w) for w in rows], 'notConnected': [clean(c) for c in nc], 'mapsUpdating': _maps_updating(f)}


def _crew_for(crew: list[dict], user: dict, aid: str) -> list[dict]:
    """The register as this user may see it: the medical fields only for medical staff (auth.MEDICAL_FIELDS)."""
    if 'health' in auth.caps(user, aid):
        return crew
    return [{k: v for k, v in m.items() if k not in auth.MEDICAL_FIELDS} for m in crew]


@router.get('/analyses/{aid}/crew')
def get_crew(aid: str, user: dict = Depends(auth.require_user)):
    return _crew_for(_crew(_folder(aid)), user, aid)


@router.put('/analyses/{aid}/crew')
def put_crew_member(aid: str, m: CrewMember, new: bool = False, user: dict = Depends(auth.require_user)):
    """Add or update one worker (same code: replaced). A wristband ID can belong to one worker only. The site safety
    lead registers workers and sets everything but the medical fields; medical staff set only the medical fields."""
    if not m.consent:
        raise HTTPException(400, 'Confirm that the worker agreed to be registered for heat safety.')
    f = _folder(aid)
    c = auth.caps(user, aid)
    norm = lambda x: (x or '').strip().lower()
    if new and any(norm(x['id']) == norm(m.id) for x in _crew(f)):   # a new registration never replaces a worker
        raise HTTPException(400, f'Worker code {m.id} is already used: choose another code.')
    old = next((x for x in _crew(f) if x['id'] == m.id), {})
    crew = [x for x in _crew(f) if x['id'] != m.id]
    if any(norm(x.get('device')) == norm(m.id) for x in crew):
        raise HTTPException(400, f'{m.id} is another worker\'s wristband ID: choose another code.')
    new = m.model_dump()
    if 'manage' not in c:  # medical staff: the medical fields of a registered worker only
        if not old:
            raise HTTPException(403, 'The site safety lead registers workers; medical staff then add the medical details.')
        new = {**old, **{k: new.get(k) for k in auth.MEDICAL_FIELDS}}
    elif 'health' not in c:  # not medical: the medical fields keep their stored values
        new = {**new, **{k: old.get(k) for k in auth.MEDICAL_FIELDS}}
    if new.get('device') and any(norm(new['device']) in (norm(x.get('device')), norm(x['id'])) for x in crew):
        raise HTTPException(400, f'Wristband {new["device"]} is already given to another worker.')
    lo_hi = (('hrLow', 'hrHigh'), ('tempLow', 'tempHigh'))
    if any(new.get(a) and new.get(b) and new[a] >= new[b] for a, b in lo_hi):
        raise HTTPException(400, 'Each lower alert limit must be below the upper one.')
    changed = [k for k in auth.MEDICAL_FIELDS if new.get(k) != old.get(k)]
    crew.append({**new, 'photo': bool(old.get('photo')),
                 'consentAt': old.get('consentAt') or clock.now().isoformat(timespec='seconds')})
    crew.sort(key=lambda x: x['id'])
    _save((f / 'crew.json'), crew, ensure_ascii=False)
    if changed:  # which medical fields, never their values
        auth.audit('medical_fields_changed', user, f, worker=m.id, fields=changed)
    if not old:
        auth.audit('worker_registered', user, f, worker=m.id)
    return _crew_for(crew, user, aid)


@router.delete('/analyses/{aid}/crew/{wid}')
def delete_crew_member(aid: str, wid: str, user: dict = Depends(auth.require_user)):
    f = _folder(aid)
    (f / 'crew_photos' / f'{_safe_id(wid)}.jpg').unlink(missing_ok=True)
    gone = next((x for x in _crew(f) if x['id'] == wid), {})
    crew = [x for x in _crew(f) if x['id'] != wid]
    _save((f / 'crew.json'), crew, ensure_ascii=False)
    from . import wristsim
    wristsim.set_worker(f, wid, False)   # a removed worker's simulated wristband stops too
    _drop_readings(f, {wid, gone.get('device')} - {None, ''})   # and their readings go: no "unknown wristband" left behind
    auth.audit('worker_removed', user, f, worker=wid)
    return _crew_for(crew, user, aid)


def _csv_swap(d: pd.DataFrame, p: Path):
    """Rewrite a CSV atomically: readers never see it empty or half written."""
    tmp = p.with_name(f'.{p.name}.{uuid.uuid4().hex[:6]}')
    d.to_csv(tmp, index=False)
    tmp.replace(p)


def _drop_readings(f: Path, names: set):
    """Delete one wristband's live readings (by worker code or wristband ID) and update the crew view."""
    raw = f / 'live_readings.csv'
    if not names or not raw.exists():
        return 0
    with _live_lock.setdefault(f.name + ':append', threading.Lock()):
        d = pd.read_csv(raw)
        keep = d[~d.worker.astype(str).isin(names)]
        _csv_swap(keep, raw)
    if keep.empty:
        (f / 'workers.json').unlink(missing_ok=True)
    else:
        _live_recompute(f, force=True)
    return len(d) - len(keep)


@router.delete('/analyses/{aid}/live/readings/{wid}')
def live_readings_delete(aid: str, wid: str, user: dict = Depends(auth.require_user)):
    """Delete the readings of one wristband nobody registered (e.g. a test device)."""
    f = _folder(aid)
    n = _drop_readings(f, {_safe_id(wid)})
    auth.audit('readings_removed', user, f, worker=wid)
    return {'deleted': n}


LOG_HEALTH = ('hr', 'temp', 'core', 'symptom')   # body values in the wristband log: medical staff only (owner's decision,
# 21 Nov 2026, replacing the 20 Nov "every role"); signal quality stays visible to supervisors; every view is audited


@router.get('/analyses/{aid}/workers/{wid}/log')
def worker_log(aid: str, wid: str, limit: int = 2000, csv: bool = False, user: dict = Depends(auth.require_user)):
    """One worker's wristband log for today, newest first, like a spreadsheet: every reading (time, heart rate, skin
    temperature, estimated core, steps, motion, battery, position, signal quality, symptom button) and the FINAL level
    of all agents + the risk engine at that minute. Body values for medical staff only (audited); csv=true: a file,
    medical staff only."""
    from fastapi.responses import Response
    f = _folder(aid)
    _safe_id(wid)
    health = 'health' in auth.caps(user, aid)
    if csv and not health:
        raise HTTPException(403, 'The wristband log download is for medical staff only.')
    m = next((x for x in _crew(f) if x['id'] == wid), {})
    names = {wid} | ({m['device']} if m.get('device') else set())
    raw = f / 'live_readings.csv'
    try:
        d = pd.read_csv(raw) if raw.exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:
        d = pd.DataFrame()
    if d.empty or 'worker' not in d:
        rows = pd.DataFrame(columns=['time'])
    else:
        rows = d[d.worker.astype(str).isin(names)].copy()
    rows['time'] = rows['time'].astype(str)
    rows = rows.sort_values('time', ascending=False).head(max(1, min(limit, 20000)))
    day = clock.now().date().isoformat()
    hist = ((_json(f / 'final_levels.json', {}) or {}).get(day) or {}).get(wid) or []
    def level_at(t: str):
        hm, out = t[11:16], None
        for k, lv in hist:
            if k <= hm:
                out = lv
        return out
    core = {}
    for w in (_json(f / 'workers.json', {}) or {}).get('workers', []):
        if w.get('id') == wid:
            for p in (w.get('measurements') or {}).get('trend') or []:
                core[str(p.get('t', ''))[:16]] = p.get('core')
    out = []
    for _, r in rows.iterrows():
        t = r['time']
        row = {'time': t, 'hr': r.get('hr'), 'temp': r.get('temp'), 'core': core.get(t[:16]), 'steps': r.get('steps'),
               'motion': r.get('acc'), 'battery': r.get('battery'), 'lat': r.get('lat'), 'lon': r.get('lon'),
               'hrq': r.get('hrq'), 'symptom': r.get('symptom'), 'level': level_at(t)}
        row = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()}
        if not health:
            row = {k: v for k, v in row.items() if k not in LOG_HEALTH}
        out.append(row)
    if health:
        auth.audit('health_view', user, f, worker=wid, what='wristband log')
    if csv:
        import io
        buf = io.StringIO()
        pd.DataFrame(out).to_csv(buf, index=False)
        return Response(buf.getvalue(), media_type='text/csv',
                        headers={'Content-Disposition': f'attachment; filename="wristband-log-{wid}-{day}.csv"'})
    return {'worker': wid, 'health': health, 'rows': out, 'total': int(len(d[d.worker.astype(str).isin(names)])) if not d.empty and 'worker' in d else 0}


def _safe_id(wid: str) -> str:
    if not re.fullmatch(r'[\w.-]{1,40}', wid):
        raise HTTPException(400, 'Worker codes may use letters, digits, ".", "-" and "_".')
    return wid


@router.put('/analyses/{aid}/crew/{wid}/photo')
def put_crew_photo(aid: str, wid: str, file: UploadFile = File(...), consent: bool = Form(False)):
    """An ID photo (with the worker's consent), stored small (320 px) for recognising the worker on site."""
    from PIL import Image, ImageOps
    if not consent:
        raise HTTPException(400, 'Confirm that the worker agreed to the photo.')
    f = _folder(aid)
    crew = _crew(f)
    m = next((x for x in crew if x['id'] == wid), None)
    if m is None:
        raise HTTPException(404, 'Register the worker first, then add the photo.')
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(file.file.read(8_000_001)))).convert('RGB')
    except Exception:
        raise HTTPException(400, 'The photo must be a JPEG or PNG image.')
    im.thumbnail((320, 320))
    (f / 'crew_photos').mkdir(exist_ok=True)
    im.save(f / 'crew_photos' / f'{_safe_id(wid)}.jpg', quality=85)  # re-encoded: no camera metadata kept
    m['photo'] = True
    _save((f / 'crew.json'), crew, ensure_ascii=False)
    return m


@router.get('/analyses/{aid}/crew/{wid}/photo')
def get_crew_photo(aid: str, wid: str):
    p = _folder(aid) / 'crew_photos' / f'{_safe_id(wid)}.jpg'
    if not p.exists():
        raise HTTPException(404, 'No photo')
    return FileResponse(p, media_type='image/jpeg', headers={'Cache-Control': 'no-cache'})


@router.delete('/analyses/{aid}/crew/{wid}/photo')
def delete_crew_photo(aid: str, wid: str):
    f = _folder(aid)
    (f / 'crew_photos' / f'{_safe_id(wid)}.jpg').unlink(missing_ok=True)
    crew = _crew(f)
    for x in crew:
        if x['id'] == wid:
            x['photo'] = False
    _save((f / 'crew.json'), crew, ensure_ascii=False)
    return {'deleted': True}


@router.post('/analyses/{aid}/crew/import')
def import_crew(aid: str, file: UploadFile = File(...), consent: bool = Form(False), user: dict = Depends(auth.require_user)):
    """CSV with columns id, name and optional trade, crew, device, lang and the other register fields (one row per
    worker; replaces the register, photos kept for workers still in it)."""
    if not consent:
        raise HTTPException(400, 'Confirm that the workers agreed to be registered for heat safety.')
    f = _folder(aid)
    had_photo = {x['id'] for x in _crew(f) if x.get('photo')}
    try:
        d = pd.read_csv(io.StringIO(file.file.read().decode('utf-8-sig')), dtype=str).fillna('')
    except (ValueError, UnicodeDecodeError) as e:
        raise HTTPException(400, f'Register file: {e}')
    d.columns = [c.strip() for c in d.columns]
    d = d.rename(columns={c: next((k for k in CrewMember.model_fields if k.lower() == c.lower()), c) for c in d.columns})
    old_med = {x['id']: {k: x.get(k) for k in auth.MEDICAL_FIELDS} for x in _crew(f)}
    if 'health' not in auth.caps(user, aid):  # medical columns are set by medical staff only: stored values kept
        d = d.drop(columns=[k for k in auth.MEDICAL_FIELDS if k in d.columns])
    if not {'id', 'name'} <= set(d.columns):
        raise HTTPException(400, 'The register needs the columns id and name (optional: trade, crew, device, lang).')
    try:
        crew = [CrewMember(**{k: (r.get(k) or None) for k in CrewMember.model_fields if k not in ('photo', 'consent')}).model_dump()
                for r in d.to_dict('records')]
        now = clock.now().isoformat(timespec='seconds')
        crew = [{**m, 'photo': m['id'] in had_photo, 'consent': True, 'consentAt': now} for m in crew]
        if 'health' not in auth.caps(user, aid):
            crew = [{**m, **old_med.get(m['id'], {k: None for k in auth.MEDICAL_FIELDS})} for m in crew]
    except ValueError as e:
        raise HTTPException(400, f'Register file: {e}')
    ids, devs = [m['id'] for m in crew], [m['device'] for m in crew if m['device']]
    if len(set(ids)) < len(ids) or len(set(devs)) < len(devs):
        raise HTTPException(400, 'Each worker code and each wristband ID may appear only once.')
    _save((f / 'crew.json'), sorted(crew, key=lambda x: x['id']), ensure_ascii=False)
    auth.audit('register_imported', user, f, workers=len(crew))
    return _crew_for(_crew(f), user, aid)


@router.post('/analyses/{aid}/workers')
def upload_workers(aid: str, file: UploadFile = File(...), consent: bool = Form(False), clothing: str = Form('normal')):
    """Wristband readings for this site. Only the derived levels are kept, not the raw file (data minimisation)."""
    if not consent:
        raise HTTPException(400, 'Confirm that the workers agreed to wear the wristbands for heat safety.')
    f = _folder(aid)
    from worker import monitor
    try:
        text = file.file.read().decode('utf-8-sig')
        raw = pd.read_csv(io.StringIO(text))
        tcol = next((c for c in raw.columns if c.strip().lower() in ('time', 'timestamp', 't')), None)
        if tcol is not None:  # outside working time: not kept (the worker's own symptom report becomes an event)
            raw = _drop_off_time(f, raw.rename(columns={c: c.strip().lower() for c in raw.columns}), tcol.strip().lower())
            if raw.empty:
                raise ValueError('every reading is outside the site\'s working time (shift or confirmed midday break)')
            text = raw.to_csv(index=False)
        result = monitor.analyse(text, _wbgt_at(f), _site_hours(f, clothing == 'impermeable'),
                                 devices=_devices(f), profiles={m['id']: m for m in _crew(f)})
    except (ValueError, UnicodeDecodeError) as e:
        raise HTTPException(400, f'Wristband file: {e}')
    result['file'] = Path(file.filename or 'wristband.csv').name
    result['clothing'] = clothing
    readings = None
    try:  # positions only (who, when, where) for recognising workers on camera; no health data, 24 h
        readings = monitor.read_csv(text)
        _gps_keep(f, readings)
        _move_keep(f, readings)
    except (ValueError, UnicodeDecodeError):
        pass
    if readings is not None:
        _agents_update(f, readings, result, now=readings.time.max(), force=True)
    _save((f / 'workers.json'), _finite(result))
    return _with_crew(f, monitor.strip(result))


@router.get('/analyses/{aid}/workers')
def get_workers(aid: str, detail: bool = False, forecast: bool = False, user: dict = Depends(auth.require_user)):
    """Crew view (levels and actions); the strain chart can include only core estimates and 15-min forecasts."""
    if detail or forecast:  # core estimates and their forecasts are health values too
        if 'health' not in auth.caps(user, aid):
            raise HTTPException(403, 'Health values are for medical staff only.')
        auth.audit('health_view', user, _folder(aid), **({} if detail else {'what': 'strain forecast chart'}))
    p = _folder(aid) / 'workers.json'
    if not p.exists():
        raise HTTPException(404, 'No wristband data for this site yet.')
    from worker import monitor
    r = json.loads(p.read_text())
    if r.get('live') and (clock.now() - pd.Timestamp(r['live']['updated'])).total_seconds() > LIVE_STALE_S:
        _live_recompute(p.parent, force=True)  # nothing arrived for a while: re-evaluate so "No signal" shows
        r = json.loads(p.read_text()) if p.exists() else r
    return _with_crew(p.parent, r if detail else monitor.strip(r, include_forecast=forecast), detail=detail)


@router.delete('/analyses/{aid}/workers')
def delete_workers(aid: str):
    f = _folder(aid)
    for n in ('workers.json', 'worker_events.json'):
        (f / n).unlink(missing_ok=True)
    return {'deleted': True}


EVENT_KINDS = {'done': 'recommended action done', 'fine': 'worker checked and fine (no symptoms)',
               'symptoms': 'heat-related symptoms reported', 'firstaid': 'first aider called (escalation)',
               'lost': 'work time lost (minutes)'}


class EventIn(BaseModel):
    worker: str
    kind: str
    minutes: float | None = None
    note: str | None = Field(None, max_length=200)
    symptoms: list[str] | None = Field(None, max_length=10, description='symptom codes (physiology.agent.SYMPTOMS)')


@router.post('/analyses/{aid}/workers/events')
def add_worker_event(aid: str, e: EventIn, user: dict = Depends(auth.require_user)):
    """What happened after an alert (requirement 6): action done, worker fine, symptoms, first aider, lost time."""
    f = _folder(aid)
    if e.kind not in EVENT_KINDS:
        raise HTTPException(400, f'Unknown event; one of {", ".join(EVENT_KINDS)}.')
    if not (f / 'workers.json').exists() or e.worker not in {w['id'] for w in json.loads((f / 'workers.json').read_text())['workers']}:
        raise HTTPException(404, 'Unknown worker for this site.')
    from physiology.agent import SYMPTOMS
    if e.symptoms and any(c not in SYMPTOMS for c in e.symptoms):
        raise HTTPException(400, f'Unknown symptom; one of {", ".join(SYMPTOMS)}.')
    if e.kind == 'lost' and not (e.minutes and 0 < e.minutes <= 720):
        raise HTTPException(400, 'Lost time needs minutes (1-720).')
    p = f / 'worker_events.json'
    events = json.loads(p.read_text()) if p.exists() else []
    events.append({**e.model_dump(), 'at': clock.now().isoformat(timespec='seconds'), 'by': user.get('name')})
    _save(p, events)
    return measures(aid)


ALERTS_PER_HOUR_OK = 6    # ISA-18.2 / IEC 62682 / EEMUA 191: about one alert per 10 min is acceptable for one person
FLOOD_ALERTS, FLOOD_MIN = 10, 10  # ... and more than 10 in 10 min is a flood


def _supervisor_load(times: list[str]) -> dict:
    """New or higher alerts the supervisor received: per hour over the hours that had any (busiest day), and floods."""
    ts = sorted(pd.Timestamp(x) for x in times)
    if not ts:
        return {'supervisorAlerts': 0, 'supervisorAlertsPerHour': None, 'alertFloods': 0, 'alertsPerHourOk': ALERTS_PER_HOUR_OK}
    per_day = pd.Series(1, index=pd.DatetimeIndex(ts)).groupby(lambda t: t.date()).size()
    day = per_day.idxmax()
    d = [t for t in ts if t.date() == day]
    hours = max((d[-1] - d[0]).total_seconds() / 3600, 1.0)
    floods, j = 0, 0
    for i in range(len(ts)):  # 10-minute windows starting at an alert, counted once per flood
        while ts[i] - ts[j] > pd.Timedelta(minutes=FLOOD_MIN):
            j += 1
        if i - j + 1 == FLOOD_ALERTS + 1:
            floods += 1
    return {'supervisorAlerts': len(ts), 'supervisorAlertsPerHour': round(len(d) / hours, 1), 'alertFloods': floods,
            'alertsPerHourOk': ALERTS_PER_HOUR_OK}


@router.get('/analyses/{aid}/workers/measures')
def measures(aid: str):
    """Safety and productivity measures for the crew (no individual health values)."""
    f = _folder(aid)
    p = f / 'workers.json'
    if not p.exists():
        raise HTTPException(404, 'No wristband data for this site yet.')
    ws = json.loads(p.read_text())['workers']
    ev = json.loads((f / 'worker_events.json').read_text()) if (f / 'worker_events.json').exists() else []
    count = lambda k: sum(e['kind'] == k for e in ev)
    alerts = [sum(w.get('alerts', [0, 0, 0])[i] for w in ws) for i in range(3)]
    serious = alerts[1]  # Act or Urgent episodes (entries into Act or above)
    root = Path(__file__).resolve().parents[2] / 'docs' / 'worker'
    val = {}
    hm, ft = root / 'heat_model.json', root / 'field_tests.json'
    if hm.exists():
        m = json.loads(hm.read_text())['run']['models']['XGBoost tuned (wristband+site)']
        a = m['alert']
        val = {'medianLeadMin': a['medianLeadMin'], 'warnedInTime': a['warnedInTime'], 'trialsReachingLimit': a['trialsReachingLimit'],
               'missed': a['missed'], 'falseAlarmTrials': a['alertedAnyway'], 'calmTrials': a['trialsNeverReaching'],
               'precision': a['precision'], 'recall': a['recall']}
    if ft.exists():
        val['realFieldActShare'] = json.loads(ft.read_text())['realFieldNoHeat']['actShare']
    judged = {'followed': 0, 'ignored': 0}  # stop alerts after their response time (crew view, risk_state.json)
    for st in _json(f / 'risk_state.json', {}).values():
        for d in (st.get('alertsJudged') or {}).values() if isinstance(st, dict) else []:
            judged = {k: judged[k] + d.get(k, 0) for k in judged}
    n_j = judged['followed'] + judged['ignored']
    load = _supervisor_load([x for st in _json(f / 'risk_state.json', {}).values() if isinstance(st, dict)
                             for v in (st.get('alertTimes') or {}).values() for x in v])
    return {
        'workers': len(ws), 'alertsIssued': {'watch': alerts[0], 'act': alerts[1], 'urgent': alerts[2]},
        'stopAlertsJudged': n_j, 'stopAlertsIgnored': judged['ignored'], **load,
        'ignoredPct': None if not n_j else round(100 * judged['ignored'] / n_j),
        'adherencePct': None if not serious else round(100 * min(count('done'), serious) / serious),
        'fieldFalseAlarmPct': None if not serious else round(100 * min(count('fine'), serious) / serious),
        'symptoms': count('symptoms'), 'escalations': count('firstaid') + 0, 'urgentAlerts': alerts[2],
        'lostWorkMin': round(sum(e.get('minutes') or 0 for e in ev if e['kind'] == 'lost')),
        'noSignalNow': sum(w.get('signal') == 'lost' for w in ws),
        'events': len(ev), 'eventKinds': EVENT_KINDS, 'validated': val,
        'log': [{k: e.get(k) for k in ('at', 'worker', 'kind', 'minutes')} for e in ev[-50:]],
    }


# ---------------------------------------------------------------- live wristband data

MOVE_COLS = ['acc_enmo', 'acc_mag_sd', 'acc_p10', 'acc_p90', 'acc_sd_x', 'acc_sd_y', 'acc_sd_z', 'acc_cadence', 'acc_cadence_power']
LIVE_COLS = ['worker', 'time', 'hr', 'temp', 'steps', 'battery', 'lat', 'lon', 'lang', 'hrq', 'acc', 'symptom'] + MOVE_COLS
LIVE_KEEP_H = 24          # raw readings kept this long (the model needs the day's heart-rate history), then deleted
LIVE_RECOMPUTE_S = 15     # at most one recompute per site this often after new readings
LIVE_STALE_S = 60         # reading the crew view recomputes if older: "No signal" must appear even when nothing arrives
_live_lock: dict[str, threading.Lock] = {}


class Reading(BaseModel):
    worker: str = Field(..., min_length=1, max_length=40)
    time: str
    hr: float = Field(..., gt=20, lt=250)
    temp: float | None = Field(None, gt=20, lt=45)
    steps: float | None = None
    battery: float | None = Field(None, ge=0, le=100)
    lat: float | None = None
    lon: float | None = None
    lang: str | None = Field(None, max_length=5)
    hrq: float | None = Field(None, ge=0, le=1, description='heart-rate signal quality from the PPG sensor, 0-1')
    acc: float | None = Field(None, ge=0, description='accelerometer activity counts per minute')
    symptom: str | None = Field(None, max_length=80, description='worker-reported symptom codes, comma separated')
    # wristband movement summary over the last 30-60 s (accelerometer magnitude in g), for the effort estimate
    acc_enmo: float | None = Field(None, ge=0, le=16, description='mean of max(|a| - 1 g, 0)')
    acc_mag_sd: float | None = Field(None, ge=0, le=16)
    acc_p10: float | None = Field(None, ge=0, le=16)
    acc_p90: float | None = Field(None, ge=0, le=16)
    acc_sd_x: float | None = Field(None, ge=0, le=16)
    acc_sd_y: float | None = Field(None, ge=0, le=16)
    acc_sd_z: float | None = Field(None, ge=0, le=16)
    acc_cadence: float | None = Field(None, ge=0, le=400, description='dominant movement rhythm, cycles per minute')
    acc_cadence_power: float | None = Field(None, ge=0)


class Batch(BaseModel):
    readings: list[Reading] = Field(..., max_length=5000)


def _key_hash(key: str) -> str:
    import hashlib
    return hashlib.sha256(key.encode()).hexdigest()


@router.post('/analyses/{aid}/live/key')
def live_key(aid: str, consent: bool = Form(False), clothing: str = Form('normal')):
    """Start (or re-key) live wristband data for this site. The key is shown once; only its hash is stored."""
    import secrets
    if not consent:
        raise HTTPException(400, 'Confirm that the workers agreed to wear the wristbands for heat safety.')
    f = _folder(aid)
    key = secrets.token_urlsafe(24)
    _save((f / 'live_key.json'), {'hash': _key_hash(key), 'created': clock.now().isoformat(timespec='seconds'),
                                                 'clothing': clothing})
    return {'key': key, 'endpoint': f'/analyses/{aid}/live/readings', 'header': 'X-Device-Key',
            'columns': LIVE_COLS, 'note': 'time in the site\'s local time (ISO 8601); one reading per worker every 1-6 min'}


def _live_check(f: Path, key: str | None):
    import hmac
    k = f / 'live_key.json'
    if not k.exists():
        raise HTTPException(404, 'Live data is not switched on for this site.')
    if not key or not hmac.compare_digest(_key_hash(key), json.loads(k.read_text())['hash']):
        raise HTTPException(401, 'Wrong or missing device key.')


def _live_recompute(f: Path, force: bool = False):
    """Recompute the crew view from today's live readings (only derived results are shown)."""
    lock = _live_lock.setdefault(f.name, threading.Lock())
    if not lock.acquire(blocking=False):
        return
    try:
        out = f / 'workers.json'
        if not force and out.exists():
            prev = json.loads(out.read_text()).get('live', {}).get('updated')
            if prev and (clock.now() - pd.Timestamp(prev)).total_seconds() < LIVE_RECOMPUTE_S:
                return
        raw = f / 'live_readings.csv'
        if not raw.exists():
            return
        now = clock.now()
        d = pd.read_csv(raw)
        t = pd.to_datetime(d.time, errors='coerce', format='ISO8601')
        if getattr(t.dt, 'tz', None) is not None:
            t = t.dt.tz_convert(now.astimezone().tzinfo).dt.tz_localize(None)
        d = d[t >= now - pd.Timedelta(hours=LIVE_KEEP_H)]  # data minimisation: older readings are deleted
        _csv_swap(d, raw)
        if d.empty:
            out.unlink(missing_ok=True)
            return
        from worker import monitor
        clothing = json.loads((f / 'live_key.json').read_text()).get('clothing', 'normal')
        result = monitor.analyse(d.to_csv(index=False), _wbgt_at(f), _site_hours(f, clothing == 'impermeable'), now=now,
                                 devices=_devices(f), profiles={m['id']: m for m in _crew(f)})
        result.update(file='live wristbands', clothing=clothing,
                      live={'updated': now.isoformat(timespec='seconds'), 'readings': len(d), 'last': str(d.time.max())})
        try:
            _agents_update(f, monitor.read_csv(d.to_csv(index=False)), result, now=now)
        except Exception:  # noqa: BLE001 - the strain levels must still be published
            traceback.print_exc()
        tmp = out.with_suffix('.part')
        _save(tmp, _finite(result))
        tmp.replace(out)
    except Exception:
        traceback.print_exc()
    finally:
        lock.release()


@router.post('/analyses/{aid}/live/readings', status_code=202)
def live_readings(aid: str, batch: Batch, x_device_key: str | None = Header(None)):
    """Readings from wristbands, a phone app or a gateway (LoRaWAN servers can forward here by webhook)."""
    f = _folder(aid)
    _live_check(f, x_device_key)
    rows = pd.DataFrame([r.model_dump() for r in batch.readings], columns=LIVE_COLS)
    if pd.to_datetime(rows.time, errors='coerce', format='ISO8601').isna().any():
        raise HTTPException(400, 'Every reading needs an ISO 8601 time, e.g. 2026-11-01T10:05:00.')
    return _wristband_ingest(f, rows)


def _wristband_ingest(f: Path, rows: pd.DataFrame) -> dict:
    """Keep live readings and update the crew view: the one path for real wristbands and simulated ones."""
    n = len(rows)
    rows = _drop_off_time(f, rows)  # outside working time: not kept
    if rows.empty:
        return {'accepted': n, 'kept': 0}
    raw = f / 'live_readings.csv'
    with _live_lock.setdefault(f.name + ':append', threading.Lock()):
        rows.to_csv(raw, mode='a', header=not raw.exists(), index=False)
    threading.Thread(target=_live_recompute, args=(f,), daemon=True).start()
    return {'accepted': n, 'kept': len(rows)}


# ------------------------------------------------------------------ simulated wristbands (testing without hardware)

class SimIn(BaseModel):
    on: bool = True
    scenario: Literal['normal', 'strain', 'emergency', 'unwell', 'lost', 'obeys', 'ignores', 'sun_rest'] = 'normal'


@router.get('/analyses/{aid}/wristsim')
def wristsim_get(aid: str):
    from . import wristsim
    f = _folder(aid)
    return {**wristsim.load(f), 'stepS': wristsim.STEP_S, 'airC': wristsim.air_temp(f)}


@router.put('/analyses/{aid}/wristsim/{wid}')
def wristsim_put(aid: str, wid: str, q: SimIn):
    """Start / stop a simulated wristband for a registered worker. Live data is switched on for the site if needed."""
    from . import wristsim
    f = _folder(aid)
    if q.on and not any(m['id'] == wid for m in _crew(f)):
        raise HTTPException(404, 'Register the worker first.')
    if q.on and not (f / 'live_key.json').exists():   # a key nobody knows: real wristbands get one with "Connect"
        import secrets
        _save(f / 'live_key.json', {'hash': _key_hash(secrets.token_urlsafe(24)), 'created': clock.now().isoformat(timespec='seconds'),
                                     'clothing': 'normal', 'simulatedOnly': True})
    return wristsim.set_worker(f, wid, q.on, q.scenario)


@router.delete('/analyses/{aid}/wristsim')
def wristsim_stop(aid: str, clear: bool = False):
    """Stop every simulated wristband; clear=true also deletes their readings (real wristbands' readings stay)."""
    from . import wristsim
    f = _folder(aid)
    sims = list(wristsim.load(f)['workers'])
    for w in sims:
        wristsim.set_worker(f, w, False)
    if clear and sims and (f / 'live_readings.csv').exists():
        crew = {m['id']: m for m in _crew(f)}
        names = set(sims) | {crew[w]['device'] for w in sims if crew.get(w, {}).get('device')}
        raw = f / 'live_readings.csv'
        with _live_lock.setdefault(f.name + ':append', threading.Lock()):
            d = pd.read_csv(raw)
            d = d[~d.worker.astype(str).isin(names)]
            _csv_swap(d, raw)
        if d.empty:
            (f / 'workers.json').unlink(missing_ok=True)
        else:
            _live_recompute(f, force=True)
    return {'stopped': sims, 'cleared': clear}


def wristsim_loop():
    """Every few seconds: one reading per simulated wristband, through the live path."""
    from . import wristsim
    while True:
        t0 = time.time()
        for p in ROOT.glob('*/wristsim.json') if ROOT.exists() else []:
            f = p.parent
            try:
                rows = wristsim.step(f, {m['id']: m for m in _crew(f)}, clock.now().isoformat(timespec='seconds'))
                if rows:
                    _wristband_ingest(f, pd.DataFrame(rows, columns=LIVE_COLS))
            except Exception:  # noqa: BLE001 - one site's problem must not stop the others
                traceback.print_exc()
        time.sleep(max(1.0, wristsim.STEP_S - (time.time() - t0)))


@router.get('/analyses/{aid}/live')
def live_status(aid: str):
    f = _folder(aid)
    on = (f / 'live_key.json').exists()
    w = f / 'workers.json'
    live = json.loads(w.read_text()).get('live') if w.exists() else None
    k = json.loads((f / 'live_key.json').read_text()) if on else {}
    return {'active': on, **({'since': k['created'], 'simulatedOnly': bool(k.get('simulatedOnly'))} if on else {}), 'live': live}


@router.delete('/analyses/{aid}/live')
def live_stop(aid: str):
    """Stop live data and delete it: key, raw readings, crew view and events."""
    f = _folder(aid)
    for n in ('live_key.json', 'live_readings.csv', 'workers.json', 'worker_events.json'):
        (f / n).unlink(missing_ok=True)
    return {'stopped': True}


# ---------------------------------------------------------------- Agent 1: workload & activity from cameras (engine/workload)

WORKLOAD_FRESH_S = 15 * 60  # a camera estimate stands for a worker this long after its window (then the register default)
VIDEO_TYPES = ('.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v')


def _finite(x):
    """NaN/inf -> None everywhere in a JSON-like value (missing measurements must not break the JSON)."""
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def _wl_dir(f: Path) -> Path:
    d = f / 'workload'
    (d / 'runs').mkdir(parents=True, exist_ok=True)
    return d


def _wl_links(f: Path) -> dict:
    p = _wl_dir(f) / 'links.json'
    return json.loads(p.read_text()) if p.exists() else {}


def _wl_latest(f: Path) -> dict:
    """The newest message of each camera track over all runs: {track_id: message}."""
    out = {}
    for p in sorted((_wl_dir(f) / 'runs').glob('*.json')):
        for m in json.loads(p.read_text()).get('messages', []):
            tid = m['subject']['track_id']
            if tid not in out or m['ts'] > out[tid]['ts']:
                out[tid] = m
    return out


EFFORT_HOUR_MIN = 60  # NIOSH judges heat and effort over about an hour


def _wl_for_workers(f: Path) -> dict:
    """Workload and effort (M, W) per registered worker for the crew view and the central engine.
    M is the last hour's average from the first source that has data (workload/effort.py):
      camera   the linked camera tracks' messages: pose + speed model, Pandolf, Garg or the activity table, per minute,
               with this worker's body from the register
      wrist    the wristband's movement summaries (wrist model), when no fresh camera estimate
      register the register's intensity -> typical rate
    The workload class (camera or register) stays for the NIOSH work/rest and water tables."""
    from workload import effort as EF
    from workload.workload import REGISTER, class_from_watts
    latest, info = _wl_latest(f), _wl_link_info(f)
    now = clock.now(tz=_local_tz())
    by_track: dict = {}
    for p in sorted((_wl_dir(f) / 'runs').glob('*.json')):
        for msg in json.loads(p.read_text()).get('messages', []):
            by_track.setdefault(msg['subject']['track_id'], []).append(msg)
    moves = None
    out = {}
    for m in _crew(f):  # the worker's most recent track (pieces of the same person over the day)
        body = EF.body_from_register(m)
        mine = [t for t, v in info.items() if v['worker'] == m['id'] and t in latest]
        tid = max(mine, key=lambda t: latest[t]['ts']) if mine else None
        msg = latest.get(tid) if tid else None
        entry, minutes = None, []
        if msg and (now - pd.Timestamp(msg['ts'])).total_seconds() <= WORKLOAD_FRESH_S + msg.get('window_s', 60):
            w = msg['workload']
            entry = {'class': w['class'], 'activity': msg['activity']['current'], 'source': 'camera', 'track': tid,
                     'at': msg['ts'], 'confidence': msg['quality'].get('confidence'), 'linkedBy': info[tid]['source']}
            t_end = pd.Timestamp(msg['ts'])
            for t in mine:
                for mm in by_track.get(t, []):
                    if t_end - pd.Timedelta(minutes=EFFORT_HOUR_MIN) < pd.Timestamp(mm['ts']) <= t_end:
                        e = EF.from_message(mm, body)
                        if e and e.get('metabolic_w') is not None:
                            minutes.append({**e, 'at': mm['ts'], 'activity': mm['activity'].get('current')})
        if not minutes:  # wristband movement (camera does not see the worker)
            if moves is None:
                moves = _move_rows(f)
            mv = moves[moves['worker'].astype(str) == m['id']] if len(moves) else moves
            if len(mv):
                t_end = mv['time'].max()
                for _, r in mv[mv['time'] > t_end - pd.Timedelta(minutes=EFFORT_HOUR_MIN)].iterrows():
                    feat = {EF.WRIST_COLS[c]: (float(r[c]) if c in r and pd.notna(r[c]) else None) for c in EF.WRIST_COLS}
                    e = EF.wrist_minute(feat, body)
                    if e:
                        minutes.append({**e, 'at': pd.Timestamp(r['time']).isoformat(), 'activity': None})
        if entry is None and m.get('intensity'):
            entry = {'class': REGISTER.get(m['intensity']), 'activity': None, 'source': 'register'}
        if not minutes and m.get('intensity'):
            minutes = [EF.register_minute(REGISTER.get(m['intensity']), body)]
        if minutes:
            meth = pd.Series([x['method'] for x in minutes]).value_counts()
            entry = entry or {'class': None, 'activity': None, 'source': 'wristband'}
            mw = float(np.mean([x['metabolic_w'] for x in minutes]))
            if entry.get('source') != 'register' or not entry.get('class'):
                # the effort word (chip, NIOSH work/rest and water tables) follows the watts, on the 70 kg ACGIH scale
                entry['class'] = class_from_watts(mw * 70.0 / (body.get('mass') or 70.0))
            entry.update(metabolicW=round(mw),
                         sdW=round(float(np.mean([x['sd_w'] for x in minutes]))), mMethod=str(meth.index[0]),
                         mMethods={k: int(v) for k, v in meth.items()}, mMinutes=len(minutes),
                         mNotes=sorted({n for x in minutes for n in x.get('notes', [])}),
                         mPoorViewMin=sum(1 for x in minutes if x.get('poor_view')),
                         _mSeries=[{'time': _minute_key(x['at']), 'w': x['metabolic_w'], 'activity': x.get('activity')}
                                   for x in minutes if x.get('at')])
            # the last hour minute by minute, for the worker's effort chart (several readings in a minute: their mean)
            per: dict = {}
            for x in minutes:
                if x.get('at'):
                    per.setdefault(str(x['at'])[:16], []).append(x)
            entry['mSeries'] = [{'t': k, 'w': round(float(np.mean([x['metabolic_w'] for x in v]))),
                                 'method': pd.Series([x['method'] for x in v]).mode()[0]} for k, v in sorted(per.items())]
        if entry:
            out[m['id']] = entry
    return out


def _minute_key(t) -> str:
    """Any timestamp -> local wall-clock minute 'YYYY-MM-DDTHH:MM' (Agent 1 and Agent 2 minutes are matched on it)."""
    ts = pd.Timestamp(t)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(_local_tz()).tz_localize(None)
    return ts.strftime('%Y-%m-%dT%H:%M')


GPS_KEEP_H = 24


def _gps_keep(f: Path, d: pd.DataFrame):
    """Append wristband positions (worker, time, lat, lon) to the site's GPS trail; older than GPS_KEEP_H dropped."""
    if not {'lat', 'lon'} <= set(d):
        return
    dev = _devices(f)
    cols = ['worker', 'time', 'lat', 'lon'] + (['steps'] if 'steps' in d else [])  # steps: work vs rest (Agent 2)
    new = d.dropna(subset=['lat', 'lon'])[cols].copy()
    if new.empty:
        return
    new['worker'] = new['worker'].map(lambda w: dev.get(str(w), str(w)))
    p = _wl_dir(f) / 'gps_trail.csv'
    old = pd.read_csv(p, parse_dates=['time']) if p.exists() else new.iloc[:0]
    allr = pd.concat([old, new]).drop_duplicates(['worker', 'time'])
    allr = allr[pd.to_datetime(allr['time']) >= pd.to_datetime(allr['time']).max() - pd.Timedelta(hours=GPS_KEEP_H)]
    allr.sort_values(['worker', 'time']).to_csv(p, index=False)


def _move_keep(f: Path, d: pd.DataFrame):
    """Append wristband movement summaries (worker, time, acc_*) for the effort estimate; older than GPS_KEEP_H dropped."""
    cols = [c for c in MOVE_COLS if c in d]
    if not cols:
        return
    dev = _devices(f)
    new = d.dropna(subset=cols, how='all')[['worker', 'time'] + cols].copy()
    if new.empty:
        return
    new['worker'] = new['worker'].map(lambda w: dev.get(str(w), str(w)))
    p = _wl_dir(f) / 'wrist_movement.csv'
    old = pd.read_csv(p, parse_dates=['time']) if p.exists() else new.iloc[:0]
    allr = pd.concat([old, new]).drop_duplicates(['worker', 'time'])
    allr = allr[pd.to_datetime(allr['time']) >= pd.to_datetime(allr['time']).max() - pd.Timedelta(hours=GPS_KEEP_H)]
    allr.sort_values(['worker', 'time']).to_csv(p, index=False)


def _move_rows(f: Path) -> pd.DataFrame:
    """All known wristband movement summaries: kept uploads plus live readings (local times)."""
    parts = []
    p = _wl_dir(f) / 'wrist_movement.csv'
    if p.exists():
        parts.append(pd.read_csv(p))
    live = f / 'live_readings.csv'
    if live.exists():
        d = pd.read_csv(live)
        cols = [c for c in MOVE_COLS if c in d]
        if cols and {'worker', 'time'} <= set(d):
            dev = _devices(f)
            d = d.dropna(subset=cols, how='all')[['worker', 'time'] + cols]
            d['worker'] = d['worker'].map(lambda w: dev.get(str(w), str(w)))
            parts.append(d)
    if not parts:
        return pd.DataFrame(columns=['worker', 'time'] + MOVE_COLS)
    d = pd.concat(parts)
    t = pd.to_datetime(d['time'], format='ISO8601', errors='coerce')
    if getattr(t.dt, 'tz', None) is not None:
        t = t.dt.tz_convert(_local_tz()).dt.tz_localize(None)
    return d.assign(time=t).dropna(subset=['time'])


def _gps_rows(f: Path) -> pd.DataFrame:
    """All known wristband positions: kept uploads plus live readings."""
    parts = []
    p = _wl_dir(f) / 'gps_trail.csv'
    if p.exists():
        parts.append(pd.read_csv(p))
    live = f / 'live_readings.csv'
    if live.exists():
        try:
            d = pd.read_csv(live)
        except pd.errors.EmptyDataError:   # being rewritten right now (new readings, data minimisation): none this time
            d = pd.DataFrame()
        if {'lat', 'lon', 'worker', 'time'} <= set(d):
            dev = _devices(f)
            d = d.dropna(subset=['lat', 'lon'])[['worker', 'time', 'lat', 'lon'] + (['steps'] if 'steps' in d else [])]
            d['worker'] = d['worker'].map(lambda w: dev.get(str(w), str(w)))
            parts.append(d)
    if not parts:
        return pd.DataFrame(columns=['worker', 'time', 'lat', 'lon'])
    d = pd.concat(parts)
    t = pd.to_datetime(d['time'], format='ISO8601', errors='coerce')
    if getattr(t.dt, 'tz', None) is not None:
        t = t.dt.tz_convert(_local_tz()).dt.tz_localize(None)
    return d.assign(time=t).dropna(subset=['time'])


def _cameras(f: Path) -> dict:
    p = _wl_dir(f) / 'cameras.json'
    return json.loads(p.read_text()) if p.exists() else {}


_SCENES: dict = {}  # site -> camreg.Scene (the drone point cloud, thinned; built once)


def _scene(f: Path):
    """The site's 3D scene for automatic camera calibration (workload/camreg.py), cached on disk and in memory."""
    from workload import camreg
    mf = _model_folder(f)
    key = str(mf)
    if key not in _SCENES:
        if not (mf / 'pointcloud.laz').exists():
            raise HTTPException(400, 'This site has no drone point cloud (pointcloud.laz): calibrate the camera by hand.')
        _SCENES[key] = camreg.build_scene(mf, _wl_dir(mf) / 'scene_points.npz')
    return _SCENES[key]


def _ground_for(f: Path, camera: str, ground_json: str = ''):
    """The camera's image -> site metres: from the request's 4+ points, else the camera's saved calibration (4 points:
    flat-ground homography; automatic: the camera's pose, each foot ray meeting the terrain), else None."""
    g = json.loads(ground_json) if ground_json.strip() else _cameras(f).get(camera)
    if not g:
        return None
    if g.get('method') == 'auto':
        from workload.camreg import CameraPose
        with rasterio.open(_model_folder(f) / 'model' / 'dsm.tif') as s:
            crs = s.crs
        cp = CameraPose(g['pose'], _scene(f))
        cp.crs = crs
        return cp
    from workload.geometry import Ground, lonlat_to_utm
    with rasterio.open(_model_folder(f) / 'model' / 'dsm.tif') as s:
        crs = s.crs
    gnd = Ground(g['image'], lonlat_to_utm(g['lonlat'], crs))
    gnd.crs = crs
    return gnd


class CameraIn(BaseModel):
    image: list[list[float]]
    lonlat: list[list[float]]
    size: list[int] | None = None


@router.get('/analyses/{aid}/cameras')
def cameras(aid: str):
    f = _folder(aid)
    snaps = {p.stem for p in (_wl_dir(f) / 'snapshots').glob('*.jpg')} if (_wl_dir(f) / 'snapshots').exists() else set()
    cams = _cameras(f)
    snaps = {s_ for s_ in snaps if not s_.endswith('_auto')}  # automatic-calibration check pictures are not cameras
    auto = _json(_auto_path(f), {})
    streams = _streams(f)
    live = _live_status(f)
    lc = live.get('cameras', {})

    def stream(c):  # never the address: it can hold the camera's password
        st = lc.get(c) or {'state': 'starting'}
        return {'stream': {**{k: st.get(k) for k in ('state', 'fps', 'fpsTarget', 'people', 'lastFrame', 'reconnects')},
                           'fpsTarget': streams[c].get('fps'), 'since': streams[c].get('added'), 'simulated': bool(streams[c].get('simulated')),
                           **({'activities': streams[c].get('activities')} if streams[c].get('simulated') else {})}}
    return [{'camera': c, 'calibrated': c in cams, 'snapshot': c in snaps, 'method': (cams.get(c) or {}).get('method', 'points'),
             **({'errorM': cams[c].get('errorM')} if c in cams else {}),
             **({'auto': {k: auto[c].get(k) for k in ('status', 'ground_error_m', 'inliers', 'at')}} if c in auto else {}),
             **(stream(c) if c in streams else {})}
            for c in sorted(set(cams) | snaps | set(streams))]


@router.get('/analyses/{aid}/cameras-live')
def cameras_live(aid: str):
    """The live process: each stream camera's state and frame rate, and how the slow model is being used."""
    st = _live_status(_folder(aid))
    return {'cameras': st.get('cameras', {}), 'slow': st.get('slow'), 'fast': st.get('fast'), 'at': st.get('at')}


@router.put('/analyses/{aid}/cameras/{camera}')
def calibrate_camera(aid: str, camera: str, q: CameraIn):
    """Calibrate a camera: 4+ points clicked on its picture and the same points on the site map (lon, lat). Clips from
    this camera then give positions on the map, speeds in m/s, and automatic worker recognition from wristband GPS."""
    f = _folder(aid)
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', camera):
        raise HTTPException(400, 'Camera name: letters, digits, - or _ (up to 32).')
    if len(q.image) < 4 or len(q.image) != len(q.lonlat):
        raise HTTPException(400, 'At least 4 points on the picture and the same number on the map.')
    try:
        gnd = _ground_for(f, camera, json.dumps({'image': q.image, 'lonlat': q.lonlat}))
    except ValueError as e:
        raise HTTPException(400, f'Calibration: {e}')
    cams = _cameras(f)
    cams[camera] = {'image': q.image, 'lonlat': q.lonlat, 'size': q.size, 'errorM': round(gnd.reprojection_error_m(), 2),
                    'at': clock.now_local().isoformat(timespec='seconds')}
    _save((_wl_dir(f) / 'cameras.json'), cams)
    return cams[camera]


class AutoCalIn(BaseModel):
    pin: list[float] | None = Field(None, description='[lon, lat] where the camera hangs (optional; makes the search faster)')
    fov_deg: float | None = Field(None, ge=20, le=150, description="horizontal field of view from the camera's spec sheet (optional; removes the zoom/distance ambiguity)")


def _auto_path(f: Path) -> Path:
    return _wl_dir(f) / 'cameras_auto.json'


@router.post('/analyses/{aid}/cameras/{camera}/auto-calibrate', status_code=202)
def auto_calibrate(aid: str, camera: str, q: AutoCalIn):
    """Find the camera's position, direction, zoom and lens bend from its picture and the drone's 3D model (no clicking).
    Background job; the result waits for the user to confirm it (PUT .../auto-calibrate/confirm)."""
    f = _folder(aid)
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', camera):
        raise HTTPException(400, 'Camera name: letters, digits, - or _ (up to 32).')
    if (_streams(f).get(camera) or {}).get('simulated') or (_wl_dir(f) / 'simcams' / f'{camera}.mp4').exists():
        raise HTTPException(400, 'A simulated camera shows clips from other sites: it cannot be placed on this site.')
    snap = _wl_dir(f) / 'snapshots' / f'{camera}.jpg'
    if not snap.exists():
        raise HTTPException(404, 'No picture from this camera yet: analyse a clip from it first.')
    jid = uuid.uuid4().hex[:12]
    JOBS[jid] = {'stage': 'calibrating', 'detail': '0 %', 'analysisId': aid, 'camera': camera}

    def work():
        try:
            import cv2
            from workload import camreg
            sc = _scene(f)
            pic = cv2.cvtColor(cv2.imread(str(snap)), cv2.COLOR_BGR2RGB)
            with rasterio.open(_model_folder(f) / 'model' / 'dsm.tif') as s:
                crs = s.crs
            to_xy = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
            pin = None
            if q.pin:
                x, y = to_xy.transform(q.pin[0], q.pin[1])
                pin = np.array([x - sc.origin[0], y - sc.origin[1]])
            bnd = None
            try:
                ring = json.loads((f / 'boundary.geojson').read_text())
                geom = ring.get('features', [ring])[0].get('geometry', ring) if isinstance(ring, dict) else ring
                pts = np.array([to_xy.transform(lo, la) for lo, la in geom['coordinates'][0]])
                bnd = pts - sc.origin[:2]
            except Exception:  # noqa: BLE001 - without a boundary the search uses a ring around the model
                bnd = None
            cal = camreg.register(pic, sc, pin_xy=pin, boundary_xy=bnd, fov_deg=q.fov_deg,
                                  progress=lambda p: JOBS[jid].update(detail=f'{round(100 * p)} %'))
            if cal['status'] != 'failed':
                camreg.save_overlay(pic, sc, cal, _wl_dir(f) / 'snapshots' / f'{camera}_auto.jpg')
            store = _json(_auto_path(f), {})
            store[camera] = {**cal, 'pin': q.pin, 'fov_given': q.fov_deg, 'at': clock.now_local().isoformat(timespec='seconds')}
            _save(_auto_path(f), _finite(store))
            JOBS[jid].update(stage='done', detail='', result={k: cal.get(k) for k in ('status', 'reason', 'inliers', 'ground_error_m', 'fov_deg')})
        except HTTPException as e:
            JOBS[jid].update(stage='error', error=e.detail)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            JOBS[jid].update(stage='error', error=f'Automatic calibration failed: {e}')
    threading.Thread(target=work, daemon=True).start()
    return {'jobId': jid}


@router.get('/analyses/{aid}/cameras/{camera}/auto-calibrate')
def auto_calibrate_result(aid: str, camera: str):
    """The latest automatic calibration waiting for confirmation (quality numbers; the overlay picture is separate)."""
    r = _json(_auto_path(_folder(aid)), {}).get(camera)
    if not r:
        raise HTTPException(404, 'No automatic calibration for this camera yet.')
    return {k: r.get(k) for k in ('status', 'reason', 'reasons', 'inliers', 'rms_px', 'ground_error_m', 'fov_deg', 'fov_given', 'height_m', 'tried', 'at', 'pin')}


@router.get('/analyses/{aid}/cameras/{camera}/auto-overlay')
def auto_overlay(aid: str, camera: str):
    p = _wl_dir(_folder(aid)) / 'snapshots' / f'{camera}_auto.jpg'
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', camera) or not p.exists():
        raise HTTPException(404, 'No automatic calibration picture for this camera.')
    return FileResponse(p, media_type='image/jpeg', headers={'Cache-Control': 'no-cache'})


@router.put('/analyses/{aid}/cameras/{camera}/auto-calibrate/confirm')
def auto_calibrate_confirm(aid: str, camera: str):
    """Use the automatic calibration for this camera (replaces a 4-point one)."""
    f = _folder(aid)
    r = _json(_auto_path(f), {}).get(camera)
    if not r or r.get('status') == 'failed':
        raise HTTPException(400, 'No usable automatic calibration for this camera: calibrate it by hand.')
    cams = _cameras(f)
    cams[camera] = {'method': 'auto', 'pose': {k: r[k] for k in ('K', 'dist', 'R', 't', 'ground_error_m', 'size')},
                    'size': r['size'], 'errorM': r['ground_error_m'], 'inliers': r['inliers'], 'status': r['status'],
                    'at': clock.now_local().isoformat(timespec='seconds')}
    _save((_wl_dir(f) / 'cameras.json'), _finite(cams))
    return {k: v for k, v in cams[camera].items() if k != 'pose'}


@router.delete('/analyses/{aid}/cameras/{camera}')
def delete_camera(aid: str, camera: str):
    f = _folder(aid)
    cams = _cameras(f)
    cams.pop(camera, None)
    _save((_wl_dir(f) / 'cameras.json'), cams)
    (_wl_dir(f) / 'snapshots' / f'{camera}.jpg').unlink(missing_ok=True)
    (_wl_dir(f) / 'snapshots' / f'{camera}_auto.jpg').unlink(missing_ok=True)
    auto = _json(_auto_path(f), {})
    if auto.pop(camera, None) is not None:
        _save(_auto_path(f), auto)
    s = _streams(f)
    if s.pop(camera, None) is not None:
        _write_streams(f, s)
        _live_ensure(f)
    return {'deleted': camera}


@router.get('/analyses/{aid}/cameras/{camera}/snapshot')
def camera_snapshot(aid: str, camera: str):
    p = _wl_dir(_folder(aid)) / 'snapshots' / f'{camera}.jpg'
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', camera) or not p.exists():
        raise HTTPException(404, 'No picture from this camera yet: analyse a clip from it first.')
    return FileResponse(p, media_type='image/jpeg', headers={'Cache-Control': 'no-cache'})


def _wl_georef(r: dict, gnd):
    """Site metres -> longitude/latitude in Agent 1's result, for the map and for GPS matching."""
    if gnd is None:
        return
    to_ll = Transformer.from_crs(gnd.crs, 'EPSG:4326', always_xy=True)
    for m in r['messages']:
        loc = m['location']
        if loc.get('x_m') is not None:
            lon, lat = to_ll.transform(loc['x_m'], loc['y_m'])
            loc.update(lat=round(lat, 7), lng=round(lon, 7))
    r['trailsLonLat'] = {tid: [[s_, *[round(v, 7) for v in to_ll.transform(x, y)[::-1]]] for s_, x, y in tr]
                         for tid, tr in r.pop('trails', {}).items()}


# ---------------------------------------------------------------- live camera streams (workload/live.py)

LIVE: dict = {}  # site folder -> the live process (one per site: every stream camera, one slow model)
STREAM_SCHEMES = ('rtsp://', 'rtsps://', 'http://', 'https://')


def _streams_path(f: Path) -> Path:
    return _wl_dir(f) / 'streams.json'


def _streams(f: Path) -> dict:
    """{camera: {url, fps, added}}. The address can hold the camera's password: it stays in this file (owner-only)
    and is never sent to the dashboard."""
    return _json(_streams_path(f), {})


def _write_streams(f: Path, s: dict):
    p = _streams_path(f)
    if not s:
        p.unlink(missing_ok=True)
        return
    tmp = p.with_suffix('.tmp')
    _save(tmp, s)
    private(tmp)
    tmp.replace(p)


def _live_status(f: Path) -> dict:
    st = _json(_wl_dir(f) / 'stream' / 'status.json', {})
    if st and time.time() - st.get('at', 0) > 15:  # the process stopped writing: it is not running
        st = {**st, 'cameras': {c: {**v, 'state': 'stopped'} for c, v in st.get('cameras', {}).items()}}
    return st


def _live_ensure(f: Path):
    """Start the site's live process when it has stream cameras, stop it when it has none; restart it if it died."""
    import subprocess
    import sys
    key = str(f)
    p = LIVE.get(key)
    alive = p is not None and p.poll() is None
    if _streams(f) and not alive:
        (_wl_dir(f) / 'stream').mkdir(exist_ok=True)
        log = open(_wl_dir(f) / 'stream' / 'live.log', 'ab')  # errors only (no images, no addresses)
        LIVE[key] = subprocess.Popen([sys.executable, '-m', 'workload.live', str(_wl_dir(f))], cwd=Path(__file__).resolve().parents[1],
                                     stdout=subprocess.DEVNULL, stderr=log)
    elif not _streams(f) and alive:
        p.terminate()
        LIVE.pop(key, None)


def _live_run_id(camera: str, start: dt.datetime) -> str:
    """One run file per camera and hour of live stream (a run id is 12 hex characters)."""
    import hashlib
    return hashlib.sha1(f"live|{camera}|{start.strftime('%Y%m%d%H')}".encode()).hexdigest()[:12]


def _live_ingest(f: Path) -> int:
    """Agent 1 for the live process's finished minutes: the same analysis as an uploaded clip, appended to the hour's
    run. Returns the number of minutes taken in."""
    import pickle
    from workload import agent
    from workload.terrain import for_site
    d = _wl_dir(f)
    chunks = sorted((d / 'stream' / 'chunks').glob('*.pkl')) if (d / 'stream' / 'chunks').exists() else []
    n = 0
    terr = None
    for c in chunks:
        try:
            ch = pickle.loads(c.read_bytes())  # written by our own live process (workload/live.py)
            cam = ch['camera']
            t0 = dt.datetime.fromisoformat(ch['t0']).astimezone(_local_tz())
            gnd = _ground_for(f, cam)
            if gnd is not None and terr is None:
                terr = for_site(_model_folder(f) / 'model')
            r = agent.analyse_tracks(ch['tracks'], ch['info'], camera=cam, t0=t0, ground=gnd, report_s=60.0, terrain=terr)
            _wl_georef(r, gnd)
            hour = t0.replace(minute=0, second=0, microsecond=0)
            rid = _live_run_id(cam, hour)
            rp = d / 'runs' / f'{rid}.json'
            run = _json(rp, None) or {'id': rid, 'camera': cam, 't0': hour.isoformat(timespec='seconds'), 'clip': 'live stream',
                                      'live': True, 'messages': [], 'tracks': {}, 'trailsLonLat': {},
                                      'info': {'seconds': 0, 'slowChecks': 0, 'slowReasons': {}, 'fps_used': ch['info']['fps_used']}}
            off = (t0 - hour).total_seconds()  # this minute's times -> seconds from the run's start
            run['messages'] += r['messages']
            from workload import live_trace
            live_trace.trace_minutes(f.name, r['messages'])  # stage 5: LangSmith, background, numbers only
            for tid, s_ in r['tracks'].items():
                old = run['tracks'].get(tid)
                s_ = {**s_, 'first': s_['first'] + off, 'last': s_['last'] + off}
                run['tracks'][tid] = s_ if old is None else {'frames': old['frames'] + s_['frames'], 'first': old['first'], 'last': s_['last']}
            for tid, tr in (r.get('trailsLonLat') or {}).items():
                run['trailsLonLat'].setdefault(tid, []).extend([[round(s_ + off, 2), la, lo] for s_, la, lo in tr])
            inf = run['info']
            inf['seconds'] = round(inf.get('seconds', 0) + ch['info']['seconds'], 1)
            inf['slowChecks'] = inf.get('slowChecks', 0) + r['info'].get('slowChecks', 0)
            for k, v in (ch['info'].get('slowReasons') or {}).items():
                inf['slowReasons'][k] = inf['slowReasons'].get(k, 0) + v
            inf['model'] = r['info'].get('model') or inf.get('model')
            run.update(created=clock.now_local().isoformat(timespec='seconds'), calibrated=gnd is not None,
                       calibrationErrorM=round(gnd.reprojection_error_m(), 3) if gnd is not None else None)
            tmp = rp.with_suffix('.tmp')
            _save(tmp, _finite(run))
            tmp.replace(rp)
            n += 1
        except Exception:  # noqa: BLE001 - one bad minute must not stop the others
            traceback.print_exc()
        finally:
            c.unlink(missing_ok=True)
    if n and any(_ground_for(f, c) is not None for c in _streams(f)):
        _wl_autolink(f)
    return n


def live_loop():
    """Every few seconds, for every site with stream cameras: keep its live process running, take in finished minutes."""
    while True:
        for p in sorted(ROOT.glob('*/workload')) if ROOT.exists() else []:
            f = p.parent
            try:
                if _streams(f) or str(f) in LIVE:
                    _live_ensure(f)
                if (p / 'stream' / 'chunks').exists():
                    _live_ingest(f)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        time.sleep(5)


LIFECYCLE_AT = '02:30'  # local time of the daily Agent 1 check (drift report, re-evaluation when needed)


def lifecycle_loop():
    """Once a day, for every site with Agent 1 results: drift report and, on drift or a model change, re-evaluation and
    the approval gate (workload/lifecycle.py). Runs in its own process so the engine never waits for it."""
    import subprocess
    import sys
    last = None
    while True:
        now = clock.now_naive()
        if now.strftime('%H:%M') >= LIFECYCLE_AT and last != now.date():
            last = now.date()
            for p in sorted(ROOT.glob('*/workload/runs')) if ROOT.exists() else []:
                if any(p.glob('*.json')):
                    try:
                        subprocess.run([sys.executable, '-m', 'workload.lifecycle', 'daily', p.parents[1].name],
                                       cwd=Path(__file__).resolve().parents[1], timeout=6 * 3600, capture_output=True)
                    except Exception:  # noqa: BLE001
                        traceback.print_exc()
        time.sleep(60)


def live_stop_all():
    for p in LIVE.values():
        if p.poll() is None:
            p.terminate()


class StreamIn(BaseModel):
    url: str
    fps: float = 5.0


@router.put('/analyses/{aid}/cameras/{camera}/stream')
def set_stream(aid: str, camera: str, q: StreamIn):
    """Connect a live camera (RTSP address from the camera or its recorder). The address is kept on the engine only."""
    f = _folder(aid)
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', camera):
        raise HTTPException(400, 'Camera name: letters, digits, - or _ (up to 32).')
    url = q.url.strip()
    if not url.lower().startswith(STREAM_SCHEMES) or len(url) > 1000 or any(ch.isspace() for ch in url):
        raise HTTPException(400, 'Stream address must start with rtsp:// (or rtsps://, http://, https://).')
    if not 1 <= q.fps <= 15:
        raise HTTPException(400, 'Frames per second: 1 to 15.')
    s = _streams(f)
    s[camera] = {'url': url, 'fps': q.fps, 'added': clock.now_local().isoformat(timespec='seconds')}
    _write_streams(f, s)
    _live_ensure(f)
    return {'camera': camera, 'stream': True}


class SimCamIn(BaseModel):
    folders: list[str] = Field(..., min_length=1, max_length=10)


@router.get('/analyses/{aid}/cameras-simulate')
def simcam_options(aid: str):
    """What a simulated camera can show: real construction clips (SARD, CC BY 4.0) by activity."""
    from workload import simcam
    _folder(aid)
    return {'options': simcam.options(), 'note': 'SARD clips were used in training: the Workload & Activity agent looks better on them than on a new site (held-out test: 90.8 %).'}


@router.put('/analyses/{aid}/cameras/{camera}/simulate')
def simcam_start(aid: str, camera: str, q: SimCamIn):
    """A simulated camera: a reel of real construction clips that the live process reads like a site camera (test only)."""
    from workload import simcam
    f = _folder(aid)
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', camera):
        raise HTTPException(400, 'Camera name: letters, digits, - or _ (up to 32).')
    s = _streams(f)
    if camera in s and not s[camera].get('simulated'):
        raise HTTPException(400, f'{camera} is a real camera: choose another name.')
    try:
        side = simcam.build(_wl_dir(f), camera, q.folders)
    except ValueError as e:
        raise HTTPException(400, str(e))
    s[camera] = {'url': str((_wl_dir(f) / 'simcams' / f'{camera}.mp4').resolve()), 'fps': 5.0, 'simulated': True,
                 'activities': side['folders'], 'added': clock.now_local().isoformat(timespec='seconds')}
    _write_streams(f, s)
    _live_ensure(f)
    return {'camera': camera, 'seconds': side['seconds'], 'clips': len(side['segments'])}


@router.get('/analyses/{aid}/cameras/{camera}/live')
def camera_live(aid: str, camera: str):
    """The live view: each worker's box in the picture, Agent 1's activity now (fast path) and effort over the last
    minute (from the minute messages); for a simulated camera also the true label of the clip playing."""
    from workload import simcam
    f = _folder(aid)
    o = _json(_wl_dir(f) / 'stream' / 'live' / f'{camera}.json', None)
    if not o:
        return {'live': False}
    effort = {}
    for p in sorted((_wl_dir(f) / 'runs').glob('*.json'), key=lambda p: p.stat().st_mtime)[-6:]:
        r = _json(p, {}) or {}
        if r.get('camera') != camera:
            continue
        for m in r.get('messages') or []:
            tid = (m.get('subject') or {}).get('track_id')
            w = m.get('workload') or {}
            mw = w.get('metabolic_w_person') or w.get('metabolic_w')   # [low, high] W over the minute
            if tid and isinstance(mw, list) and len(mw) == 2:
                effort[tid] = {'lo': mw[0], 'hi': mw[1], 'class': w.get('class'), 'ts': m.get('ts')}
    links = _wl_link_info(f)
    people = [{**x, 'effort': effort.get(x['track']), 'worker': (links.get(x['track']) or {}).get('worker')} for x in o.get('people', [])]
    return {'live': time.time() - o.get('at', 0) < 10, 'w': o.get('w'), 'h': o.get('h'), 'simulated': o.get('simulated'), 'people': people,
            'truth': simcam.label_at(_wl_dir(f), camera, o.get('pos')) if o.get('simulated') else None,
            'picture': 'live' if o.get('simulated') and (_wl_dir(f) / 'stream' / 'live' / f'{camera}.jpg').exists() else 'snapshot'}


@router.get('/analyses/{aid}/cameras/{camera}/live.jpg')
def camera_live_jpg(aid: str, camera: str):
    """The current picture of a SIMULATED camera only (public clips). A real camera's live picture is never served."""
    f = _folder(aid)
    if not (_streams(f).get(camera) or {}).get('simulated'):
        raise HTTPException(404, 'Live pictures exist for simulated cameras only.')
    p = _wl_dir(f) / 'stream' / 'live' / f'{camera}.jpg'
    if not p.exists():
        raise HTTPException(404, 'No picture yet.')
    return FileResponse(p, media_type='image/jpeg', headers={'Cache-Control': 'no-store'})


@router.delete('/analyses/{aid}/cameras/{camera}/stream')
def delete_stream(aid: str, camera: str):
    """Disconnect a camera: it leaves the camera list (stream, still photo, calibration, live view). The activity
    results already recorded stay."""
    f = _folder(aid)
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', camera):
        raise HTTPException(400, 'Camera name: letters, digits, - or _ (up to 32).')
    d = _wl_dir(f)
    for p in (d / 'snapshots' / f'{camera}.jpg', d / 'snapshots' / f'{camera}_auto.jpg',
              d / 'stream' / 'live' / f'{camera}.json', d / 'stream' / 'live' / f'{camera}.jpg'):
        p.unlink(missing_ok=True)
    for p in (d / 'cameras.json', _auto_path(f)):
        c = _json(p, None)
        if isinstance(c, dict) and camera in c:
            c.pop(camera)
            _save(p, c)
    s = _streams(f)
    if (s.get(camera) or {}).get('simulated'):   # a simulated camera: its reel and live view go too
        from workload import simcam
        simcam.remove(_wl_dir(f), camera)
        for ext in ('.json', '.jpg'):
            (_wl_dir(f) / 'stream' / 'live' / f'{camera}{ext}').unlink(missing_ok=True)
    s.pop(camera, None)
    _write_streams(f, s)
    _live_ensure(f)
    return {'camera': camera, 'stream': False}


def _wl_autolink(f: Path) -> dict:
    """Recognise workers on camera from their wristband GPS (workload/identity.py); kept in links_auto.json."""
    from workload import identity
    rows = []
    for p in sorted((_wl_dir(f) / 'runs').glob('*.json')):
        r = json.loads(p.read_text())
        t0 = pd.Timestamp(r.get('t0') or r['created']).tz_convert(_local_tz()).tz_localize(None)
        for tid, tr in (r.get('trailsLonLat') or {}).items():
            rows += [{'track': tid, 'time': t0 + pd.Timedelta(seconds=s), 'lat': la, 'lon': lo} for s, la, lo in tr]
    gps = _gps_rows(f)
    out = {}
    if rows and not gps.empty:
        tr = pd.DataFrame(rows)
        lat0, lon0 = float(tr['lat'].mean()), float(tr['lon'].mean())
        ref = tr['time'].min()
        out = identity.link(identity.frames_from_lonlat(tr, 'track', (lat0, lon0), ref),
                            identity.frames_from_lonlat(gps, 'worker', (lat0, lon0), ref))
        known = {m['id'] for m in _crew(f)}
        out = {t: v for t, v in out.items() if v['worker'] in known}
    _save((_wl_dir(f) / 'links_auto.json'), out)
    return out


def _wl_link_info(f: Path) -> dict:
    """Who each track is: manual links win over automatic (GPS) ones. {track: {worker, source, confidence}}."""
    p = _wl_dir(f) / 'links_auto.json'
    auto = json.loads(p.read_text()) if p.exists() else {}
    man = _wl_links(f)
    info = {t: {'worker': v['worker'], 'source': 'gps', 'confidence': v['confidence'], 'medianM': v.get('median_m')} for t, v in auto.items()}
    taken = {w for w in man.values() if w != '-'}
    info = {t: v for t, v in info.items() if v['worker'] not in taken and t not in man}  # hand links win
    info.update({t: {'worker': w, 'source': 'manual', 'confidence': 1.0} for t, w in man.items() if w != '-'})
    return info


def _run_clip(video_path: Path, progress, snapshot: Path | None = None, timeout_s: float = 3600):
    """Agent 1's perception (detection, tracking, pose: PyTorch) in its own process (workload/run_clip.py); returns
    (tracks, info). The engine never loads PyTorch: its OpenMP runtime and XGBoost's break each other in one process."""
    import pickle
    import subprocess
    import sys
    out = video_path.with_suffix('.pkl')
    args = [sys.executable, '-m', 'workload.run_clip', str(video_path), str(out)] + (['--snapshot', str(snapshot)] if snapshot else [])
    proc = subprocess.Popen(args, cwd=Path(__file__).resolve().parents[1], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    prog = Path(str(out) + '.progress')
    start = time.monotonic()
    try:
        while proc.poll() is None:
            if prog.exists():
                try:
                    progress(float(prog.read_text() or 0))
                except ValueError:
                    pass
            if time.monotonic() - start > timeout_s:
                proc.kill()
                raise RuntimeError('Video analysis took too long and was stopped.')
            time.sleep(1)
        if proc.returncode != 0 or not out.exists():
            err = [x for x in (proc.stderr.read() or '').strip().splitlines() if x.strip()]
            raise RuntimeError(f'Video analysis failed: {err[-1] if err else f"exit {proc.returncode}"}')
        d = pickle.loads(out.read_bytes())
        return d['tracks'], d['info']
    finally:
        out.unlink(missing_ok=True)
        prog.unlink(missing_ok=True)


@router.post('/analyses/{aid}/workload/video')
def workload_video(aid: str, file: UploadFile = File(...), camera: str = Form('cam1'), ground: str = Form(''),
                   start: str = Form('')):
    """Run Agent 1 on a site video clip (the live version reads camera streams on the edge box). The clip is
    processed and then deleted: only tracks, activities and workload estimates are kept.
    ground: optional JSON {"image": [[u, v], ...], "lonlat": [[lon, lat], ...]} with 4+ ground points (calibration);
    start: optional ISO time the clip began (default: now minus its length)."""
    f = _folder(aid)
    if not file.filename or not file.filename.lower().endswith(VIDEO_TYPES):
        raise HTTPException(400, f'Video file needed ({", ".join(VIDEO_TYPES)}).')
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', camera):
        raise HTTPException(400, 'Camera name: letters, digits, - or _ (up to 32).')
    d = _wl_dir(f)
    jid = uuid.uuid4().hex[:12]
    tmp = d / f'upload-{jid}{Path(file.filename).suffix.lower()}'
    with open(tmp, 'wb') as out:
        shutil.copyfileobj(file.file, out)
    try:
        gnd = _ground_for(f, camera, ground)  # the request's points, else the camera's saved calibration
    except (ValueError, KeyError, TypeError) as e:
        tmp.unlink(missing_ok=True)
        raise HTTPException(400, f'Ground points: {e}')
    JOBS[jid] = {'stage': 'workload', 'detail': '0 %', 'analysisId': aid}

    def work():
        from workload import video
        try:
            info = video.probe(str(tmp))
            t0 = pd.Timestamp(start).to_pydatetime() if start else (clock.now(tz=_local_tz()) - pd.Timedelta(seconds=info.get('seconds') or 0)).to_pydatetime()
            if t0.tzinfo is None:
                t0 = t0.replace(tzinfo=_local_tz())
            (d / 'snapshots').mkdir(exist_ok=True)
            snap = d / 'snapshots' / f'{camera}.jpg'
            tracks, info = _run_clip(tmp, lambda p: JOBS[jid].update(detail=f'{round(100 * p)} %'),
                                     None if snap.exists() else snap)
            from workload import agent
            from workload.terrain import for_site
            terr = for_site(_model_folder(f) / 'model') if gnd is not None else None  # slope where each worker walks
            r = agent.analyse_tracks(tracks, info, camera=camera, t0=t0, ground=gnd, report_s=60.0, terrain=terr)
            _wl_georef(r, gnd)
            r['t0'] = t0.isoformat(timespec='seconds')
            r.update(id=jid, camera=camera, created=clock.now_local().isoformat(timespec='seconds'),
                     clip=file.filename, calibrated=gnd is not None,
                     calibrationErrorM=round(gnd.reprojection_error_m(), 3) if gnd is not None else None)
            _save((d / 'runs' / f'{jid}.json'), _finite(r))
            linked = _wl_autolink(f) if gnd is not None else {}
            JOBS[jid].update(stage='done', detail='', tracks=len(r['tracks']), messages=len(r['messages']), autoLinked=len(linked))
        except Exception as e:  # noqa: BLE001 - reported to the user
            traceback.print_exc()
            JOBS[jid].update(stage='error', error=str(e))
        finally:
            tmp.unlink(missing_ok=True)  # privacy: the video is never kept
    threading.Thread(target=work, daemon=True).start()
    return {'jobId': jid, 'analysisId': aid}


@router.get('/analyses/{aid}/workload')
def workload_view(aid: str):
    """Agent 1 results for the site: runs, each track's latest estimate and activity timeline, links to workers."""
    from workload.workload import class_from_watts
    f = _folder(aid)
    runs = []
    for p in sorted((_wl_dir(f) / 'runs').glob('*.json'), key=lambda q: q.stat().st_mtime, reverse=True):
        r = json.loads(p.read_text())
        runs.append({'id': r['id'], 'camera': r['camera'], 'created': r['created'], 'clip': r.get('clip'),
                     'seconds': r['info'].get('seconds'), 'tracks': len(r['tracks']), 'model': r['info'].get('model'),
                     'calibrated': r.get('calibrated', False)})
    gps_p = _wl_dir(f) / 'gps_trail.csv'
    auto_p = _wl_dir(f) / 'links_auto.json'
    live_p = f / 'live_readings.csv'
    newest = max([p.stat().st_mtime for p in (gps_p, live_p) if p.exists()] or [0])
    if newest and (not auto_p.exists() or auto_p.stat().st_mtime < newest):
        _wl_autolink(f)  # new wristband positions since the last matching
    info = _wl_link_info(f)
    tracks = []
    for p in sorted((_wl_dir(f) / 'runs').glob('*.json')):
        r = json.loads(p.read_text())
        by = {}
        for m in r['messages']:
            by.setdefault(m['subject']['track_id'], []).append(m)
        for tid, ms in by.items():
            last = ms[-1]
            li = info.get(tid) or {}
            ref = (last.get('effort') or {}).get('reference') or {}
            if ref.get('metabolic_w') is not None:  # effort (70 kg reference until the track is linked to a worker)
                wl_class = class_from_watts(ref['metabolic_w'])
                mw = [max(ref['metabolic_w'] - (ref.get('sd_w') or 0), 0), ref['metabolic_w'] + (ref.get('sd_w') or 0)]
            else:
                wl_class, mw = last['workload']['class'], last['workload']['metabolic_w']
            tracks.append({'track': tid, 'run': r['id'], 'camera': r['camera'], 'worker': li.get('worker'),
                           'linkedBy': li.get('source'), 'linkConfidence': li.get('confidence'), 'onMap': tid in (r.get('trailsLonLat') or {}),
                           'activity': last['activity']['current'], 'workload': wl_class,
                           'classProbs': last['workload']['class_probs'], 'metabolicW': mw,
                           'confidence': last['quality'].get('confidence'),
                           'flags': last['quality'].get('flags', []), 'at': last['ts'], 'location': last['location'],
                           'bouts': [b for m in ms for b in m['activity']['bouts']], 'source': last['activity'].get('source'),
                           'intensity': {k: last['intensity'].get(k) for k in ('speed_mps', 'motion_energy', 'repetition_per_min', 'trunk_flexion_pct')}})
    tracks.sort(key=lambda t: t['at'], reverse=True)
    return _finite({'runs': runs, 'tracks': tracks, 'workers': {k: _strip_private(v) for k, v in _wl_for_workers(f).items()},
                    'cameras': cameras(aid)})


class LinkIn(BaseModel):
    track: str
    worker: str | None = None


@router.put('/analyses/{aid}/workload/link')
def workload_link(aid: str, q: LinkIn):
    """Tie a camera track to a registered worker by hand. worker = a code: that worker; "" (empty): nobody (rejects an
    automatic GPS link); null: back to automatic. Hand links always win over GPS links."""
    f = _folder(aid)
    if q.worker and q.worker not in {m['id'] for m in _crew(f)}:
        raise HTTPException(400, 'Unknown worker code.')
    links = {t: w for t, w in _wl_links(f).items() if t != q.track and (not q.worker or w != q.worker)}
    if q.worker is not None:
        links[q.track] = q.worker or '-'
    _save((_wl_dir(f) / 'links.json'), links)
    return links


@router.delete('/analyses/{aid}/workload/{run}')
def workload_delete(aid: str, run: str):
    f = _folder(aid)
    if not re.fullmatch(r'[0-9a-f]{12}', run):
        raise HTTPException(400)
    (_wl_dir(f) / 'runs' / f'{run}.json').unlink(missing_ok=True)
    return {'deleted': run}


# ---------------------------------------------------------------- Agent 2: exposure & recovery (engine/exposure)

EXPOSURE_RADIUS_M = 4.0  # typical wrist GPS error: conditions are averaged over this radius around a position


FORECAST_ERR_MIN_HOURS = 6  # checked hours (forecast kept next to the station's measurement) before an error is shown


def _forecast_wbgt_error(f: Path) -> dict | None:
    """How far the forecast weather's WBGT was from the station's on this site: over the hours where the station replaced
    the forecast and the forecast was kept (heatsim/met.merge). Same radiant temperature on both sides (air temperature
    + 20 °C, a sunny site), so only the weather's error counts, not the shade model's. RMSE and mean bias, °C."""
    from heatsim.wbgt import wbgt_paper
    d = []
    for g in [f, *(ROOT / x for x in [_meta(f).get('forecastId')] if x)]:
        for h in _json(g / 'weather.json', {}).get('hours', []):
            fc = h.get('forecast') or {}
            if h.get('fromStation') and None not in (h.get('ta'), h.get('rh'), fc.get('ta'), fc.get('rh')):
                tm = h['ta'] + 20.0
                d.append(float(wbgt_paper(tm, fc['ta'], fc['rh'], fc.get('ws') or 1.0)[0] - wbgt_paper(tm, h['ta'], h['rh'], h.get('ws') or 1.0)[0]))
    if len(d) < FORECAST_ERR_MIN_HOURS:
        return {'hours': len(d), 'rmse': None, 'bias': None}
    a = np.array(d)
    return {'hours': len(d), 'rmse': round(float(np.sqrt((a ** 2).mean())), 1), 'bias': round(float(a.mean()), 1)}


COOLED_RADIUS_M = 8.0  # an air-conditioned rest place marked by one point covers about one room or container


def _exposure_heat(f: Path):
    """Thermal conditions at (lat, lon, time) on this site: the analysis' hourly WBGT, Tmrt and shade maps by clock hour
    (each hourly value covers the hour ending at its time), or the live simulation within 60 min of its time."""
    from shapely.geometry import Polygon
    from exposure.agent import Heat
    res = json.loads((f / 'risk' / 'result.json').read_text())
    site = ROOT / _meta(f)['forecastOf'] if _meta(f).get('forecastOf') else f
    cache = {}

    def grid(p):
        if p not in cache:
            with rasterio.open(p) as s_:
                a = s_.read(1).astype(np.float32)
                if s_.nodata is not None and np.isfinite(s_.nodata):
                    a[a == s_.nodata] = np.nan
                cache[p] = (a, s_.transform, Transformer.from_crs('EPSG:4326', s_.crs, always_xy=True))
        return cache[p]

    def sample(p, lat, lon, radius_m: float = EXPOSURE_RADIUS_M):
        """Mean over the area the position may be in (GPS error), not one pixel: a worker resting in a small patch
        of shade is still found in it when the fix is off by a few metres."""
        if p is None:
            return np.nan
        a, tr, to = grid(p)
        x, y = to.transform(lon, lat)
        r, c = rasterio.transform.rowcol(tr, x, y)
        k = max(0, int(round(radius_m / abs(tr.a))))
        win = a[max(r - k, 0):r + k + 1, max(c - k, 0):c + k + 1]
        if win.size == 0 or not np.isfinite(win).any():
            return np.nan
        return float(np.nanmean(win))

    now_p = site / 'now' / 'now.json'
    now_t = pd.Timestamp(json.loads(now_p.read_text())['time']) if now_p.exists() else None
    mf = _model_folder(f) / 'model'
    bld = f / 'workload' / 'buildings.tif'  # 1 where the site model has a building (DSM >= 2.5 m above the DEM)
    if not bld.exists() and (mf / 'dsm.tif').exists():
        with rasterio.open(mf / 'dsm.tif') as a_, rasterio.open(mf / 'dem.tif') as b_:
            mask = ((a_.read(1) - b_.read(1)) >= 2.5).astype(np.float32)
            prof = a_.profile | {'dtype': 'float32', 'nodata': None, 'compress': 'deflate', 'count': 1}
        bld.parent.mkdir(exist_ok=True)
        with rasterio.open(bld, 'w', **prof) as d_:
            d_.write(mask, 1)

    now_measured = bool(now_p.exists() and (json.loads(now_p.read_text()).get('measured') or {}).get('ta') is not None)
    wx = _json(f / 'weather.json', {}).get('hours', [])
    from_station = {int(h['time'][11:13]): bool(h.get('fromStation')) for h in wx}

    def at(lat, lon, t):
        if now_t is not None and abs((t - now_t).total_seconds()) <= 3600:
            w, tm, sh = (sample(site / 'now' / f'{k}.tif', lat, lon) for k in ('WBGT', 'Tmrt', 'Shadow'))
            measured = now_measured
        else:
            h = (t + pd.Timedelta(minutes=59)).hour  # 13:30 -> the 14:00 map (13:00-14:00)
            measured = from_station.get(h, False)
            w = sample(next((f / 'risk').glob(f'WBGT_*T{h:02d}.tif'), None), lat, lon)
            tm = sample(next((f / 'solweig').glob(f'Tmrt_*_{h:02d}00*.tif'), None), lat, lon)
            sh = sample(next((f / 'solweig').glob(f'Shadow_*_{h:02d}00*.tif'), None), lat, lon)
        indoor = sample(bld, lat, lon) if bld.exists() else np.nan  # share of the area under a roof
        return {'wbgt': w, 'tmrt': tm, 'shade': sh, 'indoor': indoor, 'wbgt_indoor': room(t) if indoor >= 0.5 else np.nan,
                'measured': measured}

    rooms: dict = {}

    def room(t):
        """WBGT in a room without air conditioning: the site air without sun (globe = air temperature):
        0.7 Tw + 0.3 Ta. The roof's map value is the roof top in the sun, not the room."""
        from heatsim.wbgt import wbgt_paper
        h = pd.Timestamp(t).floor('h')
        if h not in rooms:
            met = _site_met(f, pd.Timestamp(t))
            rooms[h] = (float(wbgt_paper(met['ta'], met['ta'], met['rh'], met['ws'])[0])
                        if met and met.get('ta') is not None and met.get('rh') is not None else np.nan)
        return rooms[h]

    deg = EXPOSURE_RADIUS_M / 111_320  # a position this close to a mapped cool area counts as in it
    cool = [Polygon(c['ring']).buffer(deg) for c in res.get('coolAreas', []) if len(c['ring']) >= 3]
    zones = [(z['label'], z['category'], Polygon(z['ring'])) for z in res.get('zones', []) if len(z['ring']) >= 3]
    from shapely.geometry import Point
    cooled = [Point(c['lon'], c['lat']).buffer((c.get('radiusM') or COOLED_RADIUS_M) / 111_320 + deg)
              for c in _site_rules_for(f)['cooledRest']]
    rules = _site_rules_for(f)
    places = [{'kind': 'cooled', 'name': c.get('name') or None, 'poly': Point(c['lon'], c['lat']).buffer((c.get('radiusM') or COOLED_RADIUS_M) / 111_320)}
              for c in rules['cooledRest']]
    places += [{'kind': 'shade', 'n': i + 1, 'poly': Polygon(c['ring'])} for i, c in enumerate(res.get('coolAreas', [])) if len(c['ring']) >= 3]
    hot95: dict = {}

    def site_now(t):
        """The site as a whole at t, for minutes without a GPS position (Agent 4): the WBGT without sun (the lowest a
        worker can be in) and the 95th percentile of the hour's map (the hot side)."""
        h = (pd.Timestamp(t) + pd.Timedelta(minutes=59)).hour
        if h not in hot95:
            p = next((f / 'risk').glob(f'WBGT_*T{h:02d}.tif'), None)
            a = grid(p)[0] if p is not None else None
            hot95[h] = float(np.nanpercentile(a, 95)) if a is not None and np.isfinite(a).any() else np.nan
        return {'shade': room(t), 'p95': hot95[h]}
    return Heat(at=at, cool_areas=cool, zones=zones, cooled=cooled, forecast_err=_forecast_wbgt_error(f), places=places, site=site_now)


CAMERA_FIX_GAP = pd.Timedelta(minutes=2)  # a camera position is used only where the GPS has no fix this close


def _camera_fixes(f: Path, worker: str) -> pd.DataFrame:
    """Where the worker's linked camera tracks saw them (ground positions from the camera's calibration), one per
    minute: Agent 2's position when the wristband GPS has no fix (next to steel frames, cranes, concrete cores)."""
    info = _wl_link_info(f)
    tracks = {t for t, v in info.items() if v['worker'] == worker}
    rows = []
    for p in sorted((_wl_dir(f) / 'runs').glob('*.json')) if tracks else []:
        r = json.loads(p.read_text())
        trails = {t: v for t, v in (r.get('trailsLonLat') or {}).items() if t in tracks}
        if not trails:
            continue
        t0 = pd.Timestamp(r.get('t0') or r['created']).tz_convert(_local_tz()).tz_localize(None)
        rows += [{'time': t0 + pd.Timedelta(seconds=s_), 'lat': la, 'lon': lo} for tr in trails.values() for s_, la, lo in tr]
    if not rows:
        return pd.DataFrame(columns=['time', 'lat', 'lon'])
    d = pd.DataFrame(rows)
    return d.groupby(d['time'].dt.floor('min'))[['lat', 'lon']].mean().reset_index()


def _with_camera_fixes(f: Path, worker: str, g: pd.DataFrame) -> pd.DataFrame:
    """The worker's GPS rows plus camera positions for the minutes without a GPS fix (src 'gps' / 'camera')."""
    g = g.assign(src='gps')
    cam = _camera_fixes(f, worker)
    if cam.empty:
        return g
    fixes = g.dropna(subset=['lat', 'lon'])['time'].sort_values()
    if len(fixes):
        near = pd.merge_asof(cam[['time']].sort_values('time'), pd.DataFrame({'time': fixes, 'fix': fixes}), on='time',
                             direction='nearest')['fix']
        cam = cam[((near - cam['time']).abs() > CAMERA_FIX_GAP).fillna(True).to_numpy()]
    return pd.concat([g, cam.assign(worker=worker, src='camera')], ignore_index=True).sort_values('time')


def _agent1_for(f: Path, worker: str):
    """Agent 1's activity per minute for a worker (from camera tracks linked to them), with the period's confidence:
    Agent 2 trusts a camera "idle" as rest only when the camera was sure."""
    info = _wl_link_info(f)
    tracks = {t for t, v in info.items() if v['worker'] == worker}
    acts = []
    if not tracks:
        return None
    for p in (_wl_dir(f) / 'runs').glob('*.json'):
        for m in json.loads(p.read_text()).get('messages', []):
            if m['subject']['track_id'] in tracks:
                for b in m['activity'].get('bouts', []):
                    s0, e0 = pd.Timestamp(b['start']), pd.Timestamp(b['end'])
                    for t in pd.date_range(s0, e0, freq='1min'):
                        acts.append({'time': t.tz_convert(_local_tz()).tz_localize(None) if t.tzinfo else t, 'activity': b['label'],
                                     'conf': b.get('conf')})
    return pd.DataFrame(acts) if acts else None


def _working_m(wl_: dict, m_series: list[dict], reg_w: dict | None) -> float:
    """The working M for work minutes nothing measured (workrest.hour_twa's m_default). Agent 1's M, unless it came from
    rest only (the camera saw the worker only while resting, e.g. working inside the building and resting outside):
    rest is not the work, so the register's typical rate for the trade, else the engine's cautious default (very heavy).
    SOLGUARD-Bench 1.3.0 close calls: the rest M (184 W) stood in for unseen heavy work and gave "back to work" over the limit."""
    from central.engine import ACGIH_W, UNKNOWN_EFFORT
    from workload.workload import REGISTER
    rest_only = wl_.get('activity') == 'idle' or (m_series and all(m.get('activity') == 'idle' for m in m_series))
    if wl_.get('metabolicW') and not rest_only:
        return wl_['metabolicW']
    if not rest_only and wl_.get('class'):
        return ACGIH_W[wl_['class']]
    return ACGIH_W[REGISTER.get((reg_w or {}).get('intensity')) or UNKNOWN_EFFORT]


def _rest_rule(f: Path, rules: dict, body: dict, kind: str, cav: float, clothing: str | None, m_series: list[dict],
               m_default: float, activity: str | None):
    """The rest needed for one worker's last hour (heatsim/workrest.rest_needed): NIOSH at their effort and WBGT, the
    site's country rule (Qatar's WBGT stop, Abu Dhabi's TWL zone at their place and work type) and the planned regime."""
    from heatsim import twl as TWL, workrest as WR
    twl_cache: dict = {}

    def rule(rows: list[dict], t) -> dict:
        hour = WR.hour_twa(rows, m_series, body, rules['plannedRegime'], m_default)
        last = rows[-1] if rows else {}
        zone = None
        if rules['twl'] and last.get('tmrt') is not None:
            key = (pd.Timestamp(t).floor('h'), round(last['tmrt']))
            if key not in twl_cache:
                twl_cache[key] = _twl_now(f, {'_tmrt': last['tmrt'], '_time': pd.Timestamp(t).isoformat()}, clothing)
            heavy = WR.is_heavy(activity, (hour or {}).get('mWork') or m_default)
            zone = TWL.zone(twl_cache[key], heavy)
        return WR.rest_needed(hour, kind, cav, rules, last.get('wbgt'), zone) | {'hour': hour}
    return rule


def _exposure_run(f: Path, keep_minutes: bool = False, wl: dict | None = None, labelled: list | None = None) -> dict:
    """Agent 2 for every worker with positions: {worker: result} (with the per-minute frame when keep_minutes).
    Each worker's rest needed uses their effort (Agent 1), their limit (Agent 4: REL when acclimatized, else RAL),
    their clothing (register) and the site's heat rules. labelled (a list): collects the minutes the camera saw, with the
    steps and effort on them, for the site's threshold calibration (exposure/calibrate.py)."""
    calibrating = labelled is not None
    from acclimatization import agent as A4
    from exposure.agent import analyse_worker
    from heatsim import niosh, workrest as WR
    from workload import effort as EF
    gps = _gps_rows(f)
    reg = {m['id']: m for m in _crew(f)}
    seen = {v['worker'] for v in _wl_link_info(f).values()} & set(reg)  # on camera: a position even without GPS
    if (gps.empty and not seen) or not (f / 'risk' / 'result.json').exists():
        return {}
    heat = _exposure_heat(f)
    wl = wl if wl is not None else _wl_for_workers(f)
    rules = _site_rules_for(f)
    days = _json(f / 'worker_days.json', {})
    wj = _json(f / 'workers.json', {})
    upload_clothing = 'vapour_barrier' if wj.get('clothing') == 'impermeable' else None
    today = gps['time'].max().date() if len(gps) else clock.today()
    from exposure.calibrate import thresholds as tuned
    th = tuned(_json(f / 'exposure_calibration.json', {}).get('thresholds'))
    out = {}
    by = {str(w): g for w, g in gps.groupby('worker')} if len(gps) else {}
    for w in sorted({*by, *seen}):
        g = by.get(w, pd.DataFrame(columns=['worker', 'time', 'lat', 'lon']))
        wl_ = wl.get(w) or {}
        clothing = (reg.get(w) or {}).get('clothing') or upload_clothing
        acclimatized = bool(A4.assess(days.get(w, {}), reg.get(w), today, full_day_min=WR.full_day_min(rules, today)).get('acclimatized'))
        kind = 'REL' if acclimatized else 'RAL'
        cav = niosh.CAV.get(clothing if clothing in niosh.CAV else 'work_clothes', 0.0)
        m_series = wl_.get('_mSeries') or []
        m_default = _working_m(wl_, m_series, reg.get(w))  # as the central engine
        zp = _zone_plan_at(f, g.iloc[-1]['lat'], g.iloc[-1]['lon']) if len(g) else None   # the supervisor's plan for their zone
        rules_w = {**rules, 'plannedRegime': f"{zp['work']}/{zp['rest']}"} if zp else rules
        rule = _rest_rule(f, rules_w, EF.body_from_register(reg.get(w)), kind, cav, clothing, m_series, m_default, wl_.get('activity'))
        steps = g[['time', 'steps']].dropna() if 'steps' in g else None
        r = analyse_worker(_with_camera_fixes(f, w, g)[['time', 'lat', 'lon', 'src']], heat, agent1=_agent1_for(f, w), steps=steps, m_series=m_series,
                           rest_rule=rule, ban=(lambda t: WR.ban_active(rules, t.to_pydatetime())) if rules['ban'] else None,
                           keep_minutes=keep_minutes or calibrating, thresholds=th, off=lambda ts: _off_mask(f, ts))
        if calibrating and r and r.get('_minutes') is not None:
            a1 = _agent1_for(f, w)
            if a1 is not None:
                labelled.append(r['_minutes'][['time', 'steps_rate', 'effort_w']].merge(a1, on='time', how='inner'))
            if not keep_minutes:
                r.pop('_minutes')
        if r:
            out[w] = r
    return out


def calibrate_exposure(f: Path) -> dict:
    """Tune Agent 2's work/rest thresholds on this site's sure camera minutes and save them (exposure_calibration.json)."""
    from exposure import calibrate as C
    labelled: list = []
    _exposure_run(f, labelled=labelled)
    d = pd.concat(labelled) if labelled else pd.DataFrame(columns=['activity', 'conf', 'steps_rate', 'effort_w'])
    res = {'at': clock.now_naive().isoformat(timespec='seconds'), 'minutes': int(len(d)), 'thresholds': C.tune(d)}
    _save((f / 'exposure_calibration.json'), res, default=float)
    _EXPOSURE_CACHE.pop(f.name, None)
    return res


def _exposure_all(f: Path) -> dict:
    from exposure.agent import message
    now = clock.now_local()
    return {w: _finite(message(w, r, now)) for w, r in _exposure_run(f).items()}


@router.get('/analyses/{aid}/exposure')
def exposure(aid: str):
    """Agent 2 for every worker with positions: cumulative heat exposure, time in high-risk conditions, work/rest
    pattern, recovery adequacy (NIOSH work/rest) and current exposure."""
    f = _folder(aid)
    return {'workers': _exposure_all(f), 'computedAt': clock.now_local().isoformat(timespec='seconds')}


_EXPOSURE_CACHE: dict = {}


def _iso_blocks(f: Path, mins: pd.DataFrame) -> list[dict]:
    """Agent 2's minutes of today as ISO 7933 blocks (heatsim/iso7933.py): air, humidity and wind from the site weather,
    radiant temperature where the worker was (SOLWEIG Tmrt; the air temperature indoors), the measured effort where
    there is one (the working M is filled in later by the engine) and the share of work minutes. The air-conditioned
    rest place is its own climate."""
    from heatsim import iso7933 as ISO
    mins = mins[mins['time'].dt.date == mins['time'].max().date()]
    out, met_by = [], {}
    for _, b in mins.groupby(mins['time'].dt.floor(f'{ISO.BLOCK_MIN}min')):
        t = b['time'].iloc[0]
        if bool(b['cooled'].mean() >= 0.5):
            c = ISO.COOLED
        else:
            h = t.floor('h')
            if h not in met_by:
                met_by[h] = _site_met(f, t) or {}
            met = met_by[h]
            if met.get('ta') is None or met.get('rh') is None:
                continue
            inside = bool((b['indoor'].fillna(0) >= 0.5).mean() >= 0.5)
            tr = float(b['tmrt'].mean()) if b['tmrt'].notna().any() and not inside else float(met['ta'])
            c = dict(ta=float(met['ta']), tr=tr, rh=float(met['rh']), v=0.3 if inside else float(met.get('ws') or 1.0))
        eff = b['effort_w'][b['state'] == 'work'] if 'effort_w' in b else pd.Series(dtype=float)
        out.append({**c, 'minutes': len(b), 'work': float((b['state'] == 'work').mean()),
                    'm_work': float(eff.mean()) if eff.notna().any() else None})
    return out


def _exposure_brief(f: Path, wl: dict | None = None) -> dict:
    """Per worker, what supervisors need (no health data): heat now, time in high-risk heat, recovery status, minutes
    since an adequate cool break. Recomputed at most once a minute."""
    key = f.name
    hit = _EXPOSURE_CACHE.get(key)
    if hit and time.monotonic() - hit[0] < 60:
        return hit[1]
    from exposure.agent import message
    hours, hour_twa, rest_rule_out, iso_in = {}, {}, {}, {}
    try:
        now = clock.now_local()
        full = {}
        for w, r in _exposure_run(f, keep_minutes=True, wl=wl).items():
            mins = r.pop('_minutes', None)
            hour_twa[w], rest_rule_out[w] = r.get('_hour'), r.get('_rest')
            if mins is not None and len(mins):
                last = mins[mins['time'] > mins['time'].max() - pd.Timedelta(minutes=60)]
                hours[w] = [{'time': _minute_key(t), 'state': st, 'wbgt': None if pd.isna(wb) else float(wb)}
                            for t, st, wb in zip(last['time'], last['state'], last['wbgt'])]
                iso_in[w] = _iso_blocks(f, mins)
            full[w] = _finite(message(w, r, now))
    except Exception:  # noqa: BLE001 - the crew view must not fail because of this
        traceback.print_exc()
        full = {}
    brief = {w: {'wbgt': m['current']['wbgt'], 'wbgt60': m['current'].get('wbgt_60'), 'category': m['current']['category'], 'state': m['current']['state'],
                 'coolArea': m['current']['cool_area'], 'minutesHot': m['high_risk']['minutes_cat1_plus'],
                 'wbgtHours': m['cumulative']['wbgt_hours'], 'recovery': m['recovery']['status'],
                 'restDone': m['recovery']['done_last_hour_min'], 'restRequired': m['recovery']['required_last_hour_min'],
                 'restSource': m['recovery'].get('required_source'), 'restByLaw': m['recovery'].get('required_by_law'),
                 'restNotCounted': m['recovery'].get('not_counted_last_hour_min'), 'banWorkMin': m['high_risk'].get('ban_work_min'),
                 'cooled': m['current'].get('cooled'), 'weather': m['current'].get('weather'), 'wbgtErr': m['current'].get('wbgt_err_c'),
                 'positionSource': m['current'].get('position_source'),
                 'coolPlace': m['current'].get('cool_place'),
                 '_hourTwa': hour_twa.get(w), '_rest': rest_rule_out.get(w),
                 'minutesSinceRecovery': m['recovery']['minutes_since_adequate'], 'at': m['current']['time'],
                 'minutesHotWork': m['high_risk'].get('minutes_work_cat1_plus'),
                 '_hour': hours.get(w), '_tmrt': m['current'].get('tmrt'), '_time': m['current'].get('time'),
                 '_indoor': m['current'].get('indoor'), '_iso': iso_in.get(w)} for w, m in full.items()}
    _EXPOSURE_CACHE[key] = (time.monotonic(), brief)
    return brief


# ---------------------------------------------------------------- Agents 3, 4, central engine, Agent 6

DAYS_UPDATE_S = 300  # the daily summaries (Agent 4 history) are refreshed at most this often per site


def _json(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


def _events_today(f: Path, worker: str, day: str | None = None) -> list[dict]:
    day = day or clock.today().isoformat()
    return [e for e in _json(f / 'worker_events.json', []) if e['worker'] == worker and e['at'][:10] == day]


def _event_symptoms(f: Path, worker: str) -> list[dict]:
    """Symptoms recorded today by the supervisor, or by the worker on the wristband during a break (no code given:
    'unwell', an Act-level report)."""
    return [{'at': e['at'], 'symptoms': e.get('symptoms') or ['unwell'], 'source': e.get('source', 'supervisor')}
            for e in _events_today(f, worker) if e['kind'] == 'symptoms']


def _agents_update(f: Path, readings: pd.DataFrame, result: dict, now: pd.Timestamp, force: bool = False):
    """After the heat-strain model: Agent 3 for each worker (stored with the derived results, health view only) and
    today's daily summary for Agent 4's history (derived values only, 60 days)."""
    from acclimatization import agent as A4
    from physiology import agent as A3
    crew = {m['id']: m for m in _crew(f)}
    dev = _devices(f)
    d = readings.copy()
    if dev:
        d['worker'] = d.worker.map(lambda w: dev.get(w, w))
    phys = {}
    for w in result['workers']:
        x = d[d.worker == w['id']]
        if x.empty:
            continue
        m = w.get('measurements') or {}
        strain = {'level': w.get('level'), 'coreC': m.get('coreC'), 'core15C': m.get('core15C'), 'psi': m.get('psi')}
        try:
            phys[w['id']] = A3.analyse_worker(x, crew.get(w['id']), None, now=now, strain=strain)
            w['physio'] = _finite(phys[w['id']])
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    p = f / 'worker_days.json'
    days = _json(p, {})
    stamp = days.get('_updated')
    if stamp and (clock.now() - pd.Timestamp(stamp)).total_seconds() < DAYS_UPDATE_S and not force:
        return
    try:
        runs = _exposure_run(f, keep_minutes=True)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        runs = {}
    today = now.date()
    try:
        site = _exposure_heat(f).site if (f / 'risk' / 'result.json').exists() else None
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        site = None
    for w in {*runs, *phys, *d.worker.astype(str).unique()}:
        mins = runs.get(w, {}).get('_minutes')
        x = d[d.worker == w]
        hr_ok = not (crew.get(w) or {}).get('hrUnreliable')  # heart rate is not a heat sign: no heart-rate values kept
        for day in sorted({*(mins['time'].dt.date if mins is not None else []), *x['time'].dt.date}):
            mm = None if mins is None else mins[mins['time'].dt.date == day]
            xx = x[x['time'].dt.date == day]
            rec = A3_bouts(xx) if len(xx) and hr_ok else []
            hist = days.setdefault(w, {})
            if hist.get(day.isoformat(), {}).get('simulated'):
                continue  # never mix test history with real days
            hist[day.isoformat()] = A4.daily_summary(mm, xx, rec, site=site, hr_ok=hr_ok)
        days[w] = A4.prune(days.get(w, {}), today)
    days['_updated'] = clock.now().isoformat(timespec='seconds')
    _save(p, _finite(days))


def A3_bouts(x: pd.DataFrame) -> list[dict]:
    """Agent 3's recovery bouts from the cleaned readings (motion spikes, a stuck sensor, a weak signal left out)."""
    from physiology import agent as A3
    x = x.dropna(subset=['hr']).sort_values('time').reset_index(drop=True)
    x['move'] = A3.movement(x)
    return A3.recovery_bouts(x[A3.clean(x).eq('')].reset_index(drop=True))


PHYS_FACTORS_PUBLIC = False  # supervisors see which body sign, not its value


def _central(f: Path, rows: list[dict], nc: list[dict], reg: dict, detail: bool):
    """Agent 4, the central engine and Agent 6 for each worker row (and Agent 4 for registered workers without data)."""
    from acclimatization import agent as A4
    from central import engine as CE
    from heatsim import iso7933 as ISO, twl as TWL, workrest as WR
    from intervention import agent as A6
    from physiology import agent as A3
    from workload import effort as EF
    rules = _site_rules_for(f)
    days = _json(f / 'worker_days.json', {})
    state_p = f / 'risk_state.json'
    state = _json(state_p, {})
    now = clock.now()
    today = now.date()
    if rows and rows[0].get('last'):  # an uploaded file: its own day is "today"
        last = max(pd.Timestamp(r['last']) for r in rows if r.get('last'))
        if (now - last).total_seconds() > 6 * 3600:
            now, today = last, last.date()
    changed = False
    wj = _json(f / 'workers.json', {})
    full = {w['id']: w.get('physio') for w in wj.get('workers', [])}  # the view may be stripped
    # the upload's clothing choice applies to workers whose register entry names none
    upload_clothing = 'vapour_barrier' if wj.get('clothing') == 'impermeable' else None

    def acclim(wid, ex):
        return _finite(A4.assess(days.get(wid, {}), reg.get(wid), today, _hot_today(days, wid, today, ex),
                                 full_day_min=WR.full_day_min(rules, today)))

    out = []
    hot_side = [None]  # the site's hot side by hour (Agent 2's maps), loaded only when a position is unknown
    off = _off_period(f, now, rules)
    for w in rows:
        wid = w['id']
        if off and not [e for e in _event_symptoms(f, wid) if pd.Timestamp(e['at']) >= now - pd.Timedelta(hours=6)
                        and _off_period(f, pd.Timestamp(e['at']), rules)]:
            # outside working time (confirmed midday break, before or after the shift): nothing runs, nothing is shown
            ins = {'key': f'i.{off[0]}', 'worker_key': f'iw.{off[0]}', 'what': off[0], 'tone': 0,
                   'params': {'until': off[1]} if off[1] else {}, 'why': None, 'confirm_by': None, 'recheck': None}
            # the day so far stays (alert log, last reading); where they are and their body values do not
            keep = {k: v for k, v in w.items() if k not in ('physio', 'measurements', 'exposure', 'workload', 'position')}
            out.append({**keep, 'exposure': None, 'workload': None, 'position': None, 'level': 0, 'levelLabel': CE.LEVELS[0], 'strainLevel': 0, 'signal': 'off', 'offTime': off[0],
                        'offUntil': off[1] or None, 'acclim': None, 'assessment': {'level': 0, 'factors': []},
                        'plan': {'level': 0, 'instruction': ins, 'worker_message': {'key': ins['worker_key'], 'params': ins['params']},
                                 'supervisor': [], 'escalation': None}})
            continue
        if off:  # a report during the break: judged on the report alone, not on the morning's heat and work
            w = {**w, 'exposure': None}
        a4 = acclim(wid, w.get('exposure'))
        phys = w.get('physio') or full.get(wid)
        stored = phys or None
        if stored is not None or _event_symptoms(f, wid):  # the supervisor's symptom log joins the device reports
            base = dict(stored) if stored else None
            rep = ((base or {}).get('symptoms') or {}).get('reports', []) + _event_symptoms(f, wid)
            sev = max([max([A3.SYMPTOMS.get(c, 2) for c in r['symptoms']] or [2]) for r in rep] or [0])
            if base is not None:
                base['symptoms'] = {'reports': rep[-5:], 'severity': sev, 'kind': 'reported'}
                phys = base
            else:
                phys = {'heart_rate': {}, 'anomaly': {'codes': []}, 'symptoms': {'reports': rep[-5:], 'severity': sev},
                        'quality': {'status': 'good', 'confidence': 0.5, 'flags': []}, 'recovery': {}}
        clothing = (reg.get(wid) or {}).get('clothing') or upload_clothing
        ex_ = w.get('exposure') or {}
        wl_ = w.get('workload') or {}
        body = EF.body_from_register(reg.get(wid))
        m_default = _working_m(wl_, wl_.get('_mSeries') or [], reg.get(wid))  # what the engine uses otherwise
        hour = ex_.get('_hourTwa') or WR.hour_twa(ex_.get('_hour') or [], wl_.get('_mSeries') or [], body, rules['plannedRegime'], m_default)
        site = None
        if rules['country'] != 'none' or rules['ban'] or rules['wbgtStop'] or rules['twl']:
            t_now = pd.Timestamp(ex_['_time']) if ex_.get('_time') else now
            # the ban is about open places: a shaded area outdoors is still outdoors; a room under a roof of the site model
            # or the air-conditioned rest place is not
            indoors = bool(ex_.get('cooled')) or (ex_.get('_indoor') or 0) >= 0.5
            site = {'country': rules['country'], 'wbgtStop': rules['wbgtStop'],
                    'banActive': WR.ban_active(rules, t_now.to_pydatetime()) and not indoors,
                    'banHours': WR.ban_active(rules, t_now.to_pydatetime()),  # the ban's hours, wherever the worker is
                    'banEnd': (rules['ban'] or {}).get('end')}
            if rules['twl']:
                heavy = WR.is_heavy(wl_.get('activity'), (hour or {}).get('mWork') or wl_.get('metabolicW'))
                site['twl'] = TWL.zone(_twl_now(f, ex_, clothing), heavy)
                site['heavy'] = heavy
        at = pd.Timestamp(ex_['at']) if ex_.get('at') else None
        unknown = (now - at).total_seconds() / 60 if at is not None else (
            (now - pd.Timestamp(w['first'])).total_seconds() / 60 if w.get('first') else None)
        if unknown is not None and unknown >= CE.POSITION_UNKNOWN_MIN and not off:
            if hot_side[0] is None:
                try:
                    hot_side[0] = _exposure_heat(f).site
                except Exception:  # noqa: BLE001
                    hot_side[0] = lambda t: {}
            site = {**(site or {}), 'positionUnknownMin': unknown, 'hotSideWbgt': (hot_side[0](now) or {}).get('p95')}
            if site['hotSideWbgt'] is not None and not np.isfinite(site['hotSideWbgt']):
                site['hotSideWbgt'] = None
        iso = None
        if ex_.get('_iso'):  # ISO 7933 on today's blocks; the working M where nothing measured it, as the hour above
            m_rest = WR.rest_w(body)
            blocks = [{**b, 'm_w': b['work'] * (b['m_work'] or m_default) + (1 - b['work']) * m_rest} for b in ex_['_iso']]
            try:
                iso = ISO.predict(blocks, clothing, bool(a4 and a4.get('acclimatized')), reg.get(wid))
            except Exception:  # noqa: BLE001 - a second opinion: its failure never blocks the assessment
                traceback.print_exc()
        a = CE.assess(wid, workload=w.get('workload'), exposure=w.get('exposure'), physio=phys if phys else None,
                      acclim=a4, strain={'level': w.get('level', 0), 'signal': w.get('signal'), 'reasonKeys': w.get('reasonKeys')},
                      clothing=clothing, hour=hour, site=site, rest=ex_.get('_rest'), iso=iso)
        sched = _schedule_for(f, wid, w.get('position'), now)
        w = {**w, 'schedule': sched}
        if sched and sched['state'] in ('rest', 'lunch') and (w.get('exposure') or {}).get('state') == 'work':
            # the plan says break, Agent 2 sees work: a reason for the risk engine (Slow down at least)
            a = {**a, 'level': max(a['level'], 1), 'factors': [*a['factors'], {'code': 'break_skipped', 'agent': 'exposure', 'severity': 1,
                                                                             'params': {'until': sched['until'], 'kind': sched['state']}}]}
        st = state.setdefault(wid, {})
        if a['level'] > st.get('lv', 0):  # a new or higher alert reaches the supervisor (their load: measures())
            st.setdefault('alertTimes', {}).setdefault(today.isoformat(), []).append(now.isoformat(timespec='seconds'))
        if st.get('lv', 0) != a['level']:
            st['lv'], changed = a['level'], True
        for k in ('2', '3'):
            if a['level'] >= int(k) and not st.get(k):
                st[k], changed = now.isoformat(timespec='seconds'), True
            elif a['level'] < int(k) and st.get(k):
                st[k], changed = None, True
                st.pop(k + 'j', None)
        evs = _events_today(f, wid, today.isoformat())
        if st.get('2') and not st.get('2j') and (now - pd.Timestamp(st['2'])).total_seconds() / 60 >= A6.ACT_RESPONSE_MIN:
            # a stop alert, once its response time is over: followed (a response logged, or the worker no longer working)
            # or ignored (still working, nothing logged). Many ignored alerts = the crew no longer trusts the alerts.
            t0 = pd.Timestamp(st['2'])
            answered = any(e['kind'] in ('done', 'fine', 'firstaid') and pd.Timestamp(e['at']) >= t0 for e in evs)
            working = (w.get('exposure') or {}).get('state') == 'work'
            st['2j'] = 'ignored' if working and not answered else 'followed'
            day = st.setdefault('alertsJudged', {}).setdefault(today.isoformat(), {'followed': 0, 'ignored': 0})
            day[st['2j']] += 1
            changed = True
        plan = A6.plan(a, w.get('exposure'), a4, evs, st, now, site={'firstAider': rules.get('firstAider')})
        if not detail:  # supervisors: which factor, not the body values behind it
            a = {**a, 'factors': [{**x, 'params': {} if x['agent'] == 'physiological' else x['params']} for x in a['factors']]}
            w = {k: v for k, v in w.items() if k != 'physio'}
        w = {**w, 'exposure': _strip_private(w.get('exposure')), 'workload': _strip_private(w.get('workload'))}
        lv = a['level'] if w.get('signal') != 'off' else w.get('level', 0)
        out.append({**w, 'level': lv, 'levelLabel': CE.LEVELS[lv], 'strainLevel': w.get('level', 0),
                    'acclim': _acclim_brief(a4, detail), 'assessment': _finite(a), 'plan': _finite(plan),
                    **({'physio': _finite(phys)} if detail and phys else {})})
    nc = [{**c, 'exposure': _strip_private(c.get('exposure')), 'workload': _strip_private(c.get('workload')),
           'acclim': _acclim_brief(acclim(c['id'], c.get('exposure')), detail)} for c in nc]
    if changed:
        _save(state_p, state)
    _final_history(f, out, now)
    try:   # what each wristband shows now (the simulator's obeying workers read it; a real band gets it pushed)
        _save(f / 'wrist_now.json', {'at': now.isoformat(), 'workers': {w['id']: ((w.get('plan') or {}).get('instruction') or {}).get('what')
                                                                       for w in out if w.get('signal') != 'off'}})
    except OSError:
        pass
    if _streams(f):  # live cameras: workers near or over their NIOSH limit get the slow model first (workload/live.py)
        near = {r['id'] for r in out if (r['assessment'].get('niosh') or {}).get('close_to_limit')
                or (r['assessment'].get('niosh') or {}).get('below') is False}
        tracks = sorted(t for t, v in _wl_link_info(f).items() if v['worker'] in near)
        hp = _wl_dir(f) / 'stream' / 'hints.json'
        hp.parent.mkdir(exist_ok=True)
        tmp = hp.with_suffix('.tmp')
        _save(tmp, {'tracks': tracks, 'at': now.isoformat(timespec='seconds')})
        tmp.replace(hp)
    return out, nc


_final_lock = threading.Lock()


def _final_history(f: Path, out: list[dict], now: pd.Timestamp):
    """Keep today's history of the FINAL level (all agents + the risk engine) per worker and minute, and show it in each
    row's level series: the alert log, the counts and the level charts follow the final decision, not only the
    heat-strain model's level (a symptom or a rest rule can raise the level without any heat strain)."""
    p = f / 'final_levels.json'
    day, key = now.date().isoformat(), now.strftime('%H:%M')
    with _final_lock:
        d = (_json(p, {}) or {}).get(day, {})
        for r in out:
            if r.get('signal') == 'off':
                continue
            h = d.setdefault(r['id'], [])
            if h and h[-1][0] == key:
                h[-1][1] = max(h[-1][1], r['level'])
            else:
                h.append([key, r['level']])
        _save(p, {day: d})
    for r in out:
        h = d.get(r['id'])
        if not h:
            continue
        series, j, cur = [], 0, 0
        for s in r.get('series') or []:
            hm = str(s.get('t', ''))[11:16]
            while j < len(h) and h[j][0] <= hm:
                cur = h[j][1]
                j += 1
            series.append({**s, 'level': max(s.get('level', 0), cur if str(s.get('t', ''))[:10] == day else 0)})
        if r.get('signal') != 'off' and (not series or series[-1]['level'] < r['level']):
            series.append({'t': now.isoformat(timespec='seconds'), 'level': r['level']})
        r['series'] = series


class ZonePlanIn(BaseModel):
    source: Literal['niosh', 'custom']
    work: int = Field(..., ge=0, le=60)
    rest: int = Field(..., ge=0, le=60)
    stagger: Literal['together', 'staggered'] = 'together'
    groups: int = Field(2, ge=2, le=4)
    span: Literal['risk', 'shift'] = 'risk'


class LunchIn(BaseModel):
    start: str = Field(..., pattern=r'^([01]\d|2[0-3]):[0-5]\d$')
    end: str = Field(..., pattern=r'^([01]\d|2[0-3]):[0-5]\d$')


@router.get('/analyses/{aid}/breaks')
def breaks_get(aid: str):
    """Each heat zone's NIOSH work/rest recommendation, its hours at risk and the supervisor's confirmed plan (if any);
    lunch (approved or not) and today's midday ban."""
    from . import breaks as BR
    f = _folder(aid)
    res, plans = _risk_result(f), BR.load(f)
    zones = [{'id': z['id'], 'label': z.get('label'), 'category': z.get('category'), 'niosh': BR.niosh(z), 'hours': BR.zone_hours(res, z['id']),
              'plan': plans['zones'].get(str(z['id']))} for z in res.get('zones') or []]
    return {'zones': zones, 'lunch': plans['lunch'], 'lunchProposal': {'start': '12:00', 'end': '13:00'}}


@router.put('/analyses/{aid}/breaks/zones/{zid}')
def breaks_zone_put(aid: str, zid: str, q: ZonePlanIn, user: dict = Depends(auth.require_user)):
    """The supervisor confirms NIOSH's work/rest for a zone, or sets their own; together or staggered."""
    from . import breaks as BR
    f = _folder(aid)
    if q.work + q.rest != 60:
        raise HTTPException(400, 'Work and rest must add up to 60 minutes.')
    z = next((z for z in _risk_result(f).get('zones') or [] if str(z['id']) == zid), None)
    if not z:
        raise HTTPException(404, 'Unknown zone')
    rec = BR.niosh(z)
    d = BR.load(f)
    d['zones'][zid] = {**q.model_dump(), 'nioshRest': rec['rest'] if rec else 0, 'belowNiosh': bool(rec and q.rest < rec['rest']),
                       'by': user.get('name') or user.get('email'), 'at': clock.now().isoformat(timespec='seconds')}
    BR.save(f, d)
    auth.audit('work_rest_set', user, f, zone=zid, work=q.work, rest=q.rest, source=q.source)
    return d['zones'][zid]


@router.delete('/analyses/{aid}/breaks/zones/{zid}')
def breaks_zone_delete(aid: str, zid: str, user: dict = Depends(auth.require_user)):
    from . import breaks as BR
    f = _folder(aid)
    d = BR.load(f)
    d['zones'].pop(zid, None)
    BR.save(f, d)
    return {'deleted': zid}


@router.put('/analyses/{aid}/breaks/lunch')
def breaks_lunch_put(aid: str, q: LunchIn, user: dict = Depends(auth.require_user)):
    """The supervisor approves lunch time (every working day, until changed)."""
    from . import breaks as BR
    f = _folder(aid)
    if q.end <= q.start:
        raise HTTPException(400, 'Lunch must end after it starts.')
    d = BR.load(f)
    d['lunch'] = {'start': q.start, 'end': q.end, 'by': user.get('name') or user.get('email'), 'at': clock.now().isoformat(timespec='seconds')}
    BR.save(f, d)
    auth.audit('lunch_approved', user, f, start=q.start, end=q.end)
    return d['lunch']


@router.delete('/analyses/{aid}/breaks/lunch')
def breaks_lunch_delete(aid: str, user: dict = Depends(auth.require_user)):
    from . import breaks as BR
    f = _folder(aid)
    d = BR.load(f)
    d['lunch'] = None
    BR.save(f, d)
    return {'lunch': None}


def _outbox(f: Path) -> Path:
    return f / 'wrist_outbox.jsonl'


def breaks_notify(f: Path, now: pd.Timestamp | None = None) -> int:
    """One wristband message per worker when a break starts (within its first minute): a rest block, lunch or the
    midday ban. Kept in wrist_outbox.jsonl (gateways fetch it; the worker page lists it)."""
    now = now or clock.now()
    wj = _json(f / 'workers.json', {}) or {}
    crew = {m['id']: m for m in _crew(f)}
    sent_p = f / 'break_notices.json'
    day = now.date().isoformat()
    sent = (_json(sent_p, {}) or {}).get(day, {})
    hm, n = now.strftime('%H:%M'), 0
    for w in wj.get('workers') or []:
        wid = w['id']
        if wid not in crew:
            continue
        sch = _schedule_for(f, wid, w.get('position'), now)
        for b in (sch or {}).get('blocks') or []:
            start_m = int(b['start'][:2]) * 60 + int(b['start'][3:5])
            if not (0 <= now.hour * 60 + now.minute - start_m < 2) or f"{b['kind']}@{b['start']}" in sent.get(wid, []):
                continue
            key = {'rest': 'pl.iw.rest_owed', 'lunch': 'pl.iw.lunch_break', 'ban': 'pl.iw.ban_break'}[b['kind']]
            params = {'m': b['m'], 'placeKey': 'pl.place.any'} if b['kind'] == 'rest' else {'until': b['end']}   # placeKey: a text key
            msg = {'at': now.isoformat(timespec='seconds'), 'worker': wid, 'device': crew[wid].get('device') or wid,
                   'lang': crew[wid].get('lang') or w.get('lang'), 'kind': b['kind'], 'key': key, 'params': params}
            with open(_outbox(f), 'a') as fh:
                fh.write(json.dumps(msg) + '\n')
            sent.setdefault(wid, []).append(f"{b['kind']}@{b['start']}")
            n += 1
    if n:
        _save(sent_p, {day: sent})
    return n


def breaks_loop():
    """Every 20 s: break-start messages for every site with live wristbands."""
    while True:
        for p in ROOT.glob('*/workers.json') if ROOT.exists() else []:
            try:
                breaks_notify(p.parent)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        time.sleep(20)


@router.get('/analyses/{aid}/workers/{wid}/messages')
def worker_messages(aid: str, wid: str):
    """The break messages sent to this worker's wristband today (newest first)."""
    f = _folder(aid)
    day = clock.now().date().isoformat()
    out = []
    if _outbox(f).exists():
        for line in _outbox(f).read_text().splitlines():
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if m.get('worker') == wid and str(m.get('at', '')).startswith(day):
                out.append(m)
    return {'messages': out[::-1]}


@router.get('/analyses/{aid}/live/messages')
def live_messages(aid: str, since: str = '', x_device_key: str | None = Header(None)):
    """For the gateway or phone app (device key): wristband messages after `since` (ISO time), to show on the bands."""
    f = _folder(aid)
    _live_check(f, x_device_key)
    out = []
    if _outbox(f).exists():
        for line in _outbox(f).read_text().splitlines():
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if m.get('at', '') > since:
                out.append({k: m[k] for k in ('at', 'device', 'lang', 'kind', 'key', 'params')})
    return {'messages': out}


def _risk_result(f: Path) -> dict:
    return _json(f / 'risk' / 'result.json', {}) or {}


def _zone_plan_at(f: Path, lat, lon) -> dict | None:
    """The confirmed work/rest plan of the heat zone at this position, or None."""
    from . import breaks as BR
    try:
        z = BR.zone_at(_risk_result(f), float(lat), float(lon))
    except (TypeError, ValueError):
        return None
    return (BR.load(f)['zones'] or {}).get(str(z['id'])) if z else None


def _schedule_for(f: Path, wid: str, pos: dict | None, now: pd.Timestamp) -> dict | None:
    """A worker's breaks today and what they should be doing now (working until / on a break until)."""
    from . import breaks as BR
    plans = BR.load(f)
    ban = _ban_breaks(f).get(now.date().isoformat())
    res = _risk_result(f)
    zone = BR.zone_at(res, (pos or {}).get('lat'), (pos or {}).get('lon')) if pos else None
    bl = BR.blocks(res, _site_rules_for(f), plans, wid, zone, now.date().isoformat(), ban)
    if not bl:
        return None
    return {**BR.state_now(bl, now.strftime('%H:%M')), 'zone': zone.get('label') if zone else None, 'blocks': bl}


def _strip_private(x):
    """Engine-internal fields (leading underscore) never go to the dashboard."""
    return {k: v for k, v in x.items() if not k.startswith('_')} if isinstance(x, dict) else x


_ELEV: dict = {}


def _site_met(f: Path, t: pd.Timestamp) -> dict | None:
    """Air temperature, humidity, wind (site weather) and barometric pressure at local time t: the live run's
    measurement within 60 min, else the analysis day's same clock hour (hourly values cover the hour ending at their
    time; the same hour as the WBGT and Tmrt maps Agent 2 samples)."""
    from heatsim import twl
    if f.name not in _ELEV:
        try:
            with rasterio.open(_model_folder(f) / 'model' / 'dem.tif') as s_:
                a = s_.read(1, masked=True)
                _ELEV[f.name] = float(a.mean()) if a.count() else 0.0
        except Exception:  # noqa: BLE001 - sea level when the site has no terrain model
            _ELEV[f.name] = 0.0
    p_kpa = twl.pressure_kpa(_ELEV[f.name])
    now_p = f / 'now' / 'now.json'
    if now_p.exists():
        nj = json.loads(now_p.read_text())
        if abs((pd.Timestamp(nj['time']) - t).total_seconds()) <= 3600 and nj['measured'].get('ta') is not None:
            m = nj['measured']
            return {'ta': m['ta'], 'rh': m.get('rh'), 'ws': m.get('ws') or 1.0, 'p_kpa': p_kpa}
    r = f / 'risk' / 'result.json'
    if not r.exists():
        return None
    res = json.loads(r.read_text())
    hh = (t + pd.Timedelta(minutes=59)).floor('h').strftime('%H:00')  # by clock hour, as the WBGT maps (_exposure_heat)
    h = next((x for x in res['hours'] if x['time'][11:16] == hh), None)
    if h is None or h.get('ta') is None or h.get('rh') is None:
        return None
    return {'ta': h['ta'], 'rh': h['rh'], 'ws': h.get('ws') or 1.0, 'p_kpa': p_kpa}


def _twl_now(f: Path, ex: dict, clothing: str | None) -> float | None:
    """TWL (W/m²) where the worker is now: site air, humidity and wind + Tmrt at their position (heatsim/twl.py)."""
    from heatsim import twl
    from heatsim.wbgt import stull_tw
    if not ex or ex.get('_tmrt') is None or not ex.get('_time'):
        return None
    met = _site_met(f, pd.Timestamp(ex['_time']))
    if not met or met.get('rh') is None:
        return None
    v = float(twl.twl_for_clothing(met['ta'], float(stull_tw(met['ta'], met['rh'])), ex['_tmrt'], met['ws'], met['p_kpa'], clothing))
    return v if np.isfinite(v) else None


def _site_rules_for(f: Path) -> dict:
    from heatsim import workrest
    return workrest.site_rules(_json(f / 'heat_rules.json', {}))


def _ban_breaks(f: Path) -> dict:
    """Midday ban breaks the supervisor confirmed: {date: {start, end, by, at}} (the site stops, nobody works)."""
    return _json(f / 'ban_breaks.json', {})


def _off_period(f: Path, t: pd.Timestamp, rules: dict | None = None) -> tuple[str, str] | None:
    """('ban_break' | 'off_shift', until 'HH:MM' or '') when local time t is outside working time: inside the
    confirmed midday break, or outside the site's shift hours. Nothing is read, kept or shown then."""
    rules = rules or _site_rules_for(f)
    hm = t.strftime('%H:%M')
    c = _ban_breaks(f).get(t.date().isoformat())
    if c and c['start'] <= hm < c['end']:
        return 'ban_break', c['end']
    sh = rules.get('shift')
    if sh and not (sh['start'] <= hm < sh['end']):
        return 'off_shift', sh['start'] if hm < sh['start'] else ''
    return None


def _off_mask(f: Path, times: pd.Series) -> np.ndarray:
    rules = _site_rules_for(f)
    return np.array([_off_period(f, pd.Timestamp(t), rules) is not None for t in times], dtype=bool)


def _drop_off_time(f: Path, d: pd.DataFrame, time_col: str = 'time') -> pd.DataFrame:
    """Readings from outside working time are not kept. One exception: the worker's own "I feel unwell" (a symptom
    code) becomes an event for the first aider; no heart rate or position is kept with it."""
    if d.empty:
        return d
    t = pd.to_datetime(d[time_col], errors='coerce', format='ISO8601')
    if getattr(t.dt, 'tz', None) is not None:
        t = t.dt.tz_convert(_local_tz()).dt.tz_localize(None)
    off = _off_mask(f, t)
    if not off.any():
        return d
    sym = next((c for c in ('symptom', 'symptoms') if c in d), None)
    wcol = next((c for c in ('worker', 'id', 'worker_id', 'badge') if c in d), None)
    if sym and wcol:
        dev = _devices(f)
        rep = d[off & d[sym].notna() & (d[sym].astype(str).str.strip() != '')]
        if len(rep):
            p = f / 'worker_events.json'
            ev = _json(p, [])
            for (_, r), tt in zip(rep.iterrows(), t[rep.index]):
                codes = [c.strip() for c in str(r[sym]).replace(';', ',').split(',') if c.strip()]
                ev.append({'worker': dev.get(str(r[wcol]), str(r[wcol])), 'kind': 'symptoms', 'symptoms': codes or ['unwell'], 'minutes': None,
                           'at': tt.isoformat(timespec='seconds'), 'by': 'worker (wristband)', 'source': 'worker'})
            _save(p, ev)
    return d[~off]


class BanBreakIn(BaseModel):
    start: str = Field(..., pattern=r'^\d\d:\d\d$')
    end: str = Field(..., pattern=r'^\d\d:\d\d$')


@router.get('/analyses/{aid}/ban-break')
def get_ban_break(aid: str):
    """Today's midday break: the ban's hours (country rule or the site's), whether it was confirmed, the shift."""
    from heatsim import workrest
    f = _folder(aid)
    rules = _site_rules_for(f)
    now = clock.now()
    today = now.date().isoformat()
    off = _off_period(f, now, rules)
    return {'date': today, 'ban': workrest.ban_today(rules, now.date()), 'confirmed': _ban_breaks(f).get(today),
            'shift': rules.get('shift'), 'now': {'kind': off[0], 'until': off[1]} if off else None}


@router.post('/analyses/{aid}/ban-break')
def confirm_ban_break(aid: str, q: BanBreakIn, user: dict = Depends(auth.require_user)):
    """The supervisor confirms today's midday break: the site stops and nobody works from start to end, so nothing is
    read, kept or shown then (the worker's "I feel unwell" still reaches the first aider). Recorded in the site log."""
    if q.start >= q.end:
        raise HTTPException(400, 'The break needs a start before its end.')
    f = _folder(aid)
    today = clock.now().date().isoformat()
    b = _ban_breaks(f)
    b = {k: v for k, v in b.items() if k >= (clock.now() - pd.Timedelta(days=60)).date().isoformat()}
    b[today] = {'start': q.start, 'end': q.end, 'by': user.get('email') or user.get('name'),
                'at': clock.now().isoformat(timespec='seconds')}
    _save((f / 'ban_breaks.json'), b)
    auth.audit('ban_break_confirmed', user, f, start=q.start, end=q.end)
    _EXPOSURE_CACHE.pop(f.name, None)
    return get_ban_break(aid)


class CooledRestIn(BaseModel):
    """An air-conditioned rest place (site office, canteen, cooled container): rest there always counts as recovery."""
    name: str = Field('', max_length=60)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    radiusM: float = Field(8.0, ge=2, le=50)


class FirstAiderIn(BaseModel):
    """Who to call in a heat emergency on this site (shown on the emergency instruction)."""
    name: str = Field('', max_length=60)
    phone: str = Field('', max_length=30)


class HeatRulesIn(BaseModel):
    country: Literal['none', 'qatar', 'uae', 'abu_dhabi', 'saudi', 'kuwait', 'oman', 'bahrain'] = 'none'
    plannedRegime: Literal['continuous', '45/15', '30/30', '15/45', '20/40'] | None = None
    ban: dict | None = None
    wbgtStop: float | None = Field(None, ge=25, le=40)
    twl: bool | None = None
    custom: bool = False  # true: ban / wbgtStop / twl as sent; false: the country's values
    cooledRest: list[CooledRestIn] | None = None  # None: keep the saved places
    firstAider: FirstAiderIn | None = None        # None: keep the saved contact
    shiftHours: float | None = Field(None, ge=4, le=12)  # the site's full working day (Agent 4's build-up); None: keep
    shift: dict | None = None  # {start, end} 'HH:MM': the site's working hours; {} clears; None: keep




@router.get('/analyses/{aid}/heat-rules')
def get_heat_rules(aid: str):
    """The site's heat rules (midday ban, WBGT stop, TWL zones, planned work/rest) and the country presets."""
    from heatsim import workrest
    f = _folder(aid)
    return {'rules': _site_rules_for(f), 'presets': workrest.PRESETS, 'regimes': list(workrest.REGIMES)}


@router.put('/analyses/{aid}/heat-rules')
def put_heat_rules(aid: str, q: HeatRulesIn, user: dict = Depends(auth.require_user)):
    f = _folder(aid)
    auth.audit('heat_rules_changed', user, f, country=q.country)
    old = _json(f / 'heat_rules.json', {})
    out = {'country': q.country, 'plannedRegime': q.plannedRegime,
           'cooledRest': [c.model_dump() for c in q.cooledRest] if q.cooledRest is not None else old.get('cooledRest', []),
           'firstAider': q.firstAider.model_dump() if q.firstAider is not None else old.get('firstAider'),
           'shiftHours': q.shiftHours if q.shiftHours is not None else old.get('shiftHours'),
           'shift': (q.shift or None) if q.shift is not None else old.get('shift')}
    sh = out['shift']
    if sh and not (all(isinstance(sh.get(k), str) and re.fullmatch(r'\d\d:\d\d', sh[k]) for k in ('start', 'end'))
                   and sh['start'] < sh['end']):
        raise HTTPException(400, 'Shift: hours as HH:MM, start before end.')
    if sh:
        out['shift'] = {'start': sh['start'], 'end': sh['end']}
    if q.custom:
        if q.ban is not None:
            b = q.ban
            ok = all(isinstance(b.get(k), str) and re.fullmatch(r'\d\d-\d\d', b[k]) for k in ('from', 'to')) and \
                all(isinstance(b.get(k), str) and re.fullmatch(r'\d\d:\d\d', b[k]) for k in ('start', 'end'))
            if not ok or b['start'] >= b['end']:
                raise HTTPException(400, 'Midday break: dates as MM-DD, hours as HH:MM, start before end.')
            out['ban'] = {k: b[k] for k in ('from', 'to', 'start', 'end')}
        else:
            out['ban'] = None
        out['wbgtStop'] = q.wbgtStop
        if q.twl is not None:
            out['twl'] = q.twl
    _save((f / 'heat_rules.json'), out)
    _EXPOSURE_CACHE.pop(f.name, None)
    return get_heat_rules(aid)


MEDICAL_EVENTS = ('health_view', 'medical_fields_changed')


@router.get('/analyses/{aid}/audit')
def site_audit(aid: str, user: dict = Depends(auth.require_user)):
    """Who changed the register or the heat rules on this site; medical staff also see who opened health views and
    changed medical fields (which field could reveal a health matter, so supervisors do not see those lines)."""
    log = auth.read_audit(_folder(aid))
    return log if 'health' in auth.caps(user, aid) else [e for e in log if e['event'] not in MEDICAL_EVENTS]


def _hot_today(days: dict, wid: str, today: dt.date, ex: dict | None) -> float:
    """Hot working minutes so far today for the build-up budget: Agent 2's, or more when the wristband was worn
    through GPS gaps in hot hours (today's daily summary counts those as hot)."""
    s_ = (days.get(wid) or {}).get(today.isoformat()) or {}
    return float(max((ex or {}).get('minutesHotWork') or 0, s_.get('budgetMin') or 0))


def _acclim_private(a: dict, health: bool) -> dict:
    """Agent 4 as this user may see it: the heart-rate trend (values and words) is health data, medical staff only."""
    if health:
        return a
    return {**a, 'physiology': None, 'reasons': [r for r in a.get('reasons', []) if r != 'hr_rising_over_days']}


def _acclim_brief(a: dict, health: bool = False) -> dict:
    a = _acclim_private(a, health)
    h = a['history']
    return {k: a.get(k) for k in ('status', 'limit', 'acclimatized', 'today', 'reasons', 'confidence')} | {
        'heatDays14': h['heat_days_14'], 'runDays': h['run_days'], 'simulatedDays': h['simulated_days'],
        'estimatedHeatDays': h.get('estimated_heat_days', 0), 'estimatedMin14': h.get('heat_min_estimated_14', 0),
        'hrTrend': (a.get('physiology') or {}).get('trend') if health else None}


@router.get('/analyses/{aid}/acclimatization')
def acclimatization(aid: str, user: dict = Depends(auth.require_user)):
    """Agent 4 for every registered worker and every worker with history: status, the heat limit that applies (NIOSH
    REL or RAL), today's step of the build-up with the hot-work minutes it allows, the day-by-day evidence. The
    heart-rate trend only for medical staff."""
    from acclimatization import agent as A4
    from heatsim import workrest
    f = _folder(aid)
    days = _json(f / 'worker_days.json', {})
    reg = {m['id']: m for m in _crew(f)}
    ex = _exposure_brief(f)
    rules = _site_rules_for(f)
    today = clock.today()
    health = 'health' in auth.caps(user, aid)
    return {'workers': {w: _acclim_private(_finite(A4.assess(days.get(w, {}), reg.get(w), today, _hot_today(days, w, today, ex.get(w)),
                                                             full_day_min=workrest.full_day_min(rules, today))), health)
                        for w in sorted({*reg, *[k for k in days if not k.startswith('_')]})}}
