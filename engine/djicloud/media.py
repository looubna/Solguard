"""Photos from DJI Pilot 2: upload credentials for the photo store, then each reported photo copied into a
SOLGUARD photo set (one per drone and day), ready for Photo quality and the WebODM hand-off.

Pilot 2 asks first whether a file is already here (fast-upload / tiny fingerprints), so a photo is never uploaded twice.
Credentials: with SeaweedFS (make djicloud) a key that can only write into the photo bucket; with a MinIO or AWS store
that supports STS, a one-hour AssumeRole limited to this workspace's folder.
"""
import datetime as dt
import json
import threading
import uuid
from pathlib import Path

from heatsim import analysis_api, db
from heatsim.fileio import save_json

INDEX = db.DATA / 'djicloud' / 'media.json'
_lock = threading.Lock()


def _read() -> dict:
    return json.loads(INDEX.read_text()) if INDEX.exists() else {'files': {}, 'sets': {}}


def _write(ix: dict):
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    tmp = INDEX.with_suffix('.tmp')
    save_json(tmp, ix)
    tmp.replace(INDEX)


def known(fingerprints: list[str], tiny: bool = True) -> list[str]:
    ix = _read()
    key = 'tiny' if tiny else 'fingerprint'
    have = {f.get(key) for f in ix['files'].values()}
    return [f for f in fingerprints if f in have]


def sts(cfg: dict, workspace: str, provider=None) -> dict:
    """Upload credentials for Pilot 2 (DJI 'Obtain temporary credential' response data)."""
    s = cfg['storage']
    prefix = workspace
    if provider is None and s.get('pilot_access_key'):   # SeaweedFS (make djicloud): a key that can only write into the photo bucket
        return {'bucket': s['bucket'], 'credentials': {'access_key_id': s['pilot_access_key'], 'access_key_secret': s['pilot_secret_key'],
                                                        'expire': 3600, 'security_token': ''},
                'endpoint': s['endpoint'], 'object_key_prefix': prefix, 'provider': 'minio', 'region': s.get('region', 'us-east-1')}
    policy = json.dumps({'Version': '2012-10-17', 'Statement': [{'Effect': 'Allow', 'Action': ['s3:PutObject', 's3:AbortMultipartUpload'],
                                                                 'Resource': [f"arn:aws:s3:::{s['bucket']}/{prefix}/*"]}]})
    if provider is None:
        from minio.credentials import AssumeRoleProvider
        scheme = 'https' if s.get('secure') else 'http'
        provider = AssumeRoleProvider(f"{scheme}://{s.get('engine_endpoint') or s['endpoint'].split('://')[-1]}",
                                      s['access_key'], s['secret_key'], duration_seconds=3600, policy=policy, region=s.get('region', 'us-east-1'))
    c = provider.retrieve()
    return {'bucket': s['bucket'], 'credentials': {'access_key_id': c.access_key, 'access_key_secret': c.secret_key,
                                                    'expire': 3600, 'security_token': c.session_token},
            'endpoint': s['endpoint'], 'object_key_prefix': prefix, 'provider': 'minio', 'region': s.get('region', 'us-east-1')}


def _set_for(ix: dict, sn: str, day: str) -> Path:
    key = f'{sn}:{day}'
    uid = ix['sets'].get(key, {}).get('upload')
    d = analysis_api.UPLOADS / uid if uid else None
    if not d or not d.is_dir():
        uid = uuid.uuid4().hex[:12]
        d = analysis_api.UPLOADS / uid
        d.mkdir(parents=True)
        ix['sets'][key] = {'upload': uid, 'drone': sn, 'day': day, 'count': 0}
    return d


def reported(cfg: dict, body: dict, fetch=None) -> dict:
    """One photo Pilot 2 has put in the store: remember it and copy it into the drone-and-day photo set."""
    ext, meta = body.get('ext') or {}, body.get('metadata') or {}
    sn = ext.get('sn') or 'unknown'
    created = (meta.get('created_time') or '')[:10] or dt.date.today().isoformat()
    name = Path(body['name']).name
    with _lock:
        ix = _read()
        d = _set_for(ix, sn, created)
        ix['files'][body['object_key']] = {'name': name, 'sn': sn, 'day': created, 'tiny': ext.get('tinny_fingerprint'),
                                           'fingerprint': body.get('fingerprint'), 'upload': d.name, 'copied': False}
        _write(ix)
    threading.Thread(target=_copy, args=(cfg, body['object_key'], d, name, fetch), daemon=True).start()
    return {'object_key': body['object_key']}


def _copy(cfg: dict, key: str, d: Path, name: str, fetch=None):
    """Copy the photo from the store into the set folder and add its GPS to the set (as a dashboard upload does)."""
    try:
        if fetch is None:
            from minio import Minio
            s = cfg['storage']
            cli = Minio(s.get('engine_endpoint') or s['endpoint'].split('://')[-1], s['access_key'], s['secret_key'], secure=bool(s.get('secure')))
            cli.fget_object(s['bucket'], key, str(d / name))
        else:
            fetch(key, d / name)
        gps = analysis_api._gps(d / name)
        with _lock:
            gf = d / 'gps.json'
            pts = json.loads(gf.read_text()) if gf.exists() else {}
            pts[name] = gps
            save_json(gf, pts)
            ix = _read()
            if key in ix['files']:
                ix['files'][key]['copied'] = True
            for s in ix['sets'].values():
                if s['upload'] == d.name:
                    s['count'] = len(pts)
                    s['last'] = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
            _write(ix)
    except Exception as e:   # kept in the index so the dashboard can say which photo did not arrive
        with _lock:
            ix = _read()
            if key in ix['files']:
                ix['files'][key]['error'] = str(e)[:160]
            _write(ix)


def sets() -> list[dict]:
    """Photo sets received from Pilot 2 that still exist (a set sent to WebODM is removed from the uploads)."""
    ix = _read()
    out = []
    for s in ix['sets'].values():
        if (analysis_api.UPLOADS / s['upload']).is_dir():
            failed = sum(1 for f in ix['files'].values() if f['upload'] == s['upload'] and f.get('error'))
            out.append({**s, 'failed': failed})
    return sorted(out, key=lambda s: s.get('last') or '', reverse=True)
