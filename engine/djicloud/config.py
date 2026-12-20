"""Settings for the DJI Cloud API link: engine/data/djicloud.json (owner-only file; never sent to the browser in full).

  app_id, app_key, app_license   from developer.dji.com (an app of type "Cloud API"): typed in by the user
  workspace_id                   a UUID that groups this engine's devices, missions and photos (made once)
  public_url                     how the controller on site reaches the engine, e.g. http://192.168.1.20:8000
  mqtt   host (for the controller, tcp://...), engine_host, port, username, password
  storage endpoint (for the controller, http://...:9000), engine_endpoint, bucket, region, access_key, secret_key
`make djicloud` writes everything except the three DJI values.
"""
import json
import uuid
from pathlib import Path

from heatsim import db
from heatsim.fileio import save_json, private

FILE = db.DATA / 'djicloud.json'
DJI_KEYS = ('app_id', 'app_key', 'app_license')


def load() -> dict:
    if not FILE.exists():
        return {}
    try:
        return json.loads(FILE.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def save(cfg: dict):
    FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_suffix('.tmp')
    save_json(tmp, cfg, indent=1)
    private(tmp)
    tmp.replace(FILE)


def workspace() -> str:
    cfg = load()
    if not cfg.get('workspace_id'):
        cfg['workspace_id'] = str(uuid.uuid4())
        save(cfg)
    return cfg['workspace_id']


def missing() -> list[str]:
    """What is still to be filled in, by name (no values)."""
    cfg = load()
    need = [k for k in DJI_KEYS if not cfg.get(k)]
    if not cfg.get('public_url'):
        need.append('public_url')
    if not (cfg.get('mqtt') or {}).get('host'):
        need.append('mqtt')
    if not (cfg.get('storage') or {}).get('endpoint'):
        need.append('storage')
    return need


def summary() -> dict:
    """What the dashboard may show: which parts are set, the addresses, never the secrets."""
    cfg = load()
    m, s = cfg.get('mqtt') or {}, cfg.get('storage') or {}
    return {'missing': missing(), 'appId': cfg.get('app_id') or None, 'publicUrl': cfg.get('public_url') or None,
            'pilotUrl': f"{cfg['public_url'].rstrip('/')}/pilot/" if cfg.get('public_url') else None,
            'mqtt': m.get('host') or None, 'storage': s.get('endpoint') or None, 'workspace': cfg.get('workspace_id')}


def path(cfg_file: Path | None = None) -> Path:
    return cfg_file or FILE
