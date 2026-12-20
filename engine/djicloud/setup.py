"""`make djicloud` helper: passwords, the services' files and engine/data/djicloud.json; then the photo bucket.

  python -m djicloud.setup files    new random passwords (kept if they exist), deploy/djicloud/.secrets/{s3.json,
                                    mqtt-users}, and the engine settings with this computer's network address
  python -m djicloud.setup bucket   once the photo store runs: create the photo bucket
Nothing secret is printed. The three DJI values (App ID, Key, License) are typed into djicloud.json by the user.
"""
import json
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

from . import config
from heatsim.fileio import private

ROOT = Path(__file__).resolve().parents[2]
SECRETS = ROOT / 'deploy' / 'djicloud' / '.secrets'
BUCKET = 'solguard-media'


def lan_ip() -> str:
    """This computer's address on the site Wi-Fi (what the controller uses)."""
    for iface in ('en0', 'en1'):
        try:
            ip = subprocess.run(['ipconfig', 'getifaddr', iface], capture_output=True, text=True, timeout=3).stdout.strip()
            if ip:
                return ip
        except (OSError, subprocess.SubprocessError):
            pass
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1))
        return s.getsockname()[0]
    except OSError:
        return '127.0.0.1'
    finally:
        s.close()


def files():
    cfg = config.load()
    ip = lan_ip()
    m = cfg.get('mqtt') or {}
    st = cfg.get('storage') or {}
    m.setdefault('username', 'pilot')
    m.setdefault('password', secrets.token_urlsafe(18))
    m.setdefault('engine_username', 'engine')
    m.setdefault('engine_password', secrets.token_urlsafe(18))
    m.update(host=f'tcp://{ip}:1883', engine_host='127.0.0.1', port=1883)
    st.setdefault('access_key', 'solguard-engine')
    st.setdefault('secret_key', secrets.token_urlsafe(24))
    st.setdefault('pilot_access_key', 'solguard-pilot')
    st.setdefault('pilot_secret_key', secrets.token_urlsafe(24))
    st.update(endpoint=f'http://{ip}:8333', engine_endpoint='127.0.0.1:8333', bucket=BUCKET, region='us-east-1', secure=False)
    cfg.update(mqtt=m, storage=st, public_url=f'http://{ip}:8000')
    for k in config.DJI_KEYS:
        cfg.setdefault(k, '')
    config.save(cfg)
    config.workspace()
    SECRETS.mkdir(parents=True, exist_ok=True)
    s3 = {'identities': [
        {'name': 'engine', 'credentials': [{'accessKey': st['access_key'], 'secretKey': st['secret_key']}], 'actions': ['Admin', 'Read', 'List', 'Tagging', 'Write']},
        {'name': 'pilot', 'credentials': [{'accessKey': st['pilot_access_key'], 'secretKey': st['pilot_secret_key']}], 'actions': [f'Write:{BUCKET}']},
    ]}
    for name, text in (('s3.json', json.dumps(s3, indent=1)),
                       ('mqtt-users', f"{m['username']}:{m['password']}\n{m['engine_username']}:{m['engine_password']}\n")):
        p = SECRETS / name
        p.write_text(text)
        private(p)
    print(f'Settings written for {ip}. Fill in app_id, app_key and app_license in {config.FILE}.' if config.missing() else f'Settings written for {ip}.')


def bucket(tries: int = 30):
    from minio import Minio
    st = config.load()['storage']
    cli = Minio(st['engine_endpoint'], st['access_key'], st['secret_key'], secure=False)
    for _ in range(tries):
        try:
            if not cli.bucket_exists(BUCKET):
                cli.make_bucket(BUCKET)
            print('Photo store ready.')
            return
        except Exception:
            time.sleep(2)
    sys.exit('The photo store did not answer: is Docker running?')


if __name__ == '__main__':
    {'files': files, 'bucket': bucket}[sys.argv[1]]()
