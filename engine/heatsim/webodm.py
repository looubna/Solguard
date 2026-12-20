"""WebODM connector: send drone photos to WebODM, follow the processing, download the outputs into an analysis folder.

WebODM (github.com/OpenDroneMap/WebODM) does the photogrammetry: photo upload, processing, quality report, and makes
the orthophoto, DSM, DTM, point cloud and textured 3D model. The login is read from engine/.env (WEBODM_URL,
WEBODM_USERNAME, WEBODM_PASSWORD), written by the user; it is never stored elsewhere or sent anywhere but WebODM.
"""
import json
import os
import re
import time
from pathlib import Path

import httpx

ENV = Path(__file__).resolve().parents[1] / '.env'
COMPLETED, FAILED, CANCELED = 40, 30, 50  # WebODM task status codes
PROJECT = 'Heat dashboard'  # WebODM project that holds the flights sent from the dashboard
RESIZE_PX = -1    # no resizing: WebODM gets the photos at full size (the digital twin's detail comes from them)
# "Quick" processing (WebODM's "DSM + DTM" preset, coarser): the heat model works on 1 m cells, so 20 cm terrain and 10 cm
# orthophoto are plenty. Low features and the lowest point-cloud density (each density step costs ~4x time, ODM docs) and a
# small 3D mesh keep a ~200-photo flight short; the site is set up once and reused for every day.
_BASE = [{'name': 'dsm', 'value': True}, {'name': 'dtm', 'value': True}, {'name': 'auto-boundary', 'value': True},
         {'name': 'dem-resolution', 'value': 10}, {'name': 'orthophoto-resolution', 'value': 5},
         {'name': 'pc-filter', 'value': 2}]   # removes stray points (the floating pieces in the 3D model)


def _pitch(path: Path) -> float | None:
    """The camera tilt DJI writes in the photo (-90 = straight down)."""
    import re
    try:
        with open(path, 'rb') as fh:
            m = re.search(rb'drone-dji:GimbalPitchDegree(?:="|>)\s*([+-]?[\d.]+)', fh.read(400_000))
        return float(m.group(1)) if m else None
    except OSError:
        return None


def options_for(photos: list[Path]) -> tuple[list[dict], str]:
    """WebODM settings for this photo set, by fixed rules (no AI): high quality by default; a lighter point cloud for very
    large sets (build time); more surface detail when there are tilted photos (walls). Returns (options, why)."""
    n = len(photos)
    tilted = sum(1 for p in photos if (x := _pitch(p)) is not None and x > -75)
    big = n > 500
    walls = n and tilted >= max(10, 0.1 * n)
    opts = _BASE + [{'name': 'feature-quality', 'value': 'medium' if big else 'high'},
                    {'name': 'pc-quality', 'value': 'low' if big else 'medium'},
                    {'name': 'mesh-size', 'value': 400000 if walls else 300000},
                    {'name': 'mesh-octree-depth', 'value': 12 if walls else 11}]
    why = (f'{n} photos ({tilted} tilted): ' + ('large set, lighter point cloud; ' if big else 'high quality; ')
           + ('more surface detail for the walls' if walls else 'straight-down photos'))
    return opts, why


OPTIONS = options_for([])[0]


# ODM's processing stages (as logged "Running <stage> stage"), in order, with what users read
STAGES = {'dataset': 'Reading the photos', 'split': 'Reading the photos', 'merge': 'Reading the photos',
          'opensfm': 'Matching the photos', 'openmvs': 'Building the dense point cloud',
          'odm_filterpoints': 'Cleaning the point cloud', 'odm_meshing': 'Building the 3D mesh',
          'mvs_texturing': 'Texturing the 3D model', 'odm_georeferencing': 'Placing the model on the map',
          'odm_dem': 'Making the surface and terrain models', 'odm_orthophoto': 'Making the orthophoto',
          'odm_report': 'Writing the processing report', 'odm_postprocess': 'Finishing'}
STEPS = list(dict.fromkeys(STAGES.values()))  # distinct steps, in order
# WebODM asset name -> file name in the analysis folder
ASSETS = {'orthophoto.tif': 'ortho.tif', 'dsm.tif': 'dsm.tif', 'dtm.tif': 'dtm.tif',
          'georeferenced_model.laz': 'pointcloud.laz', 'textured_model.glb': 'model.glb', 'report.pdf': 'report.pdf'}


def _settings() -> dict:
    env = dict(os.environ)
    if ENV.exists():
        for line in ENV.read_text().splitlines():
            if '=' in line and not line.lstrip().startswith('#'):
                k, v = line.split('=', 1)
                env.setdefault(k.strip(), v.strip())
    return {'url': env.get('WEBODM_URL', 'http://localhost:8080').rstrip('/'),
            'user': env.get('WEBODM_USERNAME'), 'password': env.get('WEBODM_PASSWORD')}


class WebODM:
    def __init__(self):
        s = _settings()
        if not s['user'] or not s['password']:
            raise RuntimeError('WebODM login missing: put WEBODM_USERNAME and WEBODM_PASSWORD in engine/.env')
        self.url = s['url']
        r = httpx.post(f'{self.url}/api/token-auth/', data={'username': s['user'], 'password': s['password']}, timeout=30)
        if r.status_code != 200:
            raise RuntimeError(f'WebODM login failed ({r.status_code}). Check engine/.env and that WebODM runs at {self.url}.')
        self.headers = {'Authorization': f"JWT {r.json()['token']}"}

    def _get(self, path):
        r = httpx.get(f'{self.url}{path}', headers=self.headers, timeout=60)
        r.raise_for_status()
        return r.json()

    def _post(self, path, **kw):
        r = httpx.post(f'{self.url}{path}', headers=self.headers, timeout=kw.pop('timeout', 120), **kw)
        if r.status_code >= 400:
            raise RuntimeError(f'WebODM {path}: {r.status_code} {r.text[:200]}')
        return r.json()

    def project(self, name: str = PROJECT) -> int:
        for p in self._get('/api/projects/'):
            if p['name'] == name:
                return p['id']
        return self._post('/api/projects/', data={'name': name})['id']

    def process(self, photos: list[Path], name: str, progress=lambda *_: None) -> tuple[int, str]:
        """Upload the photos as a new task (Detailed options) and start it; returns (project, task)."""
        pid = self.project()
        opts, why = options_for(photos)
        progress(f'settings: {why}')
        task = self._post(f'/api/projects/{pid}/tasks/', data={'name': name, 'options': json.dumps(opts), 'partial': 'true',
                                                               'resize_to': RESIZE_PX})['id']
        for i, ph in enumerate(photos, 1):
            progress(f'sending photos, {i} of {len(photos)}')
            with open(ph, 'rb') as fh:
                self._post(f'/api/projects/{pid}/tasks/{task}/upload/', files={'images': (ph.name, fh, 'image/jpeg')}, timeout=600)
        self._post(f'/api/projects/{pid}/tasks/{task}/commit/')
        return pid, task

    def set_options(self, project: int, task: str, options: list[dict] = OPTIONS):
        """Change a task's processing settings and (re)start it with the photos WebODM already has."""
        r = httpx.patch(f'{self.url}/api/projects/{project}/tasks/{task}/', headers=self.headers, timeout=60,
                        data={'options': json.dumps(options)})
        if r.status_code >= 400:
            raise RuntimeError(f'WebODM: {r.status_code} {r.text[:200]}')
        self._post(f'/api/projects/{project}/tasks/{task}/restart/')

    def resume(self, project: int, task: str, stage: str | None):
        """Start a paused (canceled) task again from ODM stage `stage` (the one it was in): the steps before it are
        kept when the processing node still has them; otherwise it runs from the start with the photos WebODM keeps."""
        t = self._get(f'/api/projects/{project}/tasks/{task}/')
        if t['status'] == COMPLETED:
            return
        opts = [o for o in (t.get('options') or []) if o.get('name') != 'rerun-from']
        if stage:
            opts.append({'name': 'rerun-from', 'value': stage})
        self.set_options(project, task, opts)

    def remove(self, project: int, task: str):
        """Delete a task and its files in WebODM (a discarded build)."""
        self._post(f'/api/projects/{project}/tasks/{task}/remove/')

    def wait(self, project: int, task: str, progress=lambda *_: None, every: float = 10) -> dict:
        """Poll the task until WebODM has finished it; raises with WebODM's message if it fails."""
        lost, restarted, seen, step = 0, False, 0, None
        while True:
            try:
                t = self._get(f'/api/projects/{project}/tasks/{task}/')
                lost = 0
            except httpx.TransportError:  # WebODM restarting: keep trying for about 10 minutes
                lost += 1
                if lost * every > 600:
                    raise RuntimeError(f'WebODM stopped answering at {self.url}. Is Docker Desktop running?')
                progress('WebODM is not answering, retrying')
                time.sleep(every)
                continue
            if t['status'] == COMPLETED:
                return t
            if t['status'] == FAILED and 'went offline' in (t.get('last_error') or '') and not restarted:
                # the processing node stopped (Docker restarted, out of memory or disk): WebODM still has the photos, start again once
                progress('the processing node stopped; restarting the 3D model')
                self._post(f'/api/projects/{project}/tasks/{task}/restart/')
                restarted = True
                time.sleep(every)
                continue
            if t['status'] in (FAILED, CANCELED):
                raise RuntimeError(f"WebODM could not process the photos: {t.get('last_error') or 'task canceled'}")
            if t['status'] is None or t['status'] == 10:
                up = t.get('upload_progress') or 0
                progress(f'handing the photos to the processing node, {round(100 * up)} %' if 0 < up < 1 else 'waiting for the processing node')
            else:
                try:  # the current ODM stage from the new lines of the processing log
                    out = self._get(f'/api/projects/{project}/tasks/{task}/output/?line={seen}&f=json')
                    new, seen = out['lines'], out['count']
                    for line in new:
                        m = re.search(r'Running (\w+) stage', line)
                        if m and m[1] in STAGES:
                            step = STAGES[m[1]]
                except (httpx.HTTPError, ValueError):
                    pass
                mins = round((t.get('processing_time') or 0) / 60000)
                where = f'{step} (step {STEPS.index(step) + 1} of {len(STEPS)})' if step else 'building the 3D model'
                progress(f"{where}, {round(100 * (t.get('running_progress') or 0))} % · {mins} min")
            time.sleep(every)

    def thumbnail(self, project: int, task: str, name: str, size: int = 640) -> bytes:
        """A small copy of one of the task's photos (WebODM keeps the originals)."""
        r = httpx.get(f'{self.url}/api/projects/{project}/tasks/{task}/images/thumbnail/{name}', params={'size': size},
                      headers=self.headers, timeout=60)
        r.raise_for_status()
        return r.content

    def original(self, project: int, task: str, name: str) -> bytes:
        """One of the task's photos at full resolution, with its EXIF / XMP (camera search in drone photos)."""
        r = httpx.get(f'{self.url}/api/projects/{project}/tasks/{task}/images/download/{name}', headers=self.headers,
                      timeout=120, follow_redirects=True)
        r.raise_for_status()
        return r.content

    def tasks(self) -> list[dict]:
        """Tasks of every project, newest first."""
        out = []
        for p in self._get('/api/projects/'):
            for t in self._get(f"/api/projects/{p['id']}/tasks/"):
                out.append({'project': p['id'], 'projectName': p['name'], 'task': t['id'], 'name': t.get('name') or f"Task {t['id'][:8]}",
                            'status': t['status'], 'done': t['status'] == COMPLETED, 'images': t.get('images_count'),
                            'created': t.get('created_at'), 'assets': t.get('available_assets', []),
                            'progress': t.get('running_progress') or 0,
                            'extent': t.get('extent')})  # [west, south, east, north] WGS84
        return sorted(out, key=lambda t: t['created'] or '', reverse=True)

    def download(self, project: int, task: str, dest: Path, progress=lambda *_: None) -> dict:
        """Download WebODM's outputs; returns {file: bytes}. Only the orthophoto and DSM are required."""
        dest.mkdir(parents=True, exist_ok=True)
        got = {}
        for asset, name in ASSETS.items():
            progress(f'Downloading {asset}')
            with httpx.stream('GET', f'{self.url}/api/projects/{project}/tasks/{task}/download/{asset}', headers=self.headers,
                              timeout=600, follow_redirects=True) as r:
                if r.status_code == 404:
                    continue
                r.raise_for_status()
                with open(dest / name, 'wb') as f:
                    for chunk in r.iter_bytes(2 ** 20):
                        f.write(chunk)
            got[name] = (dest / name).stat().st_size
        missing = {'ortho.tif', 'dsm.tif'} - set(got)
        if missing:
            raise RuntimeError(f'The WebODM task has no {", ".join(sorted(missing))}: process it with DSM enabled.')
        return got
