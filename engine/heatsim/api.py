"""HTTP API for the dashboard: analyses (analysis_api.py), the NIOSH table and the accuracy tests."""
import os

# One OpenMP runtime, one thread: PyTorch and XGBoost each bring a libomp. Two copies running parallel regions from
# different threads crashed the engine (SIGSEGV in __kmp_suspend_initialize_thread, 20 Nov 2026: the wristband effort
# model ran every few seconds while camera work used PyTorch). PyTorch is loaded first so XGBoost reuses its copy (as
# workload/live.py does), and parallel regions stay on one thread (heavy model work runs in its own processes).
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('KMP_INIT_AT_FORK', 'FALSE')
try:
    import torch  # noqa: F401
    torch.set_num_threads(1)
except ImportError:
    pass

import faulthandler
import json
import signal
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from djicloud import api as dji_api, config as dji_config, mqtt as dji_mqtt
from flight import api as flight_api
from twinval import api as twinval_api

from . import analysis_api, auth, auth_api, jobs, niosh, settings_api


def start_loops():
    """Timed work (morning runs, public stations, live cameras, worker lifecycle, DJI link). Exactly one process may run
    these: the engine when HEATSIM_LOOPS=1 (default, one machine), or the scheduler (python -m heatsim.scheduler)."""
    analysis_api.resume_unfinished()
    # morning runs: each site at the time chosen on the dashboard; HEATSIM_DAILY_AT=off switches them all off
    if os.environ.get('HEATSIM_DAILY_AT', '') != 'off':
        threading.Thread(target=analysis_api.daily_loop, daemon=True).start()
    threading.Thread(target=analysis_api.expire_loop, daemon=True).start()  # unused uploads after HEATSIM_UPLOAD_EXPIRE_DAYS
    threading.Thread(target=analysis_api.public_loop, daemon=True).start()  # public live stations (MeteoSwiss), if connected
    threading.Thread(target=analysis_api.logger_loop, daemon=True).start()  # Campbell Scientific loggers (read-only pulls), if connected
    threading.Thread(target=analysis_api.live_loop, daemon=True).start()  # live camera streams (workload/live.py)
    threading.Thread(target=analysis_api.wristsim_loop, daemon=True).start()  # simulated wristbands (testing), if any
    threading.Thread(target=analysis_api.breaks_loop, daemon=True).start()
    threading.Thread(target=settings_api.retention_loop, daemon=True).start()  # delete what is older than the kept periods  # break-start messages to the wristbands
    if os.environ.get('SOLGUARD_LIFECYCLE', '1') != '0':  # daily Agent 1 drift check / re-evaluation (workload/lifecycle.py)
        threading.Thread(target=analysis_api.lifecycle_loop, daemon=True).start()
    if dji_config.load().get('mqtt'):  # DJI Pilot 2 link: listen to the message server (make djicloud)
        dji_mqtt.start_bridge(dji_config.load())


@asynccontextmanager
async def lifespan(_app):
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 <pid>: every thread's stack into the log
    loops = os.environ.get('HEATSIM_LOOPS', '1') != '0'  # 0 on extra engine copies (the scheduler runs them once)
    if loops:
        start_loops()  # only in the real server, not when tests import the app
    # heavy work (heatsim/jobs.py): workers inside this engine unless HEATSIM_WORKERS="" (separate worker containers)
    worker = jobs.Worker(jobs.parse_pools(os.environ.get('HEATSIM_WORKERS', 'photos=2,heat=2,assistant=1'))).start()
    yield
    worker.stop.set()
    if loops:
        dji_mqtt.stop_bridge()
        analysis_api.live_stop_all()


# every route is checked against heatsim/auth.py ROUTES (who may see or change what, per site)
app = FastAPI(title='Site heat-risk engine', lifespan=lifespan, dependencies=[Depends(auth.guard)])
app.add_middleware(GZipMiddleware, minimum_size=10_000)
app.include_router(auth_api.router)
app.include_router(settings_api.router)  # company settings + data retention
app.include_router(analysis_api.router)
app.include_router(flight_api.router)   # Drone Operations (engine/flight)
app.include_router(dji_api.router)      # DJI Pilot 2 cloud link (engine/djicloud)
app.include_router(twinval_api.router)  # Digital Twin validation, Section B (engine/twinval)
# extra dashboard origins (comma separated), e.g. a second dev server for an isolated test engine
EXTRA_ORIGINS = [o.strip() for o in os.environ.get('HEATSIM_CORS_EXTRA', '').split(',') if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173', *EXTRA_ORIGINS], allow_credentials=True,
                   allow_methods=['*'], allow_headers=['*'], expose_headers=['X-Points', 'X-Bounds', 'X-Range', 'Content-Disposition'])


@app.get('/health')
def health():
    return {'ok': True}


@app.get('/jobs/load')
def jobs_load():
    """Jobs waiting or running per line: the cloud starts one worker per job and stops idle ones (KEDA metrics-api)."""
    return jobs.load()


@app.get('/niosh')
def niosh_table():
    return niosh.table()


# ---------------------------------------------------------------- accuracy (engine/validation -> docs/validation)

VALIDATION = Path(__file__).resolve().parents[2] / 'docs' / 'validation'
OURS = 'Dashboard pipeline (UMEP SOLWEIG)'


def _row(label, m, source):
    return {'label': label, 'n': m['n'], 'rmse': m['rmse'], 'mae': m['mae'], 'bias': m['bias'], 'r2': m['r2'], 'source': source}


def _accuracy(name: str, d: dict) -> dict:
    """One card per test: rows of RMSE / R² against the reference measurement."""
    if name == 'v1_stephenville':
        p, o = d['paper'], d['ours']
        rows = [_row("Paper's SOLWEIG run", p['simulationVsSixDirectional'], 'paper (Fig. 9)'),
                _row('Black-globe thermometer', p['blackGlobeVsSixDirectional'], 'paper (Fig. 9)'),
                _row(f'{OURS}, paper ground', o['paper']['vsSixDirectional'], 'pipeline'),
                _row(f'{OURS}, calibrated ground', o['calibrated']['vsSixDirectional'], 'pipeline'),
                _row('WBGT from that Tmrt (paper ground)', o['paper']['wbgtVsSixDirectional'], 'pipeline')]
    elif name == 'v2_tamu_quad':
        p, o = d['paper'], d['ours']
        rows = [_row("Paper's SOLWEIG run", p['simulationVsSixDirectional'], 'paper (Fig. 6)'),
                _row('Black-globe thermometer', p['blackGlobeVsSixDirectional'], 'paper (Fig. 6)'),
                _row(f'{OURS}, paper ground', o['paper']['vsSixDirectional'], 'pipeline')]
        if 'materials' in o:
            rows.append(_row(f'{OURS}, ground from the material map', o['materials']['vsSixDirectional'], 'pipeline'))
    else:
        rows = d.get('rows', [])
    return {'id': name, 'title': d.get('title', name), 'reference': d.get('reference', ''), 'rows': rows,
            'highlights': d.get('highlights', []), 'notes': d.get('notes', []), 'generated': d.get('generated')}


@app.get('/validation')
def validation():
    out = []
    for f in sorted(VALIDATION.glob('v*.json')):
        try:
            out.append(_accuracy(f.stem, json.loads(f.read_text())))
        except (KeyError, ValueError) as e:
            out.append({'id': f.stem, 'title': f.stem, 'error': str(e), 'rows': []})
    return out
