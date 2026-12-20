"""The ArduPilot simulator (SITL), started by the engine itself where it can run it (Linux, e.g. the cloud engine):
pressing Connect -> Simulator starts ArduCopter at the site, Disconnect stops it. On a Mac the simulator runs in
Docker instead (make sitl), so the engine only connects to it.

Files: <data>/sitl/arducopter (ArduPilot's official SITL build for Linux x86-64) and copter.parm, copied to a local
folder before starting (a network share cannot run programs reliably).
Switch: FLIGHT_SITL_AUTOSTART=1 (set on the cloud engine).
"""
import atexit
import json
import os
import platform
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

from heatsim import db

PORT = 5760
RUN = Path(os.environ.get('SITL_RUN_DIR', '/tmp/solguard-sitl'))
CAMERA_PARM = Path(__file__).with_name('sitl_camera.parm')   # camera on, so mission photos are triggered and logged
LOGS = RUN / 'logs'
DEFAULT_HOME = (46.55179, 6.5723, 485.0)  # July replay site (as the Makefile)
_lock = threading.Lock()
_proc: subprocess.Popen | None = None
_home: tuple | None = None


def can_start() -> bool:
    return (os.environ.get('FLIGHT_SITL_AUTOSTART') == '1' and platform.system() == 'Linux'
            and platform.machine() in ('x86_64', 'AMD64') and (db.DATA / 'sitl' / 'arducopter').exists())


def listening(port: int | None = None) -> bool:
    try:
        with socket.create_connection(('127.0.0.1', port or PORT), timeout=1):
            return True
    except OSError:
        return False


def site_home(aid: str | None) -> tuple:
    """Lat, lon and ground elevation at the middle of the analysis' site (the simulated drone takes off there)."""
    if not aid:
        return DEFAULT_HOME
    f = db.DATA / 'analyses' / aid
    try:
        g = json.loads((f / 'boundary.geojson').read_text())['geometry']['coordinates'][0]
        lon, lat = sum(p[0] for p in g) / len(g), sum(p[1] for p in g) / len(g)
    except (OSError, KeyError, ValueError):
        return DEFAULT_HOME
    alt = DEFAULT_HOME[2]
    for dem in (f / 'model' / 'dem.tif', f / 'dtm.tif'):
        if dem.exists():
            try:
                import rasterio
                from pyproj import Transformer
                with rasterio.open(dem) as s:
                    x, y = Transformer.from_crs('EPSG:4326', s.crs, always_xy=True).transform(lon, lat)
                    v = float(next(s.sample([(x, y)]))[0])
                    if v == v and abs(v) < 9000:
                        alt = v
                break
            except Exception:
                pass
    return (round(lat, 7), round(lon, 7), round(alt, 1))


def ensure(aid: str | None = None, wait_s: float = 45.0) -> bool:
    """Start the simulator at the site if this engine may and it is not running yet. True if one is listening."""
    global _proc, _home
    if listening():
        return True
    if not can_start():
        return False
    with _lock:
        if _proc and _proc.poll() is None:
            pass
        else:
            RUN.mkdir(parents=True, exist_ok=True)
            exe = RUN / 'arducopter'
            src = db.DATA / 'sitl'
            if not exe.exists() or exe.stat().st_size != (src / 'arducopter').stat().st_size:
                shutil.copy(src / 'arducopter', exe)
                exe.chmod(0o755)
            shutil.copy(src / 'copter.parm', RUN / 'copter.parm')
            shutil.copy(CAMERA_PARM, RUN / 'sitl_camera.parm')
            _home = site_home(aid)   # -w below: start from the default settings each time (saved ones would override the camera)
            lat, lon, alt = _home
            _proc = subprocess.Popen([str(exe), '--model', 'quad', '--home', f'{lat},{lon},{alt},0', '--defaults', f"{RUN / 'copter.parm'},{RUN / 'sitl_camera.parm'}", '-I0', '-w'],
                                     cwd=RUN, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if listening():
            return True
        if _proc.poll() is not None:
            return False
        time.sleep(0.5)
    return listening()


def stop():
    """Stop a simulator this engine started (one started with make sitl is left alone)."""
    global _proc
    with _lock:
        if _proc and _proc.poll() is None:
            _proc.terminate()
            try:
                _proc.wait(5)
            except subprocess.TimeoutExpired:
                _proc.kill()
        _proc = None


def started_here() -> bool:
    return bool(_proc and _proc.poll() is None)


atexit.register(stop)
