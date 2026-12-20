"""SOLGUARD Test A1: Simulator Flight & Mission Execution, end to end on ArduPilot's real simulator (SITL).

  cd engine && .venv/bin/python ../tools/a1/run_a1.py          (or: make a1)

1. Plans, saves and approves the mission through SOLGUARD's own routes (flight/api.py: POST /flight/missions,
   /approve), from tools/a1/scenario.json. Nothing is planned by hand.
2. Starts a separate ArduCopter SITL (Docker container solguard-sitl-a1, port 5770, fresh memory, sped up), connects
   through the live-link route, sends each battery (POST /flight/link/mission), starts it (POST /flight/link/command),
   waits for landing.
3. Copies the on-board logs, checks every battery with flight/validate.py (independent of the planner and exporter),
   writes docs/tests/A1/<run>/: scenario, approved mission, sent + read-back items, logs, a1_report.json.

The test runner is a person to the engine (a stand-in user); every other step is the product code. Nothing is mocked:
if the simulator is not reachable, the run stops and says so.
"""
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / 'engine'
A1 = ROOT / 'tools' / 'a1'
SCEN = json.loads(Path(os.environ.get('A1_SCENARIO', A1 / 'scenario.json')).read_text())
SIMCFG = SCEN['simulator']
STAMP = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
OUT = Path(os.environ.get('A1_OUT', ROOT / 'docs' / 'tests' / 'A1' / f'run-{STAMP}'))
OUT.mkdir(parents=True, exist_ok=True)
os.environ['HEATSIM_DATA'] = str(OUT / 'data')          # the run keeps its own missions and flight records
sys.path.insert(0, str(ENGINE))

from fastapi import FastAPI                           # noqa: E402
from fastapi.testclient import TestClient             # noqa: E402

from flight import api as fapi, flightlog, validate   # noqa: E402
from heatsim import auth                              # noqa: E402

LOGLINES: list[str] = []


def log(msg: str):
    line = f'{dt.datetime.now().strftime("%H:%M:%S")} {msg}'
    print(line, flush=True)
    LOGLINES.append(line)


def sh(*cmd, check=True) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f'{" ".join(cmd)}: {r.stderr.strip() or r.stdout.strip()}')
    return r.stdout.strip()


def code_version() -> dict:
    """No git in this project: a fingerprint of the drone code under test."""
    h = hashlib.sha256()
    files = sorted((ENGINE / 'flight').glob('*.py'))
    for f in files:
        h.update(f.name.encode() + f.read_bytes())
    return {'flightCodeSha256': h.hexdigest()[:16], 'files': [f.name for f in files]}


def start_sitl(home: tuple) -> Path:
    sitl_dir = ENGINE / 'data' / 'sitl'
    run_dir = OUT / 'sitl'
    run_dir.mkdir(exist_ok=True)
    sh('docker', 'rm', '-f', SIMCFG['container'], check=False)
    lat, lon = home
    cmd = ['docker', 'run', '-d', '--name', SIMCFG['container'], '--platform', 'linux/amd64', '-p', f"127.0.0.1:{SIMCFG['port']}:5760",
           '-v', f'{sitl_dir}:/sitl:ro', '-v', f'{A1}:/a1:ro', '-v', f"{ENGINE / 'flight'}:/solguard:ro", '-v', f'{run_dir}:/run', '-w', '/run', 'busybox:1.36',
           '/sitl/arducopter', '--model', 'quad', '--home', f"{lat},{lon},{SCEN['site']['groundM']},0",
           '--defaults', '/sitl/copter.parm,/solguard/sitl_camera.parm,/a1/sitl_a1.parm', '-I0', '-w', '--speedup', str(SIMCFG['speedup'])]
    log('simulator: ' + ' '.join(cmd[cmd.index('/sitl/arducopter'):]))
    sh(*cmd)
    return run_dir


def wait(pred, timeout: float, every: float = 0.5, what: str = ''):
    end = time.time() + timeout
    while time.time() < end:
        v = pred()
        if v:
            return v
        time.sleep(every)
    raise TimeoutError(f'timed out waiting for {what}')


def main() -> int:
    t0 = time.time()
    user = {'id': 'a1-runner', 'name': 'A1 test runner', 'email': 'a1@test.invalid'}
    app = FastAPI()
    app.include_router(fapi.router)
    app.dependency_overrides[auth.require_user] = lambda: user
    c = TestClient(app)
    fapi.SITL = f"tcp:127.0.0.1:{SIMCFG['port']}"      # the A1 simulator, not the dashboard's one on 5760

    # ---- 1. plan, save, approve through SOLGUARD
    # approval needs the forecast for the flight day and time (Test A5): a simulated calm forecast for today, labelled
    from flight import checks
    lon0 = SCEN['site']['boundary']['geometry']['coordinates'][0][0][0]
    day = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=round(lon0 / 15))).date().isoformat()
    calm = {'source': 'simulated calm forecast (Test A1 runner)', 'utcOffset': round(lon0 / 15), 'hours': [
        {'time': f'{day}T{h:02d}:00', 'ta': 30.0, 'rain': 0.0, 'ws10': 2.0, 'ws80': 3.0, 'ws120': 3.0, 'gust': 4.0} for h in range(24)]}
    checks.fetch_weather = lambda lat, lon, date: calm
    req = {'boundary': SCEN['site']['boundary'], 'objective': SCEN['plan']['objective'], 'drone': SCEN['plan']['drone'],
           'custom': SCEN['drone'], 'app': SCEN['plan']['app'], 'name': SCEN['plan']['name'], 'date': day, 'start': '07:00'}
    r = c.post('/flight/missions', json=req)
    r.raise_for_status()
    res = r.json()
    mid = res['record']['id']
    m = res['mission']
    log(f"planned {mid}: {m['stats']['photos']} photos, {len(m['sorties'])} batteries, height {m['settings']['heightM']} m, "
        f"GSD {m['settings']['gsdCm']} cm, speed {m['settings']['speed']} m/s, photo spacing {m['settings']['photoGap']} m, verdict {res['verdict']}")
    r = c.post(f'/flight/missions/{mid}/approve', json={'confirm': True, 'permit': 'A1 simulation (no airspace use)'})
    r.raise_for_status()
    log(f"approved: verdict {r.json()['verdict']}")
    rec = json.loads((OUT / 'data' / 'missions' / f'{mid}.json').read_text())
    (OUT / 'approved_mission.json').write_text(json.dumps(rec, indent=1))
    shutil.copy(A1 / 'scenario.json', OUT / 'scenario.json')
    shutil.copy(A1 / 'sitl_a1.parm', OUT / 'sitl_a1.parm')
    shutil.copy(ENGINE / 'flight' / 'sitl_camera.parm', OUT / 'sitl_camera.parm')

    # ---- 2. fly every battery in the simulator
    lon_t, lat_t = rec['mission']['takeoff']
    run_dir = start_sitl((lat_t, lon_t))
    flights = []
    consoles: list[str] = []
    try:
        def connect():
            rr = c.post('/flight/link/connect', json={'kind': 'sitl'})
            return rr.json() if rr.status_code == 200 and rr.json().get('connected') else None
        st = wait(connect, 120, 3, 'the simulator to answer')
        log(f"connected: autopilot {st.get('autopilot')}, mode {st.get('mode')}")
        wait(lambda: (c.get('/flight/link').json().get('gpsFix') or 0) >= 3, 120, 1, 'a GPS fix')
        for k, s in enumerate(rec['mission']['sorties']):
            if k > 0:   # battery change = the drone is switched off and on with a full battery: restart the simulator
                c.post('/flight/link/disconnect')
                consoles.append(sh('docker', 'logs', SIMCFG['container'], check=False))
                start_sitl((lat_t, lon_t))
                st = wait(connect, 120, 3, 'the simulator to answer after the battery change')
                wait(lambda: (c.get('/flight/link').json().get('gpsFix') or 0) >= 3, 120, 1, 'a GPS fix')
                log(f'battery {k + 1}: battery changed (simulator restarted with a full battery)')
            r = c.post('/flight/link/mission', json={'mission': mid, 'sortie': k})
            if r.status_code != 200:
                log(f'battery {k + 1}: upload refused: {r.text}')
                flights.append({'sortie': k, 'uploadError': r.json().get('detail', r.text)})
                continue
            st = r.json()
            fl = st['flight']
            log(f"battery {k + 1}: uploaded {st['mission']['count']} items, flight record {fl['id']}")
            # arming waits for the simulated EKF to settle: retry for up to 2 minutes
            def start():
                rr = c.post('/flight/link/command', json={'do': 'start', 'confirm': True})
                return rr.status_code == 200
            wait(start, 180, 5, 'the simulator to arm')
            started = time.time()
            log(f'battery {k + 1}: started')
            wait(lambda: c.get('/flight/link').json().get('armed'), 30, 0.5, 'armed')
            wait(lambda: not c.get('/flight/link').json().get('armed'), s['seconds'] * 3 / SIMCFG['speedup'] + 300, 2, 'landing')
            time.sleep(3)
            log(f'battery {k + 1}: landed and disarmed after {time.time() - started:.0f} s (wall clock, simulator x{SIMCFG["speedup"]})')
            flights.append({'sortie': k, 'flight': fl['id'], 'dir': str(OUT / 'data' / 'missions' / 'flights' / mid / fl['id'])})
    finally:
        c.post('/flight/link/disconnect')
        sh('docker', 'stop', '-t', '5', SIMCFG['container'], check=False)
        sitl_log = sh('docker', 'logs', SIMCFG['container'], check=False)
        (OUT / 'sitl_console.txt').write_text('\n'.join(consoles + [sitl_log]))
        sh('docker', 'rm', '-f', SIMCFG['container'], check=False)

    # ---- 3. independent check of every battery
    bins = sorted((run_dir / 'logs').glob('*.BIN'), key=lambda p: p.stat().st_mtime)
    log(f'on-board logs: {[b.name for b in bins]}')
    results = []
    for i, f in enumerate(flights):
        k = f['sortie']
        d = Path(f['dir']) if f.get('dir') else None
        sent = json.loads((d / 'sent.json').read_text()) if d and (d / 'sent.json').exists() else None
        rb = json.loads((d / 'readback.json').read_text()) if d and (d / 'readback.json').exists() else None
        tl = flightlog.read_tlog(d / 'telemetry.tlog') if d else None
        bn = flightlog.read_bin(bins[i]) if i < len(bins) else None
        if bn and d:
            shutil.move(bins[i], d / 'onboard.BIN')   # one copy of the 28 MB log, next to the flight it belongs to
        v = validate.validate(rec['mission'], k, sent=sent, readback=rb, tlog=tl, bin_=bn, criteria=SCEN['criteria'],
                              upload_error=f.get('uploadError'))
        if d:
            (d / 'validation.json').write_text(json.dumps(v, indent=1))
        log(f"battery {k + 1}: {v['overall']} ({v['counts']['passed']}/{v['counts']['checks']} passed)")
        for ch in v['checks']:
            log(f"   {ch['status']:<10} {ch['name']}: {ch['value'] or ''} {('— ' + ch['cause']) if ch['cause'] else ''}")
        results.append({'sortie': k, 'flight': f.get('flight'), **v})

    overall = 'PASS' if results and all(r['overall'] == 'PASS' for r in results) and len(results) == len(rec['mission']['sorties']) else 'FAIL'
    fw = (ENGINE / 'data' / 'sitl' / 'firmware-version.txt').read_text().strip()
    import pymavlink
    report = {
        'testId': 'A1', 'testName': 'Simulator Flight & Mission Execution', 'run': STAMP, 'overall': overall,
        'solguard': code_version(),
        'environment': {'simulator': f'ArduCopter SITL {fw} (official build, firmware.ardupilot.org), frame quad, x86-64 Linux in Docker (busybox:1.36, linux/amd64)',
                        'speedup': SIMCFG['speedup'], 'docker': sh('docker', 'version', '--format', '{{.Server.Version}}', check=False),
                        'host': f'{platform.system()} {platform.machine()}', 'python': platform.python_version(),
                        'pymavlink': getattr(pymavlink, '__version__', '?')},
        'forecast': 'simulated calm forecast for the run day (approval needs a forecast since Test A5)',
        'scenario': SCEN, 'mission': {'id': mid, 'settings': rec['mission']['settings'], 'stats': rec['mission']['stats'],
                                      'sorties': rec['mission']['sorties'], 'checks': rec['checks'], 'verdict': rec['verdict']},
        'batteries': results,
        'wallClockS': round(time.time() - t0),
        'log': LOGLINES,
    }
    (OUT / 'a1_report.json').write_text(json.dumps(report, indent=1))
    latest = OUT.parent / 'latest.json'
    latest.write_text(json.dumps({'run': OUT.name}, indent=1))
    log(f'A1 {overall}: report {OUT / "a1_report.json"}')
    return 0 if overall == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
