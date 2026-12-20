"""Read what the drone really did from its logs, for the independent mission check (flight/validate.py).

Two sources, read separately and never mixed in time (their clocks differ):
  tlog  the telemetry log the live link writes (flight/link.py): every MAVLink message the drone sent, with the
        engine's clock. Gives waypoints reached (MISSION_ITEM_REACHED), camera triggers (CAMERA_FEEDBACK), position
        (GLOBAL_POSITION_INT), modes and arming (HEARTBEAT), messages (STATUSTEXT).
  bin   ArduPilot's own on-board flight log (DataFlash .BIN, written by the autopilot or the simulator). Gives the
        commands it started (CMD), camera triggers with their position (CAM), position (POS), events (EV: armed,
        disarmed, landed), errors (ERR), messages (MSG).

Output for both: one dict with the same keys. Nothing here decides pass or fail.
"""
from pathlib import Path

EV_ARMED, EV_DISARMED, EV_LAND_COMPLETE = 10, 11, 18
COPTER_MODES = {0: 'STABILIZE', 2: 'ALT_HOLD', 3: 'AUTO', 4: 'GUIDED', 5: 'LOITER', 6: 'RTL', 9: 'LAND', 17: 'BRAKE'}


def _empty(source: str, path) -> dict:
    return {'source': source, 'file': str(path), 'ok': False, 'error': None, 'messages': 0, 'track': [], 'reached': [],
            'commands': [], 'triggers': [], 'armed': [], 'modes': [], 'landed': False, 'texts': [], 'errors': [], 'truncated': False}


def _open(path: Path):
    from pymavlink import mavutil
    return mavutil.mavlink_connection(str(path), dialect='ardupilotmega', robust_parsing=True)


def read_tlog(path: Path) -> dict:
    out = _empty('tlog', path)
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        out['error'] = 'missing or empty telemetry log'
        return out
    try:
        f = _open(path)
        last_seq, last_armed, last_mode = None, None, None
        while True:
            m = f.recv_match(blocking=False)
            if m is None:
                break
            t, ty = getattr(m, '_timestamp', 0.0), m.get_type()
            if ty == 'BAD_DATA':
                continue
            out['messages'] += 1
            if ty == 'GLOBAL_POSITION_INT':
                out['track'].append([t, m.lat / 1e7, m.lon / 1e7, m.relative_alt / 1000])
            elif ty == 'MISSION_ITEM_REACHED':
                if m.seq != last_seq:
                    out['reached'].append({'t': t, 'seq': m.seq})
                    last_seq = m.seq
            elif ty == 'MISSION_CURRENT':
                if not out['commands'] or out['commands'][-1]['seq'] != m.seq:
                    out['commands'].append({'t': t, 'seq': m.seq})
            elif ty == 'CAMERA_FEEDBACK':
                out['triggers'].append({'t': t, 'lat': m.lat / 1e7, 'lon': m.lng / 1e7, 'alt': round(m.alt_rel, 2), 'img': m.img_idx})
            elif ty == 'HEARTBEAT' and m.type not in (6,) and m.autopilot != 8:   # not a ground station / not "invalid"
                armed = bool(m.base_mode & 128)
                if armed != last_armed:
                    out['armed'].append({'t': t, 'armed': armed})
                    last_armed = armed
                mode = COPTER_MODES.get(m.custom_mode, str(m.custom_mode))
                if mode != last_mode:
                    out['modes'].append({'t': t, 'mode': mode})
                    last_mode = mode
            elif ty == 'EXTENDED_SYS_STATE' and m.landed_state == 1:   # MAV_LANDED_STATE_ON_GROUND
                if out['armed'] and any(a['armed'] for a in out['armed']):
                    out['landed'] = True
            elif ty == 'STATUSTEXT':
                out['texts'].append({'t': t, 'text': m.text, 'severity': m.severity})
    except Exception as e:
        if out['messages'] == 0:
            out['error'] = f'unreadable telemetry log: {type(e).__name__}: {e}'
            return out
        out['truncated'] = True
    if out['messages'] == 0:
        out['error'] = 'the telemetry log holds no MAVLink message'
        return out
    # landed: disarmed after having been armed (the copter disarms itself on the ground after landing)
    a = out['armed']
    if len(a) >= 2 and a[-1]['armed'] is False and any(x['armed'] for x in a):
        out['landed'] = True
    out['ok'] = True
    return out


HEAD = b'\xa3\x95'
FMT_ID, FMT_LEN = 128, 89


def complete_length(data: bytes) -> int:
    """Length of the complete records at the start of a DataFlash log (header A3 95, type, then the length its FMT
    record gives). A log cut off mid-record is read up to here; pymavlink's C indexer would otherwise stop the whole
    process on the broken end."""
    lens = {FMT_ID: FMT_LEN}
    i, n = 0, len(data)
    while i + 3 <= n:
        if data[i:i + 2] != HEAD:
            return i
        t = data[i + 2]
        ln = lens.get(t)
        if ln is None or i + ln > n:
            return i
        if t == FMT_ID:
            lens[data[i + 3]] = data[i + 4]
        i += ln
    return i


def _child_bin(path: str):
    """Runs in a child process: parse and print the result as JSON."""
    import json
    import sys
    sys.stdout.write(json.dumps(_parse_bin(Path(path))))


def read_bin(path: Path, timeout: float = 300.0) -> dict:
    """The on-board log, parsed in a child process (a broken file cannot stop the engine), cut to its complete records."""
    import json
    import subprocess
    import sys
    import tempfile
    out = _empty('bin', path)
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        out['error'] = 'missing or empty on-board flight log'
        return out
    size = path.stat().st_size
    with open(path, 'rb') as fh:
        good = complete_length(fh.read())
    if good == 0:
        out['error'] = 'not an ArduPilot on-board flight log (no valid record)'
        return out
    tmp = None
    if good < size:
        tmp = tempfile.NamedTemporaryFile(suffix='.BIN', delete=False)
        with open(path, 'rb') as fh:
            tmp.write(fh.read(good))
        tmp.close()
    try:
        r = subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, sys.argv[1]); from flight.flightlog import _child_bin; _child_bin(sys.argv[2])',
                            str(Path(__file__).resolve().parents[1]), tmp.name if tmp else str(path)],
                           capture_output=True, text=True, timeout=timeout)
        res = json.loads(r.stdout) if r.returncode == 0 and r.stdout else None
    except (subprocess.TimeoutExpired, json.JSONDecodeError):
        res = None
    finally:
        if tmp:
            Path(tmp.name).unlink(missing_ok=True)
    if res is None:
        out['error'] = 'unreadable on-board flight log (the reader stopped on it)'
        return out
    res['file'] = str(path)
    if good < size:
        res['truncated'] = True
    return res


def _parse_bin(path: Path) -> dict:
    out = _empty('bin', path)
    try:
        f = _open(path)
        while True:
            m = f.recv_match(blocking=False)
            if m is None:
                break
            ty = m.get_type()
            if ty in ('FMT', 'FMTU', 'UNIT', 'MULT', 'PARM', 'BAD_DATA'):
                continue
            out['messages'] += 1
            t = getattr(m, '_timestamp', 0.0)
            if ty == 'POS':
                out['track'].append([t, m.Lat, m.Lng, getattr(m, 'RelHomeAlt', m.Alt)])
            elif ty == 'CMD':
                out['commands'].append({'t': t, 'seq': m.CNum, 'id': m.CId, 'total': m.CTot, 'lat': m.Lat, 'lon': m.Lng, 'alt': m.Alt})
            elif ty == 'CAM':
                if getattr(m, 'I', 0) not in (0, None) and getattr(m, 'I', 0) != 0:
                    continue   # one camera only
                out['triggers'].append({'t': t, 'lat': m.Lat, 'lon': m.Lng, 'alt': round(float(getattr(m, 'RelAlt', m.Alt)), 2),
                                        'img': getattr(m, 'Img', None)})
            elif ty == 'MODE':
                out['modes'].append({'t': t, 'mode': COPTER_MODES.get(m.ModeNum, str(m.ModeNum))})
            elif ty == 'EV':
                if m.Id == EV_ARMED:
                    out['armed'].append({'t': t, 'armed': True})
                elif m.Id == EV_DISARMED:
                    out['armed'].append({'t': t, 'armed': False})
                elif m.Id == EV_LAND_COMPLETE:
                    out['landed'] = True
            elif ty == 'ERR':
                out['errors'].append({'t': t, 'subsys': m.Subsys, 'code': m.ECode})
            elif ty == 'MSG':
                out['texts'].append({'t': t, 'text': m.Message})
    except Exception as e:
        if out['messages'] == 0:
            out['error'] = f'unreadable on-board flight log: {type(e).__name__}: {e}'
            return out
        out['truncated'] = True   # readable up to a broken last record: keep what is there, say it is incomplete
    if out['messages'] == 0:
        out['error'] = 'the on-board flight log holds no record'
        return out
    out['ok'] = True
    return out
