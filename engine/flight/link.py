"""Live drone link over MAVLink: ArduPilot or PX4 drones (telemetry radio, network) and ArduPilot's own simulator.

What it does: reads the drone's heartbeat, position, battery, GPS and mission progress; uploads an approved mission
(the same steps as the QGroundControl file, export.mav_items); and sends the operator's commands: start, pause,
resume, return home, land now. There is no motor kill: stopping motors in the air drops the drone, so "stop" here
means land where it is or come home. The pilot's remote controller stays in charge and can take over at any time.

DJI drones do not speak MAVLink: their live link is the DJI Cloud API (enterprise drones only), not built yet.
One link at a time per engine. Every command is written to data/missions/link_log.jsonl with who sent it.

Flight record (for the independent check in flight/validate.py): each upload opens data/missions/flights/<mission>/<flight>/
with sent.json (the items sent), readback.json (the mission read back from the drone after it accepted it) and
telemetry.tlog (every message the drone sends from then on: position, waypoints reached, camera triggers, modes).
"""
import datetime as dt
import json
import queue
import re
import threading
import time

from heatsim import db

LOG = db.DATA / 'missions' / 'link_log.jsonl'
FLIGHTS = db.DATA / 'missions' / 'flights'
ADDRESS = re.compile(r'^(tcp|udpin|udpout|udp):[A-Za-z0-9.\-]{1,253}:\d{1,5}$|^/dev/(tty|cu)[\w.\-]{1,60}(,\d{3,7})?$')
STALE_S = 3.0
MODES = {   # what each command asks of the autopilot
    'ardupilot': {'start': 'AUTO', 'pause': 'BRAKE', 'resume': 'AUTO', 'rth': 'RTL', 'land': 'LAND', 'guided': 'GUIDED'},
    'px4': {'start': 'MISSION', 'pause': 'LOITER', 'resume': 'MISSION', 'rth': 'RTL', 'land': 'LAND', 'guided': 'LOITER'},
}


def _log(entry: dict):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, 'a') as f:
        f.write(json.dumps({'at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'), **entry}) + '\n')


class Link:
    def __init__(self, address: str, kind: str, user: dict, connect=None):
        from pymavlink import mavutil
        self.mavutil = mavutil
        self.address, self.kind, self.user = address, kind, user
        self.conn = (connect or mavutil.mavlink_connection)(address, source_system=255, source_component=190, autoreconnect=True)
        self.state: dict = {'heartbeatAt': 0.0, 'texts': []}
        self.mission: dict | None = None   # {'id', 'sortie', 'count'} of the mission on the drone
        self.flight: dict | None = None    # {'id', 'mission', 'sortie', 'dir'}: the record of the current flight
        self.q: queue.Queue = queue.Queue()
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    # ------------------------------------------------------------ reading
    def _read(self):
        asked = False
        while not self.stop.is_set():
            try:
                m = self.conn.recv_match(blocking=True, timeout=0.5)
            except Exception:
                time.sleep(0.5)
                continue
            if m is None:
                continue
            t = m.get_type()
            s = self.state
            if t == 'HEARTBEAT' and m.type != 6:   # 6 = a ground station, not the drone
                s.update(heartbeatAt=time.time(), armed=bool(m.base_mode & 128), mode=self.conn.flightmode,
                         autopilot='px4' if m.autopilot == 12 else 'ardupilot' if m.autopilot == 3 else str(m.autopilot),
                         system=m.get_srcSystem())
                if not asked:   # ask for the telemetry streams once the drone is known
                    asked = True
                    self.conn.mav.request_data_stream_send(m.get_srcSystem(), m.get_srcComponent(), 0, 2, 1)
            elif t == 'GLOBAL_POSITION_INT':
                s.update(lat=m.lat / 1e7, lon=m.lon / 1e7, alt=round(m.relative_alt / 1000, 1), heading=round(m.hdg / 100) if m.hdg != 65535 else None)
            elif t == 'SYS_STATUS':
                s.update(battery=None if m.battery_remaining < 0 else m.battery_remaining, voltage=round(m.voltage_battery / 1000, 2))
            elif t == 'GPS_RAW_INT':
                s.update(gpsFix=m.fix_type, satellites=m.satellites_visible)
            elif t == 'VFR_HUD':
                s.update(speed=round(m.groundspeed, 1))
            elif t == 'MISSION_CURRENT':
                s.update(missionItem=m.seq)
            elif t == 'MISSION_ITEM_REACHED':
                s.update(reached=m.seq)
            elif t == 'CAMERA_FEEDBACK':
                s['triggers'] = s.get('triggers', 0) + 1
            elif t == 'STATUSTEXT':
                s['texts'] = (s['texts'] + [{'at': time.time(), 'text': m.text, 'severity': m.severity}])[-8:]
            elif t in ('MISSION_REQUEST', 'MISSION_REQUEST_INT', 'MISSION_ACK', 'COMMAND_ACK', 'MISSION_COUNT', 'MISSION_ITEM_INT'):
                self.q.put(m)

    def status(self) -> dict:
        s = dict(self.state)
        s['connected'] = time.time() - s.get('heartbeatAt', 0) < STALE_S
        s['lastSeenS'] = None if not s.get('heartbeatAt') else round(time.time() - s['heartbeatAt'], 1)
        s.pop('heartbeatAt', None)
        f = {k: v for k, v in self.flight.items() if k != 'dir'} if self.flight else None
        return {'kind': self.kind, 'address': self.address, 'by': self.user, 'mission': self.mission, 'flight': f, **s}

    def close(self):
        self.stop.set()
        self._end_record()
        try:
            self.conn.close()
        except Exception:
            pass

    # ------------------------------------------------------------ sending
    def _target(self) -> tuple[int, int]:
        if not self.status()['connected']:
            raise RuntimeError('The drone is not answering.')
        return self.state.get('system', 1), 1

    def _wait(self, types: tuple[str, ...], timeout: float, match=lambda m: True):
        end = time.time() + timeout
        while time.time() < end:
            try:
                m = self.q.get(timeout=max(0.05, end - time.time()))
            except queue.Empty:
                break
            if m.get_type() in types and match(m):
                return m
        return None

    def upload(self, items: list[tuple[int, int, list]], home: tuple[float, float], record: str, sortie: int) -> int:
        """MAVLink mission protocol: count, then each item the drone asks for, then its acknowledgement."""
        with self.lock:
            sysid, comp = self._target()
            mav = self.conn.mav
            full = [(16, 0, [0, 0, 0, 0, home[1], home[0], 0])] + items     # item 0: home (ArduPilot replaces it)
            while not self.q.empty():
                self.q.get_nowait()
            mav.mission_count_send(sysid, comp, len(full), 0)
            sent = set()
            while True:
                m = self._wait(('MISSION_REQUEST', 'MISSION_REQUEST_INT', 'MISSION_ACK'), 5.0)
                if m is None:
                    raise RuntimeError('The drone stopped answering during the mission upload.')
                if m.get_type() == 'MISSION_ACK':
                    if m.type != 0:
                        raise RuntimeError(f'The drone refused the mission (code {m.type}).')
                    break
                cmd, frame, p = full[m.seq]
                x, y = (int(round(p[4] * 1e7)), int(round(p[5] * 1e7))) if frame in (0, 3) else (int(p[4] or 0), int(p[5] or 0))
                mav.mission_item_int_send(sysid, comp, m.seq, {3: 6, 0: 5}.get(frame, frame), cmd, 0, 1,
                                          *[float(v or 0) for v in p[:4]], x, y, float(p[6] or 0), 0)
                sent.add(m.seq)
            self.mission = {'id': record, 'sortie': sortie, 'count': len(full)}
            self._start_record(record, sortie, full, sysid, comp)
            _log({'by': self.user, 'kind': self.kind, 'address': self.address, 'do': 'upload', 'mission': record, 'sortie': sortie,
                  'items': len(full), 'flight': (self.flight or {}).get('id')})
            return len(full)

    def download(self, sysid: int, comp: int, timeout: float = 3.0) -> list[dict]:
        """Read the mission back from the drone (MAVLink mission protocol, items as integers): what it really holds."""
        mav = self.conn.mav
        while not self.q.empty():
            self.q.get_nowait()
        mav.mission_request_list_send(sysid, comp, 0)
        c = self._wait(('MISSION_COUNT',), timeout)
        if c is None:
            raise RuntimeError('The drone did not say how many mission items it holds.')
        out = []
        for seq in range(c.count):
            mav.mission_request_int_send(sysid, comp, seq, 0)
            it = self._wait(('MISSION_ITEM_INT',), timeout, lambda m, k=seq: m.seq == k)
            if it is None:
                raise RuntimeError(f'The drone did not send back mission item {seq}.')
            out.append({'seq': it.seq, 'command': it.command, 'frame': it.frame, 'params': [it.param1, it.param2, it.param3, it.param4],
                        'x': it.x, 'y': it.y, 'z': round(float(it.z), 3)})
        mav.mission_ack_send(sysid, comp, 0, 0)
        return out

    def _start_record(self, record: str, sortie: int, full: list, sysid: int, comp: int):
        """A new flight record: what was sent, what the drone holds, and from now on everything it says (telemetry log)."""
        self._end_record()
        fid = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S') + f'-b{sortie + 1}'
        d = FLIGHTS / record / fid
        d.mkdir(parents=True, exist_ok=True)
        sent = [{'seq': i, 'command': c, 'frame': f, 'params': [float(v or 0) for v in p[:4]],
                 'lat': p[4], 'lon': p[5], 'alt': float(p[6] or 0)} for i, (c, f, p) in enumerate(full)]
        (d / 'sent.json').write_text(json.dumps(sent, indent=1))
        info = {'id': fid, 'mission': record, 'sortie': sortie, 'kind': self.kind, 'address': self.address, 'by': self.user,
                'uploadedAt': time.time(), 'items': len(full)}
        try:
            (d / 'readback.json').write_text(json.dumps(self.download(sysid, comp), indent=1))
        except RuntimeError as e:   # the check then says the upload could not be confirmed
            info['readbackError'] = str(e)
        (d / 'flight.json').write_text(json.dumps(info, indent=1))
        try:
            self.conn.setup_logfile(str(d / 'telemetry.tlog'))
        except Exception:
            pass
        self.flight = {'id': fid, 'mission': record, 'sortie': sortie, 'dir': str(d)}

    def _end_record(self):
        lf = getattr(self.conn, 'logfile', None) if hasattr(self, 'conn') else None
        if lf:
            self.conn.logfile = None
            try:
                lf.close()
            except Exception:
                pass

    def _command(self, cmd: int, *params: float) -> bool:
        sysid, comp = self._target()
        self.conn.mav.command_long_send(sysid, comp, cmd, 0, *(list(params) + [0] * (7 - len(params))))
        ack = self._wait(('COMMAND_ACK',), 5.0, lambda m: m.command == cmd)
        return ack is not None and ack.result == 0

    def _mode(self, name: str) -> bool:
        self._target()
        if name not in (self.conn.mode_mapping() or {}):
            raise RuntimeError(f'This autopilot has no {name} mode.')
        self.conn.set_mode(name)   # pymavlink sends it the ArduPilot or the PX4 way
        end = time.time() + 5
        while time.time() < end:
            if self.state.get('mode') == name:
                return True
            time.sleep(0.2)
        return False

    def command(self, what: str) -> dict:
        """start | pause | resume | rth | land."""
        modes = MODES.get(self.state.get('autopilot', 'ardupilot'), MODES['ardupilot'])
        with self.lock:
            if what == 'start':
                if not self.mission:
                    raise RuntimeError('Send an approved mission to the drone first.')
                if not self.state.get('armed'):
                    self._mode(modes['guided'])
                    if not self._command(400, 1):   # MAV_CMD_COMPONENT_ARM_DISARM
                        raise RuntimeError('The drone did not arm: look at its messages (GPS, pre-arm checks).')
                ok = self._mode(modes['start']) and self._command(300, 0, 0)   # MAV_CMD_MISSION_START
            elif what in ('pause', 'resume', 'rth', 'land'):
                ok = self._mode(modes[what])
            else:
                raise ValueError(what)
        _log({'by': self.user, 'kind': self.kind, 'address': self.address, 'do': what, 'ok': ok, 'mission': (self.mission or {}).get('id')})
        if not ok:
            raise RuntimeError('The drone did not confirm the command.')
        return self.status()


_link: Link | None = None
_guard = threading.Lock()


def current() -> Link | None:
    return _link


def connect(address: str, kind: str, user: dict, wait_s: float = 8.0, connect=None) -> Link:
    global _link
    if not ADDRESS.match(address):
        raise ValueError('Address must look like tcp:127.0.0.1:5760, udpin:0.0.0.0:14550 or /dev/tty.usbserial,57600.')
    with _guard:
        if _link:
            _link.close()
        _link = Link(address, kind, user, connect=connect)
    end = time.time() + wait_s
    while time.time() < end and not _link.status()['connected']:
        time.sleep(0.2)
    _log({'by': user, 'kind': kind, 'address': address, 'do': 'connect', 'ok': _link.status()['connected']})
    return _link


def disconnect(user: dict):
    global _link
    with _guard:
        if _link:
            _log({'by': user, 'kind': _link.kind, 'address': _link.address, 'do': 'disconnect'})
            _link.close()
        _link = None
