"""Turn a recorded A1 simulator flight into a small test fixture (engine/tests/fixtures/a1/<name>/).

  cd engine && .venv/bin/python ../tools/a1/fixtures.py <run folder> <name>

Keeps the real recorded data, only fewer message types: the logs keep exactly the messages flight/flightlog.py reads
(the on-board log keeps its format records so it stays a valid DataFlash file). Nothing is invented or edited.
"""
import json
import shutil
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engine'))
from pymavlink import mavutil   # noqa: E402

BIN_KEEP = {'FMT', 'FMTU', 'UNIT', 'MULT', 'PARM', 'CMD', 'CAM', 'POS', 'EV', 'MODE', 'MSG', 'ERR', 'GPS'}
TLOG_KEEP = {'HEARTBEAT', 'GLOBAL_POSITION_INT', 'MISSION_ITEM_REACHED', 'MISSION_CURRENT', 'CAMERA_FEEDBACK', 'STATUSTEXT',
             'EXTENDED_SYS_STATE'}


def main(run: Path, name: str):
    flight = next((run / 'data' / 'missions' / 'flights').glob('*/*'))
    out = ROOT / 'engine' / 'tests' / 'fixtures' / 'a1' / name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(run / 'approved_mission.json', out / 'approved_mission.json')
    for f in ('sent.json', 'readback.json', 'flight.json'):
        shutil.copy(flight / f, out / f)
    src = mavutil.mavlink_connection(str(flight / 'onboard.BIN'))
    with open(out / 'onboard.BIN', 'wb') as w:
        while (m := src.recv_match(blocking=False)) is not None:
            if m.get_type() in BIN_KEEP:
                w.write(m.get_msgbuf())
    src = mavutil.mavlink_connection(str(flight / 'telemetry.tlog'), dialect='ardupilotmega')
    with open(out / 'telemetry.tlog', 'wb') as w:
        while (m := src.recv_match(blocking=False)) is not None:
            if m.get_type() in TLOG_KEEP:
                w.write(struct.pack('>Q', int(m._timestamp * 1e6)) + m.get_msgbuf())
    (out / 'SOURCE.json').write_text(json.dumps({'run': run.name, 'flight': flight.name,
                                                 'note': 'recorded ArduCopter SITL flight, message types filtered, values unchanged'}, indent=1))
    print(out, sorted(p.name for p in out.iterdir()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])
