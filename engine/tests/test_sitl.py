"""Cloud drone simulator (engine/flight/sitl.py): started on Connect where the engine may run it, at the site, stopped
on Disconnect. A fake ArduCopter (a small script listening on a port) stands in for the real program."""
import socket
import sys

from flight import sitl


def _free_port():
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_started_on_demand_and_stopped(tmp_path, monkeypatch):
    port = _free_port()
    data = tmp_path / 'data'
    (data / 'sitl').mkdir(parents=True)
    fake = data / 'sitl' / 'arducopter'
    fake.write_text(f'#!{sys.executable}\nimport socket, time\ns = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n'
                    f's.bind(("127.0.0.1", {port})); s.listen(1)\ntime.sleep(60)\n')
    fake.chmod(0o755)
    (data / 'sitl' / 'copter.parm').write_text('')
    monkeypatch.setattr(sitl.db, 'DATA', data)
    monkeypatch.setattr(sitl, 'PORT', port)
    monkeypatch.setattr(sitl, 'RUN', tmp_path / 'run')
    monkeypatch.setattr(sitl, 'can_start', lambda: True)
    assert not sitl.listening()
    assert sitl.ensure(None, wait_s=15)                 # Connect -> Simulator: started and listening
    assert sitl.started_here() and sitl._home == sitl.DEFAULT_HOME
    sitl.stop()                                          # Disconnect
    assert not sitl.started_here()


def test_not_started_where_it_cannot_run(monkeypatch):
    monkeypatch.setattr(sitl, 'PORT', _free_port())
    monkeypatch.setattr(sitl, 'can_start', lambda: False)
    assert sitl.ensure(None, wait_s=1) is False          # e.g. a Mac: make sitl is the way there
