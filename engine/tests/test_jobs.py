"""Shared job queue (heatsim/jobs.py): place in line, one worker per job, hand-over between lines, dead workers,
daily limits, and many workers draining a burst of jobs."""
import json
import threading
import time

import pytest
from fastapi import HTTPException

from heatsim import jobs


@pytest.fixture(autouse=True)
def tmp_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'DIR', tmp_path / 'jobs')
    monkeypatch.setattr(jobs, 'HANDLERS', {})
    monkeypatch.setattr(jobs, '_local', {})


def test_position_wait_and_claim_once():
    ids = [jobs.submit('k', 'heat', {'i': i}) for i in range(3)]
    s = jobs.state(ids[2])
    assert s['stage'] == 'queued' and s['position'] == 3 and s['waitS'] > 0
    a, b = jobs.claim('heat', 'w1'), jobs.claim('heat', 'w2')
    assert a['id'] == ids[0] and b['id'] == ids[1]                  # oldest first, each job to one worker
    assert jobs.state(ids[2])['position'] == 1
    assert jobs.state(ids[0])['stage'] == 'starting'


def test_handler_hands_job_to_next_line_then_done():
    jobs.register('a', lambda job, say: {'next': 'heat'} if job['pool'] == 'photos' else say('risk', 'x'))
    jid = jobs.submit('a', 'photos', {})
    jobs.run_one(jobs.claim('photos', 'w'), 'w')
    assert jobs.state(jid)['stage'] == 'queued' and jobs.state(jid)['pool'] == 'heat'
    jobs.run_one(jobs.claim('heat', 'w'), 'w')
    assert jobs.state(jid)['stage'] == 'done'


def test_error_is_reported():
    def boom(job, say):
        raise RuntimeError('no model')
    jobs.register('b', boom)
    jid = jobs.submit('b', 'heat', {})
    jobs.run_one(jobs.claim('heat', 'w'), 'w')
    assert jobs.state(jid)['stage'] == 'error' and 'no model' in jobs.state(jid)['error']


def test_job_of_a_dead_worker_goes_back_in_line(monkeypatch):
    jid = jobs.submit('k', 'heat', {})
    jobs.claim('heat', 'gone')
    jobs.recover()
    assert jobs.state(jid)['stage'] == 'starting'                   # just claimed: never taken back
    later = time.time() + 1000                                      # the worker never beats again
    with monkeypatch.context() as m:
        m.setattr(jobs.time, 'time', lambda: later)
        jobs.recover()
    assert jobs.state(jid)['stage'] == 'queued' and jobs.claim('heat', 'w2')['id'] == jid


def test_daily_limit(monkeypatch):
    monkeypatch.setitem(jobs.LIMITS, 'assistant', 2)
    u = {'id': 'u1'}
    jobs.check_limit(u, 'assistant')
    jobs.check_limit(u, 'assistant')
    with pytest.raises(HTTPException) as e:
        jobs.check_limit(u, 'assistant')
    assert e.value.status_code == 429
    jobs.check_limit({'id': 'u2'}, 'assistant')                     # per user
    jobs.check_limit(None, 'assistant')                             # system runs: no limit


def test_board_reads_shared_and_local_jobs():
    jid = jobs.submit('k', 'heat', {}, analysis_id='site-1')
    board = jobs.Board()
    board['cal1'] = {'stage': 'calibrating', 'analysisId': 'site-1'}
    board['cal1'].update(detail='50 %')
    assert jid in board and board.get(jid)['stage'] == 'queued' and board['cal1']['detail'] == '50 %'
    assert {j.get('analysisId') for j in board.values()} == {'site-1'} and len(board.values()) == 2


def test_many_workers_drain_a_burst_without_doubles():
    seen, lock = [], threading.Lock()

    def h(job, say):
        time.sleep(0.01)
        with lock:
            seen.append(job['id'])
    jobs.register('h', h)
    ids = {jobs.submit('h', 'heat', {}) for _ in range(60)}
    ws = [jobs.Worker({'heat': 3}).start() for _ in range(4)]       # 4 workers x 3 threads, like 4 containers
    t0 = time.time()
    while len(seen) < 60 and time.time() - t0 < 30:
        time.sleep(0.05)
    for w in ws:
        w.stop.set()
    assert len(seen) == 60 and set(seen) == ids, (len(seen), len(set(seen)), len(ids - set(seen)))  # every job once
    assert all(jobs.state(i)['stage'] == 'done' for i in ids)


def test_run_key_ignores_where_the_model_came_from(tmp_path, monkeypatch):
    from heatsim import analysis_api as A
    monkeypatch.setattr(A, 'ROOT', tmp_path)
    f = tmp_path / 'site-1'
    f.mkdir()
    (f / 'dsm.tif').write_bytes(b'1')
    (f / 'station.csv').write_text('time,ta\n')
    b = {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [[[0, 0], [1, 0], [1, 1], [0, 0]]]}}
    first = A.AnalysisIn(name='a', boundary=b, date='2026-07-01', fromSite='other')
    again = A.AnalysisIn(name='a', boundary=b, date='2026-07-01', analysisId='site-1', stationCsv='time,ta\n')
    assert A._run_key(f, first) == A._run_key(f, again)
    (f / 'station.csv').write_text('time,ta\n1,30\n')                # other weather: a new run
    assert A._run_key(f, first) != A._run_key(f, again.model_copy(update={'date': '2026-07-02'}))
    assert A._run_key(f, first) != A._run_key(f, A.AnalysisIn(name='a', boundary=b, date='2026-07-02'))


def test_second_identical_rerun_joins_the_running_one(tmp_path, monkeypatch):
    from heatsim import analysis_api as A
    monkeypatch.setattr(A, 'ROOT', tmp_path)
    f = tmp_path / 'site-1'
    f.mkdir()
    (f / 'analysis.json').write_text('{"date": "2026-07-01"}')
    b = {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [[[0, 0], [1, 0], [1, 1], [0, 0]]]}}
    q = A.AnalysisIn(name='a', boundary=b, date='2026-07-01', analysisId='site-1')
    first = A.start(q)
    again = A.start(q)
    assert again['jobId'] == first['jobId'] and again['joined']
    with pytest.raises(HTTPException) as e:                          # other settings while it runs: refused, not mixed
        A.start(q.model_copy(update={'workAreas': [{'name': 'x'}]}))
    assert e.value.status_code == 409


def test_a_handler_may_report_its_own_detail():
    jobs.register('d', lambda job, say: {'detail': '3 cameras'})
    jid = jobs.submit('d', 'heat', {})
    jobs.run_one(jobs.claim('heat', 'w'), 'w')
    assert jobs.state(jid)['stage'] == 'done' and jobs.state(jid)['detail'] == '3 cameras'


def test_stop_a_waiting_job_and_a_running_one_with_its_log():
    waiting = jobs.submit('k', 'heat', {})
    assert jobs.cancel(waiting, 'Sam') == 'stopped'                    # still in line: taken out at once
    s = jobs.state(waiting)
    assert s['stage'] == 'error' and s['stopped'] and 'Sam' in s['error'] and jobs.claim('heat', 'w') is None

    steps = []

    def slow(job, say):
        for i in range(50):
            say('qgis', f'{i} of 50')
            steps.append(i)
            if i == 2:
                assert jobs.cancel(job['id'], 'Sam') == 'stopping'     # running: stops at its next step
        return {}
    jobs.register('slow', slow)
    jid = jobs.submit('slow', 'heat', {})
    jobs.run_one(jobs.claim('heat', 'w'), 'w')
    s = jobs.state(jid)
    assert s['stage'] == 'error' and s['stopped'] and steps == [0, 1, 2]
    log = jobs.log_lines(jid)
    assert log[0].endswith('queued') and any(l.endswith('qgis: 0 of 50') for l in log) and not any(l.endswith('qgis: 1 of 50') for l in log) and log[-1].endswith('error: Stopped by Sam.')
