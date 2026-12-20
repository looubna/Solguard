"""Live streams: when the slow model is called (workload/live.SlowScheduler). No models needed."""
from workload import live as L

SURE_WALK = {'walk': 0.9, 'idle': 0.1}
UNSURE = {'walk': 0.45, 'carry': 0.4, 'idle': 0.15}


def test_new_worker_is_checked_first_then_routine():
    s = L.SlowScheduler()
    s.note_fast('a', 0.0, SURE_WALK)
    assert s.reason('a', 0.0) == 'new'
    s.checked('a', 0.0)
    s.note_fast('a', 10.0, SURE_WALK)
    assert s.reason('a', 10.0) is None
    s.note_fast('a', 30.0, SURE_WALK)
    assert s.reason('a', 30.0) == 'routine'


def test_unsure_fast_path_triggers_a_check_but_not_more_often_than_min_gap():
    s = L.SlowScheduler()
    s.note_fast('a', 0.0, SURE_WALK)
    s.checked('a', 0.0)
    s.note_fast('a', 4.0, UNSURE)
    assert s.reason('a', 4.0) is None  # less than MIN_GAP_S since the last check
    assert s.reason('a', 10.0) == 'unsure'
    s.note_fast('a', 12.0, {'walk': 0.55, 'carry': 0.45})  # top above nothing but the gap is small
    s.checked('a', 12.0)
    assert s.reason('a', 22.0) == 'unsure'


def test_activity_change_is_confirmed_soon():
    s = L.SlowScheduler()
    s.note_fast('a', 0.0, SURE_WALK)
    s.checked('a', 0.0)
    s.note_fast('a', 6.0, {'dig_shovel': 0.9, 'walk': 0.1})
    assert s.reason('a', 6.0) == 'changed'
    s.checked('a', 6.0)
    s.note_fast('a', 12.0, {'dig_shovel': 0.9, 'walk': 0.1})
    assert s.reason('a', 12.0) is None  # same activity again: no new check


def test_near_limit_wins_over_everything():
    s = L.SlowScheduler()
    for k in ('a', 'b', 'c'):
        s.note_fast(k, 0.0, SURE_WALK)
        s.checked(k, 0.0)
    s.note_fast('a', 40.0, SURE_WALK)          # routine due
    s.note_fast('b', 40.0, UNSURE)             # unsure
    s.note_fast('c', 40.0, SURE_WALK)          # near the limit
    assert s.pick(40.0, near={'c'}, budget=3) == [('c', 'near_limit'), ('b', 'unsure'), ('a', 'routine')]
    assert s.pick(40.0, near={'c'}, budget=1) == [('c', 'near_limit')]


def test_stable_confident_worker_is_checked_less_often():
    s = L.SlowScheduler()
    s.note_fast('a', 0.0, SURE_WALK)
    s.checked('a', 0.0)
    for t in range(2, 400, 2):
        s.note_fast('a', float(t), SURE_WALK)
        if s.reason('a', float(t)):
            s.checked('a', float(t))
            last = t
    # sure of the same activity for 3 min: checks every 60 s, not 30 s
    s.note_fast('a', last + 30.0, SURE_WALK)
    assert s.reason('a', last + 30.0) is None
    assert s.reason('a', last + 60.0) == 'routine'


def test_windows_still_form_when_a_camera_runs_slower_than_set():
    import numpy as np
    from collections import deque
    lv = L.Live.__new__(L.Live)
    cam = type('C', (), {})()
    cam.win, cam.last_app = 10, {}
    crops = [np.full((2, 2, 3), i, np.uint8) for i in range(6)]
    cam.buf = {7: deque([(100.0 + 0.4 * i, c) for i, c in enumerate(crops)], maxlen=10)}  # 2.5 pictures/s, not 5
    w = lv.windows(cam, 102.1)
    assert len(w) == 1 and len(w[0][2]) == 8
    assert [int(c[0, 0, 0]) for c in w[0][2]][0] == 1 and int(w[0][2][-1][0, 0, 0]) == 5  # the last 2 s, in time order
    cam.buf = {7: deque([(100.0, crops[0]), (100.3, crops[1])], maxlen=10)}
    assert lv.windows(cam, 100.4) == []  # too few pictures for a window


def test_slow_minute_is_put_on_its_real_time_grid():
    from workload.perceive import Track
    tr = Track(1, frames=list(range(0, 300, 2)), boxes=[[0, 0, 1, 1]] * 150, kps=[None] * 150, objects=[[]] * 150)
    ch = {'tracks': {1: tr}, 'frames': 150, 'first': 1000.0, 'last': 1059.6}  # 2.5 pictures/s on a 5/s grid
    r = L.rate_used(ch, 5.0)
    assert abs(r - 2.5) < 0.01
    assert tr.frames[:3] == [0, 1, 2] and len(tr.frames) == len(tr.boxes) == 150
    assert abs(tr.frames[-1] / r - 298 / 5.0) < 0.5  # times unchanged
    ch2 = {'tracks': {}, 'frames': 295, 'first': 0.0, 'last': 59.0}
    assert L.rate_used(ch2, 5.0) == 5.0


def test_pacer_spreads_a_chunk_of_web_video_over_its_real_time():
    p = L.Pacer()
    # HLS: 4.4 s of video (66 pictures at 15/s) arrives at once at t=100
    waits = [p.wait(i / 15, 100.0) for i in range(66)]
    assert waits[0] == 0 and abs(waits[-1] - 65 / 15) < 1e-9


def test_pacer_passes_live_rtsp_through_and_resyncs_after_a_jump():
    p = L.Pacer()
    assert all(p.wait(i / 5, 50.0 + i / 5) == 0 for i in range(20))  # pictures already arrive at their own pace
    assert p.wait(3600.0, 54.2) == 0                                    # time stamp jump (new stream): restart, no long wait
    assert p.wait(3600.2, 54.2) > 0.19
