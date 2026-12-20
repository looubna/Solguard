"""Whole-chain scenarios: one generated site day each, with the answer known in advance.

A worker's day is a list of segments (minutes, place, activity). Each minute gives:
  Agent 1   a camera message for the worker's track (activity, confidence), when the camera sees them
  wristband heart rate (with its signal quality), steps, and a GPS position unless the GPS is lost
  register  start date / experience / return date, and past days for Agent 4 (from its real daily summary)
Expectations are on the worker's row of the real crew view: the level (0 normal work, 1 slow down, 2 stop and rest,
3 emergency), Agent 6's instruction, the heat limit (REL/RAL), Agent 4's status, the engine's factors.
Pairs check that one agent's answer changes the next step the right way (heavier work -> more rest needed, ...).
"""
import datetime as dt

import numpy as np
import pandas as pd

from heatsim import clock

HR = {'idle': 82, 'walk': 100, 'hand_tool': 104, 'carry': 118, 'dig_shovel': 124, 'lift_lower': 122}
STEPS = {'idle': 0, 'walk': 70, 'hand_tool': 8, 'carry': 60, 'dig_shovel': 30, 'lift_lower': 25}
HOT = dict(sun_wbgt=31.0, shade_wbgt=26.0, ta=38.0, rh=35.0)       # a Gulf summer afternoon
COOL = dict(sun_wbgt=22.0, shade_wbgt=19.0, ta=24.0, rh=45.0)
NORMAL = 0.92  # PPG signal quality


def worker(wid='W01', segments=(), camera=True, cam_conf=0.85, hrq=NORMAL, history=None, register=None, strain=False,
           gps_lost=(), hr_shift=0.0, symptom_at=None) -> dict:
    """history: 'acclimatized' | 'new' | 'returning' | None (no past days); gps_lost: places where the GPS has no fix."""
    return {'id': wid, 'segments': list(segments), 'camera': camera, 'cam_conf': cam_conf, 'hrq': hrq, 'history': history,
            'register': register or {}, 'strain': strain, 'gps_lost': list(gps_lost), 'hr_shift': hr_shift,
            'symptom_at': symptom_at}  # minutes before the end: the worker presses "I feel unwell" (code 'unwell')


def case(name, workers, site=HOT, rules=None, expect=None, hazard=False, group=None) -> dict:
    """expect: {worker: {'level': (lo, hi), 'what': set|None, 'not_what': set, 'limit': 'REL'|'RAL', 'status': set,
    'factors': set, 'no_factors': set}}; hazard: a true heat hazard (never "normal work")."""
    return {'name': name, 'workers': workers, 'site': site, 'rules': rules or {}, 'expect': expect or {}, 'hazard': hazard,
            'group': group}


def shift(minutes, place, activity):
    return (minutes, place, activity)


DIG3H = [shift(180, 'sun', 'dig_shovel')]
WORK_REST = [shift(45, 'sun', 'dig_shovel'), shift(15, 'shade', 'idle')] * 3
TODAY = clock.today()


def cases() -> list[dict]:
    acc = {'startDate': (TODAY - dt.timedelta(days=60)).isoformat(), 'heatExperienced': True}
    new = {'startDate': TODAY.isoformat()}
    out = [
        case('cool day, steady work: normal work, no alert', [worker(segments=[shift(150, 'sun', 'hand_tool')], history='acclimatized', register=acc)],
             site=COOL, expect={'W01': {'level': (0, 0), 'what': {'normal'}}}),
        case('acclimatized, work and shade breaks 45/15 in the heat: not an emergency',
             [worker(segments=WORK_REST, history='acclimatized', register=acc)],
             expect={'W01': {'level': (0, 2), 'limit': 'REL', 'not_what': {'emergency'}}}, group='breaks'),
        case('new worker digging 3 h in the sun: stop, strict limit (RAL), build-up exceeded',
             [worker(segments=DIG3H, history=None, register=new)], hazard=True,
             expect={'W01': {'level': (2, 3), 'limit': 'RAL', 'status': {'new'}, 'factors': {'over_acclimatization_step'},
                             'not_what': {'normal'}}}, group='acclim_new'),
        case('same work, acclimatized worker: normal limit (REL)',
             [worker(segments=DIG3H, history='acclimatized', register=acc)], hazard=True,
             expect={'W01': {'limit': 'REL', 'status': {'acclimatized'}, 'no_factors': {'over_acclimatization_step'},
                             'not_what': {'normal'}}}, group='acclim_old'),
        case('back from leave (return date today): strict limit again', [worker(segments=DIG3H, history='acclimatized',
             register={**acc, 'returnDate': TODAY.isoformat()})], hazard=True,
             expect={'W01': {'limit': 'RAL', 'status': {'returning'}, 'not_what': {'normal'}}}),
        case('heavy digging vs light hand tools (Agent 1 effort): more rest needed for heavy',
             [worker('W01', segments=[shift(120, 'sun', 'dig_shovel')], history='acclimatized', register=acc),
              worker('W02', segments=[shift(120, 'sun', 'hand_tool')], history='acclimatized', register=acc)],
             expect={'W01': {'not_what': {'normal'}}}, group='effort'),
        case('camera says resting (unsure) but the wristband says walking: no rest counted',
             [worker(segments=[shift(60, 'sun', 'dig_shovel'), shift(60, 'sun', 'walk')], history='acclimatized', register=acc,
                     camera='wrong_idle')],
             hazard=True, expect={'W01': {'not_what': {'normal'}}}, group='camera_wrong'),
        case('true heat strain (heart rate climbing to 170): stop or emergency',
             [worker(segments=DIG3H, history='acclimatized', register=acc, strain=True)], hazard=True,
             expect={'W01': {'level': (2, 3), 'not_what': {'normal', 'slow_down'}}}),
        case('weak wristband signal in the heat: check the wristband, never normal work',
             [worker(segments=DIG3H, history='acclimatized', register=acc, hrq=0.3)], hazard=True,
             expect={'W01': {'level': (1, 3), 'not_what': {'normal'}}}),
        case('new worker inside the building, GPS lost: build-up still counted, not normal work',
             [worker(segments=[shift(180, 'inside', 'carry')], history=None, register=new, camera=False, gps_lost=['inside'])],
             hazard=True, expect={'W01': {'level': (1, 3), 'limit': 'RAL', 'not_what': {'normal'}}}),
        case('no camera: effort from the wristband or register, still protected',
             [worker(segments=DIG3H, history=None, register={**new, 'intensity': 'heavy'}, camera=False)], hazard=True,
             expect={'W01': {'level': (2, 3), 'limit': 'RAL', 'not_what': {'normal'}}}),
        case('rest in the air-conditioned office after heavy work: recovery counted',
             [worker(segments=[shift(100, 'sun', 'dig_shovel'), shift(20, 'cooled', 'idle')], history='acclimatized', register=acc)],
             expect={'W01': {'not_what': {'emergency'}}}, group='cooled'),
        case('GPS lost beside steel, the camera still sees the worker: position from the camera',
             [worker(segments=[shift(120, 'sun', 'dig_shovel')], history='acclimatized', register=acc, gps_lost=['sun'])], hazard=True,
             expect={'W01': {'position_source': 'camera', 'not_what': {'normal'}}}),
        case('inside the building, GPS lost, nothing sees the worker, hot site: find the worker',
             [worker(segments=[shift(120, 'inside', 'hand_tool')], history='acclimatized', register=acc, camera=False, gps_lost=['inside'])],
             hazard=True, expect={'W01': {'level': (1, 3), 'what': {'find_worker'}, 'factors': {'position_unknown_in_heat'}}}),
        case('inside, GPS lost, cool day: no alert (the site is under the limit everywhere)',
             [worker(segments=[shift(120, 'inside', 'hand_tool')], history='acclimatized', register=acc, camera=False, gps_lost=['inside'])],
             site=COOL, expect={'W01': {'level': (0, 0), 'what': {'normal'}}}),
        case('midday break confirmed by the supervisor: nothing runs, the worker is shown on break',
             [worker(segments=[shift(150, 'sun', 'dig_shovel')], history='acclimatized', register=acc)],
             rules={'break': 'now'}, expect={'W01': {'level': (0, 0), 'what': {'ban_break'}}}),
        case('"I feel unwell" pressed during the confirmed break: reaches the first aider',
             [worker(segments=[shift(150, 'sun', 'dig_shovel')], history='acclimatized', register=acc, symptom_at=5)],
             rules={'break': 'now'}, hazard=True, expect={'W01': {'level': (2, 3), 'factors': {'symptoms'}, 'not_what': {'ban_break', 'normal'}}}),
        case('midday ban hours, working outdoors: stop outdoor work',
             [worker(segments=[shift(120, 'sun', 'hand_tool')], history='acclimatized', register=acc)], hazard=True,
             rules={'ban': 'now'}, expect={'W01': {'level': (2, 3), 'factors': {'midday_ban_work'}, 'not_what': {'normal'}}}),
    ]
    return out


# pairs: (case A, worker, case B, worker, what must hold)
PAIRS = [
    ('new worker digging 3 h in the sun: stop, strict limit (RAL), build-up exceeded', 'W01',
     'same work, acclimatized worker: normal limit (REL)', 'W01', 'A4: not acclimatized -> level not lower, rest needed not lower'),
    ('heavy digging vs light hand tools (Agent 1 effort): more rest needed for heavy', 'W01',
     'heavy digging vs light hand tools (Agent 1 effort): more rest needed for heavy', 'W02', 'A1: heavier effort -> more watts, rest needed not lower, level not lower'),
]


def readings(w: dict, end: pd.Timestamp, places: dict, rng) -> tuple[pd.DataFrame, list[dict]]:
    """The worker's wristband rows (1 per minute) and their minutes [(time, place, activity)]."""
    total = sum(m for m, _, _ in w['segments'])
    t0 = end - pd.Timedelta(minutes=total - 1)
    rows, mins, i, hr = [], [], 0, None
    steps = 0
    for m, place, act in w['segments']:
        for k in range(m):
            t = t0 + pd.Timedelta(minutes=i)
            target = HR.get(act, 100) + w['hr_shift'] + (min(i, 150) * 0.32 if w['strain'] else 0.0)
            hr = target if hr is None else hr + (target - hr) * (0.35 if act != 'idle' else 0.25)  # heart rate follows the work
            steps += STEPS.get(act, 20)
            lat, lon = places[place]
            jitter = rng.normal(0, 1.5e-6, 2)
            lost = place in w['gps_lost']
            sym = 'unwell' if w.get('symptom_at') is not None and total - 1 - i == w['symptom_at'] else None
            real = w.get('hr_real')  # measured heart rate per minute (bench/chain_hard.py prospie); a gap = no reading
            if real is not None and not np.isfinite(real[i]):
                mins.append((t, place, act))
                i += 1
                continue
            rows.append({'worker': w['id'], 'time': t.strftime('%Y-%m-%dT%H:%M:%S'),
                         'hr': round(real[i]) if real is not None else round(hr + rng.normal(0, 1.5)), 'symptom': sym,
                         'hrq': w['hrq'] if w['hrq'] >= 0.6 else round(float(rng.uniform(0.2, 0.45)), 2),
                         'steps': steps, 'lat': None if lost else round(lat + jitter[0], 7),
                         'lon': None if lost else round(lon + jitter[1], 7)})
            mins.append((t, place, act))
            i += 1
    return pd.DataFrame(rows), mins


def camera_messages(w: dict, mins: list, tz, places: dict | None = None) -> list[dict]:
    """Agent 1's messages for the worker's track, one per minute, in the real contract (workload/contract.py)."""
    from workload import ACTIVITIES, contract
    from workload.workload import CLASSES
    from chain import site as S
    places = places or S.PLACES
    out = []
    for t, place, act in mins:
        if place in ('inside', 'cooled'):
            continue  # cameras watch the open site
        label = act
        conf = w['cam_conf']
        if w.get('camera') == 'wrong_idle' and act != 'idle':
            label, conf = 'idle', 0.45  # the camera is wrong and unsure
        probs = {a: (0.85 if a == label else 0.15 / (len(ACTIVITIES) - 1)) for a in ACTIVITIES}
        ts = t.tz_localize(tz)
        cls = {'idle': 'rest', 'hand_tool': 'light', 'walk': 'moderate', 'carry': 'heavy', 'dig_shovel': 'heavy'}.get(label, 'moderate')
        out.append(contract.message(
            ts=ts.to_pydatetime(), window_s=60.0, track_id=f'cam1-{w["id"]}', camera='cam1',
            activity={'current': label, 'probs': probs, 'source': 'generated',
                      'bouts': [{'label': label, 'start': ts.isoformat(), 'end': (ts + pd.Timedelta(seconds=59)).isoformat(), 'conf': conf}]},
            intensity={'speed_mps': None, 'motion_energy': None, 'repetition_per_min': None, 'carrying_detected': label == 'carry',
                       'load_class': 'unknown', 'source': 'cctv'},
            workload={'class': cls if cls in CLASSES else 'moderate', 'method': 'generated'},
            quality={'confidence': conf, 'visible_frac': 0.9, 'flags': []},
            location={'lat': places[place][0], 'lng': places[place][1]},
            effort={'inputs': {'gait': None, 'side_on': None, 'pose_conf': 0.8, 'slope_pct': None}}))
    return out


def history(kind: str | None, today: dt.date) -> dict:
    """Past days for Agent 4 from its real daily summary (acclimatization/histories.py), ending yesterday."""
    if kind is None:
        return {}
    from acclimatization import agent as A4
    days = {'acclimatized': range(1, 15), 'new': range(1, 3), 'returning': range(10, 25)}[kind]
    out = {}
    for k in days:
        d = today - dt.timedelta(days=k)
        if d.weekday() == 4:
            continue  # Friday off
        t = pd.date_range(pd.Timestamp(d) + pd.Timedelta(hours=7), periods=300, freq='1min')
        mins = pd.DataFrame({'time': t, 'state': 'work', 'cat': 2, 'wbgt': 29.0, 'effort_w': 350.0, 'fresh': True})
        r = pd.DataFrame({'time': t[::6], 'hr': 115 + np.arange(len(t[::6])) % 4, 'steps': np.arange(len(t[::6])) * 300})
        out[d.isoformat()] = A4.daily_summary(mins, r)
    return out
