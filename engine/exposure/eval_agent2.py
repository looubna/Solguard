"""Agent 2 evaluation: generated shifts whose true state is known for every minute, with the noise of a real site
(wristband GPS error and gaps, camera periods that are sure or unsure, missing wristband steps).

Places on the generated site (each 40 m across, positions 3 m GPS error):
  sun        WBGT 30.5 (category 3), no shade                      rest here = hot rest
  shade      a mapped cool area, WBGT 26.0, in shade               rest here = recovery
  cooled     a room the site marked air-conditioned                rest here = recovery
  room_hot   a room without air conditioning, its air WBGT 28.0    rest here = hot rest
  room_mild  a room without air conditioning, its air WBGT 24.5    rest here = recovery (below category 1); with only
             the step count it cannot be confirmed (not a rest place: standing hand-tool work looks the same)
Truth per minute: work, recovery or hot_rest. A minute is observable when the wristband counted steps, or the camera saw
it (a resting minute only when the camera was sure). Otherwise (GPS only: standing still at work and resting look the
same) the right answer is "unknown", and it must never be counted as recovery; the unknown share is reported on its own.

Measures
  minute_state_accuracy  share of observable minutes given the true state
  false_rested_rate      share of minutes that were NOT recovery but were counted as recovery (safety: must be 0)
  rest_done_mae          mean |rest counted - true recovery that a sensor could confirm| over the last hour (minutes)
  cool_rest_unconfirmed  true cool rest no sensor could confirm (GPS only), per last hour: not counted, by design
  unknown_share          share of minutes the agent could not classify (all minutes)

Seeds 7-11, 200 shifts each: the gate numbers are over all 1,000 shifts; perSeed and spread show how much one seed moves them.
Run: .venv/bin/python -m exposure.eval_agent2  (logs to MLflow 'agent2-exposure')
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point, box

from exposure.agent import Heat, analyse_worker

LAT0, LON0 = 25.30, 51.50                 # a Gulf site
M_LAT, M_LON = 1 / 111_320, 1 / (111_320 * np.cos(np.radians(LAT0)))
SIZE_M, GPS_SD_M = 40.0, 3.0
PLACES = {  # name: (centre east m, north m, heat at the place, is it cool for rest)
    'sun': (0, 0, {'wbgt': 30.5, 'tmrt': 65.0, 'shade': 1.0, 'indoor': 0.0}, False),
    'shade': (100, 0, {'wbgt': 26.0, 'tmrt': 38.0, 'shade': 0.0, 'indoor': 0.0}, True),
    'cooled': (200, 0, {'wbgt': 33.0, 'tmrt': 70.0, 'shade': 1.0, 'indoor': 1.0, 'wbgt_indoor': 29.0}, True),
    'room_hot': (300, 0, {'wbgt': 33.0, 'tmrt': 70.0, 'shade': 1.0, 'indoor': 1.0, 'wbgt_indoor': 28.0}, False),
    'room_mild': (400, 0, {'wbgt': 33.0, 'tmrt': 70.0, 'shade': 1.0, 'indoor': 1.0, 'wbgt_indoor': 24.5}, True),
}
REST_PLACES = ['sun', 'shade', 'cooled', 'room_hot', 'room_mild']


def _box(name):
    e, n = PLACES[name][:2]
    h = SIZE_M / 2
    return box(LON0 + (e - h) * M_LON, LAT0 + (n - h) * M_LAT, LON0 + (e + h) * M_LON, LAT0 + (n + h) * M_LAT)


BOXES = {k: _box(k) for k in PLACES}


def site_heat() -> Heat:
    def at(lat, lon, t):
        p = Point(lon, lat)
        for k, b in BOXES.items():
            if b.contains(p):
                return {**PLACES[k][2], 'measured': True}
        return {**PLACES['sun'][2], 'measured': True}  # open ground between the places: in the sun
    return Heat(at=at, cool_areas=[BOXES['shade']], cooled=[BOXES['cooled']])


MADE_FOR_REST = {'shade', 'cooled'}  # the mapped cool area and the air-conditioned rest place


def shift(rng: np.random.Generator, t0='2026-07-10 08:00'):
    """One generated shift: 3-5 work bouts in the sun with rests in random places; random sensors."""
    has_steps = rng.random() < 0.7
    has_camera = rng.random() < 0.6
    gps_gap = rng.uniform(0.0, 0.15)
    w_work = rng.uniform(250, 480)
    plan = []
    for _ in range(rng.integers(3, 6)):
        plan.append(('work', 'shade' if rng.random() < 0.2 else 'sun', int(rng.integers(25, 60))))
        plan.append(('rest', str(rng.choice(REST_PLACES)), int(rng.integers(5, 30))))
    t = pd.Timestamp(t0)
    gps, steps, cam, truth, m_series, s = [], [], [], [], [], 0
    for what, where, mins in plan:
        sure = rng.random() < 0.75          # the camera is sure of this period (or not)
        conf = rng.uniform(0.62, 0.95) if sure else rng.uniform(0.3, 0.58)
        wrong = rng.random() < (0.05 if sure else 0.35)   # the camera's label for this period is wrong
        still_work = what == 'work' and rng.random() < 0.4  # hand tools, rebar tying: few steps
        for k in range(mins):
            e, n = PLACES[where][:2]
            if what == 'work':
                e += rng.uniform(-12, 12)      # moving around the work area
                n += rng.uniform(-12, 12)
            if rng.random() >= gps_gap:
                gps.append({'time': t, 'lat': LAT0 + (n + rng.normal(0, GPS_SD_M)) * M_LAT,
                            'lon': LON0 + (e + rng.normal(0, GPS_SD_M)) * M_LON})
            s += (int(rng.integers(5, 35)) if still_work else int(rng.integers(40, 90))) if what == 'work' else int(rng.integers(0, 6))
            steps.append({'time': t, 'steps': s})
            seen_work = (what == 'work') != wrong
            if has_camera:
                cam.append({'time': t, 'activity': 'hand_tool' if seen_work else 'idle', 'conf': conf})
            true_w = w_work if what == 'work' else 115.0
            sd = 0.10 if has_camera and sure else 0.38           # camera pose/activity vs wrist model error
            m_series.append({'time': t.strftime('%Y-%m-%dT%H:%M'), 'w': max(80.0, true_w * (1 + rng.normal(0, sd))),
                             'activity': 'hand_tool' if seen_work else 'idle'})
            cool = PLACES[where][3]
            # GPS alone cannot tell still work from rest; few steps alone cannot either at a cool place not made for
            # resting (a mild room: standing hand-tool work looks the same), only in a mapped rest place
            steps_ok = has_steps and not (what == 'rest' and cool and where not in MADE_FOR_REST)
            observable = steps_ok or (has_camera and sure)
            truth.append({'time': t, 'truth': 'work' if what == 'work' else 'recovery' if cool else 'hot_rest',
                          'observable': observable})
            t += pd.Timedelta(minutes=1)
    return (pd.DataFrame(gps), pd.DataFrame(steps) if has_steps else None, pd.DataFrame(cam) if cam else None,
            m_series, pd.DataFrame(truth))


def score(shifts: list, heat: Heat | None = None) -> dict:
    heat = heat or site_heat()
    rows, mae, missed = [], [], []
    for gps, steps, cam, ms, truth in shifts:
        r = analyse_worker(gps, heat, agent1=cam, steps=steps, m_series=ms, keep_minutes=True)
        m = r['_minutes'][['time', 'state']].merge(truth, on='time', how='right')
        m['state'] = m['state'].fillna('unknown')
        rows.append(m)
        last = m[m['time'] > m['time'].max() - pd.Timedelta(minutes=60)]
        mae.append(abs(r['recovery']['done_last_hour_min'] - int(((last['truth'] == 'recovery') & last['observable']).sum())))
        missed.append(int(((last['truth'] == 'recovery') & ~last['observable']).sum()))
    a = pd.concat(rows)
    obs = a[a['observable']]
    return {'minute_state_accuracy': round(float((obs['state'] == obs['truth']).mean()), 4),
            'false_rested_rate': round(float(((a['state'] == 'recovery') & (a['truth'] != 'recovery')).sum()
                                             / max((a['truth'] != 'recovery').sum(), 1)), 4),
            'false_rested_minutes': int(((a['state'] == 'recovery') & (a['truth'] != 'recovery')).sum()),
            'rest_done_mae': round(float(np.mean(mae)), 2),
            'cool_rest_unconfirmed_min_per_hour': round(float(np.mean(missed)), 2),
            'unknown_share': round(float((a['state'] == 'unknown').mean()), 4),
            'unobservable_rest_counted': int(((~a['observable']) & (a['state'] == 'recovery')).sum()),
            'shifts': len(shifts), 'minutes': int(len(a))}


def test_set(n: int = 200, seed: int = 7) -> list:
    rng = np.random.default_rng(seed)
    return [shift(rng) for _ in range(n)]


SEEDS = (7, 8, 9, 10, 11)


def main(seeds=SEEDS):
    """All seeds' shifts scored together (the gate numbers), plus each seed on its own to show the spread."""
    from workload.mlops import log_run
    sets = {s: test_set(seed=s) for s in seeds}
    res = score([x for v in sets.values() for x in v])
    res['perSeed'] = {s: score(v) for s, v in sets.items()}
    res['spread'] = {k: [min(p[k] for p in res['perSeed'].values()), max(p[k] for p in res['perSeed'].values())]
                     for k in ('minute_state_accuracy', 'rest_done_mae', 'false_rested_minutes', 'unknown_share')}
    log_run('agent2-exposure', 'evaluation (generated shifts)', {'shifts': res['shifts'], 'seeds': list(seeds), 'gps_sd_m': GPS_SD_M},
            {k: v for k, v in res.items() if isinstance(v, (int, float))}, tags={'stage': '2-3 evaluate', 'component': 'agent2'},
            text={'evaluation.json': res})
    print(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    main()
