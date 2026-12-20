"""Simulated SOLGUARD wristbands (testing without hardware): readings are made up in real time, not replayed from a file.

Every STEP_S seconds each simulated worker gets one reading, sent through the same live path as a real wristband
(analysis_api._live_ingest): heart rate, skin temperature, motion (activity counts, steps), battery and GPS position.

How the readings are made (a simple, plausible model, not a physiological simulation):
  work / rest   the worker alternates work bouts (25-45 min) and breaks (8-15 min)
  heart rate    approaches a target with a 1-min time constant: resting rate (register, else 65) + work load by the
                registered intensity (light 25 ... very heavy 70 bpm) + heat (1.2 bpm per degC of air above 24 degC,
                plus up to 20 bpm of drift over a long bout); breaks bring it back down; +-2 bpm noise
  skin temp     approaches 32.5 degC + 0.12 per degC above 25 degC (+0.8 at work), 5-min time constant
  scenario      what the test sends (never a level: every decision still comes from all the agents and the risk engine)
                  normal     the worker's day as above
                  strain     +25 bpm and +1.2 degC at work, breaks skipped: heat strain builds up
                  emergency  +55 bpm and +2.5 degC, no breaks: signs of heat stroke
                  unwell     a normal day, and the worker presses "I feel unwell" (dizzy) on the band after 1 min
                  lost       2 min of readings, then the band goes silent (No signal)
                  obeys      a normal day, and when the wristband asks for a rest the worker walks to the nearest shade
                             and rests there until the instruction is lifted (tests the GPS break check)
                  ignores    keeps working whatever the wristband says (no breaks)
                  sun_rest   stops when asked, but rests in the sun, outside any shade
  motion        each reading carries the band's per-minute motion summary, a real 30-s window of the WEEE study
                (wristsim_motion.json: rest = sit/stand ... very heavy = running), so Agent 1 estimates effort from the
                wristband as it will with real hardware
  position      a slow walk (about 0.7 m per reading) around a work spot inside a confirmed work area, else inside the
                site outline; during breaks the worker walks to a rest spot and stays
  battery       100 % lasts about 12 h of readings
Air temperature: the site's current weather (met_now.txt), else 28 degC.
State: <analysis>/wristsim.json {"workers": {id: {"scenario", "since"}}}: kept across engine restarts.
"""
import json
import math
import random
import time
from pathlib import Path

STEP_S = 10
INTENSITY_BPM = {'light': 25, 'moderate': 40, 'heavy': 55, 'very heavy': 70}
SCENARIOS = ('normal', 'strain', 'emergency', 'unwell', 'lost', 'obeys', 'ignores', 'sun_rest')
EXTRA = {'normal': (0, 0.0), 'unwell': (0, 0.0), 'lost': (0, 0.0), 'obeys': (0, 0.0), 'ignores': (0, 0.0), 'sun_rest': (0, 0.0), 'strain': (25, 1.2), 'emergency': (55, 2.5)}  # bpm, degC at work
MOVE = ['acc_enmo', 'acc_mag_sd', 'acc_p10', 'acc_p90', 'acc_sd_x', 'acc_sd_y', 'acc_sd_z', 'acc_cadence', 'acc_cadence_power']
_motion = None


def motion(kind: str, rng) -> dict:
    """A real wrist motion window (WEEE) for rest or a work intensity."""
    global _motion
    if _motion is None:
        _motion = json.loads((Path(__file__).with_name('wristsim_motion.json')).read_text())
    rows = _motion['rows'].get(kind) or _motion['rows']['moderate']
    return dict(zip(MOVE, rng.choice(rows)))
_state: dict[str, dict] = {}   # "<site>:<worker>" -> the worker's simulated body and position


def path(f: Path) -> Path:
    return Path(f) / 'wristsim.json'


def load(f: Path) -> dict:
    p = path(f)
    return json.loads(p.read_text()) if p.exists() else {'workers': {}}


def save(f: Path, d: dict):
    from .fileio import save_json
    save_json(path(f), d)


def set_worker(f: Path, wid: str, on: bool, scenario: str = 'normal'):
    d = load(f)
    if on:
        d['workers'][wid] = {'scenario': scenario if scenario in SCENARIOS else 'normal',
                             'since': time.strftime('%Y-%m-%dT%H:%M:%S')}
    else:
        d['workers'].pop(wid, None)
        _state.pop(f'{Path(f).name}:{wid}', None)
    if d['workers']:
        save(f, d)
    else:
        path(f).unlink(missing_ok=True)
    return d


def air_temp(f: Path) -> float:
    """The site's current air temperature (UMEP met file of the live run), else 28 degC."""
    p = Path(f) / 'met_now.txt'
    try:
        head, *rows = [r.split() for r in p.read_text().splitlines() if r.strip()]
        v = float(rows[-1][head.index('Td')])
        return v if -30 < v < 60 else 28.0
    except Exception:  # noqa: BLE001
        return 28.0


def _inside(x, y, ring) -> bool:
    hit = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def _rings(f: Path) -> tuple[list, list]:
    """(the site outline, confirmed work-area outlines) as [lon, lat] rings."""
    b = json.loads((Path(f) / 'boundary.geojson').read_text())
    site = (b.get('geometry') or b)['coordinates'][0]
    areas = []
    p = Path(f) / 'coverage' / 'areas.json'
    if p.exists():
        areas = [a['geometry']['coordinates'][0] for a in json.loads(p.read_text()).get('areas', []) if a.get('status') == 'confirmed']
    return site, areas


def _spot(ring, rng) -> tuple[float, float]:
    xs, ys = [p[0] for p in ring], [p[1] for p in ring]
    for _ in range(500):
        x, y = rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))
        if _inside(x, y, ring):
            return y, x
    return sum(ys) / len(ys), sum(xs) / len(xs)


def _new_body(f: Path, wid: str, member: dict, now: float) -> dict:
    rng = random.Random(f'{Path(f).name}:{wid}')
    site, areas = _rings(f)
    home = _spot(rng.choice(areas) if areas else site, rng)
    rest = _spot(site, rng)
    hr_rest = float(member.get('hrRest') or rng.uniform(60, 72))
    return {'phase': 'work', 'until': now + rng.uniform(25, 45) * 60, 'bout': now, 'hr': hr_rest + 10,
            'skin': 33.0, 'battery': 100.0, 'lat': home[0], 'lon': home[1], 'home': home, 'rest': rest, 'steps': 0.0,
            'hrRest': hr_rest, 'rng': rng}


def reading(f: Path, wid: str, member: dict, scenario: str, now: float, stamp: str, ta: float, asked: bool = False) -> dict:
    """One simulated reading for this worker (advances the worker's state by one step). asked: the wristband asks this
    worker to stop and rest now (used by obeys / ignores / sun_rest)."""
    key = f'{Path(f).name}:{wid}'
    s = _state.get(key) or _new_body(f, wid, member, now)
    _state[key] = s
    rng = s['rng']
    s.setdefault('t0', now)
    if scenario == 'lost' and now - s['t0'] > 120:   # the band went silent
        return None
    if scenario in ('obeys', 'sun_rest') and asked:   # the wristband asks for a rest: go and rest until it is lifted
        if s['phase'] != 'rest' or not s.get('asked'):
            s['phase'], s['bout'] = 'rest', now
            s['rest'] = _shade_spot(f, s, rng) if scenario == 'obeys' else _sun_spot(f, s, rng)
        s['asked'], s['until'] = True, now + 60
    elif s.get('asked'):   # lifted: back to work
        s['asked'], s['phase'], s['bout'] = False, 'work', now
        s['until'] = now + rng.uniform(25, 45) * 60
    elif now >= s['until'] and scenario in ('strain', 'emergency', 'ignores'):   # breaks skipped: the bout goes on
        s['phase'], s['until'] = 'work', now + 3600
    elif now >= s['until']:   # work <-> rest
        s['phase'] = 'rest' if s['phase'] == 'work' else 'work'
        s['until'] = now + (rng.uniform(8, 15) if s['phase'] == 'rest' else rng.uniform(25, 45)) * 60
        s['bout'] = now
    work = s['phase'] == 'work'
    add_hr, add_skin = EXTRA.get(scenario, (0, 0.0))
    heat = max(0.0, ta - 24) * 1.2
    drift = min(20.0, (now - s['bout']) / 60 * 0.4) if work else 0.0
    target = s['hrRest'] + (INTENSITY_BPM.get(member.get('intensity') or 'moderate', 40) + heat + drift + add_hr if work else 8 + 0.4 * heat)
    a = 1 - math.exp(-STEP_S / 60)
    s['hr'] += (target - s['hr']) * a + rng.gauss(0, 2)
    skin_t = 32.5 + 0.12 * (ta - 25) + (0.8 + add_skin if work else 0)
    s['skin'] += (skin_t - s['skin']) * (1 - math.exp(-STEP_S / 300)) + rng.gauss(0, 0.05)
    s['battery'] = max(0.0, s['battery'] - 100 * STEP_S / (12 * 3600))
    m_lat = 1 / 111320
    m_lon = 1 / (111320 * math.cos(math.radians(s['lat'])))
    if work:   # a slow walk around the work spot, pulled back towards it
        hy, hx = s['home']
        s['lat'] += rng.gauss(0, 0.7) * m_lat + (hy - s['lat']) * 0.05
        s['lon'] += rng.gauss(0, 0.7) * m_lon + (hx - s['lon']) * 0.05
        s['steps'] += rng.uniform(0.3, 1.0) * STEP_S
    else:      # walk to the rest spot (about 1.2 m/s), then stay
        ry, rx = s['rest']
        dy, dx = (ry - s['lat']) / m_lat, (rx - s['lon']) / m_lon
        dist = math.hypot(dx, dy)
        if dist > 2:
            k = min(1.0, 1.2 * STEP_S / dist)
            s['lat'] += dy * k * m_lat
            s['lon'] += dx * k * m_lon
            s['steps'] += min(dist, 1.2 * STEP_S) / 0.7
    kind = 'rest' if not work else 'very heavy' if scenario in ('strain', 'emergency') else (member.get('intensity') or 'moderate')
    symptom = None
    if scenario == 'unwell' and not s.get('said') and now - s['t0'] >= 60:   # the worker presses "I feel unwell" once
        s['said'] = True
        symptom = 'dizzy'
    return {**motion(kind, rng), 'symptom': symptom, 'worker': member.get('device') or wid, 'time': stamp, 'hr': round(min(max(s['hr'], 40), 210), 1),
            'temp': round(s['skin'], 2), 'steps': round(s['steps']), 'battery': round(s['battery'], 1),
            'lat': round(s['lat'], 7), 'lon': round(s['lon'], 7), 'hrq': 0.9,
            'acc': round(max(0.0, rng.gauss(2600, 500) if work else rng.gauss(150, 60)))}


REST_ASKED = {'stop_rest', 'rest_owed', 'move_cool', 'extend', 'body_check', 'urgent_cool', 'emergency', 'stop_zone', 'ban',
              'no_more_hot_work'}


def _asked(f: Path) -> set:
    """Workers whose wristband asks them to stop and rest now (the last evaluation's instruction)."""
    try:
        ws = json.loads((Path(f) / 'wrist_now.json').read_text()).get('workers', {})
    except (OSError, ValueError):
        return set()
    return {wid for wid, what in ws.items() if what in REST_ASKED}


def _cool_rings(f: Path) -> list:
    try:
        return [c['ring'] for c in json.loads((Path(f) / 'risk' / 'result.json').read_text()).get('coolAreas', []) if len(c.get('ring') or []) >= 3]
    except (OSError, ValueError):
        return []


def _shade_spot(f: Path, s: dict, rng) -> tuple[float, float]:
    """A spot inside the nearest mapped shade (cool area) to where the worker is now."""
    rings = _cool_rings(f)
    if not rings:
        return s['rest']
    k = math.cos(math.radians(s['lat']))
    def dist(r):
        cx, cy = sum(p[0] for p in r) / len(r), sum(p[1] for p in r) / len(r)
        return math.hypot((cx - s['lon']) * k, cy - s['lat'])
    return _spot(min(rings, key=dist), rng)


def _sun_spot(f: Path, s: dict, rng) -> tuple[float, float]:
    """A spot near the worker that is not in any shade."""
    rings = _cool_rings(f)
    site, _ = _rings(f)
    for _ in range(300):
        y, x = s['lat'] + rng.uniform(-25, 25) / 111320, s['lon'] + rng.uniform(-25, 25) / 111320
        if _inside(x, y, site) and not any(_inside(x, y, r) for r in rings):
            return y, x
    return s['lat'], s['lon']


def step(f: Path, crew: dict, stamp: str) -> list[dict]:
    """Readings for every simulated worker of a site, now."""
    d = load(f)
    if not d['workers']:
        return []
    ta, now = air_temp(f), time.time()
    asked = _asked(f)
    out = [reading(f, wid, crew.get(wid) or {}, w.get('scenario', 'normal'), now, stamp, ta, wid in asked)
           for wid, w in d['workers'].items() if wid in crew]
    return [r for r in out if r]
