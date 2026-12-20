"""Independent check of a flight against its approved mission (Test A1 and every simulator flight).

Independent means: the expected flight is rebuilt here from the approved mission record alone (take-off, one waypoint
per planned photo, camera on at each line start every photo spacing and off at its end, return home). It does not
call the exporter (export.mav_items), the planner or the link, and it never reads their own success flags. What
happened comes from the drone: the mission read back from it, its telemetry log and its on-board log (flightlog.py).

Each check is PASS, FAIL (with the cause) or UNVERIFIED (the event is in no log, so nothing can be said). The whole
flight passes only when every acceptance check passes. Plain geometry and counting; no AI.
"""
import math
import statistics

from pyproj import Geod

GEOD = Geod(ellps='WGS84')
NAV = {16: 'waypoint', 22: 'take-off', 20: 'return home', 21: 'land'}
CAM_DIST, MOUNT, SPEED = 206, 205, 178
KNOWN = set(NAV) | {CAM_DIST, MOUNT, SPEED}
CRITERIA = {'triggerDevM': 2.0, 'posTolM': 0.10, 'altTolM': 0.10, 'gapTolM': 0.05}
FRAME = {5: 0, 6: 3, 0: 0, 3: 3, 2: 2}   # *_INT frames read back as the plain ones


def dist(lat1, lon1, lat2, lon2) -> float:
    return abs(GEOD.inv(lon1, lat1, lon2, lat2)[2])


def _check(cid: str, name: str, status: str, value=None, criterion=None, cause=None, accept=True) -> dict:
    return {'id': cid, 'name': name, 'status': status, 'value': value, 'criterion': criterion, 'cause': cause, 'acceptance': accept}


def _stats(xs: list[float]) -> dict | None:
    if not xs:
        return None
    return {'n': len(xs), 'mean': round(statistics.fmean(xs), 3), 'median': round(statistics.median(xs), 3), 'max': round(max(xs), 3)}


# ------------------------------------------------------------------ the expected flight, from the approved mission

def expected(mission: dict, sortie: int | None) -> dict:
    st = mission['settings']
    if sortie is None:
        photos = list(mission['photos'])
    else:
        s = mission['sorties'][sortie]
        photos = mission['photos'][s['first']:s['last'] + 1]
    lines, cur = [], None
    for i, p in enumerate(photos):
        if cur is None or (p['pass'], p['line']) != cur:
            lines.append([])
            cur = (p['pass'], p['line'])
        lines[-1].append(i)
    lon0, lat0 = mission['takeoff']
    return {'photos': photos, 'lines': lines, 'takeoff': (lat0, lon0, st['heightM']), 'gap': st['photoGap'], 'height': st['heightM']}


# ------------------------------------------------------------------ helpers on the drone's data

def _items(raw: list[dict]) -> list[dict]:
    """Read-back (x, y int 1e7) or sent (lat, lon) items into one form."""
    out = []
    for it in raw:
        if 'x' in it:
            lat, lon = it['x'] / 1e7, it['y'] / 1e7
        else:
            lat, lon = it.get('lat') or 0, it.get('lon') or 0
        out.append({'seq': it['seq'], 'command': it['command'], 'frame': FRAME.get(it['frame'], it['frame']),
                    'params': [round(float(v), 4) for v in it['params'][:4]], 'lat': lat, 'lon': lon,
                    'alt': float(it.get('z', it.get('alt', 0)) or 0)})
    return out


def _at(track: list, t: float):
    """Position on the track at time t (linear between the two nearest samples)."""
    if not track:
        return None
    lo, hi = 0, len(track) - 1
    if t <= track[0][0]:
        return track[0][1:]
    if t >= track[-1][0]:
        return track[-1][1:]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if track[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    a, b = track[lo], track[hi]
    f = 0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0])
    return [a[k] + f * (b[k] - a[k]) for k in (1, 2, 3)]


def _thin(track: list, every_m: float = 2.0) -> list:
    out = []
    for p in track:
        if not out or dist(out[-1][1], out[-1][2], p[1], p[2]) >= every_m:
            out.append(p)
    if track and (not out or out[-1] is not track[-1]):
        out.append(track[-1])
    return [[round(p[1], 7), round(p[2], 7), round(p[3], 1)] for p in out]


# ------------------------------------------------------------------ the check

def validate(mission: dict, sortie: int | None, *, sent: list | None, readback: list | None, tlog: dict | None, bin_: dict | None,
             require_bin: bool = True, criteria: dict | None = None, upload_error: str | None = None) -> dict:
    cr = {**CRITERIA, **(criteria or {})}
    exp = expected(mission, sortie)
    photos, gap = exp['photos'], exp['gap']
    checks: list[dict] = []

    # ---- 1. the upload: accepted, and what the drone holds = the approved mission
    if upload_error:
        checks.append(_check('upload.accepted', 'Mission upload', 'FAIL', cause=upload_error))
    elif sent is None:
        checks.append(_check('upload.accepted', 'Mission upload', 'UNVERIFIED', cause='no record of the upload'))
    else:
        checks.append(_check('upload.accepted', 'Mission upload', 'PASS', value=f'{len(sent)} items accepted'))
    held = _items(readback) if readback else None
    src_items = held or (_items(sent) if sent else None)

    wp_seq: list[int | None] = [None] * len(photos)
    takeoff_seq = rtl_seq = None
    if src_items is None:
        checks.append(_check('upload.matches', 'Uploaded = approved', 'UNVERIFIED', cause='neither the read-back nor the sent items exist'))
    else:
        problems = []
        body = [it for it in src_items if it['seq'] > 0]                  # item 0 = home, the autopilot replaces it
        nav = [it for it in body if it['command'] in NAV]
        unknown = [it for it in body if it['command'] not in KNOWN]
        for it in unknown:
            problems.append(f"unexpected command {it['command']} at item {it['seq']}")
        if not nav or nav[0]['command'] != 22:
            problems.append('the mission does not start with a take-off')
        else:
            takeoff_seq = nav[0]['seq']
            lat0, lon0, h = exp['takeoff']
            if abs(nav[0]['alt'] - h) > cr['altTolM']:
                problems.append(f"take-off height {nav[0]['alt']} m instead of {h} m")
        if not nav or nav[-1]['command'] != 20:
            problems.append('the mission does not end with return home')
        else:
            rtl_seq = nav[-1]['seq']
        wps = [it for it in nav if it['command'] == 16]
        if len(wps) != len(photos):
            problems.append(f'{len(wps)} waypoints on the drone, {len(photos)} approved')
        for i, (it, p) in enumerate(zip(wps, photos)):
            d = dist(it['lat'], it['lon'], p['lat'], p['lon'])
            if d > cr['posTolM'] or abs(it['alt'] - p['rel']) > cr['altTolM'] or it['frame'] != 3:
                problems.append(f"waypoint {i + 1} (item {it['seq']}) is {d:.2f} m / {it['alt'] - p['rel']:+.2f} m from the approved photo point")
            wp_seq[i] = it['seq']
        # camera rule: on (every photo spacing, shoot now) right after each line's first waypoint, off after its last
        cams = [it for it in body if it['command'] == CAM_DIST]
        on = [it for it in cams if it['params'][0] > 0]
        off = [it for it in cams if it['params'][0] == 0]
        if len(on) != len(exp['lines']):
            problems.append(f'camera switched on {len(on)} times for {len(exp["lines"])} lines')
        if len(off) != len(exp['lines']):
            problems.append(f'camera switched off {len(off)} times for {len(exp["lines"])} lines')
        # the camera must fire on the approved photo points: its distance = the spacing of that line's points
        for k, (it, ln) in enumerate(zip(on, exp['lines'])):
            pts = [photos[i] for i in ln]
            want = dist(pts[0]['lat'], pts[0]['lon'], pts[1]['lat'], pts[1]['lon']) if len(pts) > 1 else gap
            if abs(it['params'][0] - want) > cr['gapTolM']:
                problems.append(f"line {k + 1}: camera every {it['params'][0]} m but the approved photo points are {want:.2f} m apart (item {it['seq']})")
        for it in body:
            if it['command'] == SPEED and abs(it['params'][1] - mission['settings']['speed']) > 0.05:
                problems.append(f"speed {it['params'][1]} m/s instead of {mission['settings']['speed']} m/s (item {it['seq']})")
        by_seq = {it['seq']: it for it in body}
        if len(wps) == len(photos):
            for k, ln in enumerate(exp['lines']):
                first_seq, last_seq = wp_seq[ln[0]], wp_seq[ln[-1]]
                nxt = [by_seq.get(first_seq + j) for j in (1, 2)]
                if not any(n and n['command'] == CAM_DIST and n['params'][0] > 0 for n in nxt):
                    problems.append(f'line {k + 1}: the camera is not switched on at its first waypoint')
                after = [s for s in sorted(by_seq) if s > last_seq]
                nav_after = next((s for s in after if by_seq[s]['command'] in NAV), None)
                if not any(by_seq[s]['command'] == CAM_DIST and by_seq[s]['params'][0] == 0 for s in after if nav_after is None or s < nav_after):
                    problems.append(f'line {k + 1}: the camera is not switched off after its last waypoint')
        if held is None:
            checks.append(_check('upload.matches', 'Uploaded = approved', 'UNVERIFIED',
                                 cause='the mission could not be read back from the drone; checked on the sent items only: '
                                       + ('; '.join(problems[:5]) if problems else 'they match')))
        else:
            checks.append(_check('upload.matches', 'Uploaded = approved', 'FAIL' if problems else 'PASS',
                                 value=f'{len(body)} items, {len(wps)} waypoints, {len(on)} camera lines', cause='; '.join(problems[:8]) or None))
        # sent vs held: anything the autopilot rejected or changed
        if held is not None and sent is not None:
            s_items = _items(sent)
            changed, normalized = [], []   # normalized: frame of a command without a position, which the autopilot does not keep
            if len(s_items) != len(held):
                changed.append(f'{len(s_items)} items sent, {len(held)} held')
            for a, b in zip(s_items[1:], held[1:]):
                if a['command'] != b['command'] or (a['frame'] != b['frame'] and a['command'] in NAV and a['command'] != 20):
                    changed.append(f"item {a['seq']}: command {a['command']}/{a['frame']} became {b['command']}/{b['frame']}")
                    continue
                if a['frame'] != b['frame']:
                    normalized.append(a['seq'])
                if a['command'] in NAV and a['command'] != 20 and (dist(a['lat'], a['lon'], b['lat'], b['lon']) > 0.05 or abs(a['alt'] - b['alt']) > 0.05):
                    changed.append(f"item {a['seq']}: position changed")
                elif any(abs(x - y) > 1e-3 for x, y in zip(a['params'], b['params'])):
                    changed.append(f"item {a['seq']}: parameters {a['params']} became {b['params']}")
            checks.append(_check('upload.unchanged', 'Nothing rejected or changed by the autopilot', 'FAIL' if changed else 'PASS',
                                 value=f'{len(held)} items compared' + (f'; frame dropped on {len(normalized)} commands without a position (no effect)' if normalized else ''),
                                 cause='; '.join(changed[:8]) or None))

    # ---- 2. the logs themselves
    t_ok = bool(tlog and tlog.get('ok'))
    b_ok = bool(bin_ and bin_.get('ok'))
    bad = [f"{x['source']} log ends abruptly (cut short)" for x in (tlog, bin_) if x and x.get('ok') and x.get('truncated')]
    if not t_ok:
        bad.append(f"telemetry log: {(tlog or {}).get('error') or 'missing'}")
    if require_bin and not b_ok:
        bad.append(f"on-board log: {(bin_ or {}).get('error') or 'missing'}")
    checks.append(_check('log.valid', 'Flight logs readable', 'FAIL' if bad else 'PASS',
                         value=', '.join(f"{x['source']} {x['messages']} messages" for x in (tlog, bin_) if x and x.get('ok')) or None,
                         cause='; '.join(bad) or None))

    # ---- 3. waypoints reached, in order, nothing else
    wp_rows = []
    nav_seqs = {s for s in [takeoff_seq] + wp_seq if s is not None}
    reached, rsrc = None, None
    if t_ok and tlog['reached']:
        reached, rsrc = [(r['t'], r['seq']) for r in tlog['reached']], 'telemetry (MISSION_ITEM_REACHED)'
    elif b_ok and bin_['commands']:
        # on-board log: a waypoint counts as reached when the autopilot starts the next navigation command
        cmds = bin_['commands']
        navs = [c for c in cmds if c['id'] in NAV]
        reached = [(b['t'], a['seq']) for a, b in zip(navs, navs[1:])]
        rsrc = 'on-board log (next command started)'
    track = (tlog['track'] if t_ok and tlog['track'] else bin_['track'] if b_ok else [])
    if reached is None or any(s is None for s in wp_seq):
        why = 'no waypoint event in any log' if reached is None else 'the waypoints on the drone are not known'
        for cid, name in (('wp.complete', 'Waypoint completion'), ('wp.order', 'Waypoint execution order'), ('wp.unplanned', 'Unplanned waypoint execution')):
            checks.append(_check(cid, name, 'UNVERIFIED', cause=why))
    else:
        first_t = {}
        for t, s in reached:
            first_t.setdefault(s, t)
        missing = [i for i, s in enumerate(wp_seq) if s not in first_t]
        # ArduPilot can report the take-off under the item that follows it; the take-off is done for sure once the
        # autopilot starts the next navigation item (it only moves on after the take-off height is reached)
        started = {c['seq'] for x in (tlog, bin_) if x and x.get('ok') for c in x['commands']}
        later_nav = [s for s in wp_seq if s is not None]
        to_missing = takeoff_seq is not None and takeoff_seq not in first_t and not (later_nav and later_nav[0] in started | set(first_t))
        n_req = len(wp_seq)
        pct = 100.0 * (n_req - len(missing)) / n_req if n_req else 0.0
        cause = None
        if missing:
            cause = f"{len(missing)} not reached: waypoint {', '.join(str(i + 1) for i in missing[:10])}{'…' if len(missing) > 10 else ''}"
        if to_missing:
            cause = ((cause + '; ') if cause else '') + 'take-off not confirmed'
        checks.append(_check('wp.complete', 'Waypoint completion', 'PASS' if not missing and not to_missing else 'FAIL',
                             value=f'{pct:.1f} % ({n_req - len(missing)}/{n_req}), from {rsrc}', criterion='100 %', cause=cause))
        order = [s for _, s in reached if s in nav_seqs]
        out_of_order = [b for a, b in zip(order, order[1:]) if b < a]
        checks.append(_check('wp.order', 'Waypoint execution order', 'FAIL' if out_of_order else 'PASS', criterion='correct',
                             cause=f"item {out_of_order[0]} reached after a later one" if out_of_order else None))
        kinds = {it['seq']: it['command'] for it in (src_items or [])}
        extra = sorted({s for _, s in reached if s not in nav_seqs and s != rtl_seq and s != 0 and kinds.get(s) in set(NAV) | {None}})
        other = sorted({s for _, s in reached if kinds.get(s) not in set(NAV) | {None}})
        checks.append(_check('wp.unplanned', 'Unplanned waypoint execution', 'FAIL' if extra else 'PASS',
                             value=f'{len(extra)}' + (f' (reached reported for non-navigation items {other}: not waypoints)' if other else ''), criterion='0',
                             cause=f"items reached that are not approved waypoints: {extra[:10]}" if extra else None))
        for i, (s, p) in enumerate(zip(wp_seq, photos)):
            row = {'i': i + 1, 'seq': s, 'lat': p['lat'], 'lon': p['lon'], 'reached': s in first_t}
            pos = _at(track, first_t[s]) if s in first_t and track and rsrc.startswith('telemetry') else None
            if pos:
                row.update(execLat=round(pos[0], 7), execLon=round(pos[1], 7), devM=round(dist(p['lat'], p['lon'], pos[0], pos[1]), 2))
            wp_rows.append(row)

    # ---- 4. camera triggers
    trig_rows, extra_rows = [], []
    trig, tsrc = None, None
    if b_ok and bin_['triggers']:
        trig, tsrc = bin_['triggers'], 'on-board log (CAM)'
    elif t_ok and tlog['triggers']:
        trig, tsrc = tlog['triggers'], 'telemetry (CAMERA_FEEDBACK)'
    elif (t_ok or b_ok):
        trig, tsrc = [], 'logs (no trigger recorded)'
    if trig is None:
        for cid, name in (('cam.match', 'Camera-trigger matching'), ('cam.unexpected', 'Unexpected triggers'),
                          ('cam.order', 'Trigger sequence'), ('cam.position', 'Trigger position deviation')):
            checks.append(_check(cid, name, 'UNVERIFIED', cause='no readable log'))
    else:
        # one trigger per planned photo point, the pairing with the smallest total distance (Hungarian method), pairs
        # further apart than half the photo spacing are not a match
        gate = gap / 2
        match: dict[int, int] = {}
        extras = []
        if trig and photos:
            import numpy as np
            from scipy.optimize import linear_sum_assignment
            D = np.array([[dist(p['lat'], p['lon'], e['lat'], e['lon']) for e in trig] for p in photos])
            big = D.max() * 10 + 1e6
            ri, ci = linear_sum_assignment(np.where(D <= gate, D, big))
            match = {int(i): int(j) for i, j in zip(ri, ci) if D[i, j] <= gate}
            used = set(match.values())
            for j in range(len(trig)):
                if j not in used:
                    b = int(D[:, j].argmin())
                    extras.append((j, b, float(D[b, j])))
        missing = [i for i in range(len(photos)) if i not in match]
        pct = 100.0 * len(match) / len(photos) if photos else 0.0
        checks.append(_check('cam.match', 'Camera-trigger matching', 'PASS' if not missing else 'FAIL',
                             value=f'{len(match)}/{len(photos)} planned matched ({pct:.1f} %), {len(trig)} fired, from {tsrc}', criterion='100 %',
                             cause=(f"{len(missing)} missing: photo {', '.join(str(i + 1) for i in missing[:12])}{'…' if len(missing) > 12 else ''}"
                                    if missing else None)))
        checks.append(_check('cam.unexpected', 'Unexpected triggers', 'FAIL' if extras else 'PASS', value=len(extras), criterion='0',
                             cause='; '.join(f"trigger {j + 1}: {'second trigger at' if bd is not None and bd <= gate else f'{bd:.1f} m from the nearest'} photo {b + 1}"
                                             for j, b, bd in extras[:8]) or None))
        seq = [match[i] for i in sorted(match)]
        bad_order = sum(1 for a, b in zip(seq, seq[1:]) if b < a)
        checks.append(_check('cam.order', 'Trigger sequence', 'FAIL' if bad_order else 'PASS', criterion='same order as planned',
                             cause=f'{bad_order} triggers out of order' if bad_order else None))
        devs = []
        for i, p in enumerate(photos):
            row = {'i': i + 1, 'lat': p['lat'], 'lon': p['lon'], 'matched': i in match}
            if i in match:
                e = trig[match[i]]
                d = dist(p['lat'], p['lon'], e['lat'], e['lon'])
                devs.append(d)
                row.update(trigger=match[i] + 1, execLat=round(e['lat'], 7), execLon=round(e['lon'], 7), devM=round(d, 2),
                           altM=e.get('alt'))
            trig_rows.append(row)
        for j, b, bd in extras:
            e = trig[j]
            extra_rows.append({'trigger': j + 1, 'lat': round(e['lat'], 7), 'lon': round(e['lon'], 7), 'nearest': None if b is None else b + 1,
                               'devM': None if bd is None else round(bd, 2)})
        s = _stats(devs)
        if s is None:
            checks.append(_check('cam.position', 'Trigger position deviation', 'UNVERIFIED', criterion=f"≤ {cr['triggerDevM']} m",
                                 cause='no trigger matched a planned photo point'))
        else:
            over = [r['i'] for r in trig_rows if r.get('devM') is not None and r['devM'] > cr['triggerDevM']]
            checks.append(_check('cam.position', 'Trigger position deviation', 'FAIL' if over else 'PASS',
                                 value=f"mean {s['mean']} m, median {s['median']} m, max {s['max']} m", criterion=f"≤ {cr['triggerDevM']} m",
                                 cause=f"{len(over)} triggers further than {cr['triggerDevM']} m: photo {', '.join(map(str, over[:10]))}" if over else None))
        if t_ok and b_ok:   # the two logs should agree on how many photos were triggered
            nt, nb = len(tlog['triggers']), len(bin_['triggers'])
            checks.append(_check('cam.sources', 'Telemetry and on-board log agree on triggers', 'PASS' if nt == nb else 'FAIL',
                                 value=f'telemetry {nt}, on-board {nb}', accept=False,
                                 cause=None if nt == nb else 'telemetry lost or added trigger messages'))

    # ---- 5. mission completed: every waypoint, then home, landed and disarmed
    srcs = [x for x in (tlog, bin_) if x and x.get('ok')]
    if not srcs:
        checks.append(_check('mission.complete', 'Mission completion', 'UNVERIFIED', cause='no readable log'))
    else:
        why = []
        last_wp = wp_seq[-1] if wp_seq and wp_seq[-1] is not None else None
        if reached is not None and last_wp is not None and last_wp not in {s for _, s in reached}:
            why.append('the last waypoint was not reached')
        modes = [m['mode'] for x in srcs for m in x['modes']]
        cmd_rtl = any(c.get('id') == 20 or c.get('seq') == rtl_seq for x in srcs for c in x['commands'])
        if 'RTL' not in modes and not cmd_rtl:
            why.append('the drone never started return home')
        landed = any(x['landed'] for x in srcs)
        disarmed_end = any(x['armed'] and x['armed'][-1]['armed'] is False for x in srcs)
        if not landed:
            why.append('no landing recorded')
        if not disarmed_end:
            why.append('the log ends with the motors armed (flight cut short or log incomplete)')
        checks.append(_check('mission.complete', 'Mission completion', 'FAIL' if why else 'PASS',
                             value='landed and disarmed' if not why else None, cause='; '.join(why) or None))
        # flight time against the battery plan (information, not an acceptance criterion)
        x = bin_ if b_ok else srcs[0]   # the on-board log runs on the autopilot's clock (simulated time)
        dur = (x['track'][-1][0] - x['track'][0][0]) if len(x['track']) > 1 else None
        if dur and sortie is not None and landed:
            plan_s = mission['sorties'][sortie]['seconds']
            checks.append(_check('battery.time', 'Flight time within the battery plan', 'PASS' if dur <= plan_s * 1.1 else 'FAIL',
                                 value=f'{dur / 60:.1f} min flown (simulator clock), {plan_s / 60:.1f} min planned', accept=False,
                                 cause=None if dur <= plan_s * 1.1 else 'longer than planned: the battery plan may be optimistic'))

    strack = bin_['track'] if b_ok else []   # speed needs the autopilot's clock (telemetry uses the engine's)
    if len(strack) > 2:
        sp = []
        for a, b in zip(strack, strack[1:]):
            dt_ = b[0] - a[0]
            if dt_ > 0:
                sp.append(dist(a[1], a[2], b[1], b[2]) / dt_)
        cruise = sorted(sp)[int(len(sp) * 0.9)] if sp else None   # 90th percentile = speed on the straight lines
        plan_v = mission['settings']['speed']
        if cruise is not None:
            checks.append(_check('speed.plan', 'Speed on the lines = planned speed', 'PASS' if abs(cruise - plan_v) <= 0.5 else 'FAIL',
                                 value=f'{cruise:.1f} m/s flown, {plan_v} m/s planned', criterion='± 0.5 m/s', accept=False,
                                 cause=None if abs(cruise - plan_v) <= 0.5 else 'flown speed differs from the plan: the battery time and the photo interval no longer match the plan'))

    acc = [c for c in checks if c['acceptance']]
    overall = 'PASS' if acc and all(c['status'] == 'PASS' for c in acc) else 'FAIL'
    wdev = _stats([r['devM'] for r in wp_rows if r.get('devM') is not None])
    tdev = _stats([r['devM'] for r in trig_rows if r.get('devM') is not None])
    return {
        'overall': overall,
        'counts': {'checks': len(acc), 'passed': sum(c['status'] == 'PASS' for c in acc), 'failed': sum(c['status'] == 'FAIL' for c in acc),
                   'unverified': sum(c['status'] == 'UNVERIFIED' for c in acc),
                   'plannedWaypoints': len(photos), 'reachedWaypoints': sum(r['reached'] for r in wp_rows),
                   'plannedTriggers': len(photos), 'executedTriggers': None if trig is None else len(trig),
                   'matchedTriggers': sum(r['matched'] for r in trig_rows), 'extraTriggers': len(extra_rows)},
        'deviation': {'waypoints': wdev, 'triggers': tdev},
        'checks': checks,
        'waypoints': wp_rows, 'triggers': trig_rows, 'extraTriggers': extra_rows,
        'track': _thin(track) if track else [],
        'sources': {'waypoints': rsrc, 'triggers': tsrc, 'readback': held is not None},
    }
