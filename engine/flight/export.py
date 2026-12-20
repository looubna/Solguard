"""Mission files: one file per battery for the flying apps, one file for the whole mission otherwise.

  dji_pilot2  DJI WPML KMZ (wpmz/template.kml + wpmz/waylines.wpml), imported by DJI Pilot 2 ("Import Route").
              Flies through the waypoints; photos every photo spacing along each line (multipleDistance trigger,
              DJI WPML common elements), heights relative to the take-off point and following the ground.
  dji_fly     DJI WPML KMZ for DJI Fly: stops at every waypoint and takes one photo there (DJI Fly runs one action
              per waypoint); a lead-in waypoint sets the camera angle. Only works by replacing a mission file DJI
              Fly made itself, which is not a DJI feature.
  qgc         QGroundControl .plan (MAVLink: PX4 / ArduPilot), camera triggered by distance.
  litchi      Litchi mission CSV (photo at each waypoint, up to 99 waypoints).
  kml         the site, the areas to inspect and the flight lines, for any app that plans its own route from an area.
  geojson     everything (site, lines, photo positions) for GIS.
DJI WPML reference: github.com/dji-sdk/Cloud-API-Doc docs/en/60.api-reference/00.dji-wpml.
"""
import csv
import io
import json
import math
import time
import zipfile
from xml.sax.saxutils import escape

from .drones import Drone
from .planner import TRANSIT

FORMATS = ('dji_pilot2', 'dji_fly', 'qgc', 'litchi', 'kml', 'geojson')
WPML_NS = 'http://www.dji.com/wpmz/1.0.2'


def available(drone: Drone) -> list[str]:
    """The formats this drone can use."""
    out = []
    if 'pilot2' in drone.apps and drone.dji_enum:
        out.append('dji_pilot2')
    if 'dji_fly' in drone.apps and drone.dji_enum:
        out.append('dji_fly')
    if 'mavlink' in drone.apps:
        out.append('qgc')
    if 'litchi' in drone.apps:
        out.append('litchi')
    return out + ['kml', 'geojson']


def _el(tag: str, v) -> str:
    return f'<wpml:{tag}>{v}</wpml:{tag}>'


def _num(v: float) -> str:
    return f'{v:.7f}'.rstrip('0').rstrip('.') if isinstance(v, float) else str(v)


def _sortie_points(mission: dict, s: dict) -> list[dict]:
    return mission['photos'][s['first']:s['last'] + 1]


def _lead_in(p: dict, gap: float) -> dict:
    """A point one photo spacing before p along its heading, where the camera is turned before shooting."""
    h = math.radians(p['heading'])
    dlat = -gap * math.cos(h) / 111_320
    dlon = -gap * math.sin(h) / (111_320 * math.cos(math.radians(p['lat'])))
    return {**p, 'lon': round(p['lon'] + dlon, 7), 'lat': round(p['lat'] + dlat, 7), 'lead': True}


def _gimbal(pitch: int, gid: int, idx: int) -> str:
    return (f'<wpml:actionGroup>{_el("actionGroupId", gid)}{_el("actionGroupStartIndex", idx)}{_el("actionGroupEndIndex", idx)}'
            f'{_el("actionGroupMode", "sequence")}<wpml:actionTrigger>{_el("actionTriggerType", "reachPoint")}</wpml:actionTrigger>'
            f'<wpml:action>{_el("actionId", 0)}{_el("actionActuatorFunc", "gimbalRotate")}<wpml:actionActuatorFuncParam>'
            f'{_el("gimbalHeadingYawBase", "aircraft")}{_el("gimbalRotateMode", "absoluteAngle")}'
            f'{_el("gimbalPitchRotateEnable", 1)}{_el("gimbalPitchRotateAngle", pitch)}{_el("gimbalRollRotateEnable", 0)}'
            f'{_el("gimbalRollRotateAngle", 0)}{_el("gimbalYawRotateEnable", 0)}{_el("gimbalYawRotateAngle", 0)}'
            f'{_el("gimbalRotateTimeEnable", 0)}{_el("gimbalRotateTime", 0)}{_el("payloadPositionIndex", 0)}'
            f'</wpml:actionActuatorFuncParam></wpml:action></wpml:actionGroup>')


def _photo_group(gid: int, a: int, b: int, trigger: str, spacing: float | None = None) -> str:
    param = _el('actionTriggerParam', round(spacing, 2)) if spacing else ''
    return (f'<wpml:actionGroup>{_el("actionGroupId", gid)}{_el("actionGroupStartIndex", a)}{_el("actionGroupEndIndex", b)}'
            f'{_el("actionGroupMode", "sequence")}<wpml:actionTrigger>{_el("actionTriggerType", trigger)}{param}</wpml:actionTrigger>'
            f'<wpml:action>{_el("actionId", 0)}{_el("actionActuatorFunc", "takePhoto")}<wpml:actionActuatorFuncParam>'
            f'{_el("payloadPositionIndex", 0)}{_el("useGlobalPayloadLensIndex", 0)}</wpml:actionActuatorFuncParam></wpml:action></wpml:actionGroup>')


def _wpml(mission: dict, drone: Drone, s: dict, fly: bool) -> tuple[str, str]:
    """(template.kml, waylines.wpml) for one battery."""
    st = mission['settings']
    pts = _sortie_points(mission, s)
    # waypoints: a lead-in where the camera turns, then the photos (DJI Fly) or the photos as fly-through points
    wps: list[dict] = []
    groups: dict[int, list[str]] = {}
    gid = 0
    for i, p in enumerate(pts):
        first_of_pass = i == 0 or pts[i - 1]['pitch'] != p['pitch']
        if first_of_pass:
            wps.append(_lead_in(p, st['photoGap']))
            groups.setdefault(len(wps) - 1, []).append(_gimbal(p['pitch'], gid, len(wps) - 1))
            gid += 1
        wps.append(p)
        if fly:
            groups.setdefault(len(wps) - 1, []).append(_photo_group(gid, len(wps) - 1, len(wps) - 1, 'reachPoint'))
            gid += 1
    if not fly:   # photos by distance along each line: one action group per line
        idx = [i for i, w in enumerate(wps) if not w.get('lead')]
        runs: list[list[int]] = []
        for i in idx:
            if runs and (wps[runs[-1][-1]]['pass'], wps[runs[-1][-1]]['line']) == (wps[i]['pass'], wps[i]['line']):
                runs[-1].append(i)
            else:
                runs.append([i])
        for r in runs:
            groups.setdefault(r[0], []).append(_photo_group(gid, r[0], r[-1], 'multipleDistance', st['photoGap']))
            gid += 1
    speed = st['speed']
    turn = 'toPointAndStopWithDiscontinuityCurvature' if fly else 'toPointAndPassWithContinuityCurvature'
    top = max(w['rel'] for w in wps)
    d_enum, d_sub, p_enum = drone.dji_enum
    payload = '' if fly else f'<wpml:payloadInfo>{_el("payloadEnumValue", p_enum)}{_el("payloadPositionIndex", 0)}</wpml:payloadInfo>'
    config = (f'<wpml:missionConfig>{_el("flyToWaylineMode", "safely")}{_el("finishAction", "goHome")}'
              f'{_el("exitOnRCLost", "executeLostAction")}{_el("executeRCLostAction", "goBack")}'
              f'{_el("takeOffSecurityHeight", round(max(20.0, st["heightM"]), 1))}{_el("globalTransitionalSpeed", TRANSIT)}'
              f'{_el("globalRTHHeight", round(top + 10, 1))}'
              f'<wpml:droneInfo>{_el("droneEnumValue", d_enum)}{_el("droneSubEnumValue", d_sub)}</wpml:droneInfo>{payload}'
              f'</wpml:missionConfig>')
    tpl_marks, way_marks = [], []
    for i, w in enumerate(wps):
        coord = f'<Point><coordinates>{_num(w["lon"])},{_num(w["lat"])}</coordinates></Point>'
        acts = ''.join(groups.get(i, []))
        tpl_marks.append(f'<Placemark>{coord}{_el("index", i)}{_el("ellipsoidHeight", w["rel"])}{_el("height", w["rel"])}'
                         f'{_el("useGlobalHeight", 0)}{_el("useGlobalSpeed", 1)}{_el("useGlobalHeadingParam", 1)}'
                         f'{_el("useGlobalTurnParam", 1)}{_el("useStraightLine", 1)}{_el("gimbalPitchAngle", w["pitch"])}{acts}</Placemark>')
        way_marks.append(f'<Placemark>{coord}{_el("index", i)}{_el("executeHeight", w["rel"])}{_el("waypointSpeed", speed)}'
                         f'<wpml:waypointHeadingParam>{_el("waypointHeadingMode", "followWayline")}</wpml:waypointHeadingParam>'
                         f'<wpml:waypointTurnParam>{_el("waypointTurnMode", turn)}{_el("waypointTurnDampingDist", 0)}</wpml:waypointTurnParam>'
                         f'{_el("useStraightLine", 1)}{acts}</Placemark>')
    now = int(time.time() * 1000)
    head = f'<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="{WPML_NS}"><Document>'
    template = (f'{head}{_el("author", "SOLGUARD")}{_el("createTime", now)}{_el("updateTime", now)}{config}'
                f'<Folder>{_el("templateType", "waypoint")}{_el("templateId", 0)}'
                f'<wpml:waylineCoordinateSysParam>{_el("coordinateMode", "WGS84")}{_el("heightMode", "relativeToStartPoint")}'
                f'</wpml:waylineCoordinateSysParam>{_el("autoFlightSpeed", speed)}{_el("globalHeight", st["heightM"])}'
                f'{_el("gimbalPitchMode", "usePointSetting")}'
                f'<wpml:globalWaypointHeadingParam>{_el("waypointHeadingMode", "followWayline")}</wpml:globalWaypointHeadingParam>'
                f'{_el("globalWaypointTurnMode", turn)}{_el("globalUseStraightLine", 1)}{"".join(tpl_marks)}</Folder></Document></kml>')
    waylines = (f'{head}{config}<Folder>{_el("templateId", 0)}{_el("executeHeightMode", "relativeToStartPoint")}'
                f'{_el("waylineId", 0)}{_el("autoFlightSpeed", speed)}{"".join(way_marks)}</Folder></Document></kml>')
    return template, waylines


def _kmz(template: str, waylines: str) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('wpmz/template.kml', template)
        z.writestr('wpmz/waylines.wpml', waylines)
    return b.getvalue()


def mav_items(mission: dict, s: dict | None) -> list[tuple[int, int, list]]:
    """The MAVLink mission for one battery: (command, frame, 7 params). Take-off, the lines with the camera triggered every
    photo spacing (on at each line start, off at its end), the camera angle when it changes, return to launch.
    Frames: 3 = global, height above the take-off point; 2 = a command, no position."""
    st = mission['settings']
    pts = mission['photos'] if s is None else _sortie_points(mission, s)
    lon0, lat0 = mission['takeoff']
    out = [(22, 3, [0, 0, 0, None, lat0, lon0, st['heightM']])]                # MAV_CMD_NAV_TAKEOFF
    prev = None
    for p in pts:
        new_line = prev is None or (prev['pass'], prev['line']) != (p['pass'], p['line'])
        if new_line and prev is not None:
            out.append((206, 2, [0, 0, 1, 0, 0, 0, 0]))                      # MAV_CMD_DO_SET_CAM_TRIGG_DIST off
        if prev is None or prev['pitch'] != p['pitch']:
            out.append((205, 2, [p['pitch'], 0, 0, 0, 0, 0, 2]))             # MAV_CMD_DO_MOUNT_CONTROL pitch, MAVLINK_TARGETING
        out.append((16, 3, [0, 0, 0, None, p['lat'], p['lon'], p['rel']]))    # MAV_CMD_NAV_WAYPOINT
        if new_line:
            out.append((206, 2, [st['photoGap'], 0, 1, 0, 0, 0, 0]))         # trigger every photo spacing, shoot now
        prev = p
    out.append((206, 2, [0, 0, 1, 0, 0, 0, 0]))
    out.append((20, 2, [0, 0, 0, 0, 0, 0, 0]))                               # MAV_CMD_NAV_RETURN_TO_LAUNCH
    return out


def _qgc(mission: dict, s: dict | None) -> str:
    """QGroundControl plan of mav_items."""
    st = mission['settings']
    lon0, lat0 = mission['takeoff']
    items = [{'type': 'SimpleItem', 'command': c, 'frame': f, 'params': ps, 'autoContinue': True, 'doJumpId': i + 1,
              'AMSLAltAboveTerrain': None, 'Altitude': ps[6], 'AltitudeMode': 1} for i, (c, f, ps) in enumerate(mav_items(mission, s))]
    plan = {'fileType': 'Plan', 'version': 1, 'groundStation': 'SOLGUARD',
            'mission': {'version': 2, 'firmwareType': 0, 'vehicleType': 2, 'cruiseSpeed': st['speed'], 'hoverSpeed': 5,
                        'plannedHomePosition': [lat0, lon0, mission.get('takeoffGround') or 0], 'items': items},
            'geoFence': {'circles': [], 'polygons': [], 'version': 2}, 'rallyPoints': {'points': [], 'version': 2}}
    return json.dumps(plan, indent=1)


LITCHI_HEADER = (['latitude', 'longitude', 'altitude(m)', 'heading(deg)', 'curvesize(m)', 'rotationdir', 'gimbalmode', 'gimbalpitchangle']
                 + [f'action{k}{i}' for i in range(1, 16) for k in ('type', 'param')]
                 + ['altitudemode', 'speed(m/s)', 'poi_latitude', 'poi_longitude', 'poi_altitude(m)', 'poi_altitudemode',
                    'photo_timeinterval', 'photo_distinterval'])


def _litchi(mission: dict, s: dict) -> str:
    st = mission['settings']
    b = io.StringIO()
    w = csv.writer(b)
    w.writerow(LITCHI_HEADER)
    for p in _sortie_points(mission, s):
        actions = [1, 0] + [-1, 0] * 14                  # action 1: take photo
        w.writerow([p['lat'], p['lon'], p['rel'], round(p['heading']), 0, 0, 2, p['pitch'], *actions,
                    0, st['speed'], 0, 0, 0, 0, -1, -1])   # altitude mode 0 = relative to the take-off point
    return b.getvalue()


def _kml(mission: dict) -> str:
    def ring(g):
        return ' '.join(f'{x},{y},0' for x, y in g['coordinates'][0])
    marks = [f'<Placemark><name>Site boundary</name><Polygon><outerBoundaryIs><LinearRing><coordinates>{ring(mission["boundary"])}'
             f'</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>']
    for z in mission.get('inspect') or []:
        if z['type'] == 'Polygon':
            marks.append(f'<Placemark><name>Inspect</name><Polygon><outerBoundaryIs><LinearRing><coordinates>{ring(z)}'
                         f'</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>')
    for p in mission['passes']:
        for i, ln in enumerate(p['lines']):
            c = ' '.join(f'{x},{y},{mission["settings"]["heightM"]}' for x, y in ln)
            marks.append(f'<Placemark><name>{escape(p["name"])} line {i + 1}</name><LineString><altitudeMode>relativeToGround</altitudeMode>'
                         f'<coordinates>{c}</coordinates></LineString></Placemark>')
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
            f'<name>{escape(mission.get("name") or "SOLGUARD mission")}</name>{"".join(marks)}</Document></kml>')


def _geojson(mission: dict) -> str:
    feats = [{'type': 'Feature', 'properties': {'kind': 'boundary'}, 'geometry': mission['boundary']}]
    for p in mission['passes']:
        for ln in p['lines']:
            feats.append({'type': 'Feature', 'properties': {'kind': 'line', 'pass': p['name'], 'pitch': p['pitch']},
                          'geometry': {'type': 'LineString', 'coordinates': ln}})
    for i, ph in enumerate(mission['photos']):
        feats.append({'type': 'Feature', 'properties': {'kind': 'photo', 'n': i, **{k: ph[k] for k in ('rel', 'agl', 'pitch', 'heading')}},
                      'geometry': {'type': 'Point', 'coordinates': [ph['lon'], ph['lat']]}})
    return json.dumps({'type': 'FeatureCollection', 'features': feats})


def files(mission: dict, drone: Drone, fmt: str) -> dict[str, bytes]:
    """{file name: content} for one format; flying formats give one file per battery."""
    if fmt not in available(drone):
        raise ValueError(f'{fmt} is not available for {drone.name}')
    name = (mission.get('name') or 'solguard-mission').replace(' ', '-')
    sorties = mission['sorties']
    n = len(sorties)
    part = (lambda s: f'-{s["index"] + 1}of{n}') if n > 1 else (lambda s: '')
    if fmt in ('dji_pilot2', 'dji_fly'):
        return {f'{name}{part(s)}.kmz': _kmz(*_wpml(mission, drone, s, fmt == 'dji_fly')) for s in sorties}
    if fmt == 'qgc':
        return {f'{name}{part(s)}.plan': _qgc(mission, s).encode() for s in sorties}
    if fmt == 'litchi':
        return {f'{name}{part(s)}.csv': _litchi(mission, s).encode() for s in sorties}
    if fmt == 'kml':
        return {f'{name}.kml': _kml(mission).encode()}
    return {f'{name}.geojson': _geojson(mission).encode()}


def bundle(found: dict[str, bytes]) -> tuple[str, bytes]:
    """One download: the file itself, or a zip when there are several (one per battery)."""
    if len(found) == 1:
        return next(iter(found.items()))
    b = io.BytesIO()
    with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED) as z:
        for k, v in found.items():
            z.writestr(k, v)
    stem = next(iter(found)).rsplit('-', 1)[0]
    return f'{stem}.zip', b.getvalue()
