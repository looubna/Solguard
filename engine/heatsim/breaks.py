"""Breaks: the supervisor's work/rest plan per heat zone, lunch, the confirmed midday ban, and each worker's timetable.

Who decides
  NIOSH         recommends a work/rest ratio per zone (the zone's "hard work" advice from the heat maps, NIOSH 2016)
  supervisor    confirms it or sets their own ratio, chooses "together" (the whole zone rests at once) or "staggered"
                (the crew in groups, one group rests while the others work), and whether it applies during the zone's
                hours at risk or the whole shift; approves lunch time. Nothing applies until confirmed.
  engine        builds each worker's timetable from the zone they are in (wristband GPS): rest at the end of each hour
                (45/15: work :00-:45, rest :45-:00; a staggered group's rest comes earlier), plus lunch and the midday ban
File: <analysis>/breaks.json {"zones": {zone id: plan}, "lunch": {start, end, by, at} | null}
"""
import hashlib
import json
from pathlib import Path

from .fileio import save_json
from . import workrest as WR


def path(f: Path) -> Path:
    return Path(f) / 'breaks.json'


def load(f: Path) -> dict:
    p = path(f)
    d = json.loads(p.read_text()) if p.exists() else {}
    return {'zones': d.get('zones') or {}, 'lunch': d.get('lunch')}


def save(f: Path, d: dict):
    save_json(path(f), d)


def niosh(zone: dict) -> dict | None:
    """NIOSH's work/rest for hard work in this zone: {'work', 'rest'}; None when work is unlimited."""
    r = ((zone.get('advice') or {}).get('hard') or {}).get('workRest')
    w = WR.regime_work(r) if r and r != 'Unlimited' else None
    return None if w is None or w >= 60 else {'work': w, 'rest': 60 - w}


def zone_hours(result: dict, zid) -> list[str]:
    """The hours (labels 'HH:00', each covering the hour before) when the zone is at risk (an alert names it)."""
    return sorted({a['time'] for a in result.get('alerts') or [] if zid in (a.get('zoneIds') or []) and a.get('category', 0) >= 1})


def _inside(lon: float, lat: float, ring: list) -> bool:
    hit = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > lat) != (y2 > lat) and lon < x1 + (lat - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def zone_at(result: dict, lat: float | None, lon: float | None) -> dict | None:
    if lat is None or lon is None:
        return None
    return next((z for z in result.get('zones') or [] if z.get('ring') and _inside(lon, lat, z['ring'])), None)


def _hm(m: int) -> str:
    m %= 24 * 60
    return f'{m // 60:02d}:{m % 60:02d}'


def _min(hm: str) -> int:
    return int(hm[:2]) * 60 + int(hm[3:5])


def group_of(wid: str, groups: int) -> int:
    """A worker's group in a staggered zone: stable (the same worker, the same group every day)."""
    return int(hashlib.sha1(wid.encode()).hexdigest(), 16) % max(1, groups)


def blocks(result: dict, rules: dict, plans: dict, wid: str, zone: dict | None, day_iso: str, ban: dict | None) -> list[dict]:
    """Today's breaks for one worker: [{start, end, kind: rest | lunch | ban, zone, m}] sorted by start."""
    out = []
    plan = (plans.get('zones') or {}).get(str(zone['id'])) if zone else None
    if plan and plan.get('rest'):
        rest, groups = int(plan['rest']), int(plan.get('groups') or 1) if plan.get('stagger') == 'staggered' else 1
        g = group_of(wid, groups)
        if plan.get('span') == 'shift':
            sh = rules.get('shift') or {'start': '07:00', 'end': '19:00'}
            hours = [_hm(h * 60) for h in range(_min(sh['start']) // 60 + 1, _min(sh['end']) // 60 + 1)]
        else:
            hours = zone_hours(result, zone['id'])
        for h in hours:   # rest at the end of the hour; a later group rests one rest-length earlier
            end = _min(h) - (g * rest) % 60
            out.append({'start': _hm(end - rest), 'end': _hm(end), 'kind': 'rest', 'zone': zone.get('label'), 'm': rest})
    lunch = plans.get('lunch')
    if lunch:
        out.append({'start': lunch['start'], 'end': lunch['end'], 'kind': 'lunch', 'm': _min(lunch['end']) - _min(lunch['start'])})
    if ban:
        out.append({'start': ban['start'], 'end': ban['end'], 'kind': 'ban', 'm': _min(ban['end']) - _min(ban['start'])})
    # a rest block inside lunch or the ban is not separate
    big = [b for b in out if b['kind'] != 'rest']
    out = [b for b in out if b['kind'] != 'rest' or not any(x['start'] <= b['start'] < x['end'] for x in big)]
    return sorted(out, key=lambda b: b['start'])


def state_now(bl: list[dict], hm: str) -> dict:
    """Working or on a break now, and until when: {'state': working | rest | lunch | ban, 'until', 'next'}."""
    cur = next((b for b in bl if b['start'] <= hm < b['end']), None)
    if cur:
        return {'state': cur['kind'], 'until': cur['end'], 'm': cur['m']}
    nxt = next((b for b in bl if b['start'] > hm), None)
    return {'state': 'working', 'until': nxt['start'] if nxt else None, 'next': nxt['kind'] if nxt else None}
