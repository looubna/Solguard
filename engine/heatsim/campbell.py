"""Campbell Scientific data loggers (CR1000X and the other CRBasic loggers with a web server) as a site weather station.

Two read-only ways in, both ending in the same readings store as every other station (analysis_api._store_readings):
  web API   the logger's own web server (CR1000X OS 6+): DataQuery returns a table's records with each field's
            units and process (Smp = sample, Avg, Max, Min, Tot). SolGuard asks for "since-record <last record number>",
            so a dropped 4G link loses nothing: the logger keeps recording in its memory/SD card, the next pull fills the
            gap, and record numbers keep duplicates out. It never writes to the logger (no SetValueEx, no file upload,
            no program change); use a read-only web account (.csipasswd access level "read only").
  TOA5      the data files LoggerNet (or PC400) already collects: header lines name the station, program, table, field
            names, units and processes. tools/stations/toa5_push.py on the LoggerNet computer sends new lines.

What the heat model gets, and what it does not:
  * Air temperature, humidity, wind and solar radiation are used only when the logger stores them as averages or
    samples. A table with only maxima (e.g. AirTC_Max of a 5 s table) is kept and shown as "maximum", but not used
    for WBGT unless a supervisor explicitly allows it for that variable (a short-interval maximum reads a little high).
  * Diffuse (DIF) and direct normal (DNI) radiation, if measured (e.g. SPN1), replace SOLWEIG's own split of GHI.
  * Battery voltage is shown for maintenance only.
  * Globe temperature is used only if a black-globe sensor is wired (tg); otherwise WBGT's globe temperature stays a
    model value from the simulated radiant temperature (ISO 7726), labelled as calculated.
"""
from __future__ import annotations

import csv
import io
import math
import re

import httpx

# SolGuard variable -> (field-name patterns, tried in order; unit family)
VARS = {
    'ta': ([r'^airt(c)?(_|$)', r'^t_?air', r'^temp(_c)?(_|$)', r'^airtemp'], 'C'),
    'rh': ([r'^rh(_|$)', r'^relhum', r'^humidity'], '%'),
    'ws': ([r'^ws_?ms(_|$)', r'^wind_?sp(ee)?d', r'^ws(_|$)'], 'm/s'),
    'ghi': ([r'ghi', r'^slrw', r'^sr_?(w|avg)', r'^solar', r'^sw_?in', r'total'], 'W/m2'),
    'dif': ([r'dif', r'diffuse'], 'W/m2'),
    'dni': ([r'dni', r'direct'], 'W/m2'),
    'tg': ([r'black_?globe', r'^bgt', r'^tg(_|$)', r'globe'], 'C'),
    'batt': ([r'^batt'], 'V'),
}
HEAT_VARS = ('ta', 'rh', 'ws', 'ghi', 'dif', 'dni', 'tg')   # used by the heat model (if averages or samples)
RANGES = {'ta': (-40, 60), 'rh': (0, 100), 'ws': (0, 60), 'ghi': (0, 1500), 'dif': (0, 1000), 'dni': (0, 1200),
          'tg': (-40, 100), 'batt': (0, 30)}
KIND = {'smp': 'sample', 'avg': 'average', 'max': 'maximum', 'min': 'minimum', 'tot': 'total', 'wvc': 'average',
        'std': 'std', '': 'sample'}
PREFER = {'average': 0, 'sample': 1, 'maximum': 2, 'minimum': 3}   # for heat: an average beats a sample beats a maximum
MISSING = {-7999.0, 7999.0, -99999.0, 99999.0, -9999.0}             # CRBasic's NAN/INF markers in older files


class LoggerError(Exception):
    """The logger could not be read (network, login, firmware without the web API, unknown table)."""


# ---------------------------------------------------------------- units

def unit_family(units: str) -> tuple[str, callable] | None:
    """('C' | '%' | 'm/s' | 'W/m2' | 'V', converter to SolGuard's unit) from a logger's units text, None if unknown."""
    u = (units or '').strip().lower().replace('°', 'deg ').replace('^', '').replace('²', '2').replace(' ', '')
    table = {
        ('degc', 'c', 'celsius', 'degreesc', 'degc_avg'): ('C', lambda v: v),
        ('degf', 'f', 'fahrenheit'): ('C', lambda v: (v - 32) * 5 / 9),
        ('k', 'kelvin'): ('C', lambda v: v - 273.15),
        ('%', 'percent', '%rh'): ('%', lambda v: v),
        ('m/s', 'meters/second', 'metres/second', 'm/sec', 'ms-1', 'meterspersecond'): ('m/s', lambda v: v),
        ('km/h', 'kph', 'km/hr'): ('m/s', lambda v: v / 3.6),
        ('mph', 'miles/hour'): ('m/s', lambda v: v * 0.44704),
        ('knots', 'kt', 'kts'): ('m/s', lambda v: v * 0.514444),
        ('w/m2', 'wm-2', 'w/meter2', 'watts/m2', 'watts/meter2'): ('W/m2', lambda v: v),
        ('kw/m2',): ('W/m2', lambda v: v * 1000),
        ('volts', 'v', 'volt'): ('V', lambda v: v),
    }
    for names, fam in table.items():
        if u in names:
            return fam
    return None


# ---------------------------------------------------------------- tables -> SolGuard variables

def auto_map(fields: list[dict]) -> dict:
    """Pick, for each SolGuard variable, the logger field that measures it: name pattern first, then the best process
    for heat (average > sample > maximum). Returns {var: {field, units, process, kind, ok, note}}; a variable whose units
    are not understood is left out with a note (never guessed)."""
    out, notes = {}, []
    for var, (pats, fam) in VARS.items():
        cands = []
        for i, f in enumerate(fields):
            name = f['name'].lower()
            if name in ('timestamp', 'recnum', 'record'):
                continue
            rank = next((k for k, p in enumerate(pats) if re.search(p, name)), None)
            if rank is None:
                continue
            if var == 'ghi' and re.search(r'dif|dni|direct|diffuse', name):
                continue
            proc = (f.get('process') or '').strip().lower()
            if not proc:   # web API "process" may be empty: read it from the name suffix (_Avg, _Max ...)
                m = re.search(r'_(avg|max|min|smp|tot|std)$', name)
                proc = m[1] if m else 'smp'
            kind = KIND.get(proc, proc)
            cands.append((PREFER.get(kind, 9), rank, i, f, kind))
        if not cands:
            continue
        _, _, i, f, kind = min(cands)
        fam_conv = unit_family(f.get('units', ''))
        if fam_conv is None and f.get('units'):
            notes.append(f"{var}: units '{f['units']}' of {f['name']} not understood, not used")
            continue
        if fam_conv and fam_conv[0] != fam:
            notes.append(f"{var}: {f['name']} is in {f['units']}, expected {fam}; not used")
            continue
        out[var] = {'field': f['name'], 'index': i, 'units': f.get('units', ''), 'process': f.get('process') or kind,
                    'kind': kind, 'forHeat': var in HEAT_VARS and kind in ('average', 'sample')}
    return {'map': out, 'notes': notes}


def _num(v) -> float | None:
    if v is None or v == '' or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None   # "NAN", "INF", text
    return None if math.isnan(x) or math.isinf(x) or x in MISSING else x


def to_rows(records: list[dict], mapping: dict, allow_max: dict | None = None) -> tuple[list[dict], list[str]]:
    """Logger records [{time, no, vals}] -> SolGuard rows {time, rec, ta, rh, ...} in SolGuard units, plus problems.
    A value out of its physical range is dropped (None) and reported, not clipped. Heat variables recorded only as a
    maximum or minimum go to '<var>_max'/'<var>_min' unless allow_max[var] is set by a supervisor."""
    allow_max = allow_max or {}
    rows, problems = [], []
    for r in records:
        row = {'time': r['time'], 'rec': r.get('no')}
        for var, m in mapping.items():
            raw = _num(r['vals'][m['index']]) if m['index'] < len(r['vals']) else None
            if raw is None:
                continue
            fam = unit_family(m['units'])
            v = fam[1](raw) if fam else raw
            lo, hi = RANGES.get(var, (-1e9, 1e9))
            if not lo <= v <= hi:
                problems.append(f"{r['time']}: {m['field']} = {raw} {m['units']} is out of range, dropped")
                continue
            if var == 'rh' and v < 0.5:
                v = 0.5   # a few probes read 0 % in dry air: the wet-bulb formula needs RH > 0
            if var in HEAT_VARS and m['kind'] not in ('average', 'sample') and not allow_max.get(var):
                row[f"{var}_{'max' if m['kind'] == 'maximum' else 'min'}"] = round(v, 3)
            else:
                row[var] = round(v, 3)
        rows.append(row)
    return rows, problems


# ---------------------------------------------------------------- TOA5 files (LoggerNet, PC400, card readers)

def parse_toa5(text: str) -> dict:
    """A TOA5 file (or the new lines of one, with its 4 header lines first) -> {environment, table, fields, records}."""
    rd = list(csv.reader(io.StringIO(text.lstrip('﻿'))))
    if len(rd) < 4 or rd[0][0] != 'TOA5':
        raise LoggerError('Not a TOA5 data file (the first line must start with "TOA5").')
    env = dict(zip(['format', 'station_name', 'model', 'serial_no', 'os_version', 'prog_name', 'prog_sig', 'table_name'], rd[0]))
    names, units, procs = rd[1], rd[2], rd[3]
    if names[:2] != ['TIMESTAMP', 'RECORD']:
        raise LoggerError('TOA5 file without TIMESTAMP and RECORD columns.')
    fields = [{'name': n, 'units': u, 'process': p} for n, u, p in zip(names[2:], units[2:], procs[2:])]
    records = []
    for line in rd[4:]:
        if len(line) < 2 or not line[0]:
            continue
        records.append({'time': line[0].replace(' ', 'T'), 'no': int(float(line[1])) if line[1] not in ('', 'NAN') else None, 'vals': line[2:]})
    return {'environment': env, 'table': env.get('table_name'), 'fields': fields, 'records': records}


# ---------------------------------------------------------------- the logger's web API

class Logger:
    """Read-only client for a CRBasic logger's web server (DataQuery / BrowseSymbols / ClockCheck, JSON format)."""

    def __init__(self, url: str, username: str | None = None, password: str | None = None, timeout: float = 20,
                 verify: bool = True):
        self.url = url.rstrip('/')
        self.auth = httpx.BasicAuth(username, password or '') if username else None
        self.timeout, self.verify = timeout, verify

    def _get(self, **params) -> dict:
        try:
            r = httpx.get(self.url + '/', params={**params, 'format': 'json'}, auth=self.auth, timeout=self.timeout,
                          verify=self.verify, follow_redirects=False)
        except httpx.TimeoutException:
            raise LoggerError('The logger did not answer in time (weak or lost 4G link?).')
        except httpx.TransportError as e:
            raise LoggerError(f'The logger cannot be reached ({e.__class__.__name__}). Is the modem online and its web port forwarded?')
        if r.status_code == 401:
            raise LoggerError('The logger refused the login (wrong user or password, or no web access for this account).')
        if r.status_code == 404:
            raise LoggerError('The logger web server does not know this command: its operating system may be too old for the web API.')
        if r.status_code >= 400:
            raise LoggerError(f'The logger answered HTTP {r.status_code}.')
        try:
            return r.json()
        except ValueError:
            raise LoggerError('The logger answered, but not with JSON: is this the logger\'s web address?')

    def tables(self) -> list[str]:
        j = self._get(command='BrowseSymbols', uri='dl:')
        return [s['name'] for s in j.get('symbols', []) if s.get('name') not in ('Public', 'Status', 'DataTableInfo')]

    def clock(self) -> str | None:
        j = self._get(command='ClockCheck')
        return j.get('time')

    def query(self, table: str, mode: str, p1=None) -> dict:
        """DataQuery: mode most-recent (p1 = records), since-record (p1 = record number), backfill (p1 = seconds)."""
        params = {'command': 'DataQuery', 'uri': f'dl:{table}', 'mode': mode}
        if p1 is not None:
            params['p1'] = p1
        j = self._get(**params)
        if 'head' not in j:
            raise LoggerError(f"The logger has no table '{table}'.")
        head = j['head']
        return {'environment': head.get('environment', {}), 'table': table, 'more': bool(j.get('more')),
                'fields': [{'name': f.get('name'), 'units': f.get('units', ''), 'process': f.get('process', '')} for f in head.get('fields', [])],
                'records': [{'time': d.get('time'), 'no': d.get('no'), 'vals': d.get('vals', [])} for d in j.get('data', [])]}

    def since(self, table: str, last_record: int | None, first_backfill_s: int = 86400, max_rounds: int = 60) -> dict:
        """Every record after `last_record` (or the last `first_backfill_s` seconds on the first pull), in several
        rounds if the logger sends them in parts ("more"). A record number lower than the last one means the program
        was reloaded (numbering restarts): then the last day is fetched again and duplicates go by time."""
        out = self.query(table, 'backfill', first_backfill_s) if last_record is None else self.query(table, 'since-record', last_record + 1)
        recs = out['records']
        if last_record is not None and recs and recs[0]['no'] is not None and recs[0]['no'] < last_record and len(recs) <= 1:
            out = self.query(table, 'backfill', first_backfill_s)
            out['restarted'] = True
            recs = out['records']
        rounds = 1
        while out.get('more') and recs and rounds < max_rounds:
            nxt = self.query(table, 'since-record', recs[-1]['no'] + 1)
            if not nxt['records']:
                break
            recs = recs + nxt['records']
            out['more'] = nxt['more']
            rounds += 1
        out['records'] = recs
        return out


def interval_s(records: list[dict]) -> float | None:
    """The table's recording interval from its timestamps (median step), for staleness and labels."""
    import datetime as dt
    ts = []
    for r in records[-50:]:
        try:
            ts.append(dt.datetime.fromisoformat(str(r['time'])[:19]))
        except ValueError:
            pass
    steps = sorted((b - a).total_seconds() for a, b in zip(ts, ts[1:]) if b > a)
    return steps[len(steps) // 2] if steps else None
