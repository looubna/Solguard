"""Agent 5: SOLWEIG settings for the Digital Twin.

  suggest(folder)     site facts -> a value for every setting (rules, fitted defaults, standard values), checks,
                      expected accuracy, and what the last run used
  job_params(choices) -> the parts of the QGIS job (settings, cell, margin, points of interest, person)
  site_check(...)     with a black-globe temperature at the station: simulated vs measured radiant temperature at the
                      station, and SOLWEIG trial runs over the fitted settings to see if another value fits this site better

Who does what: rules (rules.py), a search over field measurements (fit.py, run once, offline), physics (UMEP SOLWEIG).
The result is a suggestion; a supervisor applies it with "Re-run with these settings".
"""
import json
import math
from pathlib import Path

import numpy as np

from . import facts as facts_mod
from . import rules
from .catalogue import GROUPS, SETTINGS
from heatsim.fileio import save_json

HERE = Path(__file__).parent
FITTED = HERE / 'fitted.json'
UMEP_KEYS = ('TRANS_VEG', 'LEAF_START', 'LEAF_END', 'CONIFER_TREES', 'INPUT_THEIGHT', 'ALBEDO_WALLS', 'EMIS_WALLS', 'ALBEDO_GROUND',
             'EMIS_GROUND', 'LANDCOVER', 'ABS_S', 'ABS_L', 'POSTURE', 'CYL', 'ONLYGLOBAL', 'ANISO', 'WALL_LIMIT')
# what runs used before Agent 5 (pipeline/run.py + qgis_site.DEFAULTS)
LEGACY = {'CELL': 1.0, 'MARGIN': 40.0, 'TRANS_VEG': 3, 'LEAF_START': 97, 'LEAF_END': 300, 'CONIFER_TREES': False, 'INPUT_THEIGHT': 25.0,
          'ALBEDO_WALLS': 0.2, 'EMIS_WALLS': 0.9, 'ALBEDO_GROUND': 0.15, 'EMIS_GROUND': 0.95, 'LANDCOVER': True, 'ABS_S': 0.7,
          'ABS_L': 0.97, 'POSTURE': 0, 'CYL': True, 'ONLYGLOBAL': True, 'ANISO': True, 'WALL_LIMIT': 1.0, 'POIS': 0}


_G = [{'label': 'Lindberg et al. 2008', 'url': 'https://doi.org/10.1007/s00484-008-0162-7'},
      {'label': 'Lindberg & Grimmond 2011', 'url': 'https://doi.org/10.1007/s00704-010-0382-8'}]
_GD = {'label': 'UMEP-dev/solweig (tests/validation)', 'url': 'https://github.com/UMEP-dev/solweig'}
FIELD_REFS = {   # where each field test comes from: the study and the measured data
    'V1': {'papers': [{'label': 'Kim & Ham 2024, Automation in Construction', 'url': 'https://doi.org/10.1016/j.autcon.2024.105805'}],
           'data': {'label': 'values read from the paper (Fig. 9)', 'url': None}},
    'V2': {'papers': [{'label': 'Kim & Ham, Construction Research Congress 2024', 'url': 'https://doi.org/10.1061/9780784485262.008'}],
           'data': {'label': 'values read from the paper (Fig. 6)', 'url': None}},
    'V3': {'papers': [], 'data': {'label': 'Krayenhoff & Aiello 2024, Borealis (CC BY 4.0)', 'url': 'https://doi.org/10.5683/SP3/YY1GCU'}},
    'V4-GA': {'papers': _G, 'data': _GD}, 'V4-GVC': {'papers': _G, 'data': _GD}, 'V4-KR': {'papers': _G, 'data': _GD},
}


def _not_in_checks(findings: list[dict], chk: list[dict]) -> list[dict]:
    """The assistant's findings without what the site checks above already say (survey reach, missing globe)."""
    kinds = {(c.get('action') or {}).get('kind') for c in chk if not c.get('ok')}
    words = {'widen_survey': ('survey', 'shadow', 'margin', 'beyond'), 'add_globe': ('globe',)}
    drop = [w for k in kinds for w in words.get(k, ())]
    return [x for x in findings if not (x.get('tone') == 'warn' and any(w in (x.get('text') or '').lower() for w in drop))]


def _field_tests(fit: dict | None) -> list[dict]:
    """Each field test behind the expected error: where, how many measurements, the model's error there."""
    if not fit:
        return []
    from .llm_agent import FIELD
    row = fit['table'].get(fit.get('kept', 'default')) or {}
    return [{'id': k, 'place': FIELD.get(k, k), 'n': v['n'], 'rmse': v['rmse'], 'bias': v['bias'], **FIELD_REFS.get(k, {})}
            for k, v in sorted(row.items()) if k != 'all']


def fitted() -> dict | None:
    return json.loads(FITTED.read_text()) if FITTED.exists() else None


def used(folder: Path) -> dict:
    """The settings of the run now on screen (saved by qgis_site and pipeline/run.py), or the pre-Agent-5 values."""
    folder = Path(folder)
    p = folder / 'simsettings_used.json'
    if p.exists():
        return json.loads(p.read_text())
    s = folder / 'solweig' / 'settings_used.json'
    return {**LEGACY, **(json.loads(s.read_text()) if s.exists() else {})}


def suggest(folder: Path) -> dict:
    folder = Path(folder)
    f = facts_mod.site_facts(folder)
    fit = fitted()
    choices = rules.choose(f, fit)
    now = used(folder)
    for c in choices:
        meta = SETTINGS[c['key']]
        c.update(group=meta[0], name=meta[1], unit=meta[2], meaning=meta[5])
        c['current'] = now.get(c['key'])
        # POIS counts points made from the hottest zones, which exist only after a run: not a setting to re-run for
        c['changed'] = c['key'] != 'POIS' and c['current'] is not None and not _same(c['current'], c['value'])
    ag = folder / 'simsettings_agent.json'
    agent = json.loads(ag.read_text()) if ag.exists() else None
    prop = {c['key']: c for c in ((agent or {}).get('proposal') or {}).get('changes', [])}
    for c in choices:
        if c['key'] in prop:
            p = prop[c['key']]
            c['agent'] = {'value': p['value'], 'why': p['why'], 'sources': p['sources']}
            c['changed'] = not _same(c['current'], p['value']) if c['current'] is not None else True   # against the AI's value, not the rule's
    # the supervisor's own values (edited in the Simulation tab): they win over the rules and the AI's proposal
    from .catalogue import BOOLEAN, RANGES
    m = folder / 'analysis.json'
    mine = (json.loads(m.read_text()).get('simUser') if m.exists() else None) or {}
    for c in choices:
        k = c['key']
        c['editable'] = k in RANGES
        if k in RANGES:
            c['min'], c['max'] = RANGES[k]
            c['boolean'] = k in BOOLEAN
        if k in mine:
            c['user'] = {'value': mine[k]}
            c['changed'] = c['current'] is None or not _same(c['current'], mine[k])
    check = folder / 'simsettings_check.json'
    chk = rules.checks(f, choices)
    return {
        'agent': 'Agent 5: simulation settings', 'groups': GROUPS, 'settings': choices, 'checks': chk,
        'facts': {k: v for k, v in f.items() if k != 'pois'}, 'pois': f.get('pois', []),
        'expected': {**((fit or {}).get('expected') or {'tmrtRmse': 5.2, 'basis': 'V1–V3 field tests with the UMEP defaults (before fitting)'}),
                     'tests': _field_tests(fit)},
        'siteCheck': json.loads(check.read_text()) if check.exists() else None,
        'changes': sum(1 for c in choices if c['changed']),
        'agent': None if not agent else {'at': agent.get('at'), 'model': agent.get('model'), 'summary': ((agent.get('proposal') or {}).get('summary')),
                                         'headline': (agent.get('proposal') or {}).get('headline'), 'findings': _not_in_checks((agent.get('proposal') or {}).get('findings') or [], chk),
                                         'changes': list(prop.values()), 'refused': ((agent.get('proposal') or {}).get('refused') or []),
                                         'searches': agent.get('searches', []), 'sources': agent.get('sources', []),
                                         'trials': agent.get('trials', []), 'validations': agent.get('validations', []), 'stop': agent.get('stop')},
    }


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return a == b


def job_params(sug: dict) -> dict:
    """The QGIS job fields for these choices (pipeline/qgis_site.py)."""
    v = {c['key']: c['value'] for c in sug['settings']}
    return {
        'settings': {k: v[k] for k in UMEP_KEYS if k in v}, 'cell': float(v['CELL']), 'margin': float(v['MARGIN']),
        'pois': [{'id': p['id'], 'lat': p['lat'], 'lng': p['lng']} for p in sug.get('pois', [])],
        'person': {'age': v['AGE'], 'activity': v['ACTIVITY'], 'clo': v['CLO'], 'weight': v['WEIGHT'], 'height': v['HEIGHT'],
                   'sex': 0, 'windHeight': v['SENSOR_HEIGHT']},
    }


def values(sug: dict, with_agent: bool = True) -> dict:
    """{key: value} of a suggestion: the rules, the reasoning agent's proposal on top (when it made one and it is
    wanted), and the supervisor's own values on top of both."""
    v = {c['key']: c['value'] for c in sug['settings']}
    if with_agent:
        for c in (sug.get('agent') or {}).get('changes', []):
            v[c['key']] = c['value']
    for c in sug['settings']:
        if c.get('user'):
            v[c['key']] = c['user']['value']
    return v


def params_from_values(v: dict, pois: list[dict]) -> dict:
    return job_params({'settings': [{'key': k, 'value': x} for k, x in v.items()], 'pois': pois})


def run_params(folder: Path) -> dict:
    """What pipeline/run.py passes to QGIS: the settings a supervisor applied (analysis.json "simSettings"); for a new
    analysis, Agent 5's rule-based values; for an older analysis re-run without applying, the values it always used."""
    folder = Path(folder)
    meta = json.loads((folder / 'analysis.json').read_text()) if (folder / 'analysis.json').exists() else {}
    if isinstance(meta.get('simSettings'), dict):
        return {**params_from_values({**{c['key']: c['value'] for c in suggest(folder)['settings']}, **meta['simSettings']},
                                     facts_mod.site_facts(folder).get('pois', [])), 'source': 'applied'}
    if not (folder / 'solweig').exists():
        sug = suggest(folder)
        return {**job_params(sug), 'source': 'rules'}
    used = folder / 'simsettings_used.json'   # a re-run: the settings this site last ran with, not older defaults
    last = json.loads(used.read_text()) if used.exists() else {}
    if last.get('SOURCE') in ('rules', 'applied', 'last'):
        vals = {k: v for k, v in last.items() if k not in ('SOURCE', 'UTC', 'POIS')}
        return {**params_from_values({**{c['key']: c['value'] for c in suggest(folder)['settings']}, **vals},
                                     facts_mod.site_facts(folder).get('pois', [])), 'source': 'last'}
    return {'cell': LEGACY['CELL'], 'margin': LEGACY['MARGIN'], 'source': 'legacy'}   # first run before Agent 5


def save_used(folder: Path, sug: dict):
    """Remember what a run used (shown as 'now' on the settings card)."""
    save_json((Path(folder) / 'simsettings_used.json'), {c['key']: c['value'] for c in sug['settings']})


def poi_results(folder: Path) -> list[dict]:
    """Tmrt, PET and UTCI at each point of interest at the hottest hour (SOLWEIG POI_<id>.txt)."""
    folder = Path(folder)
    names = {p['id']: p['name'] for p in facts_mod.site_facts(folder).get('pois', [])} if (folder / 'boundary.geojson').exists() else {}
    out = []
    for p in sorted((folder / 'solweig').glob('POI_*.txt')):
        try:
            a = np.genfromtxt(p, names=True)
        except ValueError:
            continue
        if a.size == 0 or 'Tmrt' not in a.dtype.names:
            continue
        a = np.atleast_1d(a)
        k = int(np.nanargmax(a['Tmrt']))
        pid = int(p.stem.split('_')[1]) if p.stem.split('_')[1].isdigit() else p.stem
        out.append({'id': pid, 'name': names.get(pid, str(pid)), 'time': f"{int(a['it'][k]):02d}:{int(a['imin'][k]):02d}",
                    'tmrt': round(float(a['Tmrt'][k]), 1), 'pet': round(float(a['PET'][k]), 1), 'utci': round(float(a['UTCI'][k]), 1)})
    return out


# ---------------------------------------------------------------- site check (black globe at the station)
def tmrt_from_globe(tg: float, ta: float, ws: float, d: float = 0.15, eps: float = 0.95) -> float:
    """ISO 7726 (forced convection) mean radiant temperature from a black globe of diameter d (m)."""
    return ((tg + 273.15) ** 4 + 1.1e8 * max(ws, 0.1) ** 0.6 / (eps * d ** 0.4) * (tg - ta)) ** 0.25 - 273.15


def site_check(folder: Path, lat: float, lng: float, trials: list[dict] | None = None, log=lambda l: None) -> dict:
    """Simulated vs measured radiant temperature at the station (needs 'tg' hours in weather.json and the station
    position). With `trials`, SOLWEIG runs each settings variant and keeps the one that fits best."""
    from .trial import solweig_only
    folder = Path(folder)
    wx = json.loads((folder / 'weather.json').read_text())
    obs = {h['time'][:16]: tmrt_from_globe(h['tg'], h['ta'], h.get('ws') or 0.5) for h in wx['hours']
           if h.get('tg') is not None and h.get('ta') is not None and (h.get('ghi') or 0) > 50}
    if len(obs) < 3:
        return {'ok': False, 'text': 'Fewer than 3 sunny hours with a black-globe reading.'}

    def score(sol: Path) -> dict:
        got = _sample(sol, lat, lng)
        pairs = [(got[t], o) for t, o in obs.items() if t in got and math.isfinite(got[t])]
        e = np.array([s - o for s, o in pairs])
        return {'n': len(e), 'rmse': round(float(np.sqrt(np.mean(e ** 2))), 2) if len(e) else None, 'bias': round(float(np.mean(e)), 2) if len(e) else None}

    base = score(folder / 'solweig')
    res = {'ok': True, 'hours': len(obs), 'now': base, 'best': None}
    best = None
    for k, s in enumerate(trials or []):
        out = solweig_only(folder, s, out=f'agent5_check_{k}', log=log)
        sc = score(out)
        if sc['rmse'] is not None and (best is None or sc['rmse'] < best[1]['rmse']):
            best = (s, sc)
    if best and base['rmse'] is not None and best[1]['rmse'] < base['rmse'] - 1.0:
        res['best'] = {'settings': best[0], **best[1]}
    save_json((folder / 'simsettings_check.json'), res)
    return res


def _sample(sol: Path, lat: float, lng: float) -> dict:
    """{'YYYY-MM-DDTHH:MM': Tmrt} at one point from a SOLWEIG output folder."""
    import datetime as dt
    import re

    import rasterio
    from pyproj import Transformer
    stamp = re.compile(r'Tmrt_(\d{4})_(\d{1,3})_(\d{2})(\d{2})')
    out = {}
    for p in sorted(sol.glob('Tmrt_*.tif')):
        m = stamp.search(p.name)
        if not m:
            continue
        y, doy, hh, mm = (int(v) for v in m.groups())
        t = (dt.datetime(y, 1, 1) + dt.timedelta(days=doy - 1, hours=hh, minutes=mm)).strftime('%Y-%m-%dT%H:%M')
        with rasterio.open(p) as s:
            x, yy = Transformer.from_crs('EPSG:4326', s.crs, always_xy=True).transform(lng, lat)
            out[t] = float(next(s.sample([(x, yy)]))[0])
    return out
