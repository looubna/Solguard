"""Agent 5 rules: site facts (facts.py) -> one value per SOLWEIG setting, each with who chose it and why.

Rules only; the fitted values come from fit.py (fitted.json) and replace a default only where they won on held-out data.
"""
import math

from .catalogue import SETTINGS, SOURCES

MIN_SUN_DEG = 15.0     # below this sun height, shade is long but the sun is weak: the margin covers shadows down to it
UNIFORM_MAX_MATERIALS = 2  # main ground materials (each > 5 % of the site)
UNIFORM_MAX_HEIGHT_M = 3.0  # nothing taller inside the site
WORK_MET_WM2 = 165.0   # ISO 8996 moderate work (W per m² of body surface)
CLOTHES_CLO = 0.6      # ISO 9920: light work clothes (long trousers, shirt, safety vest)


def _c(key, value, how, why, src):
    return {'key': key, 'value': value, 'how': how, 'why': why, 'source': SOURCES[src], 'default': SETTINGS[key][3]}


def choose(f: dict, fitted: dict | None = None) -> list[dict]:
    out = []
    lat = f.get('lat', 0.0)

    # --- model grid
    area = f.get('areaM2') or 0
    cell = 0.5 if 0 < area < 2000 else 2.0 if area > 200_000 else 1.0
    out.append(_c('CELL', cell, 'rule', (
        f'Site of {area:,.0f} m²: 0.5 m squares show narrow shade on a small site; 2 m keeps a very large site fast; otherwise 1 m. '
        f'The drone map has {f.get("pixelM", "?")} m detail, fine enough.') if area else 'No surface model yet: 1 m.', 'umep'))
    tall = f.get('tallestOutsideM') or 0.0
    need = tall / math.tan(math.radians(MIN_SUN_DEG))
    beyond = f.get('surveyBeyondM')
    margin = round(max(20.0, min(150.0, need)))
    why = f'The tallest object around the site is {tall:.0f} m; its shadow is {need:.0f} m long when the sun is {MIN_SUN_DEG:.0f}° high.'
    if beyond is not None and beyond < margin:
        why += f' The drone survey reaches only {beyond:.0f} m beyond the site, so shade from further away is missing: fly wider.'
    out.append(_c('MARGIN', margin, 'rule', why, 'shadow'))
    low = f.get('lowObjectsPct', 0)
    out.append(_c('WALL_LIMIT', 1.0, 'rule',
                  f'{low:.1f} % of the site is covered by low objects (1–3 m: stacks, containers, site huts) that shade workers; '
                  'city models often use 3 m and would miss them.', 'site'))

    # --- trees
    trees = (f.get('treeCells') or 0) > 0
    evergreen = abs(lat) < 30
    out.append(_c('CONIFER_TREES', evergreen, 'rule',
                  ('Hot climate (latitude below 30°): site trees (palms, acacia, ghaf, eucalyptus) keep their leaves all year.' if evergreen else
                   'Temperate climate: trees are taken as deciduous and lose their leaves in winter.') + ('' if trees else ' No trees found on the site.'),
                  'site'))
    south = lat < 0
    start, end = (280, 120) if south else (97, 300)
    doy = f.get('doy')
    leaves = (doy > start or doy < end) if south else (start < (doy or 0) < end)
    out.append(_c('LEAF_START', start, 'rule', 'Southern hemisphere: the leaf season is shifted by half a year.' if south else "UMEP's northern-hemisphere leaf season.", 'umep'))
    out.append(_c('LEAF_END', end, 'rule', ('On this day the trees have leaves.' if leaves else 'On this day deciduous trees are bare: SOLWEIG lets half the sun through.')
                  if doy and not evergreen else 'Not used: the trees keep their leaves.' if evergreen else 'No date yet.', 'umep'))
    out.append(_c('TRANS_VEG', 3, 'rule', 'Measured for full crowns in leaf. The sky view factor uses the same value (the two must match).', 'konarska'))
    out.append(_c('INPUT_THEIGHT', 25.0, 'rule', f"Trees are {f.get('treeHeightM', 0):.0f} m tall (median); the lowest quarter is open trunk." if trees
                  else 'No trees found on the site.', 'umep'))

    # --- surfaces: fitted where the fit won, else UMEP defaults
    fit = (fitted or {}).get('values', {})
    # a flat, open site with one or two main ground materials (e.g. a bare parking lot): the material map adds little but
    # its edge and class errors; one ground value is what the field study used and scored better there (V1, 5.25 vs 6.94 °C)
    uniform = ('LANDCOVER' not in fit and 0 < (f.get('groundMaterials') or 0) <= UNIFORM_MAX_MATERIALS
               and (f.get('tallestInsideM') or 0) < UNIFORM_MAX_HEIGHT_M and (f.get('treePct') or 0) < 1.0)
    for k in ('LANDCOVER', 'ALBEDO_GROUND', 'EMIS_GROUND', 'ALBEDO_WALLS', 'EMIS_WALLS'):
        if k == 'LANDCOVER' and uniform:
            out.append(_c(k, False, 'rule', f"Flat open site (nothing above {UNIFORM_MAX_HEIGHT_M:.0f} m, no trees) with only "
                          f"{f['groundMaterials']} main ground materials: one ground value for the whole site.", 'umep'))
        elif k in fit:
            out.append(_c(k, fit[k]['value'], 'fit', fit[k]['why'], 'fit'))
        else:
            why = ({'LANDCOVER': f"The material map has {f.get('groundMaterials', '?')} main ground materials; each gets its own values."}
                   .get(k, 'UMEP default; the field data did not support a different value.' if fitted else 'UMEP default (not fitted yet).'))
            out.append(_c(k, SETTINGS[k][3], 'fit' if fitted else 'rule', why, 'fit' if fitted else 'umep'))
    out.append(_c('WALL_SCHEME', False, 'fixed', 'Needs each wall\'s material and a 3D wall survey (voxel data); not available from one drone flight.', 'umep'))

    # --- sky and sun
    split = bool(f.get('measuredSplit'))
    out.append(_c('ONLYGLOBAL', not split, 'rule', 'The station measures direct and scattered sunlight: SOLWEIG uses them.' if split else
                  'Only total sunlight is known: SOLWEIG splits it into direct and scattered.', 'met'))
    out.append(_c('ANISO', True, 'fixed', 'The more accurate sky model; it uses the sky view factor\'s shadow maps.', 'aniso'))
    utc = f.get('utcOffset')
    out.append(_c('UTC', utc if utc is not None else 0, 'rule', 'From the weather source for this place and date (summer time included).', 'site'))

    # --- the person (standard values, never tuned)
    out.append(_c('POSTURE', 0, 'fixed', 'Workers on site stand.', 'umep'))
    out.append(_c('CYL', True, 'fixed', 'Matches measured radiation on people better than a box.', 'holmer'))
    out.append(_c('ABS_S', 0.70, 'fixed', 'Standard value; tuning it would hide errors made elsewhere.', 'iso7726'))
    out.append(_c('ABS_L', 0.97, 'fixed', 'Standard value used by Kim & Ham 2024.', 'iso7726'))

    # --- comfort at points (PET, UTCI): the crew's averages
    crew = f.get('crew') or {}
    w, h = crew.get('weightKg') or 75.0, crew.get('heightCm') or 180.0
    body = 0.007184 * w ** 0.425 * h ** 0.725  # DuBois body surface area (m²)
    out.append(_c('POIS', len(f.get('pois', [])), 'rule', 'Rest areas, the hottest zones and the site centre.', 'site'))
    out.append(_c('ACTIVITY', round(WORK_MET_WM2 * body), 'rule', f'Moderate work ({WORK_MET_WM2:.0f} W per m² of body, ISO 8996) for a body of {body:.1f} m².', 'site'))
    out.append(_c('CLO', CLOTHES_CLO, 'rule', 'Light work clothes with a safety vest.', 'iso9920'))
    out.append(_c('AGE', crew.get('age') or 35, 'rule', f"Crew average ({crew['n']} workers in the register)." if crew else 'UMEP default (no register yet).', 'site' if crew else 'umep'))
    out.append(_c('WEIGHT', w, 'rule', 'Crew average.' if crew.get('weightKg') else 'UMEP default.', 'site' if crew.get('weightKg') else 'umep'))
    out.append(_c('HEIGHT', h, 'rule', 'Crew average.' if crew.get('heightCm') else 'UMEP default.', 'site' if crew.get('heightCm') else 'umep'))
    out.append(_c('SENSOR_HEIGHT', 2.0 if f.get('station') else 10.0, 'rule',
                  'Site station on a mast of about 2 m (change it if yours is higher).' if f.get('station') else 'Forecast wind is given at 10 m.', 'site'))
    return out


def checks(f: dict, choices: list[dict]) -> list[dict]:
    """Things to verify before trusting a run (UMEP tutorial: inputs, coordinate systems, weather)."""
    v = {c['key']: c['value'] for c in choices}
    out = []
    utc, lon = f.get('utcOffset'), f.get('lon')
    if utc is not None and lon is not None:
        ok = abs(utc - lon / 15) <= 2.5
        out.append({'ok': ok, 'text': 'Time zone fits the site position' if ok else f'Time zone UTC{utc:+g} is far from the site position ({lon:.1f}°): check the sun position'})
    beyond = f.get('surveyBeyondM')
    if beyond is not None:
        ok = beyond >= v['MARGIN']
        out.append({'ok': ok, 'text': 'The drone survey covers the shade area around the site' if ok else
                    f"The drone survey reaches {beyond:.0f} m beyond the site; {v['MARGIN']} m is needed for the long morning and evening shadows",
                    **({} if ok else {'action': {'kind': 'widen_survey', 'marginM': v['MARGIN']}})})
    out.append({'ok': True, 'text': 'All map layers are cut to one grid and one coordinate system by QGIS before SOLWEIG'})
    out.append({'ok': True, 'text': 'Sky view factor and SOLWEIG use the same light-through-trees value'})
    if f.get('globeHours'):
        out.append({'ok': True, 'text': f"The station measured a black-globe temperature for {f['globeHours']} hours: the simulation can be checked against it"})
    else:
        out.append({'ok': False, 'text': 'No black-globe temperature at the station: the simulated radiant heat cannot be checked on this site',
                    'action': {'kind': 'add_globe'}})
    return out
