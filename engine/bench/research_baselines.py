"""Published methods used as baselines in SOLGUARD-Bench (added 14 Nov 2026): what a site or a researcher would use today,
run on the same days as SOLGUARD. Each returns 0 (carry on), 1 (slow down / take care) or 2 (stop or scheduled rest),
the bench's scale.

  heat_index_nws   Heat Index from air temperature and humidity (Rothfusz regression, US National Weather Service;
                   the index behind the OSHA-NIOSH Heat Safety Tool). NWS categories as computed by pythermalcomfort:
                   "danger" or worse -> 2, "extreme caution" -> 1. Shade value, as the tool shows it (NWS: full sun can
                   add up to 15 F, the tool does not).
  hong_kong        Hong Kong Heat Stress at Work Warning (Labour Department, Guidance Notes on Prevention of Heat Stroke
                   at Work, 2nd ed. April 2024): HKHI = 0.80 natural wet bulb + 0.05 globe + 0.15 air (Hong Kong
                   Observatory; Lee et al. 2016, Int J Biometeorol 60:1029), Amber 30, Red 32, Black 34, raised one level
                   when the air reaches 35 C (section 3.2.2). Hourly rest from Appendix 4 by workload (Appendix 1),
                   15 min less in the shade or indoors (5.3, Appendix 4(a)), 15 min more for a worker not used to the
                   heat (5.4.4). Any hourly rest -> 2. The warning is for the whole territory (an open-air station), so
                   the sun conditions set the level.
  acgih_body       ACGIH TLV physiological limits (as quoted in NIOSH 2016, Criteria for a Recommended Standard,
                   chapter 7): heart rate above 180 - age for 5 minutes or more, or core temperature above 38.5 C
                   (38.0 C for a worker not used to the heat), in the last hour -> 2. Core is the wristband's estimate
                   (nothing on a site measures it); the recovery heart rate rule is not used (no defined peak).
  psi_moran        Physiological Strain Index (Moran, Shitzer & Pandolf 1998, Am J Physiol 275:R129):
                   5 (Tc - Tc0) / (39.5 - Tc0) + 5 (HR - HR0) / (180 - HR0), Tc0 and HR0 the day's first readings;
                   Moran's "high" strain (7 or more) in the last hour -> 2, "moderate" (5 to 7) -> 1. The base of the
                   US Army's field index (Buller et al.).

  twl              Thermal Work Limit (Brake & Bates 2002, Appl Occup Environ Hyg 17:176; bench/twl.py, checked against the
                   paper's Table I): the climate where the worker worked in the last hour (sun / shade / inside, air
                   speed 1 m/s as in the site model's globe conversion), the paper's standard clothing. Protocol
                   (Table II): withdrawal (below 115 W/m2, dry bulb above 44 C or wet bulb above 32 C) -> 2; buffer
                   (115-140) -> 2 for a worker not used to the heat ("no unacclimatized person to work"), else 1;
                   acclimatization zone (140-220) -> 1 for a worker not used to the heat, else 0; above 220 -> 0.
"""
import numpy as np

AGE = 36            # the generated register's birth year 1990
WINDOW_MIN = 60     # body baselines look at the last hour, like the reference label
SUSTAINED_MIN = 5

HK_LEVELS = [(34.0, 3), (32.0, 2), (30.0, 1)]   # Black, Red, Amber
HK_REST = {  # Appendix 4, outdoor work, minutes of rest per hour (60 = suspension of work)
    1: {'light': 0, 'moderate': 15, 'heavy': 30, 'very_heavy': 45},
    2: {'light': 15, 'moderate': 30, 'heavy': 45, 'very_heavy': 60},
    3: {'light': 30, 'moderate': 45, 'heavy': 60, 'very_heavy': 60},
}
HK_WORKLOAD = {'idle': None, 'hand_tool': 'light', 'walk': 'moderate', 'carry': 'heavy', 'lift_lower': 'heavy',
               'dig_shovel': 'heavy'}  # Appendix 1: low-powered tools light; walking 2.5-5 km/h moderate; carrying, shovelling heavy
HK_ORDER = ['light', 'moderate', 'heavy', 'very_heavy']
HK_HOT_AIR = 35.0


def heat_index_nws(site: dict) -> int:
    from pythermalcomfort.models import heat_index_rothfusz
    cat = heat_index_rothfusz(site['ta'], site['rh'], limit_inputs=False).stress_category
    return 2 if cat in ('danger', 'extreme danger') else 1 if cat == 'extreme caution' else 0


def hkhi(site: dict) -> float:
    from bench import chain_bench as B
    from bench.chain_hard import _globe
    ta, rh = site['ta'], site['rh']
    return 0.80 * B.stull_tw(ta, rh) + 0.05 * _globe(site['sun_wbgt'], ta, rh) + 0.15 * ta


def hong_kong(site: dict, w: dict, hist: str) -> int:
    h = hkhi(site)
    level = next((lv for lim, lv in HK_LEVELS if h >= lim), 0)
    if site['ta'] >= HK_HOT_AIR:
        level = min(max(level, 0) + 1, 3)
    if not level:
        return 0
    last = [(p, a) for m, p, a in w['segments'] for _ in range(m)][-WINDOW_MIN:]
    work = [(p, a) for p, a in last if HK_WORKLOAD.get(a)]
    if not work:
        return 0
    load = max((HK_WORKLOAD[a] for _, a in work), key=HK_ORDER.index)  # Appendix 1: the higher workload counts
    place = max({p for p, _ in work}, key=[p for p, _ in work].count)
    if place == 'cooled':
        return 0  # air-conditioned work: no special rest (5.3)
    rest = HK_REST[level][load] - (15 if place in ('shade', 'inside') else 0) + (0 if hist == 'acclimatized' else 15)
    return 2 if rest > 0 else 0


def _trend(row: dict) -> tuple[np.ndarray, np.ndarray]:
    tr = (row.get('measurements') or {}).get('trend') or []
    hr = np.array([t['hr'] if t.get('hr') is not None else np.nan for t in tr], dtype=float)
    core = np.array([t['core'] if t.get('core') is not None else np.nan for t in tr], dtype=float)
    return hr, core


def _age(w: dict | None) -> int:
    from heatsim import clock
    by = ((w or {}).get('register') or {}).get('birthYear')
    return clock.today().year - int(by) if by else AGE


def acgih_body(row: dict, w: dict | None, hist: str) -> int:
    hr, core = _trend(row)
    hr, core = hr[-WINDOW_MIN:], core[-WINDOW_MIN:]
    lim, run = 180 - _age(w), 0
    for h in hr:
        run = run + 1 if np.isfinite(h) and h > lim else 0
        if run >= SUSTAINED_MIN:
            return 2
    core_lim = 38.5 if hist == 'acclimatized' else 38.0
    return 2 if np.any(core[np.isfinite(core)] > core_lim) else 0


def psi_moran(row: dict) -> int:
    hr, core = _trend(row)
    ok = np.isfinite(hr) & np.isfinite(core)
    if not ok.any():
        return 0
    hr0, tc0 = hr[ok][0], core[ok][0]
    psi = 5 * (core - tc0) / (39.5 - tc0) + 5 * (hr - hr0) / (180 - hr0)
    top = np.nanmax(psi[-WINDOW_MIN:]) if np.isfinite(psi[-WINDOW_MIN:]).any() else 0.0
    return 2 if top >= 7 else 1 if top >= 5 else 0


def twl_protocol(site: dict, w: dict, hist: str) -> int:
    from bench import twl as T
    from bench.chain_hard import _tr
    last = [p for m, p, a in w['segments'] for _ in range(m) if a != 'idle'][-WINDOW_MIN:] or \
           [p for m, p, a in w['segments'] for _ in range(m)][-WINDOW_MIN:]
    place = max(set(last), key=last.count)
    ta, tr, v = _tr(place, site)
    rh = 50.0 if place == 'cooled' else site['rh']
    pa = rh / 100 * T.psat(ta)
    z = T.zone(T.twl(ta, tr, v, pa), ta, T.wb_from_pa(ta, pa))
    new = hist != 'acclimatized'
    return {'withdrawal': 2, 'buffer': 2 if new else 1, 'acclimatization': 1 if new else 0}.get(z, 0)


def all_of(site: dict, row: dict, w: dict | None, hist: str | None) -> dict:
    hist = hist or 'acclimatized'
    out = {'heat_index_nws': heat_index_nws(site), 'acgih_body': acgih_body(row, w, hist), 'psi_moran': psi_moran(row)}
    out['hong_kong'] = hong_kong(site, w, hist) if w else None
    out['twl'] = twl_protocol(site, w, hist) if w else None
    return out
