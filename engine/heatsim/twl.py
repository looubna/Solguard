"""Thermal Work Limit (TWL): the highest metabolic rate (W/m² of skin) a well-hydrated, acclimatized, self-paced worker
can keep up in an environment while deep body temperature stays at or below 38.2 °C (Brake & Bates 2002, Appl Occup
Environ Hyg 17(3):176-186, Appendix 1). Abu Dhabi's ADOSH-SF Technical Guideline "Safety in the Heat" v4.0
(15 July 2024) uses it to set work/rest and water (ZONES below).

Model (Appendix 1, all W/m²; temperatures °C; pressures kPa):
  thermoregulatory signal  tΣ = 0.1 t_skin + 0.9 t_core                       (Cabanac)
  core -> skin             H  = K_cs (t_core − t_skin),  K_cs = 84 + 72 tanh(1.3 (tΣ − 37.9))
  sweat rate (kg/m²/h)     S_r = 0.42 + 0.44 tanh(1.16 (tΣ − 37.4)),  λ = 2430 kJ/kg
  convection               h_c = 0.608 P^0.6 V^0.6   (0.2 <= V <= 4 m/s)
  radiation                h_r = 4.61 [1 + (t_rad + t_skin)/546]^3, posture factor f_r = 0.73 (standing)
  clothing (ASHRAE 1997)   h = h_r f_r + h_c;  t_oper = (h_r f_r t_rad + h_c t_a)/(h_r f_r + h_c);  f_cl = 1 + 0.3 I_cl;
                           R_cl = 0.155 I_cl;  F_cle = f_cl/(1 + f_cl h R_cl);  C + R = F_cle h (t_skin − t_oper)
  evaporation              h_e = 1587 h_c P/(P − p_a)²;  R_ecl = R_cl/(16.5 i_cl);  F_pcl = 1/(1 + f_cl h_e R_ecl)
                           E_max = F_pcl f_cl h_e (p_s(t_skin) − p_a)   (fully wet skin)
                           x = λS_r/E_max;  E = λS_r if x < 0.46;  E_max if x > 1.7;  else λS_r exp(−0.4127 (x − 0.46)^1.168)
                           (the paper prints "1.8 λS_r/E_max − 0.46"; without the 1.8 the curve joins both neighbours exactly
                           (E = λS_r at x = 0.46, E = E_max at x = 1.7) and the model reproduces Table I; with it, it does not)
  respiration              B = 0.0014 M (34 − t_a) + 0.0173 M (5.87 − p_a)
  balance                  H = C + R + E  (one skin temperature satisfies it),  TWL = M = H + B
Checked against the paper's Table I (45 published values) and its worked example (tests/test_twl.py).
TWL is not valid for encapsulating (vapour-barrier) clothing, nor when the dew point is above the skin temperature.
"""
import numpy as np

T_CORE = 38.2
F_R = 0.73
LR = 16.5
LAMBDA = 2430.0 / 3.6  # W/m² per kg/m²/h
# clothing (I_cl clo, i_cl): Brake & Bates use 0.35/0.45 (light work clothes) and 0.69/0.40 (heavier) in Table I
CLOTHING = {'work_clothes': (0.35, 0.45), 'cloth_coveralls': (0.69, 0.40), 'double_layer_cloth': (1.0, 0.40),
            'sms_coveralls': (0.69, 0.35), 'polyolefin_coveralls': (0.69, 0.30), 'vapour_barrier': None}

# ADOSH-SF Technical Guideline "Safety in the Heat" v4.0 (15 July 2024), Table 1: TWL working zones
ZONES = [  # (lowest TWL of the zone, zone, work/rest for light work, for heavy work, water L/h for light, heavy)
    (140.0, 'low', 'continuous', 'continuous', '0.6-1', '0.6-1'),
    (115.0, 'medium', 'continuous', '45/15', '1-1.2', '>1.2'),
    (-np.inf, 'high', '45/15', '20/40', '>1.2', '>1.2'),
]


def p_sat(t):
    """Saturated water vapour pressure (kPa), Magnus (Alduchov & Eskridge 1996)."""
    t = np.asarray(t, float)
    return 0.61094 * np.exp(17.625 * t / (t + 243.04))


def p_vapour(ta, twb, p_kpa):
    """Water vapour pressure (kPa) from dry and (psychrometric) wet bulb: ventilated psychrometer, A = 6.66e-4 /K."""
    return p_sat(twb) - 6.66e-4 * p_kpa * (np.asarray(ta, float) - np.asarray(twb, float))


def pressure_kpa(elevation_m: float) -> float:
    """Standard-atmosphere barometric pressure at a height above sea level."""
    return float(101.325 * (1 - 2.25577e-5 * max(elevation_m, 0.0)) ** 5.25588)


def _flows(tsk, ta, trad, pa, p, v, icl, iclp):
    tsig = 0.1 * tsk + 0.9 * T_CORE
    kcs = 84 + 72 * np.tanh(1.3 * (tsig - 37.9))
    H = kcs * (T_CORE - tsk)
    sr = 0.42 + 0.44 * np.tanh(1.16 * (tsig - 37.4))
    hc = 0.608 * p ** 0.6 * v ** 0.6
    hr = 4.61 * (1 + (trad + tsk) / 546) ** 3 * F_R
    h = hr + hc
    top = (hr * trad + hc * ta) / h
    fcl = 1 + 0.3 * icl
    rcl = 0.155 * icl
    fcle = fcl / (1 + fcl * h * rcl)
    cr = fcle * h * (tsk - top)
    he = 1587 * hc * p / (p - pa) ** 2
    recl = rcl / (LR * iclp) if icl > 0 else 0.0
    fpcl = 1 / (1 + fcl * he * recl)
    emax = fpcl * fcl * he * (p_sat(tsk) - pa)
    sw = LAMBDA * sr
    x = sw / np.maximum(emax, 1e-9)
    e = np.where(x < 0.46, sw, np.where(x > 1.7, emax, sw * np.exp(-0.4127 * np.maximum(x - 0.46, 0) ** 1.168)))
    e = np.where(emax <= 0, 0.0, e)
    return H, cr + e


def twl(ta, twb, trad, wind, p_kpa=101.325, icl=0.35, iclp=0.45):
    """TWL (W/m²) for arrays of dry bulb, wet bulb, mean radiant temperature (°C), wind (m/s) and pressure (kPa).
    NaN where the model is not valid (dew point at or above the skin temperature that balances)."""
    ta, twb, trad = np.broadcast_arrays(np.asarray(ta, float), np.asarray(twb, float), np.asarray(trad, float))
    v = np.clip(np.broadcast_to(np.asarray(wind, float), ta.shape), 0.2, 4.0)
    p = np.broadcast_to(np.asarray(p_kpa, float), ta.shape)
    pa = p_vapour(ta, twb, p)
    lo, hi = np.full(ta.shape, 20.0), np.full(ta.shape, T_CORE - 1e-6)
    for _ in range(60):  # bisection on skin temperature: core->skin flow falls, skin->environment loss rises
        mid = 0.5 * (lo + hi)
        H, loss = _flows(mid, ta, trad, pa, p, v, icl, iclp)
        up = H > loss
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    tsk = 0.5 * (lo + hi)
    H, _ = _flows(tsk, ta, trad, pa, p, v, icl, iclp)
    m = H / (1 - 0.0014 * (34 - ta) - 0.0173 * (5.87 - pa))
    dew_ok = p_sat(tsk) > pa
    return np.where(dew_ok & np.isfinite(m), m, np.nan)


def twl_for_clothing(ta, twb, trad, wind, p_kpa, clothing: str | None):
    c = CLOTHING.get(clothing or 'work_clothes', CLOTHING['work_clothes'])
    if c is None:
        return np.full(np.shape(ta), np.nan)  # not valid for encapsulating clothing
    return twl(ta, twb, trad, wind, p_kpa, *c)


def zone(t: float | None, heavy: bool) -> dict | None:
    """ADOSH-SF v4.0 Table 1 for one TWL value: zone, work/rest for the work type, water, rules."""
    if t is None or not np.isfinite(t):
        return None
    for lo, name, light, hard, w_l, w_h in ZONES:
        if t >= lo:
            return {'twl': round(float(t)), 'zone': name, 'workRest': hard if heavy else light,
                    'waterLPerH': w_h if heavy else w_l, 'unacclimatizedAllowed': name == 'low',
                    'aloneAllowed': name == 'low', 'source': 'ADOSH-SF Safety in the Heat v4.0 (2024), Table 1'}


MAP_CLOTHING = 'work_clothes'   # the site map: light work clothes (each worker's own TWL uses their clothing)


def site_map_on(folder) -> bool:
    """A TWL map only where the site's heat rules include Abu Dhabi's TWL zones (ADOSH-SF): it is not a NIOSH/ISO index."""
    import json
    from pathlib import Path
    from heatsim import workrest
    p = Path(folder) / 'heat_rules.json'
    return bool(workrest.site_rules(json.loads(p.read_text()) if p.exists() else {}).get('twl'))


def site_map(tmrt: np.ndarray, ta: float, rh: float, ws10: float, ghi: float | None, p_kpa: float) -> np.ndarray:
    """TWL (W/m²) for every cell of an hour: the hour's air temperature, humidity and wind (at 1.1 m, heatsim/wbgt.wind_at)
    with each cell's radiant temperature. Within an hour only Tmrt varies across the site, so TWL is solved on Tmrt
    steps of 0.25 °C and read off (to well under 1 W/m²)."""
    from heatsim.wbgt import stull_tw, wind_at
    ok = np.isfinite(tmrt)
    out = np.full(tmrt.shape, np.nan, np.float32)
    if not ok.any():
        return out
    lo, hi = float(np.floor(np.nanmin(tmrt))), float(np.ceil(np.nanmax(tmrt)))
    grid = np.arange(lo, hi + 0.25, 0.25)
    vals = twl_for_clothing(np.full(grid.shape, ta), np.full(grid.shape, float(stull_tw(ta, rh))), grid,
                            float(wind_at(ws10, ghi)), p_kpa, MAP_CLOTHING)
    out[ok] = np.interp(tmrt[ok], grid, vals).astype(np.float32)
    return out


def site_pressure(dem: np.ndarray) -> float:
    a = dem[np.isfinite(dem)]
    return pressure_kpa(float(a.mean()) if a.size else 0.0)
