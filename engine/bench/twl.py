"""Thermal Work Limit (TWL): the highest metabolic rate (W/m2) an acclimatized, well-hydrated, self-paced worker can keep
up in a climate with deep body core at most 38.2 C and sweat at most 1.2 kg/h (0.67 kg/m2/h).

Written from Brake & Bates 2002, "Limiting Metabolic Rate (Thermal Work Limit) as an Index of Thermal Stress",
Appl Occup Environ Hyg 17(3):176-186, Appendix 1 (equation numbers as printed there), and checked against its Table I
(tests/test_twl.py). Protocol (Appendix 2, Table II): below 115 W/m2 (or dry bulb above 44 C, or wet bulb above 32 C)
withdrawal; 115-140 buffer (no unacclimatized person to work); 140-220 acclimatization zone; above 220 unrestricted.
"""
import math

CORE_LIMIT = 38.2       # C
SWEAT_MAX = 0.67        # kg/m2/h (1.2 l/h for a standard person)
LAMBDA = 2430e3         # J/kg, latent heat of sweat at 30 C (ASHRAE eq. 14)
LEWIS = 16.5            # Lewis ratio
FR = 0.73               # posture factor, standing
ICL, IPERM = 0.35, 0.45  # clothing: intrinsic insulation (clo), vapour permeation efficiency (Brake & Bates' standard)
WIND_MIN, WIND_MAX = 0.2, 4.0
WITHDRAWAL, BUFFER, ACCLIM = 115.0, 140.0, 220.0


def psat(t: float) -> float:
    """Saturated water vapour pressure, kPa (Magnus form)."""
    return 0.61078 * math.exp(17.27 * t / (t + 237.3))


def pa_from_wb(db: float, wb: float, p: float = 101.325) -> float:
    """Vapour pressure from a ventilated (psychrometric) wet bulb, kPa."""
    return psat(wb) - 0.000662 * p * (db - wb)


def wb_from_pa(db: float, pa: float, p: float = 101.325) -> float:
    lo, hi = -10.0, db
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if pa_from_wb(db, mid, p) < pa else (lo, mid)
    return (lo + hi) / 2


def _skin_balance(tsk: float, db: float, trad: float, v: float, pa: float, p: float, icl: float, iperm: float):
    """Core-to-skin heat flow H minus skin-to-environment loss (C + R + E), W/m2, at mean skin temperature tsk."""
    t6 = 0.1 * tsk + 0.9 * CORE_LIMIT                                  # thermoregulatory signal (Cabanac)
    kcs = 84 + 72 * math.tanh(1.3 * (t6 - 37.9))                       # physiological conductance (Fig. 1 fit)
    h_core = kcs * (CORE_LIMIT - tsk)                                  # EESAM eq. 23
    sr = min(0.42 + 0.44 * math.tanh(1.16 * (t6 - 37.4)), SWEAT_MAX)  # sweat rate, kg/m2/h (Fig. 2 fit), capped
    hr = 4.61 * (1 + (trad + tsk) / 546) ** 3                          # EESAM eq. 9
    hc = 0.608 * p ** 0.6 * v ** 0.6                                   # EESAM eq. 13
    he = 1587 * hc * p / (p - pa) ** 2                                 # EESAM eq. 17
    h = hr * FR + hc                                                   # ASHRAE eq. 9 with the posture factor of EESAM eq. 8
    toper = (hr * FR * trad + hc * db) / (hr * FR + hc)                # ASHRAE eq. 8
    fcl = 1.0 + 0.3 * icl                                              # ASHRAE eq. 47
    rcl = 0.155 * icl                                                  # ASHRAE eq. 41
    fcle = fcl / (1 + fcl * h * rcl)                                   # as printed (ASHRAE Table II)
    sensible = fcle * h * (tsk - toper)
    recl = rcl / (LEWIS * iperm)
    fpcl = 1 / (1 + fcl * he * recl)
    emax = fpcl * fcl * he * (psat(tsk) - pa)                          # fully wet skin (w = 1)
    lsr = LAMBDA * sr / 3600                                           # sweat as W/m2
    if emax <= 0:
        e = 0.0
    else:
        x = lsr / emax
        # Fig. 3: at x = 1.7 about 60 % of the sweat evaporates (text), which this curve gives and which makes it meet
        # E = Emax there; the "1.8 x" in the PDF's text layer does neither
        e = lsr if x < 0.46 else emax if x > 1.7 else lsr * math.exp(-0.4127 * (x - 0.46) ** 1.168)  # Fig. 3 zones
    return h_core - (sensible + e)


def twl(db: float, trad: float, v: float, pa: float, p: float = 101.325, icl: float = ICL, iperm: float = IPERM) -> float | None:
    """TWL in W/m2 (None: no heat balance possible, i.e. not even light work)."""
    v = min(max(v, WIND_MIN), WIND_MAX)
    lo, hi = 20.0, CORE_LIMIT - 0.01
    f = lambda t: _skin_balance(t, db, trad, v, pa, p, icl, iperm)
    # the balance can have several solutions (the sweat curve and its 1.2 kg/h cap bend it); Brake & Bates' Table I
    # values are those of the coolest skin that balances (checked in tests/test_twl.py)
    grid = [lo + (hi - lo) * k / 400 for k in range(401)]
    root = None
    for t1, t2 in zip(grid, grid[1:]):
        if (f(t1) > 0) != (f(t2) > 0):
            a, b = t1, t2
            for _ in range(60):
                m = (a + b) / 2
                a, b = (m, b) if (f(m) > 0) == (f(a) > 0) else (a, m)
            root = (a + b) / 2
            break
    if root is None:
        return None
    t6 = 0.1 * root + 0.9 * CORE_LIMIT
    hcore = (84 + 72 * math.tanh(1.3 * (t6 - 37.9))) * (CORE_LIMIT - root)
    resp = 0.0014 * (34 - db) + 0.0173 * (5.87 - pa)                   # ASHRAE eq. 26, B = M x resp
    return hcore / (1 - resp)                                          # M = H + B


def zone(value: float | None, db: float, wb: float) -> str:
    if value is None or value < WITHDRAWAL or db > 44 or wb > 32:
        return 'withdrawal'
    return 'buffer' if value < BUFFER else 'acclimatization' if value < ACCLIM else 'unrestricted'
