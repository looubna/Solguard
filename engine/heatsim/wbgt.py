"""WBGT from SOLWEIG output, as in Kim & Ham (2023/2024): Stull (2011) psychrometric wet bulb, ISO 7726 globe
from Tmrt, WBGT = 0.7 Tw + 0.2 Tg + 0.1 Ta. Ta, RH and wind are shared across the site (SOLWEIG does not resolve them).
The wind given is at 10 m (forecasts, weather stations' standard height); the globe sits at about 1.1 m, where the wind
is weaker: it is brought down with the power law of Liljegren et al. (2008), urban exponents by atmospheric stability."""
import numpy as np

GLOBE_EPS = 0.95
GLOBE_D = 0.15  # m, standard black globe


def stull_tw(ta, rh):
    """Psychrometric wet-bulb (°C), Stull (2011); valid RH 5–99 %, Ta −20–50 °C."""
    ta, rh = np.asarray(ta, float), np.asarray(rh, float)
    return (ta * np.arctan(0.151977 * (rh + 8.313659) ** 0.5) + np.arctan(ta + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def globe_from_tmrt(tmrt, ta, va, eps=GLOBE_EPS, d=GLOBE_D):
    """Globe temperature (°C) from Tmrt by inverting the ISO 7726 forced-convection balance:
    Tg⁴ − Tmrt⁴ + 1.1e8·va^0.6/(ε·D^0.4)·(Tg − Ta) = 0 (kelvin in the 4th powers).
    Monotone in Tg, solved by Newton iteration."""
    tmrt, ta = np.asarray(tmrt, float), np.asarray(ta, float)
    k = 1.1e8 * np.maximum(va, 0.1) ** 0.6 / (eps * d ** 0.4)
    tm4 = (tmrt + 273.15) ** 4
    tg = 0.5 * (tmrt + ta)
    for _ in range(30):
        tk = tg + 273.15
        f = tk ** 4 - tm4 + k * (tg - ta)
        tg = tg - f / (4 * tk ** 3 + k)
    return tg


GLOBE_HEIGHT_M = 1.1   # ISO 7243 / 7726: the globe at abdomen height of a standing worker
WIND_REF_M = 10.0      # height of the wind in the weather data
MIN_WIND = 0.13        # m/s, Liljegren et al. (2008): the slowest wind the globe balance is used with
URBAN_P = {'A': 0.15, 'B': 0.15, 'C': 0.20, 'D': 0.25, 'E': 0.30, 'F': 0.30}   # Liljegren et al. (2008), urban terrain


def stability(ghi, ws10) -> str:
    """Pasquill stability class from sunshine and wind (Liljegren et al. 2008, Table 2): strong sun and light wind mix
    the air near the ground (A), night and light wind keep it still (F)."""
    if ghi is None:
        return 'D'
    ghi, ws10 = float(ghi), float(ws10)
    if ghi > 0:   # day: strong (>925 W/m²), moderate (>675), slight sunshine
        col = 0 if ghi > 925 else 1 if ghi > 675 else 2
        rows = [(2, 'AAB'), (3, 'ABC'), (5, 'BBC'), (6, 'CCD'), (1e9, 'CDD')]
    else:
        col = 0
        rows = [(2, 'F'), (3, 'E'), (1e9, 'D')]
    return next(r for lim, r in rows if ws10 < lim)[min(col, len(rows[0][1]) - 1) if ghi > 0 else 0]


def wind_at(ws10, ghi=None, z: float = GLOBE_HEIGHT_M):
    """Wind at height z (m) from the 10 m wind: u(z) = u10 (z / 10)^p, p from the stability class (urban)."""
    p = URBAN_P[stability(ghi, ws10)]
    return np.maximum(np.asarray(ws10, float) * (z / WIND_REF_M) ** p, MIN_WIND)


def wbgt_paper(tmrt, ta, rh, ws, ghi=None):
    """WBGT (°C), globe temperature and wet bulb. `ws`: wind at 10 m; `ghi`: sunshine (W/m²) for the stability
    class that sets how much weaker the wind is at the globe (None: neutral)."""
    tg = globe_from_tmrt(tmrt, ta, wind_at(ws, ghi))
    tw = stull_tw(ta, rh)
    return 0.7 * tw + 0.2 * tg + 0.1 * ta, tg, np.broadcast_to(tw, np.shape(tmrt))
