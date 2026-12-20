"""Heat indices and risk classes used by Kim & Ham (2024, Automation in Construction 168:105805).

UTCI       -- per cell from Tmrt (Bröde et al. 2012 polynomial via thermofeel, wind at 10 m), Fig. 12c.
Heat Index -- NWS (Rothfusz regression with the NWS adjustments), from Ta and RH only, Fig. 12a.
Classes    -- the paper's Table 2 for Heat Index, WBGT and UTCI.
Globe      -- Tmrt from a measured black globe (ISO 7726 forced convection), the paper's
              "black-globe thermometer method" (Section 4.2).
RAL / REL  -- NIOSH recommended alert / exposure limits (Kim & Ham, CRC 2024, Eqs. 4–5).
"""
import numpy as np
import thermofeel

from .wbgt import GLOBE_D, GLOBE_EPS

# Table 2 of the paper: (lower bound °C, label). Below the first bound = the first label in `below`.
CLASSES = {
    'hi': {'below': 'None', 'steps': [(27, 'Caution'), (32, 'Extreme caution'), (41, 'Danger'), (54, 'Extreme danger')]},
    'wbgt': {'below': 'None', 'steps': [(25.6, 'Category 1'), (27.8, 'Category 2'), (29.5, 'Category 3'),
                                        (31.1, 'Category 4'), (32.2, 'Category 5')]},
    'utci': {'below': 'No thermal stress', 'steps': [(26, 'Moderate heat stress'), (32, 'Strong heat stress'),
                                                     (38, 'Very strong heat stress'), (46, 'Extreme heat stress')]},
}
# Rows of Fig. 12d share one colour scale across indices: level 0..5
WORKLOAD_W = {'easy': 250, 'moderate': 425, 'hard': 600}


def level(index: str, v):
    """0 = below the first class, 1..n = class; NaN -> -1."""
    v = np.asarray(v, float)
    bounds = [b for b, _ in CLASSES[index]['steps']]
    return np.where(np.isfinite(v), np.searchsorted(bounds, v, side='right'), -1)


def label(index: str, lv: int) -> str:
    c = CLASSES[index]
    return c['below'] if lv <= 0 else c['steps'][min(lv, len(c['steps'])) - 1][1]


def utci(tmrt, ta, rh, ws10):
    """UTCI (°C) per cell. Valid for wind 0.5–17 m/s at 10 m; outside that the wind is clipped."""
    t = np.asarray(tmrt, np.float64)
    tk = np.full_like(t, float(ta) + 273.15)
    e = thermofeel.calculate_saturation_vapour_pressure(tk) * float(rh) / 100
    ws = np.full_like(t, float(np.clip(ws10, 0.5, 17.0)))
    return (thermofeel.calculate_utci(tk, ws, t + 273.15, ehPa=e) - 273.15).astype(np.float32)


def heat_index(ta, rh):
    """NWS Heat Index (°C) from air temperature (°C) and RH (%), wpc.ncep.noaa.gov/html/heatindex_equation.shtml."""
    t = np.asarray(ta, float) * 9 / 5 + 32
    rh = np.asarray(rh, float)
    simple = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + rh * 0.094)
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh - 6.83783e-3 * t * t
          - 5.481717e-2 * rh * rh + 1.22874e-3 * t * t * rh + 8.5282e-4 * t * rh * rh - 1.99e-6 * t * t * rh * rh)
    dry = (rh < 13) & (t >= 80) & (t <= 112)
    hi = np.where(dry, hi - (13 - rh) / 4 * np.sqrt(np.maximum(17 - np.abs(t - 95), 0) / 17), hi)
    humid = (rh > 85) & (t >= 80) & (t <= 87)
    hi = np.where(humid, hi + (rh - 85) / 10 * (87 - t) / 5, hi)
    out = np.where((simple + t) / 2 >= 80, hi, simple)
    return (out - 32) * 5 / 9


def tmrt_from_globe(tg, ta, va, eps=GLOBE_EPS, d=GLOBE_D):
    """Tmrt (°C) from a measured black-globe temperature, ISO 7726 forced convection (paper Eq. 6 solved for Tmrt)."""
    tg, ta = np.asarray(tg, float), np.asarray(ta, float)
    k = 1.1e8 * np.maximum(va, 0.1) ** 0.6 / (eps * d ** 0.4)
    return ((tg + 273.15) ** 4 + k * (tg - ta)) ** 0.25 - 273.15


def ral_rel(metabolic_w: float) -> dict:
    """NIOSH WBGT limits (°C) for unacclimatised (RAL) and acclimatised (REL) workers at metabolic rate M (W)."""
    m = np.log10(metabolic_w)
    return {'ral': round(59.9 - 14.1 * m, 1), 'rel': round(56.7 - 11.5 * m, 1)}


def table() -> dict:
    return {'classes': CLASSES, 'limits': {k: {'metabolicW': w, **ral_rel(w)} for k, w in WORKLOAD_W.items()}}
