"""Heat categories and advice, as in Kim & Ham (2023) Table 1 (from NIOSH, Jacklitsch et al. 2016)."""
import numpy as np

# lower WBGT bound (°C) of categories 1..5, Kim & Ham (2024) Table 2 (NIOSH/DoD 85 °F = 29.4 is rounded to 29.5 there)
BOUNDS = [25.6, 27.8, 29.5, 31.1, 32.2]
WORKLOADS = ('easy', 'moderate', 'hard')  # 250 / 425 / 600 W
# per category: (work/rest, water qt/h) for easy, moderate, hard
ADVICE = {
    1: (('Unlimited', 0.5), ('Unlimited', 0.75), ('40/20', 0.75)),
    2: (('Unlimited', 0.5), ('50/10', 0.75), ('30/30', 1.0)),
    3: (('Unlimited', 0.75), ('40/20', 0.75), ('30/30', 1.0)),
    4: (('Unlimited', 0.75), ('30/30', 0.75), ('20/40', 1.0)),
    5: (('50/10', 1.0), ('20/40', 1.0), ('10/50', 1.0)),
}


def category(wbgt):
    """0 = below category 1, else 1..5; NaN stays -1."""
    w = np.asarray(wbgt, float)
    c = np.searchsorted(BOUNDS, w, side='right')
    return np.where(np.isfinite(w), c, -1)


def advice(cat: int, workload: str):
    if cat <= 0:
        return {'workRest': 'Normal', 'waterQtPerH': None}
    wr, water = ADVICE[min(cat, 5)][WORKLOADS.index(workload)]
    return {'workRest': wr, 'waterQtPerH': water}


QT_L = 0.946  # US quart in litres


def plain(workRest: str, waterQtPerH: float | None) -> str:
    """Advice in words a worker reads at a glance: '40/20', 0.75 -> 'work 40 min, rest 20 min each hour; drink 0.7 L of water per hour'."""
    if workRest == 'Normal' or waterQtPerH is None:
        return 'normal breaks and water'
    rest = 'no forced breaks' if workRest == 'Unlimited' else 'work {} min, rest {} min each hour'.format(*workRest.split('/'))
    return f'{rest}; drink {waterQtPerH * QT_L:.1f} L of water per hour'


def table():
    from . import indices
    return {'bounds': BOUNDS, 'advice': {str(k): v for k, v in ADVICE.items()}, 'workloads': list(WORKLOADS), **indices.table()}


# ------------------------------------------------------------------ NIOSH alert / exposure limit check
# NIOSH 2016 (Jacklitsch et al., DHHS (NIOSH) 2016-106), section 8 / Appendix: limits in °C-WBGT, M in W
#   RAL (not acclimatized) = 59.9 - 14.1 log10 M      REL (acclimatized) = 56.7 - 11.5 log10 M
# Clothing adjustment factors (°C-WBGT) added to the measured WBGT: NIOSH 2016 Table 3-2, "2006" column (adapted from
# Bernard / ACGIH). NIOSH lists no value for a hood, so none is added here.
CAV = {'work_clothes': 0.0, 'cloth_coveralls': 0.0, 'double_layer_cloth': 3.0, 'sms_coveralls': 0.5,
       'polyolefin_coveralls': 1.0, 'vapour_barrier': 11.0}
LIMIT_SLOPE = {'RAL': 14.1, 'REL': 11.5}
M_REL_ERR = 0.10  # typical error of the effort estimate (camera + pose + speed test: 9.8 %)


def limit(m_w: float, kind: str) -> float:
    """RAL or REL (°C-WBGT) at metabolic rate m_w (W); M below 100 W is treated as 100 W (resting)."""
    lg = np.log10(max(float(m_w), 100.0))
    return float(59.9 - 14.1 * lg) if kind == 'RAL' else float(56.7 - 11.5 * lg)


def alert_check(m_w: float, acclimatized: bool, wbgt_measured: float | None, clothing: str | None = None,
                m_rel_err: float = M_REL_ERR) -> dict:
    """Is the worker below the NIOSH limit under the assessed conditions?
    REL if acclimatized, else RAL, at M; WBGT_eff = WBGT_measured + CAV(clothing); below = WBGT_eff < limit.
    close_to_limit: the margin is smaller than the limit shift caused by the typical error of M."""
    kind = 'REL' if acclimatized else 'RAL'
    cl = clothing if clothing in CAV else 'work_clothes'
    lim = limit(m_w, kind)
    out = {'limit_type': kind, 'limit_c': round(lim, 1), 'metabolic_w': round(float(m_w)), 'clothing': cl,
           'cav_c': CAV[cl], 'acclimatized': bool(acclimatized)}
    if wbgt_measured is None or not np.isfinite(wbgt_measured):
        return {**out, 'below': None, 'wbgt_measured_c': None, 'wbgt_eff_c': None, 'margin_c': None, 'close_to_limit': None,
                'statement': 'Not assessed: no WBGT at the worker\'s position'}
    eff = float(wbgt_measured) + CAV[cl]
    margin = lim - eff
    below = bool(eff < lim)
    name = 'alert limit (RAL)' if kind == 'RAL' else 'exposure limit (REL)'
    return {**out, 'below': below, 'wbgt_measured_c': round(float(wbgt_measured), 1), 'wbgt_eff_c': round(eff, 1),
            'margin_c': round(margin, 1), 'close_to_limit': bool(abs(margin) < LIMIT_SLOPE[kind] * np.log10(1 + m_rel_err)),
            'statement': f'The worker is {"below" if below else "above"} the NIOSH {name} under the assessed conditions'}
