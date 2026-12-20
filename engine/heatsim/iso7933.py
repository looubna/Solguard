"""ISO 7933 Predicted Heat Strain for one worker's day: a heat-balance model of the body (sweat, skin, core), a second
opinion next to the NIOSH limits that the central engine uses (SOLGUARD-Bench 2.0.0: the two standards disagree on many
days; NIOSH missed days where the body's heat balance predicts a rectal temperature over 38.0 C).

Inputs per block of minutes, all from the site model and the agents: air temperature, humidity and wind (site weather),
mean radiant temperature where the worker was (SOLWEIG Tmrt), metabolic rate (Agent 1, else the engine's working M),
clothing insulation (register), acclimatized (Agent 4). Each block starts from the body state the previous one ended
with (pythermalcomfort.models.phs, ISO 7933:2023).

Output: the predicted rectal temperature now, the minutes left before it reaches 38.0 C if the worker carries on as in
the last block, and, while resting, the minutes before it would reach it back at the last work (None: not within the
next hour). Used only for an early, soft instruction (take the next break
earlier), never to stop work on its own: ISO 7933 needs inputs the site measures only roughly (wind at the worker,
clothing), so it is a prediction to plan with, not a measurement.
"""
import threading

import numpy as np

LIMIT_C = 38.0       # ISO 7933 rectal temperature limit
BLOCK_MIN = 10       # minutes per simulation block
AHEAD_MIN = 60       # how far ahead "minutes left" looks
STEP_MIN = 5         # ... in steps of
CLO = {'work_clothes': 0.6, 'cloth_coveralls': 0.9, 'double_layer_cloth': 1.0, 'sms_coveralls': 0.9,
       'polyolefin_coveralls': 1.0}  # vapour_barrier: outside ISO 7933 (impermeable); NIOSH's +11 C covers it
BSA_M2 = 1.9         # body surface for W -> W/m2 when the register gives no size
COOLED = dict(ta=24.0, tr=24.0, rh=50.0, v=0.2)


def bsa(body: dict | None) -> float:
    """DuBois body surface area (m2) from the register's height and weight."""
    b = body or {}
    h, w = b.get('heightCm') or b.get('height_cm'), b.get('weightKg') or b.get('mass_kg')
    return float(0.007184 * w ** 0.425 * h ** 0.725) if h and w else BSA_M2


_PHS_LOCK = threading.Lock()


def predict(blocks: list[dict], clothing: str | None, acclimatized: bool, body: dict | None = None) -> dict | None:
    """blocks: [{minutes, ta, tr, rh, v, m_w}] oldest first. None when ISO 7933 does not apply (impermeable clothing) or
    there is nothing to simulate."""
    from pythermalcomfort.models import phs
    clo = CLO.get(clothing or 'work_clothes')
    blocks = [b for b in blocks if b.get('minutes') and all(np.isfinite(b[k]) for k in ('ta', 'tr', 'rh', 'v', 'm_w'))]
    if clo is None or not blocks:
        return None
    area = bsa(body)
    state, core = {}, 36.8

    def run(b, minutes, st):
        with _PHS_LOCK:  # pythermalcomfort's phs runs on numba's parallel pool, which aborts the whole engine when two
            return phs(tdb=b['ta'], tr=max(b['tr'], b['ta']), v=max(b['v'], 0.1), rh=b['rh'], met=b['m_w'] / (58.15 * area), clo=clo,
                   posture='standing', round_output=False, duration=int(minutes), limit_inputs=False,
                       acclimatized=100 if acclimatized else 0, **st)  # requests call it at once

    keys = ('t_sk', 't_cr', 't_re', 't_cr_eq', 't_sk_t_cr_wg', 'sweat_rate_watt', 'evap_load_wm2_min')
    for b in blocks:
        r = run(b, b['minutes'], state)
        state = {k: getattr(r, k) for k in keys}
        core = float(r.t_re)
    def time_to_limit(b):  # carry on as in block b, 5 min at a time (the library's own duration limit ignores the
        st, t = dict(state), 0  # state a chained run starts from)
        while t < AHEAD_MIN:
            r = run(b, STEP_MIN, st)
            st, t = {k: getattr(r, k) for k in keys}, t + STEP_MIN
            if float(r.t_re) >= LIMIT_C:
                return t
        return None

    left = 0 if core >= LIMIT_C else time_to_limit(blocks[-1])
    # resting now: how long the next work period may last before the limit, if the worker goes back to the last work
    work = [b for b in blocks if b.get('work', 1) >= 0.5]
    back = time_to_limit(work[-1]) if work and blocks[-1].get('work', 1) < 0.5 else None
    return {'coreC': round(core, 2), 'minutesTo38': left, 'backToWorkMinutesTo38': back, 'clo': clo}
