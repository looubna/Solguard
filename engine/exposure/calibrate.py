"""Agent 2's work/rest thresholds tuned on the site's own data: minutes the camera was sure of (confidence >= SURE_CONF)
are the labels (working or idle); the wristband's steps per minute and Agent 1's effort in watts on the same minutes are
what the thresholds cut. Each threshold is the cut that keeps working minutes called rest at or below MAX_WORK_AS_REST
(safety first) and, within that, calls the most idle minutes rest.

Only with enough labelled minutes (MIN_EACH of each); otherwise the sourced defaults stay (exposure/sensitivity.py).
The result is saved per site (exposure_calibration.json) and used by Agent 2 from then on.
"""
import numpy as np
import pandas as pd

SURE_CONF = 0.8
MIN_EACH = 120             # labelled working and idle minutes needed before a threshold is tuned
MAX_WORK_AS_REST = 0.01    # at most 1 % of the camera's sure working minutes may fall on the rest side of the cut
BOUNDS = {'ACTIVE_STEPS_PER_MIN': (5, 60), 'REST_MAX_W': (130.0, 320.0)}  # never tuned outside these


def _cut(work: np.ndarray, idle: np.ndarray, lo: float, hi: float) -> dict | None:
    """Rest when value <= cut. The highest cut with work-as-rest <= MAX_WORK_AS_REST, inside the bounds."""
    work, idle = work[np.isfinite(work)], idle[np.isfinite(idle)]
    if len(work) < MIN_EACH or len(idle) < MIN_EACH:
        return None
    best = None
    for c in np.unique(np.clip(np.concatenate([work, idle]), lo, hi)):
        war = float((work <= c).mean())
        if war <= MAX_WORK_AS_REST:
            best = {'cut': float(c), 'work_as_rest': round(war, 4), 'idle_as_rest': round(float((idle <= c).mean()), 4)}
    return best


def tune(minutes: pd.DataFrame) -> dict:
    """minutes: one row per worker-minute with activity, conf (camera), steps_rate, effort_w.
    -> {threshold: {cut, work_as_rest, idle_as_rest, n_work, n_idle} or {'kept': default, 'why': ...}}"""
    from exposure import agent as A
    sure = minutes[minutes['conf'] >= SURE_CONF]
    work, idle = sure[sure['activity'] != 'idle'], sure[sure['activity'] == 'idle']
    out = {}
    for name, col in (('ACTIVE_STEPS_PER_MIN', 'steps_rate'), ('REST_MAX_W', 'effort_w')):
        lo, hi = BOUNDS[name]
        r = _cut(work[col].to_numpy(float), idle[col].to_numpy(float), lo, hi) if col in sure else None
        n = {'n_work': int(work[col].notna().sum()) if col in sure else 0, 'n_idle': int(idle[col].notna().sum()) if col in sure else 0}
        out[name] = ({**r, **n} if r else
                     {'kept': getattr(A, name), 'why': f'fewer than {MIN_EACH} sure working and idle minutes', **n})
    return out


def thresholds(cal: dict | None) -> dict:
    """The tuned values to use (only the ones that were tuned)."""
    return {k: v['cut'] for k, v in (cal or {}).items() if isinstance(v, dict) and 'cut' in v}
