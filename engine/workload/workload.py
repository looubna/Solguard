"""Physical workload from activity and measured intensity: transparent rules (rules.yaml), never a black box.

Activity (predicted probabilities) x intensity (measured) -> metabolic rate in MET for each activity, mixed by the
activity probabilities -> a distribution over the ACGIH classes and a metabolic range in W. Values are heuristic
estimates (ISO 8996 level 2 style), reported with their uncertainty; heart rate (Agent 3) outranks them.
"""
import functools
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import norm

RULES = Path(__file__).with_name('rules.yaml')
CLASSES = ['rest', 'light', 'moderate', 'heavy', 'very_heavy']


@functools.lru_cache(maxsize=4)
def rules(path: str = str(RULES)) -> dict:
    return yaml.safe_load(Path(path).read_text())


def acsm_walking_met(speed_mps: float, grade: float = 0.0) -> float:
    """ACSM walking equation (valid ~50-100 m/min): VO2 = 3.5 + 0.1 v + 1.8 v grade (ml/kg/min), MET = VO2 / 3.5."""
    v = 60.0 * max(speed_mps, 0.0)
    return (3.5 + 0.1 * v + 1.8 * v * grade) / 3.5


def _scale(x, lo, hi):
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0)) if x is not None and np.isfinite(x) else None


def intensity_position(it: dict, r: dict) -> float:
    """Where in an activity's MET range the measured movement puts the worker (0 bottom ... 1 top); 0.5 if unknown."""
    cfg = r['intensity']
    parts = {'motion_energy': _scale(it.get('motion_energy'), *cfg['motion_energy_ref']),
             'repetition': _scale(it.get('repetition_per_min'), *cfg['repetition_ref']),
             'trunk_flexion': _scale(it.get('trunk_flexion_pct'), 0, 100)}
    w = {k: cfg['weights'][k] for k, v in parts.items() if v is not None}
    return sum(parts[k] * w[k] for k in w) / sum(w.values()) if w else 0.5


def activity_met(activity: str, it: dict, r: dict) -> tuple[float, float, float]:
    """(estimate, low, high) MET for one activity given measured intensity."""
    a = r['activities'][activity]
    lo, hi = a['met']
    sp = it.get('speed_mps')
    if a.get('speed_equation') == 'acsm_walking' and sp is not None and np.isfinite(sp):
        est = float(np.clip(acsm_walking_met(it['speed_mps'], it.get('grade', 0.0)), lo, hi))
    else:
        est = lo + intensity_position(it, r) * (hi - lo)
        if not np.isfinite(est):
            est = (lo + hi) / 2
        if it.get('carrying_detected') and activity == 'walk':  # walking with a load: at least light carrying
            est = max(est, r['activities']['carry']['met'][0])
    floor = r['intensity']['posture_floor']
    tf = it.get('trunk_flexion_pct')
    if tf is not None and np.isfinite(tf) and tf >= floor['trunk_flexion_pct']:
        est = max(est, min(floor['met'], hi))
    return est, lo, hi


def class_edges(r: dict) -> np.ndarray:
    v = np.array([r['classes'][c] for c in CLASSES], float)
    return (v[:-1] + v[1:]) / 2  # W


def class_from_watts(m_w: float, r: dict | None = None) -> str:
    """The ACGIH class an effort in W (70 kg reference worker) falls in (edges halfway between the typical rates)."""
    return CLASSES[int(np.searchsorted(class_edges(r or rules()), m_w))]


def estimate(activity_probs: dict, it: dict, confidence: float = 1.0, mass_kg: float | None = None, r: dict | None = None) -> dict:
    """Workload class probabilities and metabolic range for a window.

    activity_probs: {activity: p} (from the classifier; need not sum to 1); it: intensity metrics; confidence 0..1."""
    r = r or rules()
    probs = {a: p for a, p in activity_probs.items() if a in r['activities'] and p > 0}
    if not probs:
        return {'class': None, 'class_probs': None, 'metabolic_w': None, 'met': None, 'kind': 'heuristic', 'method': 'none'}
    tot = sum(probs.values())
    w_per_met = r['w_per_met_per_kg'] * r['reference_mass_kg']  # classes are defined for the 70 kg reference worker
    edges = class_edges(r)
    cls = np.zeros(len(CLASSES))
    mets = []
    unc = r['uncertainty']
    for a, p in probs.items():
        est, lo, hi = activity_met(a, it, r)
        sd = unc['base_sd_frac'] * (hi - lo) + (1 - float(np.clip(confidence, 0, 1))) * unc['low_quality_sd_met']
        cdf = norm.cdf(edges / w_per_met, loc=est, scale=max(sd, 1e-3))
        cls += (p / tot) * np.diff(np.concatenate([[0.0], cdf, [1.0]]))
        mets.append((p / tot, est, sd))
    mean = sum(p * e for p, e, _ in mets)
    var = sum(p * (s ** 2 + (e - mean) ** 2) for p, e, s in mets)
    lo_w, hi_w = (mean - np.sqrt(var)) * w_per_met, (mean + np.sqrt(var)) * w_per_met
    out = {'class': CLASSES[int(np.argmax(cls))], 'class_probs': {c: round(float(x), 3) for c, x in zip(CLASSES, cls)},
           'met': round(float(mean), 2), 'metabolic_w': [round(float(max(lo_w, 0))), round(float(hi_w))],
           'method': 'Compendium-2024 + ISO 8996 L2 + ACSM walking', 'rules': r['version'], 'kind': 'heuristic'}
    if mass_kg:  # this worker's own metabolic rate (W) scales with body mass; the class stays on the reference scale
        out['metabolic_w_person'] = [round(float(max(mean - np.sqrt(var), 0) * r['w_per_met_per_kg'] * mass_kg)),
                                     round(float((mean + np.sqrt(var)) * r['w_per_met_per_kg'] * mass_kg))]
    return out


# The dashboard's register field used the same words; map them for the fallback and the UI
REGISTER = {'light': 'light', 'moderate': 'moderate', 'heavy': 'heavy', 'very heavy': 'very_heavy'}
NIOSH_WORKLOAD = {'rest': 'easy', 'light': 'easy', 'moderate': 'moderate', 'heavy': 'hard', 'very_heavy': 'hard'}
