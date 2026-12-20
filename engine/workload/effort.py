"""Effort (metabolic rate M, W) of one worker per minute, from the camera, the pose model and the wristband IMU.

One method per minute, the first that applies (docs/agents/effort-tests-and-benchmark.md, section 8):
  1 pose + speed model   walking-type work seen side-on: hip and knee angles + camera speed + body (XGBoost trained
                         on Slade et al. 2021, MIT use agreement; tested on new people, energy_camera.py)
  2 Pandolf 1977         walking / carrying: camera speed + slope from the terrain model + body mass (+ load if known)
  3 Garg 1978            lifting / lowering: standing-bent posture + energy per lift x lifts per minute (heights from
                         the pose model; load term only when known)
  4 activity table       other work (shovelling, hand tools, ...): 2024 Compendium range placed by measured movement
  5 wristband IMU model  when the camera cannot see the worker (XGBoost trained on WEEE, CC BY 4.0)
  6 register             the register's intensity -> typical rate, marked assumed
When the activity is uncertain, M is the activity-probability-weighted mix of the per-activity values.
No load weight is ever assumed: a formula's load term is used only when the load is known.
"""
import functools
import json
from pathlib import Path

import numpy as np

from heatsim import clock

MODELS = Path(__file__).with_name('effort_models')
CAM_HZ = 10.0
KCAL_MIN_TO_W = 69.78
W_PER_MET_KG = 1.163
WALK_KINDS = {'walk', 'carry'}
SIDE_ON_MAX = 0.45      # shoulder width / torso length below this: the camera sees the body from the side
MIN_POSE_CONF = 0.5     # pose quality needed for the pose + speed model
MIN_VIEW_CONF = 0.3     # camera view confidence (Agent 1 quality: visibility x keypoints x size) below this: poor view,
POOR_VIEW_SD_X = 1.5    # body pose is not used for effort and the error of M is widened by this factor
MAX_WALK_SPEED = 2.5    # m/s: faster is not walking on a site (a tracking jump or a calibration error)
REL_SD = {'pose_speed_model': 0.10, 'pandolf': 0.13, 'garg': 0.20, 'activity_table': 0.20, 'wrist_model': 0.38,
          'register': 0.30}  # typical error of each method (tests and literature; table/garg: ISO 8996 level 2)


# ---------------------------------------------------------------- gait features (shared by training and live use)

def _smooth(a: np.ndarray, hz: float) -> np.ndarray:
    """Low-pass 3 Hz (2nd-order Butterworth, both directions): pose jitter is frame-to-frame, gait is below 3 Hz."""
    from scipy.signal import butter, filtfilt
    if len(a) < 12:
        return a
    b, c = butter(2, min(3.0 / (hz / 2), 0.99))
    return filtfilt(b, c, a, axis=0)


def _cadence(sig: np.ndarray, hz: float) -> float:
    s = sig - sig.mean()
    f = np.fft.rfftfreq(len(s), 1 / hz)
    p = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
    band = (f >= 0.3) & (f <= 4.0)
    return float(60 * f[band][np.argmax(p[band])]) if band.any() and p[band].max() > 0 else 0.0


def gait_features(hip_deg: np.ndarray, knee_deg: np.ndarray, hz: float = CAM_HZ) -> dict | None:
    """Hip and knee flexion (degrees, unsigned as a camera measures them) over one window -> features."""
    ang = np.c_[hip_deg, knee_deg].astype(float)
    ok = np.isfinite(ang).all(1)
    if ok.sum() < max(10, 0.6 * len(ang)):
        return None
    idx = np.arange(len(ang))
    ang = np.c_[np.interp(idx, idx[ok], ang[ok, 0]), np.interp(idx, idx[ok], ang[ok, 1])]
    ang = _smooth(ang, hz)
    out = {}
    for j, name in enumerate(('hip', 'knee')):
        a = ang[:, j]
        v = np.gradient(a) * hz
        out[f'{name}_mean'] = float(a.mean())
        out[f'{name}_rom'] = float(np.percentile(a, 95) - np.percentile(a, 5))
        out[f'{name}_sd'] = float(a.std())
        out[f'{name}_vel_rms'] = float(np.sqrt((v ** 2).mean()))
    out['cadence'] = _cadence(ang[:, 1], hz)
    return out


GAIT = [f'{j}_{k}' for j in ('hip', 'knee') for k in ('mean', 'rom', 'sd', 'vel_rms')] + ['cadence']
POSE_SPEED_INPUTS = GAIT + ['speed_mps', 'mass', 'height']


def camera_leg_angles(kp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(T, 17, 3) COCO keypoints -> unsigned hip flexion, knee flexion (deg, the better-seen leg each frame) and the
    side-on ratio (shoulder width / torso length; small = seen from the side)."""
    from .features import J, _angle
    P = kp[..., :2]
    c = kp[..., 2]
    sho = (P[:, J['l_sho']] + P[:, J['r_sho']]) / 2
    out = []
    for s in ('l', 'r'):
        hip = 180 - _angle(sho, P[:, J[f'{s}_hip']], P[:, J[f'{s}_knee']])
        knee = 180 - _angle(P[:, J[f'{s}_hip']], P[:, J[f'{s}_knee']], P[:, J[f'{s}_ank']])
        conf = np.nanmin(c[:, [J[f'{s}_hip'], J[f'{s}_knee'], J[f'{s}_ank']]], axis=1)
        out.append((hip, knee, np.nan_to_num(conf)))
    use_l = out[0][2] >= out[1][2]
    hip = np.where(use_l, out[0][0], out[1][0])
    knee = np.where(use_l, out[0][1], out[1][1])
    hipc = (P[:, J['l_hip']] + P[:, J['r_hip']]) / 2
    torso = np.linalg.norm(sho - hipc, axis=1)
    width = np.linalg.norm(P[:, J['l_sho']] - P[:, J['r_sho']], axis=1)
    return hip, knee, width / (torso + 1e-9)


# ---------------------------------------------------------------- formulas

def pandolf(mass: float, load: float, speed: float, grade_pct: float = 0.0, eta: float = 1.0) -> float:
    """Pandolf, Givoni & Goldman 1977 (W). Downhill counts as level (the equation is for level and uphill walking)."""
    g = max(grade_pct, 0.0)
    L = max(load, 0.0)
    return float(1.5 * mass + 2.0 * (mass + L) * (L / mass) ** 2 + eta * (mass + L) * (1.5 * speed ** 2 + 0.35 * speed * g))


def garg_lift(mass: float, lifts_per_min: float, h1: float, h2: float, load: float | None = None, male: bool = True) -> float:
    """Garg, Chaffin & Herrin 1978 (elements as reprinted in NASA TM 19880005485, Table 2), W:
    standing bent posture 0.028 BW kcal/min + stoop lifts 0.01 {0.325 BW (0.81 - H1) + [1.41 L + 0.76 S L] (H2 - H1)}
    kcal each. The load term is used only when the load is known."""
    h1, h2 = float(np.clip(h1, 0.0, 0.81)), float(np.clip(h2, 0.0, 2.0))
    per = 0.325 * mass * (0.81 - h1)
    if load:
        per += (1.41 * load + 0.76 * (1.0 if male else 0.0) * load) * max(h2 - h1, 0.0)
    return float((0.028 * mass + lifts_per_min * 0.01 * per) * KCAL_MIN_TO_W)


# ---------------------------------------------------------------- trained models

@functools.lru_cache(maxsize=4)
def _model(name: str):
    p = MODELS / f'{name}.json'
    if not p.exists():
        return None
    from xgboost import XGBRegressor
    m = XGBRegressor()
    m.load_model(str(p))
    card = json.loads((MODELS / f'{name}.card.json').read_text())
    return m, card


def model_card(name: str) -> dict | None:
    m = _model(name)
    return m[1] if m else None


def predict(name: str, row: dict) -> float | None:
    m = _model(name)
    if m is None:
        return None
    model, card = m
    x = [[row.get(k, np.nan) if row.get(k) is not None else np.nan for k in card['inputs']]]
    return float(model.predict(np.array(x, float))[0])


WRIST_INPUTS = ['enmo', 'mag_sd', 'mag_p10', 'mag_p90', 'sd_x', 'sd_y', 'sd_z', 'cadence', 'cadence_power',
                'age', 'male', 'weight', 'height']


# ---------------------------------------------------------------- one minute

def per_activity(activity: str, it: dict, body: dict, gait: dict | None, slope_pct: float | None, rules: dict,
                 load_kg: float | None = None) -> tuple[float, str, list[str]]:
    """M (W) for one activity in one minute, the method used, and what was assumed or missing."""
    from .workload import activity_met
    mass = body.get('mass') or 70.0
    notes = [] if body.get('mass') else ['body mass 70 kg (not registered)']
    speed = it.get('speed_mps')
    if speed is not None and np.isfinite(speed) and speed > MAX_WALK_SPEED:
        notes.append(f'camera speed {speed:.1f} m/s not plausible (not used)')
        speed = None
    if activity in WALK_KINDS and speed is not None and np.isfinite(speed):
        if gait is not None and _model('pose_speed') is not None and load_kg is None and activity == 'walk':
            m = predict('pose_speed', {**gait, 'speed_mps': speed, 'mass': mass, 'height': body.get('height') or 1.72})
            if m is not None:
                # the model learned level walking: uphill adds Pandolf's grade term eta (W + L) 0.35 V G
                if slope_pct is not None and np.isfinite(slope_pct) and slope_pct > 0:
                    m += mass * 0.35 * speed * slope_pct
                elif slope_pct is None:
                    notes.append('slope unknown (level assumed)')
                return max(m, 1.5 * mass), 'pose_speed_model', notes
        g = slope_pct if slope_pct is not None and np.isfinite(slope_pct) else 0.0
        if slope_pct is None:
            notes.append('slope unknown (level assumed)')
        if activity == 'carry' and load_kg is None:
            notes.append('load not known (load term not used)')
        return pandolf(mass, load_kg or 0.0, speed, g), 'pandolf', notes
    if activity == 'lift_lower' and it.get('lift_h1_m') is not None and it.get('repetition_per_min'):
        if load_kg is None:
            notes.append('load not known (load term not used)')
        return garg_lift(mass, it['repetition_per_min'], it['lift_h1_m'], it.get('lift_h2_m') or 0.81, load_kg,
                         body.get('sex') != 'F'), 'garg', notes
    est, lo, hi = activity_met(activity, it, rules)
    return est * W_PER_MET_KG * mass, 'activity_table', notes


def minute(activity_probs: dict, it: dict, body: dict, gait: dict | None = None, slope_pct: float | None = None,
           side_on: float | None = None, pose_conf: float | None = None, load_kg: float | None = None,
           view_conf: float | None = None) -> dict:
    """Effort for one minute of camera data: mixed over the activity probabilities.
    view_conf below MIN_VIEW_CONF (poor view): no pose-based input (gait model, lift heights); M from the activity and
    the ground speed only (the box, not the pose), with a wider error."""
    from .workload import rules as load_rules
    r = load_rules()
    poor = view_conf is not None and view_conf < MIN_VIEW_CONF
    if poor:
        gait = None
        it = {k: v for k, v in it.items() if k not in ('lift_h1_m', 'lift_h2_m')}
    if gait is not None and not (side_on is not None and side_on <= SIDE_ON_MAX and (pose_conf or 0) >= MIN_POSE_CONF):
        gait = None  # the trained model learned sagittal angles: only seen from the side, with good keypoints
    probs = {a: p for a, p in activity_probs.items() if a in r['activities'] and p > 0}
    if not probs:
        return {'metabolic_w': None, 'sd_w': None, 'method': 'none', 'notes': []}
    tot = sum(probs.values())
    parts, notes, methods = [], set(), {}
    for a, p in probs.items():
        m, how, nt = per_activity(a, it, body, gait, slope_pct, r, load_kg)
        parts.append((p / tot, m, REL_SD[how] * m))
        notes.update(nt)
        methods[how] = methods.get(how, 0) + p / tot
    mean = sum(w * m for w, m, _ in parts)
    var = sum(w * (s ** 2 + (m - mean) ** 2) for w, m, s in parts)
    main = max(methods, key=methods.get)
    sd = float(np.sqrt(var))
    if poor:
        sd *= POOR_VIEW_SD_X
        notes.add('poor camera view (pose not used, wider range)')
    return {'metabolic_w': round(mean), 'sd_w': round(sd), 'method': main, 'poor_view': poor,
            'methods': {k: round(v, 2) for k, v in methods.items()}, 'slope_pct': None if slope_pct is None else round(slope_pct, 1),
            'notes': sorted(notes)}


def wrist_minute(feat: dict, body: dict) -> dict | None:
    """Effort from the wristband IMU alone (camera cannot see the worker)."""
    if _model('wrist') is None or any(feat.get(k) is None or not np.isfinite(feat[k]) for k in WRIST_INPUTS[:9]):
        return None  # the model was trained with all nine movement features; partial inputs give unreliable values
    row = {**feat, 'age': body.get('age') or 35, 'male': 0.0 if body.get('sex') == 'F' else 1.0,
           'weight': body.get('mass') or 70.0, 'height': (body.get('height') or 1.72) * 100}
    m = predict('wrist', row)
    if m is None:
        return None
    notes = [] if body.get('mass') else ['body mass 70 kg (not registered)']
    return {'metabolic_w': round(m), 'sd_w': round(REL_SD['wrist_model'] * m), 'method': 'wrist_model', 'notes': notes}


def register_minute(intensity_class: str | None, body: dict) -> dict:
    from central.engine import ACGIH_W
    w = ACGIH_W.get(intensity_class or 'moderate', 300)
    if body.get('mass'):
        w = w * body['mass'] / 70.0
    return {'metabolic_w': round(w), 'sd_w': round(REL_SD['register'] * w), 'method': 'register',
            'notes': ['typical rate of the register intensity' if intensity_class else 'no data: moderate work assumed']}


def body_from_register(m: dict | None) -> dict:
    """The worker register's entry -> the body values the methods use (mass kg, height m, sex, age)."""
    import datetime as dt
    m = m or {}
    return {'mass': m.get('weightKg'), 'height': (m['heightCm'] / 100) if m.get('heightCm') else None, 'sex': m.get('sex'),
            'age': (clock.today().year - m['birthYear']) if m.get('birthYear') else None}


def from_inputs(activity_probs: dict, it: dict, e_in: dict, body: dict, view_conf: float | None = None) -> dict:
    """One minute from Agent 1's activity probabilities, intensity and effort inputs, for this worker's body."""
    h = body.get('height') or 1.72
    it2 = dict(it)
    if e_in.get('lift_h1_bh') is not None:
        it2['lift_h1_m'] = max(e_in['lift_h1_bh'], 0.0) * h
        it2['lift_h2_m'] = max(e_in.get('lift_h2_bh') or 0.0, 0.0) * h
    vc = e_in.get('view_conf', view_conf)
    return minute(activity_probs, it2, body, e_in.get('gait'), e_in.get('slope_pct'), e_in.get('side_on'), e_in.get('pose_conf'),
                  view_conf=vc)


def from_message(msg: dict, body: dict) -> dict | None:
    """Effort for one Agent 1 message (None for messages written before effort inputs existed)."""
    e = msg.get('effort')
    if not e:
        return None
    return from_inputs(msg['activity'].get('probs') or {}, msg.get('intensity') or {}, e.get('inputs') or {}, body,
                       view_conf=(msg.get('quality') or {}).get('confidence'))  # messages written before view_conf existed


# wristband movement columns (per-minute summaries the band sends; names as in the WEEE features)
WRIST_COLS = {'acc_enmo': 'enmo', 'acc_mag_sd': 'mag_sd', 'acc_p10': 'mag_p10', 'acc_p90': 'mag_p90', 'acc_sd_x': 'sd_x',
              'acc_sd_y': 'sd_y', 'acc_sd_z': 'sd_z', 'acc_cadence': 'cadence', 'acc_cadence_power': 'cadence_power'}
