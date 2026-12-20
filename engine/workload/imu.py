"""Optional wrist/body IMU branch: activity from accelerometer + gyroscope windows, movement intensity, and binding
a camera track to a consenting worker's device by matching their motion (identity without faces).

Training/benchmark data: VTT-ConIoT (Mäkelä et al. 2021, CC BY 4.0): 13 workers, 16 construction tasks, IMUs on
the trousers (hip), back and hand at 100 Hz. A wrist band is closest to the "hand" sensor.
Fusion with the camera is late and confidence-weighted (Gong et al. 2025: vision + acceleration 96.4 % AP vs 86.7 %
vision only, as reported by Chen et al. 2026).
"""
from pathlib import Path

import numpy as np
import pandas as pd

VTT = Path(__file__).resolve().parents[1] / 'data' / 'workload' / 'datasets' / 'vtt' / 'VTT_ConIot_Dataset'
SENSORS = ('hand', 'back', 'trousers')
IMU_HZ = 100


def load_vtt_imu(user: int, task: int) -> pd.DataFrame | None:
    p = VTT / 'VTT-ConIot-IMU-Data' / f'activity_{task}_user_{user}_combined.csv'
    return pd.read_csv(p) if p.exists() else None


def _feat(x: np.ndarray, hz: float) -> list[float]:
    x = x[np.isfinite(x)]
    if len(x) < 4:
        return [np.nan] * 8
    f = np.abs(np.fft.rfft(x - x.mean()))
    freqs = np.fft.rfftfreq(len(x), 1 / hz)
    band = (freqs > 0.3) & (freqs < 8)
    dom = float(freqs[band][np.argmax(f[band])]) if band.any() else 0.0
    return [x.mean(), x.std(), *np.percentile(x, [10, 50, 90]), np.abs(np.diff(x)).mean() * hz, dom,
            float((f[band] ** 2).sum() / max((f ** 2).sum(), 1e-9)) if band.any() else 0.0]


def window_features(df: pd.DataFrame, start: int, n: int, sensors=SENSORS, hz: float = IMU_HZ) -> np.ndarray:
    """Features of one window [start, start+n) samples: per sensor, total acceleration and angular speed plus each
    accelerometer axis (orientation carries posture: kneeling, arms up)."""
    out = []
    for s in sensors:
        w = df.iloc[start:start + n]
        for col in ('tot_g', 'tot_dps', 'Ax_g', 'Ay_g', 'Az_g'):
            out += _feat(w[f'{s}_{col}'].to_numpy(float), hz)
    return np.array(out, np.float32)


def feature_names(sensors=SENSORS) -> list[str]:
    stats = ['mean', 'sd', 'p10', 'p50', 'p90', 'jerk', 'dom_hz', 'band_power']
    return [f'{s}_{c}_{k}' for s in sensors for c in ('tot_g', 'tot_dps', 'Ax_g', 'Ay_g', 'Az_g') for k in stats]


def enmo(acc_g: np.ndarray) -> float:
    """Euclidean norm minus one (g), floored at 0: the standard accelerometer intensity measure."""
    return float(np.mean(np.clip(np.linalg.norm(acc_g, axis=1) - 1.0, 0, None)))


def match_score(imu_acc_mag: np.ndarray, imu_hz: float, track_wrist_xy: np.ndarray, video_hz: float,
                max_lag_s: float = 3.0) -> tuple[float, float]:
    """How well a device's motion matches a camera track's wrist motion: the best correlation (and its lag in s)
    between the IMU acceleration magnitude and the wrist's image acceleration magnitude, both resampled to video_hz
    and band-passed to movement frequencies. Used to bind tracks to consenting workers' bands."""
    if len(track_wrist_xy) < video_hz * 4:
        return 0.0, 0.0
    # IMU -> video rate
    t_imu = np.arange(len(imu_acc_mag)) / imu_hz
    t_vid = np.arange(len(track_wrist_xy)) / video_hz
    a = np.interp(t_vid, t_imu, imu_acc_mag, left=np.nan, right=np.nan)
    xy = pd.DataFrame(track_wrist_xy).interpolate(limit_direction='both').to_numpy()
    v = np.gradient(xy, axis=0) * video_hz
    acc = np.linalg.norm(np.gradient(v, axis=0) * video_hz, axis=1)

    def norm(x):
        x = pd.Series(x).interpolate(limit_direction='both').to_numpy()
        x = x - pd.Series(x).rolling(int(video_hz * 2), center=True, min_periods=1).mean().to_numpy()  # drop drift
        return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-9)
    a, acc = norm(a), norm(acc)
    best, best_lag = -1.0, 0.0
    L = int(max_lag_s * video_hz)
    for lag in range(-L, L + 1):
        if lag >= 0:
            x, y = a[lag:], acc[:len(acc) - lag]
        else:
            x, y = a[:lag], acc[-lag:]
        m = min(len(x), len(y))
        if m < video_hz * 3:
            continue
        x, y = x[:m], y[:m]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < video_hz * 3:
            continue
        c = float(np.corrcoef(x[ok], y[ok])[0, 1])
        if c > best:
            best, best_lag = c, lag / video_hz
    return best, best_lag


def fuse(p_cam: dict | None, c_cam: float, p_imu: dict | None, c_imu: float) -> tuple[dict, str]:
    """Late fusion of activity probabilities weighted by each source's confidence; either may be missing."""
    if not p_imu or c_imu <= 0:
        return p_cam or {}, 'cctv'
    if not p_cam or c_cam <= 0:
        return p_imu, 'imu'
    keys = set(p_cam) | set(p_imu)
    w = c_cam + c_imu
    out = {k: (c_cam * p_cam.get(k, 0) + c_imu * p_imu.get(k, 0)) / w for k in keys}
    s = sum(out.values())
    return {k: round(v / s, 3) for k, v in out.items()}, 'fused'
