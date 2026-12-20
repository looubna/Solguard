"""Shared parts of the digital-twin validation: thresholds, verdict rules, run records, raster sampling, CRS handling.

Verdicts are deterministic. Each test gives a list of rule results; a rule result is PASS, FAIL or INCONCLUSIVE with
the numbers it used. The test verdict: FAIL if any rule fails, else INCONCLUSIVE if any rule is inconclusive, else PASS.
Missing or unreliable reference data is INCONCLUSIVE, never PASS.
"""
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import numpy as np

# Thresholds (all configurable per run / site; documented in RULES). None = not set yet: the rule is INCONCLUSIVE.
# Approved by the user on 19 Nov 2026: B1 >= 4 check points (5 control + 5 check recommended), vertical unset; B2 90 % within
# 0.5 m and DSM fit within 0.5 m; B3 position 1.0 m, orientation 1.0 deg, coverage 30 %, spread 0.10, B3-R active;
# B4 kappa < 0.80 -> INCONCLUSIVE, accuracy after corrections >= 80 %.
APPROVED = {'date': '2026-11-19', 'by': 'user (chat approval)',
            'pending': {'b1.v_rmse_m': 'vertical threshold: waits for a field-based requirement'}}
DEFAULTS = {
    'b1': {'h_rmse_gsd_factor': 3.0,          # horizontal RMSE <= 3 x GSD (proposed target)
           'v_rmse_m': None,                  # vertical: pending field requirements (not invented)
           'min_check_points': 4,             # proposed minimum of independent check points
           'search_radius_m': 3.0,            # where to look for a target around its surveyed position
           'gsd_m': None},                    # None: the orthophoto's own pixel size
    'b2': {'tolerance_m': 0.5,                # |height error| <= 0.5 m (proposed)
           'min_share_within': 0.9,           # share of objects within tolerance (proposed)
           'min_objects': 10,
           'top_percentile': 95.0,            # object top = this percentile of the DSM inside its footprint
           'alignment_bias_m': 0.15,          # DSM - DTM on bare ground must stay within this (median)
           'dtm_step_m': 0.3,                 # DTM under an object vs around it: larger = ground misclassified
           'min_valid_share': 0.5,            # share of valid DSM pixels in a footprint (else occluded / no data)
           'max_shift_m': 0.5,                # DSM vs surveyed footprints, horizontal (proposed)
           'max_edge_m': 1.0},                # explanation only: wider object edges = smoothed by interpolation
    'b3': {'median_m': 0.5, 'max_m': 1.0,     # ground-mark position errors (proposed)
           'min_marks': 10,
           'min_image_coverage': 0.30,        # convex hull of the marks / image area: below, distortion is not tested
           'pose_position_m': 1.0,            # recovered camera position vs surveyed (proposed, configurable)
           'pose_angle_deg': 1.0,             # recovered orientation vs orientation solved from the marks (proposed)
           'min_spread': 0.10,                # smallest / largest spread of the marks: below = (nearly) on one line
           'reprojection_rule': True},        # B3-R approved 19 Nov 2026
    'b4': {'min_accuracy': 0.80,              # after corrections (proposed target)
           'min_kappa': 0.80,                 # inter-annotator agreement (proposed target)
           'n_points': 100, 'seed': 20261118},
}

RULES = {
    'B1-H1': 'enough independent check points (>= min_check_points) found in the orthophoto, else INCONCLUSIVE',
    'B1-H2': 'horizontal RMSE of the check points <= h_rmse_gsd_factor x GSD, else FAIL',
    'B1-V0': 'vertical datums of survey and DSM known and equal (or a geoid separation given), else INCONCLUSIVE',
    'B1-V1': 'a vertical threshold is set (v_rmse_m), else INCONCLUSIVE (pending field requirements)',
    'B1-V2': 'vertical RMSE of the check points <= v_rmse_m, else FAIL',
    'B1-I1': 'inputs consistent: no point both control and check; check points not used in the reconstruction; '
             'coordinates inside the product; known CRS and units (else the run is refused)',
    'B2-N': 'at least min_objects objects with valid DSM/DTM data, else INCONCLUSIVE',
    'B2-A': '|median DSM - DTM on bare ground around the objects| <= alignment_bias_m, else FAIL',
    'B2-H': 'horizontal fit: the DSM matches the surveyed footprints best within max_shift_m of where it is, else FAIL',
    'B2-T': 'share of objects with |height error| <= tolerance_m >= min_share_within, else FAIL',
    'B3-N': 'at least min_marks surveyed marks seen and clicked, else INCONCLUSIVE',
    'B3-C': 'the marks cover >= min_image_coverage of the image (convex hull) and are not on one line (spread >= min_spread), '
            'else INCONCLUSIVE',
    'B3-G': 'median ground-mark error <= median_m and maximum <= max_m, else FAIL',
    'B3-P': 'camera position within pose_position_m of the surveyed position and orientation within pose_angle_deg '
            'of the orientation solved from the marks, else FAIL (INCONCLUSIVE if no surveyed camera position)',
    'B3-R': 'median reprojection <= f x tan(pose_angle_deg) pixels and every mark\'s '
            'reprojection converted to the ground (pixels x metres per pixel there) <= max_m, else FAIL',
    'B4-N': 'n_points sample points labelled by both annotators, every disagreement resolved, else INCONCLUSIVE',
    'B4-K': "Cohen's kappa between the annotators >= min_kappa, else INCONCLUSIVE (reference unreliable); copied "
            'annotation files (same labels and time stamps) are INCONCLUSIVE',
    'B4-A': 'model accuracy after the user corrections >= min_accuracy against the resolved labels, else FAIL',
}


def rule(rid: str, status: str, why: str, **numbers) -> dict:
    assert status in ('PASS', 'FAIL', 'INCONCLUSIVE')
    return {'rule': rid, 'text': RULES[rid], 'status': status, 'why': why, 'numbers': numbers}


def verdict(rules: list[dict]) -> str:
    s = [r['status'] for r in rules]
    return 'FAIL' if 'FAIL' in s else 'INCONCLUSIVE' if ('INCONCLUSIVE' in s or not s) else 'PASS'


def config(test: str, overrides: dict | None = None) -> dict:
    c = dict(DEFAULTS[test])
    for k, v in (overrides or {}).items():
        if k not in c:
            raise ValueError(f'unknown {test} setting: {k}')
        c[k] = v
    return c


def software_version() -> dict:
    """No git in this project: a fingerprint of the validation code and the production modules it reads."""
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / 'twinval').glob('*.py')) + [root / 'heatsim' / 'materials.py', root / 'workload' / 'camreg.py']
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + f.read_bytes())
    return {'twinvalSha256': h.hexdigest()[:16], 'files': [str(f.relative_to(root)) for f in files]}


def run_record(test: str, dataset: dict, cfg: dict, rules: list[dict], metrics: dict, measurements: list[dict],
               warnings: list[str] | None = None, errors: list[str] | None = None) -> dict:
    """Everything needed to understand and repeat a validation run."""
    kind = dataset.get('validation_type')
    if kind not in ('synthetic', 'real-world'):
        raise ValueError("dataset.validation_type must be 'synthetic' or 'real-world'")
    v = verdict(rules) if not errors else 'INCONCLUSIVE'
    return {'test': test, 'at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
            'dataset': dataset, 'validationType': kind,
            'label': ('SYNTHETIC software validation: not a measurement of real-world accuracy' if kind == 'synthetic'
                      else 'real-world validation'),
            'software': software_version(), 'config': cfg, 'rules': rules, 'verdict': v, 'metrics': metrics,
            'measurements': measurements, 'warnings': warnings or [], 'errors': errors or []}


def save_run(run: dict, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"{run['test']}_{run['at'].replace(':', '').replace('-', '')}.json"
    f.write_text(json.dumps(run, indent=1, default=float))
    return f


def stats(x: list[float]) -> dict:
    a = np.asarray([v for v in x if v is not None and math.isfinite(v)], float)
    if not len(a):
        return {'n': 0}
    return {'n': int(len(a)), 'mean': round(float(a.mean()), 4), 'rmse': round(float(np.sqrt((a ** 2).mean())), 4),
            'median': round(float(np.median(a)), 4), 'maxAbs': round(float(np.abs(a).max()), 4)}


# ---------------------------------------------------------------- rasters and coordinates

def sample(path: Path, xs, ys, band: int = 1, window: int = 0, how: str = 'median') -> np.ndarray:
    """Raster values at CRS coordinates; window > 0 takes the median (or a percentile 'p95') of the (2w+1)^2 pixels.
    NaN outside the raster or on nodata."""
    import rasterio
    out = np.full(len(xs), np.nan)
    with rasterio.open(path) as s:
        a = s.read(band, masked=True).astype(float).filled(np.nan)
        inv = ~s.transform
        for i, (x, y) in enumerate(zip(xs, ys)):
            c, r = inv * (x, y)
            r, c = int(math.floor(r)), int(math.floor(c))
            if not (0 <= r < a.shape[0] and 0 <= c < a.shape[1]):
                continue
            win = a[max(0, r - window):r + window + 1, max(0, c - window):c + window + 1]
            win = win[np.isfinite(win)]
            if len(win):
                out[i] = float(np.median(win)) if how == 'median' else float(np.percentile(win, float(how[1:])))
    return out


UNITS = {'m': 1.0, 'metre': 1.0, 'meter': 1.0, 'ft': 0.3048, 'us-ft': 1200 / 3937, 'cm': 0.01, 'mm': 0.001}


def to_metres(value: float, unit: str) -> float:
    if unit not in UNITS:
        from .messages import msg
        raise ValueError(msg('unknown_unit', unit=unit))
    return value * UNITS[unit]


def transformer(src_crs: str, dst_crs: str):
    from pyproj import CRS, Transformer
    return Transformer.from_crs(CRS.from_user_input(src_crs), CRS.from_user_input(dst_crs), always_xy=True)


def is_geographic(crs: str) -> bool:
    from pyproj import CRS
    return CRS.from_user_input(crs).is_geographic
