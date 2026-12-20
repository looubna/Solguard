"""SOLGUARD Test A2: ground-target GSD check, software validation on rendered photos (NOT a field test).

  cd engine && .venv/bin/python ../tools/a2/run_a2.py      -> docs/tests/A2/images/*.jpg (+ .truth.json), a2_results.json

Each case: SOLGUARD's planner (flight/planner.py) plans a mapping mission for the camera and gives the planned GSD and
height; render.py draws the photo of a 1 x 1 m checkerboard (4 x 4 squares) at the case's height and view; the check
(flight/gsdcheck.py) measures it. The oracle is the renderer's analytic ground truth, independent of both.
"""
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engine'))
sys.path.insert(0, str(Path(__file__).parent))
import render                                         # noqa: E402

from flight import drones, gsdcheck, planner          # noqa: E402

OUT = ROOT / 'docs' / 'tests' / 'A2'
IMG = OUT / 'images'
SITE = {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [[[55.16, 25.09], [55.162, 25.09], [55.162, 25.0915], [55.16, 25.0915], [55.16, 25.09]]]}}
TARGET = {'widthM': 1.0, 'heightM': 1.0, 'squares': [4, 4]}


def render_cam(drone: drones.Drone, width_px: int | None = None) -> dict:
    """The renderer's camera: the physical sensor + focal length when known, else a pinhole with the published
    field of view (pixel pitch 1 um, focal length from the FOV). Optional photo width (another resolution mode)."""
    c = drone.camera
    w = width_px or c.width_px
    h = round(c.height_px * w / c.width_px)
    if c.sensor_w_mm and c.focal_mm:
        return {'width_px': w, 'height_px': h, 'sensor_w_mm': c.sensor_w_mm, 'focal_mm': c.focal_mm}
    tw = math.tan(math.radians(c.diag_fov_deg) / 2) * c.width_px / math.hypot(c.width_px, c.height_px)
    pitch_mm = 0.001
    return {'width_px': w, 'height_px': h, 'sensor_w_mm': pitch_mm * w, 'focal_mm': pitch_mm * w / 2 / tw}


ONE_INCH = drones.custom('1-inch 20 MP survey camera', 5472, 3648, sensor_w_mm=13.2, focal_mm=8.8, mechanical=True, apps=('mavlink',))
CASES = [
    # id, drone, planned GSD cm, height factor, render options, photo meta, target elevation, note
    ('A2-01', ONE_INCH, 2.5, 1.00, {}, {}, None, 'photo at the planned height: 0 % expected'),
    ('A2-02', ONE_INCH, 2.5, 1.05, {}, {}, None, 'photo 5 % higher than planned: 5 % expected'),
    ('A2-03', ONE_INCH, 2.5, 1.10, {}, {}, None, 'photo 10 % higher: on the limit'),
    ('A2-04', ONE_INCH, 2.5, 1.20, {}, {}, None, 'photo 20 % higher: 20 % expected, FAIL'),
    ('A2-05', 'm3e', None, 1.00, {'image_offset_px': (700, 450)}, {'pitch': -90.0}, None, 'DJI M3E (published field of view), board off-centre'),
    ('A2-06', 'mini4pro', None, 1.00, {'width_px': 8064}, {}, None, 'DJI Mini 4 Pro planned at 12 MP, photo in 48 MP mode'),
    ('A2-07', ONE_INCH, 2.5, 1.00, {'tilt_deg': 15}, {}, None, 'camera tilted 15 deg'),
    ('A2-08', ONE_INCH, 5.0, 1.00, {}, {}, None, 'coarse plan (5 cm): board only ~20 px'),
    ('A2-09', ONE_INCH, 2.0, 1.00, {'blur_px': 2.0, 'noise': 6.0}, {}, None, 'motion/defocus blur 2 px and noise'),
    ('A2-10', 'm3e', None, 1.00, {'k1': -0.06, 'image_offset_px': (2300, 1700)}, {}, None, 'lens distortion, board near the corner'),
    ('A2-11', ONE_INCH, 2.5, 1.00, {'raise_m': 5.0}, {'relAlt': None}, 5.0, 'board on a 5 m platform; photo height is above take-off'),
]


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    results = []
    for cid, dr, gsd, factor, opts, meta, elev, note in CASES:
        d = drones.get(dr) if isinstance(dr, str) else dr
        m = planner.plan(SITE, 'mapping', d, gsd_cm=gsd, app='mavlink')
        st = m['settings']
        opts = dict(opts)
        width = opts.pop('width_px', None)
        raise_m = opts.pop('raise_m', 0.0)
        cam = render_cam(d, width)
        H = st['heightM'] * factor - raise_m                       # camera above the board
        t0 = time.time()
        img, truth = render.render(cam, H, **opts)
        p = IMG / f'{cid}.jpg'
        render.save(p, img, truth, quality=92)
        meta = dict(meta)
        if 'relAlt' in meta:
            meta['relAlt'] = st['heightM'] * factor                # height above take-off, as a drone records it
        try:
            r = gsdcheck.run(p, TARGET, gsdcheck.camera_of(d), {'gsdCm': st['gsdCm'], 'heightM': st['heightM']},
                             photo_meta=meta, target_elevation_m=elev)
        except gsdcheck.GsdInputError as e:
            r = {'status': 'INVALID', 'reasons': [str(e)]}
        (IMG / cid).mkdir(exist_ok=True)
        if r.get('status') != 'INVALID':
            gsdcheck.pictures(p, r, IMG / cid)
        truth_err = abs(truth['gsdAtTargetM'] * 100 - st['gsdCm']) / st['gsdCm'] * 100
        row = {'id': cid, 'note': note, 'drone': d.name, 'cameraModel': gsdcheck.camera_of(d), 'renderCamera': cam,
               'plannedGsdCm': st['gsdCm'], 'plannedHeightM': st['heightM'], 'cameraAboveBoardM': round(H, 2),
               'trueGsdCm': round(truth['gsdAtTargetM'] * 100, 4), 'trueErrorPct': round(truth_err, 3),
               'status': r['status'], 'reasons': r['reasons'], 'warnings': r.get('warnings', []),
               'achievedGsdCm': r.get('achievedGsdCm'), 'errorPct': r.get('errorPct'), 'measured': r.get('measured'),
               'expectedAtPhotoHeight': r.get('expectedAtPhotoHeight'), 'seconds': round(time.time() - t0, 1),
               'measurementErrorPct': None if r.get('achievedGsdCm') is None else round((r['achievedGsdCm'] / (truth['gsdAtTargetM'] * 100) - 1) * 100, 3)}
        results.append(row)
        print(cid, row['status'], row['reasons'], 'planned', st['gsdCm'], 'true', row['trueGsdCm'], 'achieved', row['achievedGsdCm'],
              'error', row['errorPct'], '(true error', row['trueErrorPct'], ') meas vs truth', row['measurementErrorPct'], flush=True)
    (OUT / 'a2_results.json').write_text(json.dumps({'test': 'A2', 'name': 'Ground Target / GSD Validation (software, rendered photos)',
                                                     'target': TARGET, 'limitPct': gsdcheck.LIMIT_PCT, 'cases': results}, indent=1))


if __name__ == '__main__':
    main()
