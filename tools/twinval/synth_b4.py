"""Synthetic B4 data: an orthophoto with known materials, an automatic and a corrected material map, simulated annotators.

Independent of engine/twinval. Writes
  product/   ortho.tif (0.10 m RGB), materials_auto.tif and materials.tif (0.25 m, SOLGUARD class codes), product.json
  truth/     labels.tif (true test class per 0.25 m pixel: 1 concrete 2 asphalt 3 soil 4 vegetation 5 metal 6 other),
             truth.json (pixel accuracy of both maps, injected errors, expected outcome)
  generation.json
and, with simulate_annotators(), annotations/SIM-*.json and resolutions.json, all flagged "simulated": true.
The site: 100 m x 100 m of 10 m patches, each one material; the automatic map gets a share of patches wrong with
plausible confusions; the 'user corrections' fix some of those patches.
"""
import json
from pathlib import Path

import numpy as np

CRS = 'EPSG:32640'
E0, N0 = 333000.0, 2779000.0
SIZE_M, ORTHO_RES, MAT_RES, PATCH_M = 100.0, 0.10, 0.25, 10.0
TEST = ['concrete', 'asphalt', 'soil', 'vegetation', 'metal', 'other']
# test class -> SOLGUARD codes used to write it (several SOLGUARD classes can mean one test class)
CODES = {'concrete': [1], 'asphalt': [2], 'soil': [3], 'vegetation': [6, 7], 'metal': [4], 'other': [5, 9, 11, 10]}
COLOUR = {'concrete': (190, 188, 182), 'asphalt': (62, 62, 66), 'soil': (176, 138, 98), 'vegetation': (92, 140, 60),
          'metal': (150, 175, 195), 'other': (200, 120, 60)}
WEIGHTS = [0.22, 0.16, 0.28, 0.12, 0.10, 0.12]
CONFUSE = {'concrete': 'asphalt', 'asphalt': 'concrete', 'soil': 'concrete', 'vegetation': 'soil', 'metal': 'other', 'other': 'metal'}

CASES = {
    # wrong: share of patches the automatic map gets wrong; fixed: share of those the user corrects;
    # ann_err: label error of each simulated annotator; flags for injected input errors.
    'good':              {'wrong': 0.22, 'fixed': 0.7, 'expect': 'PASS'},
    'before_low':        {'wrong': 0.45, 'fixed': 0.85, 'expect': 'PASS'},   # weak model, strong corrections: before/after differ
    'after_poor':        {'wrong': 0.40, 'fixed': 0.1, 'expect': 'FAIL'},
    'low_kappa':         {'wrong': 0.22, 'fixed': 0.7, 'ann_err': (0.04, 0.35), 'expect': 'INCONCLUSIVE'},
    'unresolved':        {'wrong': 0.22, 'fixed': 0.7, 'no_reviewer': True, 'expect': 'INCONCLUSIVE'},
    'one_annotator':     {'wrong': 0.22, 'fixed': 0.7, 'annotators': 1, 'expect': 'INCONCLUSIVE'},
    'copied':            {'wrong': 0.22, 'fixed': 0.7, 'copy': True, 'expect': 'INCONCLUSIVE'},
    'class_permuted':    {'wrong': 0.22, 'fixed': 0.7, 'permute': ('concrete', 'soil'), 'expect': 'FAIL'},  # codes swapped in the corrected map
    'map_shifted':       {'wrong': 0.22, 'fixed': 0.7, 'shift_m': 6.0, 'expect': 'FAIL'},                  # corrected map 6 m off
    'real_with_sim':     {'wrong': 0.22, 'fixed': 0.7, 'claim_real': True, 'expect': 'REFUSED'},
    'unknown_points':    {'wrong': 0.22, 'fixed': 0.7, 'extra_point': True, 'expect': 'REFUSED'},
}


def _write(path, a, res, count=1, dtype='uint8', nodata=None):
    import rasterio
    from rasterio.transform import from_origin
    prof = {'driver': 'GTiff', 'width': a.shape[-1], 'height': a.shape[-2], 'count': count, 'dtype': dtype, 'crs': CRS,
            'transform': from_origin(E0, N0 + SIZE_M, res, res), 'compress': 'deflate'}
    if nodata is not None:
        prof['nodata'] = nodata
    with rasterio.open(path, 'w', **prof) as d:
        d.write(a if count > 1 else a[None])


def generate(out: Path, case: str, seed: int = 4) -> dict:
    p = CASES[case]
    rng = np.random.default_rng(seed)
    k = int(SIZE_M / PATCH_M)
    truth_p = rng.choice(len(TEST), size=(k, k), p=WEIGHTS)               # patch -> test class index
    wrong = rng.random((k, k)) < p['wrong']
    fixed = wrong & (rng.random((k, k)) < p['fixed'])
    auto_p = np.where(wrong, np.vectorize(lambda t: TEST.index(CONFUSE[TEST[t]]))(truth_p), truth_p)
    corr_p = np.where(fixed, truth_p, auto_p)
    code_p = rng.integers(0, 10, (k, k))                                   # which SOLGUARD code writes a test class

    def to_codes(cls_p):
        return np.vectorize(lambda c, j: CODES[TEST[c]][j % len(CODES[TEST[c]])])(cls_p, code_p).astype(np.uint8)

    m = int(SIZE_M / MAT_RES)
    up = int(PATCH_M / MAT_RES)
    truth = np.kron(truth_p, np.ones((up, up), int))
    auto = np.kron(to_codes(auto_p), np.ones((up, up), np.uint8))
    corr = np.kron(to_codes(corr_p), np.ones((up, up), np.uint8))
    if 'permute' in p:
        a, b = (CODES[x][0] for x in p['permute'])
        corr = np.where(corr == a, b, np.where(corr == b, a, corr)).astype(np.uint8)
    if 'shift_m' in p:
        corr = np.roll(corr, int(p['shift_m'] / MAT_RES), axis=1)
    no = int(PATCH_M / ORTHO_RES)
    ortho = np.zeros((3, int(SIZE_M / ORTHO_RES), int(SIZE_M / ORTHO_RES)), np.float32)
    for i in range(k):
        for j in range(k):
            c = COLOUR[TEST[truth_p[i, j]]]
            for ch in range(3):
                ortho[ch, i * no:(i + 1) * no, j * no:(j + 1) * no] = c[ch]
    ortho += rng.normal(0, 9, ortho.shape)
    ortho = ortho.clip(1, 255).astype(np.uint8)

    out = Path(out)
    for sub in ('product', 'truth'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    _write(out / 'product' / 'ortho.tif', ortho, ORTHO_RES, 3)
    _write(out / 'product' / 'materials_auto.tif', auto, MAT_RES, nodata=0)
    _write(out / 'product' / 'materials.tif', corr, MAT_RES, nodata=0)
    _write(out / 'truth' / 'labels.tif', (truth + 1).astype(np.uint8), MAT_RES, nodata=0)
    (out / 'product' / 'product.json').write_text(json.dumps({'crs': CRS, 'ortho': 'ortho.tif', 'auto': 'materials_auto.tif',
                                                              'corrected': 'materials.tif', 'source': 'synthetic'}, indent=1))
    t = {'case': case, 'expect': p['expect'], 'pixel_accuracy_before': float((auto_p == truth_p).mean()),
         'pixel_accuracy_after_intended': float((corr_p == truth_p).mean()), 'test_classes': TEST,
         'labels_tif_values': {i + 1: c for i, c in enumerate(TEST)}}
    (out / 'truth' / 'truth.json').write_text(json.dumps(t, indent=1))
    gen = {'generator': 'tools/twinval/synth_b4.py', 'case': case, 'seed': seed, 'parameters': p,
           'world': {'crs': CRS, 'size_m': SIZE_M, 'patch_m': PATCH_M, 'ortho_res_m': ORTHO_RES, 'material_res_m': MAT_RES,
                     'class_weights': dict(zip(TEST, WEIGHTS)), 'confusions': CONFUSE}}
    (out / 'generation.json').write_text(json.dumps(gen, indent=1))
    return gen


def simulate_annotators(out: Path, case: str, points: list[dict], seed: int = 40):
    """SIMULATED annotators: the true label with a random error rate; a SIMULATED reviewer resolves with the true label.
    Never human data; every file says so."""
    import rasterio
    p = CASES[case]
    rng = np.random.default_rng(seed)
    with rasterio.open(Path(out) / 'truth' / 'labels.tif') as s:
        a = s.read(1)
        lab = []
        for q in points:
            c, r = ~s.transform * (q['E'], q['N'])
            lab.append(TEST[int(a[int(r), int(c)]) - 1])
    errs = p.get('ann_err', (0.04, 0.05))[:p.get('annotators', 2)]
    names = [f'SIM-ANNOTATOR-{i + 1}' for i in range(len(errs))]
    labels = []
    for e in errs:
        lb = [x if rng.random() >= e else rng.choice([c for c in TEST if c != x]) for x in lab]
        labels.append(lb)
    if p.get('copy') and len(labels) == 2:
        labels[1] = list(labels[0])
    d = Path(out) / 'annotations'
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob('*.json'):
        f.unlink()
    stamp = ['2026-11-18T10:00:00+00:00', '2026-11-18T10:40:00+00:00']
    for i, (nm, lb) in enumerate(zip(names, labels)):
        st = stamp[0] if p.get('copy') else stamp[i]
        L = {q['id']: {'label': x, 'at': st} for q, x in zip(points, lb)}
        if p.get('extra_point') and i == 0:
            L['P999'] = {'label': 'soil', 'at': st}
        (d / f'{nm}.json').write_text(json.dumps({'annotator': nm, 'simulated': True, 'submitted_at': st, 'labels': L}, indent=1))
    res = {}
    if len(labels) == 2 and not p.get('no_reviewer'):
        for q, x, y, t in zip(points, labels[0], labels[1], lab):
            if x != y:
                res[q['id']] = {'label': t, 'reviewer': 'SIM-REVIEWER', 'simulated': True, 'at': '2026-11-18T11:00:00+00:00'}
    (Path(out) / 'resolutions.json').write_text(json.dumps(res, indent=1))
    return {'annotators': names, 'true_labels': dict(zip([q['id'] for q in points], lab))}
