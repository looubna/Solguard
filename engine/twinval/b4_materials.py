"""B4 — Material classification: SOLGUARD's material map against two independent annotators.

Input
  product/  ortho.tif (what annotators look at), materials_auto.tif (automatic map, never edited) and materials.tif
            (automatic map + the user's polygon corrections), product.json
  points.json      sample points (sample_points: n random points on valid orthophoto pixels, fixed seed)
  annotations/<annotator>.json   {"annotator": id, "simulated": bool, "submitted_at": ..., "labels": {point: {"label", "at"}}}
  resolutions.json {point: {"label", "reviewer", "simulated": bool, "at"}} for disagreements
Classes compared (test classes; SOLGUARD's 12 classes are mapped, see MAP):
  concrete, asphalt, soil, vegetation (grass, tree), metal, other (roof, water, shade cloth, plywood, wall, unknown)
Metrics: Cohen's kappa between the annotators; disputed labels; reference = agreed label or the reviewer's; for the map
BEFORE corrections (independent model performance) and AFTER corrections (final map incl. human corrections) separately:
overall accuracy, per-class precision / recall / F1, confusion matrix.
Verdict rules B4-N, B4-K, B4-A: see common.RULES. Simulated annotators are flagged everywhere: their agreement is a
software check, never human inter-annotator agreement; they are refused for a real-world run.
"""
import datetime as dt
import json
from pathlib import Path

import numpy as np

from . import common as C
from .messages import msg

TEST_CLASSES = ['concrete', 'asphalt', 'soil', 'vegetation', 'metal', 'other']
MAP = {1: 'concrete', 2: 'asphalt', 3: 'soil', 4: 'metal', 5: 'other', 6: 'vegetation', 7: 'vegetation', 8: 'other',
       9: 'other', 10: 'other', 11: 'other', 12: 'other'}         # SOLGUARD class id -> test class (0 = no data)


def sample_points(product: Path, n: int, seed: int) -> list[dict]:
    """n random points on valid orthophoto pixels (pixel centres), reproducible from the seed."""
    import rasterio
    with rasterio.open(product / 'ortho.tif') as s:
        a = s.read(4 if s.count >= 4 else 1, masked=True)              # alpha band when there is one (WebODM orthophotos)
        valid = ~np.ma.getmaskarray(a) & (np.asarray(a) > 0)
        rows, cols = np.nonzero(valid)
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
        out = []
        for k, i in enumerate(sorted(pick)):
            x, y = s.transform * (cols[i] + 0.5, rows[i] + 0.5)
            out.append({'id': f'P{k + 1:03d}', 'E': float(x), 'N': float(y)})
    return out


def kappa(a: list[str], b: list[str]) -> float | None:
    if not a:
        return None
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return 1.0 if pe >= 1 else (po - pe) / (1 - pe)


def scores(ref: list[str], pred: list[str]) -> dict:
    n = len(ref)
    cm = {t: {p: 0 for p in TEST_CLASSES} for t in TEST_CLASSES}
    for t, p in zip(ref, pred):
        cm[t][p] += 1
    per = {}
    for c in TEST_CLASSES:
        tp = cm[c][c]
        fp = sum(cm[t][c] for t in TEST_CLASSES if t != c)
        fn = sum(cm[c][p] for p in TEST_CLASSES if p != c)
        pr = tp / (tp + fp) if tp + fp else None
        rc = tp / (tp + fn) if tp + fn else None
        f1 = 2 * pr * rc / (pr + rc) if pr and rc else (0.0 if (pr == 0 or rc == 0) else None)
        per[c] = {'support': tp + fn, 'precision': None if pr is None else round(pr, 3), 'recall': None if rc is None else round(rc, 3),
                  'f1': None if f1 is None else round(f1, 3)}
    acc = sum(t == p for t, p in zip(ref, pred)) / n if n else None
    return {'n': n, 'accuracy': None if acc is None else round(acc, 4), 'per_class': per, 'confusion': cm,
            'confusion_note': 'rows = reference label, columns = map label'}


def map_labels(path: Path, pts: list[dict]) -> list[str | None]:
    v = C.sample(path, [p['E'] for p in pts], [p['N'] for p in pts])
    return [MAP.get(int(x)) if np.isfinite(x) and int(x) in MAP else None for x in v]


def run(folder: Path, dataset: dict, overrides: dict | None = None) -> dict:
    """folder: product/, points.json, annotations/, resolutions.json (as written by the annotation tool)."""
    cfg = C.config('b4', overrides)
    folder = Path(folder)
    product = folder / 'product'
    errors, warnings = [], []
    pts = json.loads((folder / 'points.json').read_text())
    ids = [p['id'] for p in pts]
    anns = [json.loads(f.read_text()) for f in sorted((folder / 'annotations').glob('*.json'))]
    res = json.loads((folder / 'resolutions.json').read_text()) if (folder / 'resolutions.json').exists() else {}
    simulated = any(a.get('simulated') for a in anns) or any(r.get('simulated') for r in res.values())
    if dataset.get('validation_type') == 'real-world' and simulated:
        errors.append(msg('b4.sim_real'))
    names = [a.get('annotator') for a in anns]
    open_ = [a.get('annotator') for a in anns if not a.get('submitted_at')]
    if open_:
        warnings.append(msg('b4.not_submitted', names=', '.join(map(str, open_))))
        anns = [a for a in anns if a.get('submitted_at')]
        names = [a.get('annotator') for a in anns]
    if len(set(names)) != len(names) or None in names:
        errors.append(msg('b4.no_id'))
    for a in anns:
        extra = set(a['labels']) - set(ids)
        bad = {v['label'] for v in a['labels'].values()} - set(TEST_CLASSES)
        if extra:
            errors.append(msg('b4.extra_points', name=a['annotator'], n=len(extra)))
        if bad:
            errors.append(msg('b4.bad_classes', name=a['annotator'], classes=', '.join(sorted(bad))))
    if errors:
        return C.run_record('B4', dataset, cfg, [C.rule('B4-N', 'INCONCLUSIVE', msg('inputs_refused', detail='; '.join(errors)))], {}, [], warnings, errors)

    rules = []
    if len(anns) < 2:
        rules.append(C.rule('B4-N', 'INCONCLUSIVE', f'{len(anns)} annotator(s); two independent annotators are needed', annotators=len(anns)))
        return C.run_record('B4', dataset, cfg, rules, {'annotators': names}, [], warnings)
    if len(anns) > 2:
        warnings.append(msg('b4.more_than_two', n=len(anns), a=names[0], b=names[1]))
    A, B = anns[0], anns[1]
    both = [i for i in ids if i in A['labels'] and i in B['labels']]
    la, lb = [A['labels'][i]['label'] for i in both], [B['labels'][i]['label'] for i in both]
    k = kappa(la, lb)
    copied = bool(both) and la == lb and all(A['labels'][i].get('at') == B['labels'][i].get('at') for i in both)
    if both and la == lb and not copied:
        warnings.append(msg('b4.all_agree'))
    tA, tB = A.get('submitted_at'), B.get('submitted_at')
    seen_other = [x for x, y in ((A, tB), (B, tA)) if y and any(v.get('at', '') > y for v in x['labels'].values())]
    if seen_other:
        warnings.append(msg('b4.changed_after'))
    disputed = [i for i, x, y in zip(both, la, lb) if x != y]
    unresolved = [i for i in disputed if i not in res]
    ref = {}
    for i, x, y in zip(both, la, lb):
        if x == y:
            ref[i] = x
        elif i in res:
            ref[i] = res[i]['label']
    ref_ids = [i for i in ids if i in ref]
    sub = [p for p in pts if p['id'] in ref]
    before = map_labels(product / 'materials_auto.tif', sub)
    after = map_labels(product / 'materials.tif', sub)
    keep = [j for j, (b_, a_) in enumerate(zip(before, after)) if b_ is not None and a_ is not None]
    if len(keep) < len(sub):
        warnings.append(msg('b4.outside_map', n=len(sub) - len(keep)))
    r = [ref[ref_ids[j]] for j in keep]
    sb, sa = scores(r, [before[j] for j in keep]), scores(r, [after[j] for j in keep])
    meas = [{'id': p['id'], 'E': p['E'], 'N': p['N'], 'annotator_1': A['labels'].get(p['id'], {}).get('label'),
             'annotator_2': B['labels'].get(p['id'], {}).get('label'), 'disputed': p['id'] in disputed,
             'reference': ref.get(p['id']), 'resolved_by': res.get(p['id'], {}).get('reviewer'),
             'map_before': None, 'map_after': None} for p in pts]
    by = {m['id']: m for m in meas}
    for j, p in enumerate(sub):
        by[p['id']]['map_before'], by[p['id']]['map_after'] = before[j], after[j]
    metrics = {'annotators': names, 'simulated_annotators': simulated,
               'production_classifier_status': ('NOT YET VALIDATED: no real two-annotator reference exists yet' if simulated or
                                                dataset.get('validation_type') != 'real-world' else 'validated on this site only'),
               'agreement_kind': 'SIMULATED annotators: software check only, not human inter-annotator agreement' if simulated
               else 'human inter-annotator agreement',
               'points': len(pts), 'labelled_by_both': len(both), 'kappa': None if k is None else round(k, 4),
               'disputed': len(disputed), 'disputed_pct': round(100 * len(disputed) / len(both), 1) if both else None,
               'unresolved': len(unresolved), 'reference_points': len(r),
               'before_corrections': {**sb, 'meaning': 'independent model performance (automatic map, no human input)'},
               'after_corrections': {**sa, 'meaning': 'final map including the user\'s corrections: not independent model performance'}}
    tag = 'SIMULATED annotators: ' if simulated else ''
    if len(both) < cfg['n_points'] or unresolved:
        rules.append(C.rule('B4-N', 'INCONCLUSIVE', f'{len(both)} of {cfg["n_points"]} points labelled by both; '
                            f'{len(unresolved)} disagreements unresolved', both=len(both), unresolved=len(unresolved)))
    else:
        rules.append(C.rule('B4-N', 'PASS', f'{len(both)} points labelled by both, {len(disputed)} disagreements all resolved',
                            both=len(both), unresolved=0))
    if copied:
        rules.append(C.rule('B4-K', 'INCONCLUSIVE', 'the two annotation files have the same labels and the same time stamps on '
                            'every point: one is a copy, there is no independent second annotator', kappa=k))
    elif k is None or k < cfg['min_kappa']:
        rules.append(C.rule('B4-K', 'INCONCLUSIVE', f'{tag}kappa {k if k is None else round(k, 3)} < {cfg["min_kappa"]}: the reference labels '
                            'are not reliable enough to judge the map', kappa=k))
    else:
        rules.append(C.rule('B4-K', 'PASS', f'{tag}kappa {k:.3f} >= {cfg["min_kappa"]}', kappa=k))
    if rules[0]['status'] == 'PASS' and rules[1]['status'] == 'PASS':
        ok = sa['accuracy'] is not None and sa['accuracy'] >= cfg['min_accuracy'] - 1e-9
        rules.append(C.rule('B4-A', 'PASS' if ok else 'FAIL', f'accuracy after corrections {100 * sa["accuracy"]:.0f} % '
                            f'({"≥" if ok else "<"} {100 * cfg["min_accuracy"]:.0f} %); before corrections {100 * sb["accuracy"]:.0f} % '
                            '(reported, not judged)', after=sa['accuracy'], before=sb['accuracy']))
    return C.run_record('B4', dataset, cfg, rules, metrics, meas, warnings)


def save_annotation(folder: Path, annotator: str, labels: dict, simulated: bool = False) -> Path:
    """Store one annotator's labels (with time stamps). The annotation tool must not show other annotators' files."""
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    d = folder / 'annotations'
    d.mkdir(parents=True, exist_ok=True)
    f = d / f'{annotator}.json'
    f.write_text(json.dumps({'annotator': annotator, 'simulated': simulated, 'submitted_at': now,
                             'labels': {k: {'label': v, 'at': now} for k, v in labels.items()}}, indent=1))
    return f
