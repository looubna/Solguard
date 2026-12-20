"""Section B, Phase 3 evidence: regenerate every synthetic case from its seed, validate it, compare with the truth.

  python tools/twinval/run_phase3.py [work_dir]
Writes docs/tests/B/phase3/<test>/<case>/{run.json, truth.json, generation.json} and docs/tests/B/phase3/summary.json,
SUMMARY.md. Rasters are not kept (regenerated identically from the seed); work_dir holds them during the run.
SYNTHETIC software validation only.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engine'))
sys.path.insert(0, str(Path(__file__).parent))
import synth_b1, synth_b2, synth_b3, synth_b4  # noqa: E402
from twinval import b1_gcp, b2_heights, b3_camera, b4_materials, common as C  # noqa: E402

OUT = ROOT / 'docs' / 'tests' / 'B' / 'phase3'
B1_TEST_V = 0.10   # vertical limit used ONLY to exercise rule B1-V2 here; the real one is pending field requirements


def keep(test, case, d, run):
    o = OUT / test / case
    o.mkdir(parents=True, exist_ok=True)
    (o / 'run.json').write_text(json.dumps(run, indent=1, default=float))
    for f in ('truth/truth.json', 'generation.json'):
        shutil.copy(d / f, o / Path(f).name)


def main(work: Path):
    rows = []
    for case in synth_b1.CASES:
        d = work / 'b1' / case
        synth_b1.generate(d, case)
        t = json.loads((d / 'truth' / 'truth.json').read_text())
        r = b1_gcp.run(d / 'product', d / 'reference', {'id': f'syn-b1-{case}', 'validation_type': 'synthetic'}, {'v_rmse_m': B1_TEST_V})
        got = 'REFUSED' if r['errors'] else r['metrics']['horizontal_verdict']
        dev = [max(abs(m['dE'] - t['points'][m['id']]['expected_dE']), abs(m['dN'] - t['points'][m['id']]['expected_dN']))
               for m in r['measurements'] if m.get('found')]
        lay = [w for w in r['warnings'] if 'known limit' not in w and 'not found' not in w]
        rows.append({'test': 'B1', 'case': case, 'kind': _kind(t['expect_h'], case), 'expected': t['expect_h'], 'got': got,
                     'layout_warnings': lay,
                     'vertical': r['metrics'].get('vertical_verdict'), 'key': f"H RMSE {r['metrics'].get('horizontal', {}).get('rmse')} m",
                     'measurement_vs_truth_m': round(max(dev), 4) if dev else None, 'note': (r['errors'] or [w for w in r['warnings'] if 'not found' in w] or [f'{len(lay)} layout warning(s)' if lay else ''])[0]})
        keep('B1', case, d, r)
    for case in synth_b2.CASES:
        d = work / 'b2' / case
        synth_b2.generate(d, case)
        t = json.loads((d / 'truth' / 'truth.json').read_text())
        r = b2_heights.run(d / 'product', d / 'reference', {'id': f'syn-b2-{case}', 'validation_type': 'synthetic'})
        bad = [f"{m['id']}: {m['why'][0]}" for m in r['measurements'] if m.get('why') and (m.get('error') is None or abs(m['error']) > 0.5)]
        rows.append({'test': 'B2', 'case': case, 'kind': _kind(t['expect'], case), 'expected': t['expect'], 'got': r['verdict'],
                     'key': f"RMSE {r['metrics'].get('rmse_m')} m, bias {r['metrics'].get('bias_m')} m, "
                            f"{r['metrics'].get('within_tolerance')}/{r['metrics'].get('usable')} within 0.5 m",
                     'note': '; '.join(bad[:2]) or (r['warnings'] or [''])[0]})
        keep('B2', case, d, r)
    for case in synth_b3.CASES:
        d = work / 'b3' / case
        synth_b3.generate(d, case)
        t = json.loads((d / 'truth' / 'truth.json').read_text())
        r = b3_camera.run(d / 'product', d / 'reference', {'id': f'syn-b3-{case}', 'validation_type': 'synthetic'})
        dev = [abs(m['ground_error_m'] - t['marks'][m['id']]['expected_ground_error_m']) for m in r['measurements'] if m.get('ground_error_m') is not None]
        g = r['metrics']['ground_error_m']
        rows.append({'test': 'B3', 'case': case, 'kind': _kind(t['expect'], case), 'expected': t['expect'], 'got': r['verdict'],
                     'key': f"ground median {g.get('median')} / max {g.get('max')} m, pose {_r(r['metrics']['pose']['position_error_m'])} m, "
                            f"{r['metrics']['pose']['angle_vs_marks_deg']} deg, coverage {r['metrics']['coverage']}",
                     'measurement_vs_truth_m': round(max(dev), 4) if dev else None,
                     'B3R': next((x['status'] for x in r['rules'] if x['rule'] == 'B3-R'), None),
                     'reproj_px_median': r['metrics']['reprojection_px'].get('median'),
                     'reproj_ground_max_m': r['metrics'].get('reprojection_ground_max_m'),
                     'note': '; '.join(f"{x['rule']} {x['status']}" for x in r['rules'] if x['status'] != 'PASS')})
        keep('B3', case, d, r)
    for case, p in synth_b4.CASES.items():
        d = work / 'b4' / case
        synth_b4.generate(d, case)
        pts = b4_materials.sample_points(d / 'product', 100, C.DEFAULTS['b4']['seed'])
        (d / 'points.json').write_text(json.dumps(pts))
        synth_b4.simulate_annotators(d, case, pts)
        t = json.loads((d / 'truth' / 'truth.json').read_text())
        r = b4_materials.run(d, {'id': f'syn-b4-{case}', 'validation_type': 'real-world' if p.get('claim_real') else 'synthetic'})
        m = r['metrics']
        rows.append({'test': 'B4', 'case': case, 'kind': _kind(t['expect'], case), 'expected': t['expect'],
                     'got': 'REFUSED' if r['errors'] else r['verdict'],
                     'key': f"kappa {m.get('kappa')} (simulated), before {m.get('before_corrections', {}).get('accuracy')}, "
                            f"after {m.get('after_corrections', {}).get('accuracy')}",
                     'note': (r['errors'] or [x['why'] for x in r['rules'] if x['status'] != 'PASS'] or [''])[0]})
        keep('B4', case, d, r)
        shutil.copy(d / 'points.json', OUT / 'B4' / case / 'points.json')
    for x in rows:
        x['match'] = x['expected'] == x['got']
    summary = {'label': 'SYNTHETIC software validation — not real-world accuracy', 'software': C.software_version(),
               'b1_vertical_limit_used_for_tests_only_m': B1_TEST_V, 'cases': rows,
               'totals': {k: {'cases': sum(1 for x in rows if x['test'] == k), 'matching': sum(1 for x in rows if x['test'] == k and x['match'])}
                          for k in ('B1', 'B2', 'B3', 'B4')}}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))
    lines = ['# Section B — Phase 3 (synthetic software validation)', '',
             '**SYNTHETIC data only. These results show the validators measure correctly and give the documented verdicts; '
             'they are not a measurement of SOLGUARD\'s real-world accuracy.**', '',
             f"Software fingerprint `{summary['software']['twinvalSha256']}`. B1 vertical limit {B1_TEST_V} m used for tests only "
             '(real limit pending field requirements: default verdict INCONCLUSIVE).', '',
             '| Test | Case | Kind | Expected | Got | Key numbers | Measurement vs truth | Note |', '|---|---|---|---|---|---|---|---|']
    for x in rows:
        lines.append(f"| {x['test']} | {x['case']} | {x['kind']} | {x['expected']} | {x['got']}{'' if x['match'] else ' ✗'} | {x['key']} | "
                     f"{'' if x.get('measurement_vs_truth_m') is None else str(x['measurement_vs_truth_m']) + ' m'} | {str(x['note'])[:140]} |")
    (OUT / 'SUMMARY.md').write_text('\n'.join(lines) + '\n')
    eng = ROOT / 'engine' / 'data' / 'eval' / 'twinval' / 'phase3'   # the copy the engine serves to the dashboard
    shutil.rmtree(eng, ignore_errors=True)
    shutil.copytree(OUT, eng, ignore=shutil.ignore_patterns('*.pdf', '*.html', 'pytest_*.xml'))
    print(json.dumps(summary['totals']))


def _r(v):
    return None if v is None else round(v, 2)


KIND = {'recommended_5_5': 'positive (approved layout)', 'small_layout': 'layout warning', 'bunched_checks': 'layout warning',
        'feet': 'positive', 'wgs84': 'positive', 'id_swap_checks': 'documented limit (not detectable)',
        'dtm_offset_0p4': 'negative', 'datum_mismatch': 'insufficient data (vertical)'}


def _kind(expect, case):
    if case in KIND:
        return KIND[case]
    if expect in ('REFUSED',) or any(w in case for w in ('typo', 'swap', 'feet', 'used', 'permuted', 'shifted', 'copied', 'real_with',
                                                          'unknown', 'ignored', 'misclass')):
        return 'error injection'
    if any(w in case for w in ('0p26', '0p34', '0p4', '0p1', '0p25', 'low_cov', '3pct', 'rotated')):
        return 'boundary'
    return {'PASS': 'positive', 'FAIL': 'negative', 'INCONCLUSIVE': 'insufficient data'}[expect]


if __name__ == '__main__':
    w = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix='twinval_'))
    main(w)
