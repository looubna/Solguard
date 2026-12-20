"""Section B — digital-twin validation (B1 GCP, B2 heights, B3 camera, B4 materials) on SYNTHETIC data.

Every fixture comes from tools/twinval/synth_b*.py (fixed seeds). Their ground truth (truth/truth.json, truth/labels.tif)
is read only here, by the tests, never by the validators. These tests check the software (does it measure correctly
and give the documented verdict, including on deliberately wrong inputs); they say nothing about real-world accuracy.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'twinval'))
import synth_b1, synth_b2, synth_b3, synth_b4  # noqa: E402

from twinval import b1_gcp, b2_heights, b3_camera, b4_materials, common as C  # noqa: E402

SYN = {'validation_type': 'synthetic'}


def _rules(run):
    return {r['rule']: r['status'] for r in run['rules']}


@pytest.fixture(scope='module')
def work(tmp_path_factory):
    return tmp_path_factory.mktemp('twinval')


# ---------------------------------------------------------------- B1

@pytest.mark.parametrize('case', list(synth_b1.CASES))
def test_b1_case(work, case):
    d = work / 'b1' / case
    synth_b1.generate(d, case)
    truth = json.loads((d / 'truth' / 'truth.json').read_text())
    run = b1_gcp.run(d / 'product', d / 'reference', {**SYN, 'id': case}, {'v_rmse_m': 0.10})  # test-only vertical limit
    assert run['validationType'] == 'synthetic' and 'SYNTHETIC' in run['label']
    if truth['expect_h'] == 'REFUSED':
        assert run['errors'] and run['verdict'] == 'INCONCLUSIVE'
        return
    assert not run['errors']
    assert run['metrics']['horizontal_verdict'] == truth['expect_h']
    if truth.get('expect_v'):
        assert run['metrics']['vertical_verdict'] == truth['expect_v']
    for m in run['measurements']:                         # the measurement itself, against the generator's truth
        t = truth['points'][m['id']]
        assert m['found'] == t['visible']
        if m['found']:
            assert abs(m['dE'] - t['expected_dE']) < 0.03 and abs(m['dN'] - t['expected_dN']) < 0.03
            if m.get('dZ') is not None:
                assert abs(m['dZ'] - t['expected_dZ']) < 0.05


def test_b1_vertical_without_threshold_is_inconclusive(work):
    d = work / 'b1v'
    synth_b1.generate(d, 'good')
    run = b1_gcp.run(d / 'product', d / 'reference', SYN)        # default: no vertical threshold (pending)
    assert run['metrics']['horizontal_verdict'] == 'PASS'
    assert run['metrics']['vertical_verdict'] == 'INCONCLUSIVE' and run['verdict'] == 'INCONCLUSIVE'
    assert run['metrics']['vertical']['rmse'] is not None         # still measured and reported


def test_b1_rule_boundaries():
    cfg = C.config('b1', {'v_rmse_m': 0.10})
    assert C.verdict(b1_gcp.decide_horizontal(0.30, 4, 0.10, cfg)) == 'PASS'          # exactly 3 x GSD
    assert C.verdict(b1_gcp.decide_horizontal(0.3001, 4, 0.10, cfg)) == 'FAIL'
    assert C.verdict(b1_gcp.decide_horizontal(0.01, 3, 0.10, cfg)) == 'INCONCLUSIVE'  # too few check points
    assert C.verdict(b1_gcp.decide_vertical(0.10, 4, True, '', cfg)) == 'PASS'
    assert C.verdict(b1_gcp.decide_vertical(0.1001, 4, True, '', cfg)) == 'FAIL'
    assert C.verdict(b1_gcp.decide_vertical(0.01, 4, False, 'datum', cfg)) == 'INCONCLUSIVE'


# ---------------------------------------------------------------- B2

@pytest.mark.parametrize('case', list(synth_b2.CASES))
def test_b2_case(work, case):
    d = work / 'b2' / case
    synth_b2.generate(d, case)
    truth = json.loads((d / 'truth' / 'truth.json').read_text())
    run = b2_heights.run(d / 'product', d / 'reference', {**SYN, 'id': case})
    assert run['verdict'] == truth['expect']
    rs = _rules(run)
    for k, v in truth['expect_rules'].items():
        assert rs[k] == v
    for m in run['measurements']:
        t = truth['objects'][m['id']]
        if m.get('usable') and not t['effects'] and case in ('good', 'dsm_shift_0p4', 'few'):
            # an object without injected effects: twin height within 0.25 m of the true height
            assert abs(m['twin_height'] - t['true_height']) < 0.25, m['id']
        if m.get('error') is not None and abs(m['error']) > 0.5:
            assert m['why'], f'{m["id"]}: failing object without an explanation'


def test_b2_explanations_name_the_injected_cause(work):
    want = {'ground_misclass': ('BLD1', 'ground misclassified'), 'veg_loss': ('TRE1', 'vegetation'),
            'smoothing': ('TMP3', 'interpolation'), 'holes': ('TRE3', 'occluded'), 'feet': ('BLD1', 'feet')}
    for case, (oid, word) in want.items():
        d = work / 'b2' / case
        if not d.exists():
            synth_b2.generate(d, case)
        run = b2_heights.run(d / 'product', d / 'reference', SYN)
        m = next(x for x in run['measurements'] if x['id'] == oid)
        assert any(word in w for w in m['why']), (case, m['why'])


# ---------------------------------------------------------------- B3

def _b3_oracle(truth, cfg):
    """Expected B3-G from the generator's true ground error of each visible mark (independent ray tracing)."""
    e = [m['expected_ground_error_m'] for m in truth['marks'].values() if m['visible']]
    return 'PASS' if np.median(e) <= cfg['median_m'] and max(e) <= cfg['max_m'] else 'FAIL'


@pytest.mark.parametrize('case', list(synth_b3.CASES))
def test_b3_case(work, case):
    d = work / 'b3' / case
    synth_b3.generate(d, case)
    truth = json.loads((d / 'truth' / 'truth.json').read_text())
    run = b3_camera.run(d / 'product', d / 'reference', {**SYN, 'id': case})
    assert run['verdict'] == truth['expect']
    rs = _rules(run)
    cfg = run['config']
    assert rs['B3-G'] == _b3_oracle(truth, cfg)
    ce = truth['calibration_error']
    if rs['B3-P'] != 'INCONCLUSIVE' and not truth['lens_error'] and not truth['reference_error']:
        # pose-only oracle; a wrong lens or wrong marks also make the calibration inconsistent with the marks (B3-P FAIL)
        expect_p = 'PASS' if ce['position_m'] <= cfg['pose_position_m'] and ce['angle_deg'] <= cfg['pose_angle_deg'] else 'FAIL'
        assert rs['B3-P'] == expect_p
    for m in run['measurements']:
        if m.get('ground_error_m') is not None:
            assert abs(m['ground_error_m'] - truth['marks'][m['id']]['expected_ground_error_m']) < 0.03, m['id']


def test_b3_lens_error_is_explained(work):
    d = work / 'b3' / 'distortion_ignored'
    if not d.exists():
        synth_b3.generate(d, 'distortion_ignored')
    run = b3_camera.run(d / 'product', d / 'reference', SYN)
    p = next(r for r in run['rules'] if r['rule'] == 'B3-P')
    assert p['status'] == 'FAIL' and 'wrong lens' in p['why']
    assert run['metrics']['reprojection_px']['median'] > 50       # the lens error is visible in the pixels too


def test_b3_recovered_pose_matches_truth(work):
    d = work / 'b3' / 'good'
    if not d.exists():
        synth_b3.generate(d, 'good')
    truth = json.loads((d / 'truth' / 'truth.json').read_text())
    run = b3_camera.run(d / 'product', d / 'reference', SYN)
    C_true = np.array(truth['camera']['C_crs'])
    assert np.linalg.norm(np.array(run['metrics']['pose']['calibrated_C']) - C_true) < 0.15
    assert np.linalg.norm(np.array(run['metrics']['pose']['marks_solution_C']) - C_true) < 0.5   # independent solve from marks


# ---------------------------------------------------------------- B4

@pytest.mark.parametrize('case', list(synth_b4.CASES))
def test_b4_case(work, case):
    p = synth_b4.CASES[case]
    d = work / 'b4' / case
    synth_b4.generate(d, case)
    pts = b4_materials.sample_points(d / 'product', 100, C.DEFAULTS['b4']['seed'])
    (d / 'points.json').write_text(json.dumps(pts))
    sim = synth_b4.simulate_annotators(d, case, pts)
    run = b4_materials.run(d, {'validation_type': 'real-world' if p.get('claim_real') else 'synthetic', 'id': case})
    truth = json.loads((d / 'truth' / 'truth.json').read_text())
    if truth['expect'] == 'REFUSED':
        assert run['errors'] and run['verdict'] == 'INCONCLUSIVE'
        return
    assert run['verdict'] == truth['expect']
    mt = run['metrics']
    if mt.get('simulated_annotators') is not None:
        assert mt['simulated_annotators'] is True and 'SIMULATED' in mt['agreement_kind']
    if 'B4-A' in _rules(run) and not p.get('no_reviewer'):
        tl = sim['true_labels']                            # oracle: true accuracy at the sampled points
        for key, f in (('before_corrections', 'materials_auto.tif'), ('after_corrections', 'materials.tif')):
            ml = b4_materials.map_labels(d / 'product' / f, pts)
            true_acc = np.mean([a == tl[q['id']] for a, q in zip(ml, pts)])
            assert abs(mt[key]['accuracy'] - true_acc) < 1e-9   # reference resolved to the truth: must be exact


def test_kappa_textbook():
    # Cohen (1960)-style 2 x 2 example: 50 items, agreement 0.70, chance 0.50 -> kappa 0.40
    a = ['y'] * 20 + ['y'] * 5 + ['n'] * 10 + ['n'] * 15
    b = ['y'] * 20 + ['n'] * 5 + ['y'] * 10 + ['n'] * 15
    assert abs(b4_materials.kappa(a, b) - 0.40) < 1e-9
    assert b4_materials.kappa(['a', 'b'], ['a', 'b']) == 1.0


def test_b4_before_and_after_are_separate(work):
    d = work / 'b4' / 'before_low'
    run = b4_materials.run(d, SYN)
    mt = run['metrics']
    assert mt['before_corrections']['accuracy'] < 0.8 <= mt['after_corrections']['accuracy']
    assert 'independent model performance' in mt['before_corrections']['meaning']
    assert 'not independent' in mt['after_corrections']['meaning']
    a = next(r for r in run['rules'] if r['rule'] == 'B4-A')
    assert a['numbers']['after'] == mt['after_corrections']['accuracy']   # the verdict uses the corrected map only


# ---------------------------------------------------------------- general

def test_verdict_aggregation():
    r = lambda s: {'status': s}  # noqa: E731
    assert C.verdict([r('PASS'), r('PASS')]) == 'PASS'
    assert C.verdict([r('PASS'), r('INCONCLUSIVE')]) == 'INCONCLUSIVE'
    assert C.verdict([r('INCONCLUSIVE'), r('FAIL')]) == 'FAIL'
    assert C.verdict([]) == 'INCONCLUSIVE'                 # nothing judged is never PASS


def test_dataset_must_say_synthetic_or_real():
    with pytest.raises(ValueError):
        C.run_record('B1', {'id': 'x'}, {}, [], {}, [])


def test_deterministic(tmp_path):
    out = []
    for k in range(2):
        d = tmp_path / str(k)
        synth_b2.generate(d, 'good')
        run = b2_heights.run(d / 'product', d / 'reference', SYN)
        out.append(json.dumps([run['metrics'], run['rules'], run['measurements']], sort_keys=True, default=float))
    assert out[0] == out[1]


def test_validators_never_read_truth_or_generators():
    import inspect
    from twinval import api as tv_api
    for fn in (tv_api.run_b1, tv_api.run_b2, tv_api.run_b3, tv_api.run_b4):   # real-world runs never touch synthetic truth
        assert not re.search(r'truth|synth', inspect.getsource(fn)), fn.__name__
    for f in (ROOT / 'engine' / 'twinval').glob('*.py'):
        if f.name == 'api.py':                           # serves the synthetic truth file as evidence (display only)
            continue
        src = f.read_text()
        assert not re.search(r"truth\.json|labels\.tif|['\"]truth['\"]|synth_b\d|tools/twinval", src), f.name
    for f in (ROOT / 'tools' / 'twinval').glob('synth_b*.py'):
        imports = [ln for ln in f.read_text().splitlines() if re.match(r'\s*(from|import)\s', ln)]
        assert not [ln for ln in imports if re.search(r'twinval|workload|heatsim', ln)], f.name


# ---------------------------------------------------------------- closure review (19 Nov)

def test_b1_survey_layout_and_swap_limit_are_reported(work):
    d = work / 'b1' / 'few_checks'
    if not d.exists():
        synth_b1.generate(d, 'few_checks')
    run = b1_gcp.run(d / 'product', d / 'reference', SYN)
    assert run['metrics']['horizontal_verdict'] == 'INCONCLUSIVE'                 # 5 control + 3 check: no verdict
    assert any('3 check points' in w for w in run['warnings'])
    assert any('cannot be detected' in w for w in run['warnings'])               # label-swap limit stated in every run


def test_b2_both_criteria_decide(work):
    for case, failing in (('dsm_shift_1m', 'B2-H'), ('veg_loss', 'B2-T')):       # each criterion alone makes it FAIL
        d = work / 'b2' / case
        if not d.exists():
            synth_b2.generate(d, case)
        run = b2_heights.run(d / 'product', d / 'reference', SYN)
        rs = _rules(run)
        other = {'B2-H': 'B2-T', 'B2-T': 'B2-H'}[failing]
        assert rs[failing] == 'FAIL' and rs[other] == 'PASS' and run['verdict'] == 'FAIL'
        assert all('error' in m for m in run['measurements'] if m.get('usable'))  # every object's own error kept


def test_b3_pose_pass_cannot_override_ground_fail(work):
    for case in ('shallow_pitch_0p5', 'focal_8pct', 'height_0p8'):
        d = work / 'b3' / case
        if not d.exists():
            synth_b3.generate(d, case)
        rs = _rules(b3_camera.run(d / 'product', d / 'reference', SYN))
        assert rs['B3-G'] == 'FAIL' and rs['B3-P'] == 'PASS'
        assert C.verdict([{'status': s} for s in rs.values()]) == 'FAIL'


def test_b3_collinear_marks_inconclusive(work):
    d = work / 'b3' / 'line'
    if not d.exists():
        synth_b3.generate(d, 'line')
    run = b3_camera.run(d / 'product', d / 'reference', SYN, {'min_marks': 3, 'min_image_coverage': 0.0})
    rs = _rules(run)                                     # even with count and area relaxed, a line stays INCONCLUSIVE
    assert run['metrics']['spread'] < 0.1 and rs['B3-C'] == 'INCONCLUSIVE' and rs['B3-P'] == 'INCONCLUSIVE'
    assert run['verdict'] == 'INCONCLUSIVE'


def test_b3_reprojection_rule_active_and_both_errors_visible(work):
    d = work / 'b3' / 'good'
    if not d.exists():
        synth_b3.generate(d, 'good')
    run = b3_camera.run(d / 'product', d / 'reference', SYN)
    assert _rules(run)['B3-R'] == 'PASS'                                          # approved 19 Nov: active by default
    assert abs(run['metrics']['reprojection_limit_px'] - 1144.0 * np.tan(np.radians(1.0))) < 0.5  # f x tan(1 deg)
    for m in run['measurements']:                        # pixel error and ground error kept separately per mark
        assert {'reprojection_px', 'reprojection_ground_m', 'ground_error_m', 'metres_per_px'} <= set(m)
    assert run['metrics']['reprojection_px']['median'] and run['metrics']['ground_error_m']['median']
    off = b3_camera.run(d / 'product', d / 'reference', SYN, {'reprojection_rule': False})
    assert 'B3-R' not in _rules(off) and off['metrics']['B3R_not_active']['status'] == 'PASS'
    d2 = work / 'b3' / 'mark_typo'
    if not d2.exists():
        synth_b3.generate(d2, 'mark_typo')
    assert _rules(b3_camera.run(d2 / 'product', d2 / 'reference', SYN))['B3-R'] == 'FAIL'   # 2 m typo: 3.8 m on the ground


def test_b1_layout_warnings_relative_to_site(work):
    for case in ('recommended_5_5', 'small_layout', 'bunched_checks', 'good'):
        d = work / 'b1' / case
        if not d.exists():
            synth_b1.generate(d, case)
        run = b1_gcp.run(d / 'product', d / 'reference', SYN)
        lay = [w for w in run['warnings'] if 'known limit' not in w]
        want = json.loads((d / 'truth' / 'truth.json').read_text()).get('expect_warn')
        if want is not None:
            assert all(any(k in w for w in lay) for k in want), (case, lay)
            if not want:
                assert lay == [], (case, lay)                 # approved 5 + 5 layout: no warning
        if case == 'good':                                   # original ring: checks outside the control area
            assert any('extrapolation' in w for w in lay)
        assert run['metrics']['horizontal_verdict'] == 'PASS'   # warnings never change the verdict


def test_b4_simulated_never_human_and_classifier_not_validated(work):
    d = work / 'b4' / 'good'
    run = b4_materials.run(d, SYN)
    mt = run['metrics']
    assert mt['simulated_annotators'] and 'not human' in mt['agreement_kind']
    assert mt['production_classifier_status'].startswith('NOT YET VALIDATED')
    k = next(r for r in run['rules'] if r['rule'] == 'B4-K')
    assert k['why'].startswith('SIMULATED')
    real = b4_materials.run(d, {'validation_type': 'real-world'})
    assert real['errors'] and real['verdict'] == 'INCONCLUSIVE'


def test_b4_human_workflow_blind_locked_reviewed(work):
    """Drives tools/twinval/b4_annotate.py over HTTP on a throwaway session (synthetic product, human-style files)."""
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    import b4_annotate as T
    d = work / 'b4' / 'good'
    if not (d / 'points.json').exists():
        synth_b4.generate(d, 'good')
        pts0 = b4_materials.sample_points(d / 'product', 100, C.DEFAULTS['b4']['seed'])
        (d / 'points.json').write_text(json.dumps(pts0))
        synth_b4.simulate_annotators(d, 'good', pts0)
    ses = work / 'b4human'
    (ses / 'product').mkdir(parents=True, exist_ok=True)
    for f in ('ortho.tif', 'materials_auto.tif', 'materials.tif'):
        if not (ses / 'product' / f).exists():
            (ses / 'product' / f).symlink_to(d / 'product' / f)
    (ses / 'points.json').write_text((d / 'points.json').read_text())
    (ses / 'annotations').mkdir(exist_ok=True)
    T.SESSION, T.SITE = ses, 'test'
    srv = ThreadingHTTPServer(('127.0.0.1', 0), T.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}'

    def call(path, body=None):
        req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        try:
            return json.loads(urllib.request.urlopen(req).read())
        except urllib.error.HTTPError as e:
            return json.loads(e.read())
    try:
        truth = json.loads((d / 'annotations' / 'SIM-ANNOTATOR-1.json').read_text())['labels']
        pts = [p['id'] for p in json.loads((ses / 'points.json').read_text())]
        for who, flip in (('Ann One', set()), ('Ann Two', set(pts[:3]))):
            assert 'error' in call('/api/submit', {'who': who})                       # cannot submit incomplete
            for pid in pts:
                lab = truth[pid]['label']
                if pid in flip:
                    lab = 'other' if lab != 'other' else 'soil'
                assert call('/api/label', {'who': who, 'pid': pid, 'label': lab}).get('ok')
            if who == 'Ann One':
                assert 'error' in call('/api/disputes?who=Rev')                        # review closed: 1 submitted
            mine = call(f'/api/mine?who={who.replace(" ", "%20")}')
            assert set(mine) == {'order', 'labels', 'submitted_at'}                    # own labels only
            assert call('/api/submit', {'who': who}).get('submitted_at')
            assert 'error' in call('/api/label', {'who': who, 'pid': pts[0], 'label': 'metal'})  # locked
        assert 'error' in call('/api/disputes?who=Ann%20One')                          # reviewer must be a third person
        dis = call('/api/disputes?who=Rev')
        assert len(dis['items']) == 3
        for it in dis['items']:
            assert call('/api/resolve', {'who': 'Rev', 'pid': it['id'], 'label': truth[it['id']]['label']}).get('ok')
        out = call('/api/run', {'who': 'Rev'})
        run = json.loads(Path(out['saved']).read_text())
        assert run['validationType'] == 'real-world' and run['metrics']['simulated_annotators'] is False
        assert run['metrics']['disputed'] == 3 and run['metrics']['unresolved'] == 0
        assert run['metrics']['production_classifier_status'] == 'validated on this site only'
        Path(out['saved']).unlink()
    finally:
        srv.shutdown()


# ---------------------------------------------------------------- one language (Phase 4 closure)

def _matchers():
    from twinval.messages import MESSAGES
    out = []
    for code, tpl in MESSAGES.items():
        rx = ''.join('(?:.+?)' if re.fullmatch(r'\{\w+\}', part) else re.escape(part) for part in re.split(r'(\{\w+\})', tpl))
        out.append((code, re.compile(f'^{rx}$', re.S)))
    return out


def test_dashboard_has_the_engine_message_catalogue():
    from twinval.messages import MESSAGES
    ts = (ROOT / 'web' / 'src' / 'twinMessages.ts').read_text()
    pairs = dict(re.findall(r'^  \[("[^"]+"), ("(?:[^"\\]|\\.)*")\],$', ts, re.M))
    assert {json.loads(k): json.loads(v) for k, v in pairs.items()} == MESSAGES   # regenerate: tools/twinval/make_messages_ts.py


def test_every_engine_sentence_comes_from_the_catalogue(work):
    """All warnings, refusals and per-item reasons of every synthetic case can be translated on the dashboard."""
    M = _matchers()
    seen = set()

    def check(s):
        hit = next((c for c, r in M if r.match(s)), None)
        assert hit, f'not in engine/twinval/messages.py: {s!r}'
        seen.add(hit)
    runs = []
    for case in synth_b1.CASES:
        d = work / 'msg' / 'b1' / case
        synth_b1.generate(d, case)
        runs.append(b1_gcp.run(d / 'product', d / 'reference', SYN))
    for case in synth_b2.CASES:
        d = work / 'msg' / 'b2' / case
        synth_b2.generate(d, case)
        runs.append(b2_heights.run(d / 'product', d / 'reference', SYN))
    for case in synth_b3.CASES:
        d = work / 'msg' / 'b3' / case
        synth_b3.generate(d, case)
        runs.append(b3_camera.run(d / 'product', d / 'reference', SYN))
    for case, p in synth_b4.CASES.items():
        d = work / 'msg' / 'b4' / case
        synth_b4.generate(d, case)
        pts = b4_materials.sample_points(d / 'product', 100, C.DEFAULTS['b4']['seed'])
        (d / 'points.json').write_text(json.dumps(pts))
        synth_b4.simulate_annotators(d, case, pts)
        runs.append(b4_materials.run(d, {'validation_type': 'real-world' if p.get('claim_real') else 'synthetic'}))
    for r in runs:
        for s in r['warnings'] + r['errors']:
            check(s)
        for m in r['measurements']:
            w = m.get('why')
            for s in ([w] if isinstance(w, str) else w or []):
                check(s)
        for x in r['rules']:
            if x['why'].startswith('inputs refused'):
                check(x['why'])
    assert len(seen) >= 16              # distinct messages the 64 synthetic cases produce (of 57 in the catalogue)
