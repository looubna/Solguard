"""Stage 3: put every Agent 1 evaluation done so far into MLflow (one experiment per part), so they can be compared,
gated (stage 4) and re-run (stage 5). Each run names the file it came from; nothing is re-computed here.

Run: .venv/bin/python -m workload.mlops_import
"""
import json
from pathlib import Path

from .mlops import ROOT, log_run

DOCS = ROOT.parent / 'docs' / 'agents'
SCRATCH_JUDGE = None  # set by main() when the blind-judge files are passed


def _j(name):
    return json.loads((DOCS / name).read_text())


def activity():
    d = _j('vlm_comparison.json')
    common = {'test': '3157 windows, 5 folds grouped by video source (sources never seen in training)', 'source_file': 'docs/agents/vlm_comparison.json'}
    x = d['xclip']
    log_run('agent1-activity', 'fast: X-CLIP + probe', {**common, 'model': x['model']},
            {'accuracy_unseen_sources': x['accuracy'], 'macro_f1_unseen_sources': x['macro_f1'],
             **{f'f1_{k}': v for k, v in x['per_class_f1'].items()}},
            tags={'stage': '2-3', 'component': 'activity_fast'}, text={'per_class.json': {'f1': x['per_class_f1'], 'n': x['per_class_n']}})
    v = d['davlf']
    for kind in ('zero_shot', 'lora'):
        r = v[kind]
        log_run('agent1-activity', f'slow: InternVL3-1B {kind.replace("_", "-")}', {**common, 'model': v['model'], 'variant': kind,
                                                                                    'gpu': v.get('gpu')},
                {'accuracy_unseen_sources': r['accuracy'], 'macro_f1_unseen_sources': r['macro_f1'],
                 **{f'f1_{k}': s for k, s in r['per_class_f1'].items()}, 'ms_per_window_batch16': v.get('ms_per_window_batch16')},
                tags={'stage': '2-3', 'component': 'activity_slow'}, text={'per_class.json': r['per_class_f1'],
                                                                           'paired_vs_xclip.json': d['paired']})


def effort():
    d = _j('energy_camera_results.json')['by_noise']['5_deg']['methods']
    names = {'F_formula_speed': 'speed formula (Pandolf/ACSM)', 'P_pose': 'pose only', 'PS_pose_speed': 'pose + speed (live)',
             'REF_leg_imu': 'reference: leg IMU'}
    for k, v in d.items():
        log_run('agent1-effort', f'camera: {names.get(k, k)}', {'data': 'Slade 2021, 13 people, gas analyser, leave-one-person-out',
                                                                 'pose_error_deg': 5, 'source_file': 'docs/agents/energy_camera_results.json'},
                {'mape': v['mape_pct'] / 100, 'mae_w': v['mae_w'], 'mape_walking': v['mape_by_kind_pct'].get('walk', 0) / 100,
                 **{f'mape_{kk}': vv / 100 for kk, vv in v['mape_by_kind_pct'].items()}},
                tags={'stage': '2-3', 'component': 'effort_camera'})
    w = _j('energy_wrist_camera_results.json')['methods']
    for k, v in w.items():
        log_run('agent1-effort', f'wrist/camera: {k}', {'data': 'WEEE, 17 people, gas analyser, leave-one-person-out',
                                                        'source_file': 'docs/agents/energy_wrist_camera_results.json'},
                {'mape': v['mape_pct'] / 100, 'mae_w': v['mae_w']}, tags={'stage': '2-3', 'component': 'effort_wrist'})


def decision():
    a = _j('agent1_eval_results.json')['part_a_decision_accuracy']
    for ds, methods in a['datasets'].items():
        for k, v in methods.items():
            log_run('agent1-decision', f'{ds.split("_")[0]}: {k.split(" (")[0]}', {'dataset': ds, 'm_source': k,
                                                                                 'conditions': a['site_conditions'],
                                                                                 'source_file': 'docs/agents/agent1_eval_results.json'},
                    {kk: vv for kk, vv in v.items() if isinstance(vv, (int, float)) and kk != 'judgements'} | {'m_mape': v['m_mape_pct'] / 100},
                    tags={'stage': '2-3', 'component': 'decision', 'live_method': str('live method' in k)})


def workflow():
    b = _j('agent1_eval_results.json')['part_b_traces']
    rc = b['rule_checker_on_labelled_set']
    log_run('agent1-workflow', 'rule checker (code) on 110 traces', {'traces': b['traces'], 'source': b['source']},
            {'planted_error_catch_rate': rc['catch_rate'], 'clean_pass_rate': rc['clean_pass_rate'], 'rule_agreement': rc['rule_agreement'],
             'system_clean_traces_all_rules_pass': float(all(v.split('/')[0] == v.split('/')[1] for v in b['system_on_clean_traces'].values()))},
            tags={'stage': '2-3', 'component': 'workflow'}, text={'part_b.json': b})


def judge(quality_files: dict):
    for name, p in quality_files.items():
        q = json.loads(Path(p).read_text())
        log_run('agent1-judge', name, {'traces': q['traces'], 'pairs': q['pairs'], 'blind': True},
                {'rule_agreement': q['agreement'], 'kappa': q['kappa'], 'safety_fail_recall': q['safety_fail_recall'],
                 'false_acceptance_rate': q['false_acceptance_rate'], 'false_rejection_rate': q['false_rejection_rate'],
                 **{f'kappa_{k}': v for k, v in q['kappa_per_rule'].items() if v is not None}},
                tags={'stage': '3', 'component': 'judge'}, text={'quality.json': q})


def calibration():
    c = _j('camreg_results.json')
    for mode in ('pin', 'no_pin'):
        s = c[mode]
        log_run('agent1-calibration', f'automatic calibration, {mode.replace("_", " ")}', {'pictures': c['pictures'], 'matcher': c['matcher']},
                {'passed_share': s['passed'] / s['cameras'], 'ground_error_m_median': s['ground_error_m_median'], 'seconds_median': s['seconds_median']},
                tags={'stage': '2-3', 'component': 'calibration'})


def main(judge_files: dict | None = None):
    activity(), effort(), decision(), workflow(), calibration()
    if judge_files:
        judge(judge_files)
    print('imported')


if __name__ == '__main__':
    import sys
    main(dict(a.split('=', 1) for a in sys.argv[1:]))
