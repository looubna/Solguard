"""Agent 1 model lifecycle: one MLflow store for every evaluation, the model registry (stage 1) and the approval gate
(stage 4). Stages: 1 select (Hugging Face cards) -> 2 test on labelled data -> 3 evaluate and compare (MLflow) ->
4 approve (thresholds, safety checks) -> 5 monitor (LangSmith traces, Evidently drift, MLflow daily metrics).

MLflow runs locally: tracking in engine/mlflow.db, artifacts in engine/mlartifacts.
  .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001      (then http://127.0.0.1:5001)
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKING = f"sqlite:///{ROOT / 'mlflow.db'}"
ARTIFACTS = ROOT / 'mlartifacts'
os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT', '1')

# Stage 1: the models Agent 1 runs, where they come from and what their makers published
REGISTRY = {
    'detector': {'model': 'YOLO11m (COCO)', 'source': 'https://huggingface.co/Ultralytics/YOLO11', 'licence': 'AGPL-3.0 (enterprise licence needed to sell)',
                 'published': 'COCO val2017 mAP50-95 51.5 (Ultralytics)', 'alternatives': 'YOLO11s (faster, 47.0), RT-DETR (Apache-2.0)'},
    'pose': {'model': 'RTMPose-m body7 256x192', 'source': 'https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose', 'licence': 'Apache-2.0',
             'published': 'COCO val2017 AP: see the project page (not yet copied here)', 'alternatives': 'ViTPose-B (https://huggingface.co/usyd-community/vitpose-base-simple)'},
    'activity_fast': {'model': 'X-CLIP base patch32 + logistic probe', 'source': 'https://huggingface.co/microsoft/xclip-base-patch32',
                      'licence': 'MIT', 'published': 'Kinetics-400 top-1 80.4 (zero-shot classes differ)', 'alternatives': 'VideoMAE, SigLIP frames'},
    'activity_slow': {'model': 'InternVL3-1B + SOLGUARD LoRA', 'source': 'https://huggingface.co/OpenGVLab/InternVL3-1B-hf', 'licence': 'MIT (Qwen2.5 part Apache-2.0)',
                      'published': 'video benchmarks: see the model card (not yet copied here)', 'alternatives': 'Qwen2.5-VL-3B, SmolVLM2'},
    'effort_pose_speed': {'model': 'XGBoost on camera gait + speed', 'source': 'trained here on Slade et al. 2021 (SimTK)', 'licence': 'own model; data MIT use agreement',
                          'published': 'paper: leg IMU 13 % error', 'alternatives': 'Pandolf formula, activity table'},
    'effort_wrist': {'model': 'XGBoost on wrist accelerometer', 'source': 'trained here on WEEE (Zenodo 6420886)', 'licence': 'own model; data CC BY 4.0',
                     'published': 'paper: movement models 25-35 % error', 'alternatives': 'ISO 8996 heart-rate method'},
}

# Stage 4: what a version must reach to be approved (agreed 8 Nov 2026); 'safety' marks the ones that can never be waived
GATES = {  # 'run': which MLflow run is the version in use (its name starts with this)
    'detector.person_recall': {'min': 0.90, 'experiment': 'agent1-detector', 'run': 'yolo11m', 'metric': 'person_recall'},
    'pose.keypoint_AP': {'min': 0.65, 'experiment': 'agent1-pose', 'run': 'RTMPose-m', 'metric': 'kp_AP'},
    'activity.macro_f1_unseen_sources': {'min': 0.75, 'experiment': 'agent1-activity', 'run': 'slow: InternVL3-1B lora',
                                         'metric': 'macro_f1_unseen_sources'},
    'effort.mape_walking': {'max': 0.15, 'experiment': 'agent1-effort', 'run': 'camera: pose + speed', 'metric': 'mape_walking'},
    'decision.missed_exceedance_rate': {'max': 0.02, 'experiment': 'agent1-decision', 'run': 'slade2021: camera_pose_speed',
                                        'metric': 'missed_exceedance_rate', 'safety': True},
    'workflow.planted_errors_caught': {'min': 1.0, 'experiment': 'agent1-workflow', 'run': 'rule checker', 'metric': 'planted_error_catch_rate',
                                       'safety': True},
    'judge.rule_agreement': {'min': 0.95, 'experiment': 'agent1-judge', 'run': None, 'metric': 'rule_agreement'},
    'judge.kappa': {'min': 0.80, 'experiment': 'agent1-judge', 'run': None, 'metric': 'kappa'},
    'judge.safety_fail_recall': {'min': 1.0, 'experiment': 'agent1-judge', 'run': None, 'metric': 'safety_fail_recall', 'safety': True},
    'judge.false_acceptance_rate': {'max': 0.0, 'experiment': 'agent1-judge', 'run': None, 'metric': 'false_acceptance_rate', 'safety': True},
}
# judge gates: met if at least one judge (the one used in monitoring) meets them; the best judge's run is reported


def mlflow():
    import mlflow as mf
    mf.set_tracking_uri(TRACKING)
    return mf


def experiment(name: str):
    mf = mlflow()
    if mf.get_experiment_by_name(name) is None:
        mf.create_experiment(name, artifact_location=(ARTIFACTS / name).as_uri())
    mf.set_experiment(name)
    return mf


def log_run(exp: str, run_name: str, params: dict, metrics: dict, artifacts: list[Path] | None = None, tags: dict | None = None,
            text: dict | None = None):
    """One evaluation as an MLflow run: parameters, metrics (numbers only), files, tags."""
    mf = experiment(exp)
    with mf.start_run(run_name=run_name) as r:
        mf.log_params({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in params.items()})
        mf.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        mf.set_tags(tags or {})
        for p in artifacts or []:
            if Path(p).exists():
                mf.log_artifact(str(p))
        for name, body in (text or {}).items():
            mf.log_text(body if isinstance(body, str) else json.dumps(body, indent=1, default=str), name)
        return r.info.run_id


def gate(out: Path | None = None) -> dict:
    """Stage 4: check the latest run of each part against GATES. Approved only when every gate passes; a failed
    safety gate is reported first and can never be waived."""
    mf = mlflow()
    rows = []
    for name, g in GATES.items():
        df = mf.search_runs(experiment_names=[g['experiment']], order_by=['attributes.start_time DESC'])
        col = f"metrics.{g['metric']}"
        if g['run']:
            df = df[df['tags.mlflow.runName'].str.startswith(g['run'])] if len(df) else df
        if not len(df) or col not in df:
            rows.append({'gate': name, 'status': 'missing', 'value': None, **g})
            continue
        if g['run']:
            r = df.iloc[0]
        else:  # judges: the best one
            r = df.sort_values(col, ascending='min' not in g).iloc[0]
        v = float(r[col])
        ok = v >= g['min'] if 'min' in g else v <= g['max']
        rows.append({'gate': name, 'status': 'pass' if ok else 'FAIL', 'value': round(v, 4), 'run': r['tags.mlflow.runName'],
                     'run_id': r['run_id'], **{k: g[k] for k in ('min', 'max', 'safety') if k in g}})
    approved = all(x['status'] == 'pass' for x in rows)
    res = {'approved': approved, 'safety_ok': all(x['status'] == 'pass' for x in rows if x.get('safety')), 'gates': rows}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
    log_run('agent1-approval', 'gate ' + ('APPROVED' if approved else 'NOT approved'), {'gates': list(GATES)},
            {'approved': float(approved), 'safety_ok': float(res['safety_ok']), 'gates_passed': sum(x['status'] == 'pass' for x in rows)},
            tags={'stage': '4 approve'}, text={'gate.json': res})
    return res
