"""Agent 1's output message to the central heat-risk engine (docs/agents/agent1-workload.md, section 6).

One message per worker (or anonymous track) per reporting window. Each block says what kind of value it holds:
measured (geometry, kinematics), predicted (ML), derived (formula on measured values) or heuristic (rules).
"""
import datetime as dt

from . import ACTIVITIES, VERSION
from .workload import CLASSES

KINDS = {'location': 'measured', 'activity': 'predicted', 'intensity': 'measured', 'workload': 'heuristic'}
# effort (M, W): formulas and trained models on measured inputs (workload/effort.py); optional, newer messages only
EFFORT_KIND = 'estimated'


def message(*, ts: dt.datetime, window_s: float, track_id: str, camera: str, activity: dict, intensity: dict,
            workload: dict, quality: dict, effort: dict | None = None, worker_id: str | None = None, id_link: str = 'none',
            id_conf: float | None = None, location: dict | None = None, model: str = '', rules: str = '') -> dict:
    return {
        'agent': 'workload-activity', 'version': VERSION, 'model': model, 'rules': rules,
        'ts': ts.isoformat(timespec='seconds'), 'window_s': window_s,
        'subject': {'track_id': track_id, 'worker_id': worker_id, 'id_link': id_link, 'id_conf': id_conf},
        'location': {**(location or {}), 'camera': camera, 'kind': KINDS['location']},
        'activity': {**activity, 'kind': KINDS['activity']},
        'intensity': {**intensity, 'kind': KINDS['intensity']},
        'workload': {**workload, 'kind': KINDS['workload']},
        **({'effort': {**effort, 'kind': EFFORT_KIND}} if effort is not None else {}),
        'quality': quality,
    }


def validate(m: dict) -> list[str]:
    """Problems with a message (empty list = valid). Used by the engine before trusting it, and in the tests."""
    err = []
    for k in ('agent', 'version', 'ts', 'window_s', 'subject', 'activity', 'intensity', 'workload', 'quality'):
        if k not in m:
            err.append(f'missing {k}')
    if err:
        return err
    try:
        dt.datetime.fromisoformat(m['ts'])
    except ValueError:
        err.append('ts is not ISO 8601')
    a = m['activity']
    if a.get('current') is not None and a['current'] not in ACTIVITIES:
        err.append(f"unknown activity {a['current']}")
    p = a.get('probs') or {}
    if p and abs(sum(p.values()) - 1) > 0.02:
        err.append('activity probabilities do not sum to 1')
    w = m['workload']
    if w.get('class') is not None and w['class'] not in CLASSES:
        err.append(f"unknown workload class {w['class']}")
    cp = w.get('class_probs') or {}
    if cp and abs(sum(cp.values()) - 1) > 0.02:
        err.append('workload class probabilities do not sum to 1')
    c = m['quality'].get('confidence')
    if c is not None and not 0 <= c <= 1:
        err.append('confidence outside 0..1')
    for block, kind in KINDS.items():
        if m.get(block, {}).get('kind') != kind:
            err.append(f'{block}.kind must be {kind}')
    return err
