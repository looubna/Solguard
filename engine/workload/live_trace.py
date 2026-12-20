"""Stage 5 (monitor): every worker-minute Agent 1 produces on a live stream becomes a LangSmith trace (project
'solguard-agent1-live'): activity (fast model + slow checks with their reasons) -> effort inputs -> effort M. Sent in a
background thread, never blocking the engine; nothing is sent without LANGSMITH_API_KEY (engine/.env).
Sent: activity names, probabilities, numbers, track ids like 'cam1-17'. Not sent: images, worker names, positions.
"""
import os
import threading

PROJECT = 'solguard-agent1-live'
_lock = threading.Lock()


def enabled() -> bool:
    from .eval_agent1 import _keys_from_env_file
    _keys_from_env_file()
    return bool(os.environ.get('LANGSMITH_API_KEY')) and os.environ.get('SOLGUARD_LIVE_TRACING', '1') != '0'


def _send(site: str, messages: list[dict]):
    from langsmith.run_trees import RunTree
    with _lock:
        for m in messages:
            a, e = m.get('activity') or {}, m.get('effort') or {}
            root = RunTree(name=f"Agent 1 minute · {m['subject']['track_id']}", run_type='chain', project_name=PROJECT,
                           inputs={'camera': m['source']['camera'] if 'source' in m and isinstance(m['source'], dict) else m.get('subject', {}).get('camera'),
                                   'track': m['subject']['track_id'], 'minute': m['ts']},
                           extra={'metadata': {'site': site, 'model': m.get('model'), 'confidence': (m.get('quality') or {}).get('confidence')}},
                           tags=['live', site])
            act = root.create_child(name='Activity · fast model + slow checks', run_type='chain',
                                    inputs={'slow_checks': a.get('slow_checks')})
            act.end(outputs={'activity': a.get('current'), 'probs': a.get('probs'), 'source': a.get('source')})
            eff = root.create_child(name='Effort M', run_type='chain', inputs=e.get('inputs') or {})
            eff.end(outputs=e.get('reference') or {})
            root.end(outputs={'activity': a.get('current'), 'metabolic_w_70kg': (e.get('reference') or {}).get('metabolic_w'),
                              'flags': (m.get('quality') or {}).get('flags')})
            root.post()
            act.post()
            eff.post()


def trace_minutes(site: str, messages: list[dict]):
    """Fire and forget: one LangSmith trace per worker-minute."""
    if not messages or not enabled():
        return
    threading.Thread(target=lambda: _safe(site, messages), daemon=True).start()


def _safe(site, messages):
    try:
        _send(site, messages)
    except Exception as e:  # noqa: BLE001 - monitoring must never break the engine
        print('LangSmith live tracing failed:', type(e).__name__, str(e)[:200])
