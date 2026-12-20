"""Stage 5 (monitor): has what Agent 1 sees and outputs drifted from what it was tested on? Evidently data-drift report.

Runs in its own environment (Evidently needs pandas < 3; the engine uses pandas 3):
  .venv-monitor/bin/python workload/monitor_drift.py SITE_WORKLOAD_DIR REFERENCE_TRACES OUT_DIR [hours]
Reference: the worker-minutes Agent 1 was tested on (docs/agents/agent1_eval_traces.json, clean traces).
Current:   the last `hours` (default 24) of Agent 1 messages on the site (workload/runs/*.json).
Columns (no images, no names): activity, activity source, camera view confidence, person height in pixels, effort M
(70 kg reference), speed, whether a slow check happened, whether the slow model disagreed with the minute's activity.
Writes OUT_DIR/drift_<UTC date>.html (the report) and .json (summary: share of drifted columns, per-column result).
"""
import datetime as dt
import json
import sys
import warnings

warnings.filterwarnings('ignore')  # scipy warns on empty categories; the report is unaffected
from pathlib import Path

import pandas as pd

COLS_NUM = ['confidence', 'height_px', 'metabolic_w', 'speed_mps', 'slow_disagree']
COLS_CAT = ['activity', 'source', 'slow_checked']


def rows_from_messages(msgs: list[dict]) -> pd.DataFrame:
    out = []
    for m in msgs:
        a, q = m.get('activity') or {}, m.get('quality') or {}
        ref = ((m.get('effort') or {}).get('reference') or {})
        sc = a.get('slow_checks') or []
        out.append({'activity': a.get('current'), 'source': a.get('source'), 'confidence': q.get('confidence'),
                    'height_px': q.get('height_px'), 'metabolic_w': ref.get('metabolic_w'),
                    'speed_mps': (m.get('intensity') or {}).get('speed_mps'), 'slow_checked': 'yes' if sc else 'no',
                    'slow_disagree': float(any(c.get('top') != a.get('current') for c in sc)) if sc else None, 'ts': m.get('ts')})
    return pd.DataFrame(out)


def reference(traces_file: Path) -> pd.DataFrame:
    items = json.loads(traces_file.read_text())
    msgs = []
    for it in items:
        if it.get('planted'):
            continue
        t = it['trace']
        a = t['agent1_minute']
        msgs.append({'activity': {'current': a['activity'], 'source': a['activity_source'], 'slow_checks': a['slow_checks']},
                     'quality': {**a['quality'], 'height_px': a['quality'].get('height_px')},
                     'effort': {'reference': {'metabolic_w': t['effort']['metabolic_w']}}, 'intensity': a.get('intensity') or {}})
    return rows_from_messages(msgs)


def current(site_wl: Path, hours: float) -> pd.DataFrame:
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)
    msgs = []
    for p in (site_wl / 'runs').glob('*.json'):
        for m in json.loads(p.read_text()).get('messages', []):
            try:
                if dt.datetime.fromisoformat(m['ts']).astimezone(dt.timezone.utc) >= since:
                    msgs.append(m)
            except (KeyError, ValueError):
                continue
    return rows_from_messages(msgs)


def main(site_wl: str, ref_file: str, out_dir: str, hours: float = 24.0):
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset
    ref, cur = reference(Path(ref_file)), current(Path(site_wl), float(hours))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    day = dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d')
    summary = {'day': day, 'reference_minutes': len(ref), 'current_minutes': len(cur), 'hours': hours}
    if len(cur) < 30:
        summary.update(status='too_little_data', note='fewer than 30 worker-minutes in the window: no drift test')
        (out / f'drift_{day}.json').write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary))
        return
    cols = [c for c in COLS_NUM + COLS_CAT if ref[c].notna().any() and cur[c].notna().any()]
    defin = DataDefinition(numerical_columns=[c for c in cols if c in COLS_NUM], categorical_columns=[c for c in cols if c in COLS_CAT])
    snap = Report([DataDriftPreset()]).run(Dataset.from_pandas(cur[cols], data_definition=defin),
                                           Dataset.from_pandas(ref[cols], data_definition=defin))
    snap.save_html(str(out / f'drift_{day}.html'))
    d = snap.dict()
    per = {}
    share = None
    for mres in d.get('metrics', []):
        name = str(mres.get('metric_name', ''))
        val = mres.get('value')
        if name.startswith('DriftedColumnsCount') and isinstance(val, dict):
            share = float(val.get('share'))
        elif name.startswith('ValueDrift'):
            col = name.split('column=')[1].split(',')[0]
            per[col] = {'method': name.split('method=')[1].split(',')[0], 'value': round(float(val), 6)}
    summary.update(status='ok', drifted_share=share, per_column_pvalue_or_distance=per, columns=cols,
                   current_means={c: (float(cur[c].mean()) if c in COLS_NUM and cur[c].notna().any() else None) for c in cols},
                   reference_means={c: (float(ref[c].mean()) if c in COLS_NUM and ref[c].notna().any() else None) for c in cols},
                   drift=bool(share is not None and share >= 0.5))
    (out / f'drift_{day}.json').write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: summary[k] for k in ('day', 'current_minutes', 'drifted_share', 'drift')}))


if __name__ == '__main__':
    main(*sys.argv[1:])
