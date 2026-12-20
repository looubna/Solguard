"""Agent 5 benchmark: does it choose better SOLWEIG settings than the defaults, scored on measured radiant temperature?

For each field dataset D (V1, V2, V3, V4-KR, V4-GA, V4-GVC):
  default  the settings every run used before Agent 5 (agent.LEGACY), i.e. the saved SOLWEIG output
  rules    Agent 5's rule-based values for D's site facts (no AI)
  agent    the reasoning agent's proposal, made BLIND to D: its field-validation tool may use every dataset except D
           (leave one dataset out), so it cannot fit D's own measurements
The rules' and agent's values that SOLWEIG can apply to the saved site model (catalogue.TRIALABLE) are run on every day
of D and scored against D's measurements (RMSE, bias, °C). Settings that change the model itself (grid, margin, walls)
are reported but not scored here.

Run:  cd engine && .venv/bin/python -m simsettings.benchmark [--toolset base|plus] [--datasets V2,V4-GA]
Writes docs/agents/agent5_benchmark[_<toolset>].json and prints the table.
"""
import argparse
import datetime as dt
import json
import re
from pathlib import Path

import numpy as np

from . import agent as base
from . import facts as facts_mod
from . import fit, llm_agent, rules
from .catalogue import TRIALABLE

DOCS = Path(__file__).resolve().parents[2] / 'docs' / 'agents'

# What the SOLWEIG library advises (UMEP-dev/solweig: parametersforsolweig.json; the authors' Gothenburg site files
# parametersforsolweig_KR/GA/GVC.json; their validation runs: anisotropic sky, measured direct/diffuse where available).
LIBRARY = {
    'TRANS_VEG': (3, 'Tree_settings.Transmissivity 0.03'), 'INPUT_THEIGHT': (25.0, 'Tree_settings.Trunk_ratio 0.25'),
    'LEAF_START': (97, 'Tree_settings.First_day_leaf'), 'LEAF_END': (300, 'Tree_settings.Last_day_leaf'),
    'CONIFER_TREES': (False, 'deciduous by default'), 'LANDCOVER': (True, 'albedo/emissivity per land-cover class'),
    'ALBEDO_WALLS': (0.20, 'Albedo.Walls'), 'EMIS_WALLS': (0.90, 'Emissivity.Walls'),
    'ABS_S': (0.70, 'Tmrt_params.absK'), 'ABS_L': (0.97, 'Tmrt_params.absL (0.95 in the authors\' Gothenburg site files)'),
    'POSTURE': (0, 'Tmrt_params.posture Standing'), 'CYL': (True, 'Posture.Standing.Fcyl (cylinder)'),
    'ANISO': (True, 'validation runs use the anisotropic sky'),
    'ONLYGLOBAL': (True, 'estimate from global radiation unless direct/diffuse are measured (then measured: False)'),
}


def library_values(dataset: str, measured_split: bool) -> dict:
    v = {k: x[0] for k, x in LIBRARY.items()}
    if dataset.startswith('V4'):
        v['ABS_L'] = 0.95          # the authors' own site parameter files
    if measured_split:
        v['ONLYGLOBAL'] = False    # their runs use the measured direct and diffuse sunlight
    return v


def parameter_table(library: dict, rules_v: dict, agent_v: dict | None) -> list[dict]:
    """Setting by setting: the library's advice, Agent 5's rules, the reasoning agent; same or not."""
    out = []
    for k in LIBRARY:
        row = {'key': k, 'library': library.get(k), 'libraryNote': LIBRARY[k][1], 'rules': rules_v.get(k)}
        row['rulesSame'] = base._same(row['library'], row['rules'])
        if agent_v is not None:
            row['agent'] = agent_v.get(k, row['rules'])
            row['agentSame'] = base._same(row['library'], row['agent'])
        out.append(row)
    return out


def ensure_site_files(folder: Path):
    """V1–V3 run folders were made before Agent 5: give them the files its site facts read (from job.json and met.txt)."""
    folder = Path(folder)
    if (folder / 'analysis.json').exists() and (folder / 'weather.json').exists():
        return
    job = json.loads((folder / 'job.json').read_text())
    (folder / 'boundary.geojson').write_text(json.dumps(job['boundary']))
    rows = [l.split() for l in (folder / 'met.txt').read_text().splitlines()[1:] if l.strip()]
    t0 = dt.datetime(int(rows[0][0]), 1, 1) + dt.timedelta(days=int(rows[0][1]) - 1)
    (folder / 'analysis.json').write_text(json.dumps({'id': folder.name, 'name': folder.name, 'date': t0.date().isoformat()}))
    hours = [{'time': (dt.datetime(int(r[0]), 1, 1) + dt.timedelta(days=int(r[1]) - 1, hours=int(r[2]), minutes=int(float(r[3])))).strftime('%Y-%m-%dT%H:%M'),
              'ta': float(r[11]), 'rh': float(r[10]), 'ghi': float(r[14]), 'ws': float(r[9])} for r in rows]
    (folder / 'weather.json').write_text(json.dumps({'hours': hours, 'utcOffset': job['utc'], 'source': 'field campaign'}))


def score(cases: list[dict], changes: dict | None, out: str) -> dict:
    """RMSE/bias over all days of a dataset: the saved run (changes None) or SOLWEIG with `changes`."""
    from .trial import discard, solweig_only
    sims, obs = [], []
    for c in cases:
        sol = c['folder'] / 'solweig' if changes is None else solweig_only(c['folder'], {**c['ground'], **changes}, out=out)
        sims += list(fit.sample(sol, c['pairs']))
        if changes is not None:
            discard(sol)
        obs += [p[3] for p in c['pairs']]
    m = fit.metrics(sims, obs)
    return {k: m[k] for k in ('n', 'rmse', 'bias', 'r2')}


def fitted_without(d: str) -> dict | None:
    """The field-tested values as fit.py would choose them with dataset d left out (its own fold): no leak of d."""
    fit = base.fitted()
    if not fit:
        return None
    fold = next((f for f in fit.get('folds', []) if f['heldOut'] == d), None)
    if not fold or fold['chosen'] == 'default' or fold['heldOutRmse'] >= fold['defaultRmse']:
        return {'values': {}}
    return {'values': {k: {'value': v, 'why': f'fitted on the field datasets other than {d}'} for k, v in fit['variants'][fold['chosen']].items()}}


def trialable(values: dict, defaults: dict) -> dict:
    """The values SOLWEIG can apply to a saved model, only where they differ from what the saved run used."""
    return {k: v for k, v in values.items() if k in TRIALABLE and k in defaults and not base._same(defaults[k], v)}


def run(toolset: str = 'plus', only: list[str] | None = None, progress=print, with_agent: bool = False, library_blind: bool = False) -> dict:
    allc = llm_agent.field_cases()
    names = [d for d in allc if not only or d in only]
    out = {'generated': dt.datetime.now().isoformat(timespec='seconds'), 'toolset': toolset,
           'model': llm_agent.config()['AGENT5_MODEL'], 'libraryBlind': library_blind, 'datasets': {}}
    for d in names:
        cases = allc[d]
        for c in cases:
            ensure_site_files(c['folder'])
        rep = cases[0]['folder']
        legacy = {**base.LEGACY, **{k: v for k, v in cases[0]['ground'].items()}}
        f = facts_mod.site_facts(rep)
        rule_vals = {c['key']: c['value'] for c in rules.choose(f, fitted_without(d))}
        row = {'place': llm_agent.FIELD.get(d, ''), 'days': len(cases), 'default': score(cases, None, '')}
        lib = library_values(d, bool(f.get('measuredSplit')))
        lch = {k: v for k, v in lib.items() if k not in ('CELL', 'MARGIN', 'WALL_LIMIT', 'TRANS_VEG', 'ANISO') and not base._same(legacy.get(k), v)}
        row['library'] = {'changes': lch, **(score(cases, lch, 'agent5_bench_library') if lch else row['default'])}
        rch = trialable(rule_vals, legacy)
        row['rules'] = {'changes': rch, **(score(cases, rch, 'agent5_bench_rules') if rch else row['default'])}
        progress(f'{d}: default {row["default"]["rmse"]} °C, library {row["library"]["rmse"]} °C, rules {row["rules"]["rmse"]} °C')
        row['parameters'] = parameter_table(lib, rule_vals, None)
        if with_agent and llm_agent.available():  # paid: only when asked (--agent)
            sess = llm_agent.Session(rep, exclude={d}, toolset=toolset, progress=lambda s, x='': None, library_blind=library_blind)
            res = sess.run()
            if res.get('proposal') is None:  # no answer (network, budget): recorded as a failure, never as "kept the rules"
                row['agentFailed'] = {'stop': res.get('stop'), 'tokens': res.get('tokens')}
                progress(f'{d}: agent gave no proposal ({res.get("stop")})')
                out['datasets'][d] = row
                continue
            prop = {c['key']: c['value'] for c in ((res.get('proposal') or {}).get('changes') or [])}
            ach = trialable({**rule_vals, **prop}, legacy)
            row['agent'] = {'changes': ach, 'allProposed': prop, 'summary': (res.get('proposal') or {}).get('summary'),
                            'searches': len(res['searches']), 'trials': len(res['trials']), 'validations': len(res['validations']),
                            'turns': res.get('turns'), 'tokens': res.get('tokens'), 'read': res.get('read'), 'blocked': res.get('blocked'), **(score(cases, ach, 'agent5_bench_agent') if ach else row['default'])}
            progress(f'{d}: agent {row["agent"]["rmse"]} °C ({len(prop)} changes proposed)')
            row['parameters'] = parameter_table(lib, rule_vals, {**rule_vals, **prop})
        out['datasets'][d] = row
    DOCS.mkdir(parents=True, exist_ok=True)
    path = DOCS / f"agent5_benchmark_{toolset}{'_libraryblind' if library_blind else ''}.json"
    if only and path.exists():  # a run on some datasets: merge into the earlier results
        prev = json.loads(path.read_text())
        for d, r in out['datasets'].items():
            if 'agent' not in r and 'agent' in prev['datasets'].get(d, {}):
                r['agent'] = prev['datasets'][d]['agent']  # a free re-run keeps the paid agent result
        prev['datasets'].update(out['datasets'])
        out = {**prev, 'generated': out['generated']}
    keys = ['default', 'library', 'rules']
    out['summary'] = {k: round(float(np.mean([r[k]['rmse'] for r in out['datasets'].values()])), 2) for k in keys}
    withagent = [d for d, r in out['datasets'].items() if 'agent' in r]
    if withagent:  # compared on the datasets the agent has run on
        out['agentSummary'] = {'datasets': withagent, **{k: round(float(np.mean([out['datasets'][d][k]['rmse'] for d in withagent])), 2)
                                                         for k in keys + ['agent']}}
    path.write_text(json.dumps(out, indent=1, default=float))
    return out


def table(res: dict) -> str:
    keys = ['default', 'library', 'rules', 'agent']
    lines = [f"{'dataset':8} " + ''.join(f'{k:>16}' for k in keys)]
    for d, r in res['datasets'].items():
        lines.append(f'{d:8} ' + ''.join(f"{r[k]['rmse']:>9.2f} ({r[k]['bias']:+.1f})" if k in r else f"{'–':>16}" for k in keys))
    lines.append(f"{'mean':8} " + ''.join(f"{res['summary'][k]:>16.2f}" if k in res['summary'] else f"{'':>16}" for k in keys))
    if res.get('agentSummary'):
        a = res['agentSummary']
        lines.append(f"on the {len(a['datasets'])} agent datasets: " + ', '.join(f'{k} {a[k]}' for k in keys))
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--toolset', default='plus', choices=('base', 'plus'))
    ap.add_argument('--datasets', default='')
    ap.add_argument('--agent', action='store_true', help='also run the reasoning agent (paid model calls)')
    ap.add_argument('--library-blind', action='store_true', help='the agent cannot see SOLWEIG/UMEP sources')
    a = ap.parse_args()
    r = run(a.toolset, [x for x in a.datasets.split(',') if x] or None, with_agent=a.agent, library_blind=a.library_blind)
    print(table(r))
