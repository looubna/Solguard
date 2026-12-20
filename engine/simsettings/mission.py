"""Mission test: can a user give drone data and weather, choose no SOLWEIG setting, and still get accurate heat outputs?

Three contestants on the 6 field datasets (each scored on data it was not tuned on):
  defaults   a non-expert keeps the SOLWEIG library / tutorial values (benchmark.library_values)
  automatic  what the product does: Agent 5's rules (fit without the scored dataset) + the AI agent's saved
             proposal for that dataset (benchmark JSON; no new paid model calls)
  expert     the SOLWEIG authors' own published run on their own Gothenburg sites (Tmrt RMSE only)
Scored outputs: Tmrt against the measurement, and the indices users read (UTCI, PET, WBGT), each computed twice with
the same weather: once from the measured Tmrt and once from the simulated Tmrt. The difference is the error the
simulation adds; "wrong level" = the heat-stress class (what triggers an alert) differs.

Run:  cd engine && .venv/bin/python -m simsettings.mission      writes docs/agents/agent5_mission.json
"""
import datetime as dt
import json

import numpy as np

from heatsim import indices, wbgt

from . import agent as base
from . import benchmark as bm
from . import facts as facts_mod
from . import fit, llm_agent, rules

EXPERT = {'V4-KR': [6.5, 6.5], 'V4-GA': [3.3, 4.9], 'V4-GVC': [3.6, 6.9]}  # VALIDATION.md of UMEP-dev/solweig
PET_CLASSES = [(23, 'Slight heat stress'), (29, 'Moderate heat stress'), (35, 'Strong heat stress'), (41, 'Extreme heat stress')]
PERSON = {'met': 80 / 58.2, 'clo': 0.9, 'age': 35, 'weight': 75, 'height': 1.8, 'position': 'standing'}  # SOLWEIG's default person


def met_lookup(folder) -> dict:
    """{'YYYY-MM-DDTHH:MM': (ta, rh, ws)} from the UMEP met file, keyed like SOLWEIG's output stamps (fit.sample)."""
    out = {}
    for line in (folder / 'met.txt').read_text().splitlines()[1:]:
        p = line.split()
        if len(p) < 15:
            continue
        t = dt.datetime(int(p[0]), 1, 1) + dt.timedelta(days=int(p[1]) - 1, hours=int(p[2]), minutes=int(float(p[3])))
        ws = float(p[9])
        out[t.strftime('%Y-%m-%dT%H:%M')] = (float(p[11]), float(p[10]), ws if ws >= 0 else np.nan)
    return out


def pet(tmrt, ta, rh, ws):
    from pythermalcomfort.models import pet_steady
    return float(pet_steady(tdb=ta, tr=tmrt, v=max(ws, 0.1), rh=rh, **PERSON).pet)


def pet_level(v: float) -> int:
    return int(np.searchsorted([b for b, _ in PET_CLASSES], v, side='right'))


def index_values(tmrt: float, ta: float, rh: float, ws: float) -> dict:
    return {'utci': float(indices.utci(np.array([tmrt]), ta, rh, ws)[0]),
            'wbgt': float(wbgt.wbgt_paper(np.array([tmrt]), ta, rh, ws)[0][0]),
            'pet': pet(tmrt, ta, rh, ws)}


def level(name: str, v: float) -> int:
    return pet_level(v) if name == 'pet' else int(indices.level(name, v))


def hours(cases: list[dict], changes: dict | None, out: str) -> list[dict]:
    """Every measured hour with simulated and measured Tmrt and the weather of that hour."""
    from .trial import discard, solweig_only
    rows = []
    for c in cases:
        sol = c['folder'] / 'solweig' if not changes else solweig_only(c['folder'], {**c['ground'], **changes}, out=out)
        met = met_lookup(c['folder'])
        sampled = fit.sample(sol, c['pairs'])
        if changes:
            discard(sol)
        for (t, _, _, obs), sim in zip(c['pairs'], sampled):
            w = met.get(t)
            if w and np.isfinite(sim) and np.isfinite(obs):
                rows.append({'t': t, 'sim': float(sim), 'obs': float(obs), 'ta': w[0], 'rh': w[1],
                             'ws': w[2] if np.isfinite(w[2]) else 1.0})
    return rows


def errors(rows: list[dict]) -> dict:
    """Tmrt RMSE/bias and, per index, RMSE of (from simulated − from measured) and the share of hours with a wrong level."""
    d = np.array([r['sim'] - r['obs'] for r in rows])
    res = {'n': len(rows), 'tmrt': {'rmse': round(float(np.sqrt(np.mean(d ** 2))), 2), 'bias': round(float(d.mean()), 2)}}
    for name in ('utci', 'pet', 'wbgt'):
        diff, wrong = [], 0
        for r in rows:
            a = r.setdefault('_obs', index_values(r['obs'], r['ta'], r['rh'], r['ws']))[name]
            b = r.setdefault('_sim', index_values(r['sim'], r['ta'], r['rh'], r['ws']))[name]
            diff.append(b - a)
            wrong += level(name, a) != level(name, b)
        diff = np.array(diff)
        res[name] = {'rmse': round(float(np.sqrt(np.mean(diff ** 2))), 2), 'bias': round(float(diff.mean()), 2),
                     'wrongLevelPct': round(100 * wrong / max(len(rows), 1), 1)}
    return res


def paired(a: list[dict], b: list[dict], n: int = 2000, seed: int = 0) -> dict:
    """RMSE(b) − RMSE(a) on the same hours, with a 95 % bootstrap interval (negative = b is more accurate)."""
    ea = np.array([r['sim'] - r['obs'] for r in a])
    eb = np.array([r['sim'] - r['obs'] for r in b])
    rm = lambda e: np.sqrt(np.mean(e ** 2))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ea), (n, len(ea)))
    boot = np.sqrt((eb[idx] ** 2).mean(1)) - np.sqrt((ea[idx] ** 2).mean(1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    verdict = 'better' if hi < 0 else 'worse' if lo > 0 else 'same' if np.allclose(ea, eb) else 'no clear difference'
    return {'diff': round(float(rm(eb) - rm(ea)), 2), 'ci95': [round(float(lo), 2), round(float(hi), 2)],
            'closerHoursPct': round(100 * float(np.mean(np.abs(eb) < np.abs(ea) - 1e-9)), 1), 'verdict': verdict}


def automatic_changes(d: str, cases: list[dict], legacy: dict, agent_row: dict | None) -> tuple[dict, dict]:
    f = facts_mod.site_facts(cases[0]['folder'])
    rule_vals = {c['key']: c['value'] for c in rules.choose(f, bm.fitted_without(d))}
    prop = (agent_row or {}).get('allProposed') or {}
    return bm.trialable({**rule_vals, **prop}, legacy), prop


def run(progress=print) -> dict:
    prev = json.loads((bm.DOCS / 'agent5_benchmark_plus.json').read_text())['datasets']
    out = {'generated': dt.datetime.now().isoformat(timespec='seconds'), 'person': PERSON, 'datasets': {}}
    alla, allb = [], []
    for d, cases in llm_agent.field_cases().items():
        for c in cases:
            bm.ensure_site_files(c['folder'])
        legacy = {**base.LEGACY, **cases[0]['ground']}
        f = facts_mod.site_facts(cases[0]['folder'])
        lib = bm.library_values(d, bool(f.get('measuredSplit')))
        lch = {k: v for k, v in lib.items() if k not in ('CELL', 'MARGIN', 'WALL_LIMIT', 'TRANS_VEG', 'ANISO')
               and not base._same(legacy.get(k), v)}
        ach, prop = automatic_changes(d, cases, legacy, prev.get(d, {}).get('agent'))
        a = hours(cases, lch, 'mission_defaults')
        b = hours(cases, ach, 'mission_auto') if ach != lch else [dict(r) for r in a]
        alla += a
        allb += b
        row = {'place': llm_agent.FIELD.get(d, ''), 'defaults': {'changes': lch, **errors(a)},
               'automatic': {'changes': ach, 'agentProposed': prop, **errors(b)}, 'compare': paired(a, b)}
        if d in EXPERT:
            row['expertTmrtRmse'] = EXPERT[d]
        out['datasets'][d] = row
        progress(f"{d}: Tmrt defaults {row['defaults']['tmrt']['rmse']} vs automatic {row['automatic']['tmrt']['rmse']} °C "
                 f"({row['compare']['verdict']}); UTCI {row['defaults']['utci']['rmse']} vs {row['automatic']['utci']['rmse']}")
    rows = out['datasets'].values()
    out['all'] = {'defaults': errors(alla), 'automatic': errors(allb), 'compare': paired(alla, allb),
                  'neverWorse': sum(r['compare']['verdict'] != 'worse' for r in rows), 'datasets': len(rows),
                  'meanTmrtRmse': {k: round(float(np.mean([r[k]['tmrt']['rmse'] for r in rows])), 2) for k in ('defaults', 'automatic')}}
    (bm.DOCS / 'agent5_mission.json').write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == '__main__':
    r = run()
    print(json.dumps(r['all'], indent=1))
