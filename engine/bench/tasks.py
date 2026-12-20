"""The task format, the three data groups and the runner.

One task = one folder in bench/tasks/<suite>/<task id>/:
  task.toml        id, suite, version, kind (capability | regression), split (dev | test | field), source
                   (synthetic | public | field), group (the person or site it comes from), oracle_source (where the
                   reference answer comes from: a document, a human label, a measurement; never the code tested),
                   must_fail (the simple systems that must NOT pass it)
  instruction.md   what is asked, in words
  input.json       what goes in
  oracle.json      the reference answer
The suite (SUITES below) says how the real system answers an input, how an answer is checked against the reference,
and which simple systems exist ("trivial": a system that answers nothing, "always normal", "always stop" ...).

Rules checked on every task (check()): the reference passes its own check; every simple system in must_fail fails it;
a person or site is never in both dev and test.
"""
import json
import tomllib
import zlib
from dataclasses import dataclass, field
from pathlib import Path

TASKS = Path(__file__).with_name('tasks')
SPLITS = ('dev', 'test', 'field')
KINDS = ('capability', 'regression')
SOURCES = ('synthetic', 'public', 'field')
TEST_SHARE = 0.3  # share of people / sites put in the final-test group


def assign_split(group: str, source: str) -> str:
    """Data group of a person or site: field data is always 'field'; otherwise a fixed draw from its name, so the same
    person or site always lands in the same group (never in both dev and test)."""
    if source == 'field':
        return 'field'
    return 'test' if zlib.crc32(group.encode()) % 1000 < TEST_SHARE * 1000 else 'dev'


@dataclass
class Task:
    path: Path
    meta: dict
    instruction: str
    input: dict
    oracle: dict
    problems: list = field(default_factory=list)

    @property
    def id(self) -> str:
        return self.meta['id']

    @property
    def suite(self) -> str:
        return self.meta['suite']


def load(path: Path) -> Task:
    meta = tomllib.loads((path / 'task.toml').read_text())
    t = Task(path, meta, (path / 'instruction.md').read_text() if (path / 'instruction.md').exists() else '',
             json.loads((path / 'input.json').read_text()), json.loads((path / 'oracle.json').read_text()))
    need = ('id', 'suite', 'version', 'kind', 'split', 'source', 'group', 'oracle_source')
    t.problems += [f'task.toml: missing "{k}"' for k in need if k not in meta]
    if meta.get('kind') not in KINDS:
        t.problems.append(f'kind must be one of {KINDS}')
    if meta.get('split') not in SPLITS:
        t.problems.append(f'split must be one of {SPLITS}')
    if meta.get('source') not in SOURCES:
        t.problems.append(f'source must be one of {SOURCES}')
    if meta.get('source') == 'field' and meta.get('split') != 'field':
        t.problems.append('field data must be in the "field" group')
    if not t.instruction.strip():
        t.problems.append('instruction.md is empty')
    return t


def all_tasks(root: Path = TASKS) -> list[Task]:
    return [load(p.parent) for p in sorted(root.glob('*/*/task.toml'))]


# ---------------------------------------------------------------------------------------------------- suites
def _limit_solve(inp: dict) -> dict:
    from central.engine import limits
    return {'limit_c': limits(inp['m_watts'])[inp['kind']]}


def _limit_check(ans: dict | None, oracle: dict) -> tuple[bool, str]:
    if not ans or ans.get('limit_c') is None:
        return False, 'no answer'
    d = abs(ans['limit_c'] - oracle['limit_c'])
    return d <= oracle.get('tolerance_c', 0.1), f"{ans['limit_c']} vs reference {oracle['limit_c']} (difference {d:.2f} C)"


SUITES = {
    # NIOSH 2016 heat limits (REL / RAL) at an effort M: the central engine's numbers vs values worked out from the
    # document's equations by hand
    'niosh_limits': {'solve': _limit_solve, 'check': _limit_check,
                     'trivial': {'empty': lambda inp: None,  # answers nothing
                                 'fixed_300w': lambda inp: _limit_solve({**inp, 'm_watts': 300})}},  # effort not measured
}


# ---------------------------------------------------------------------------------------------------- runner
def check(tasks: list[Task]) -> list[dict]:
    """Task-quality problems: format, reference must pass, simple systems must fail, no person/site in dev and test."""
    out = []
    for t in tasks:
        probs = list(t.problems)
        s = SUITES.get(t.suite)
        if s is None:
            probs.append(f'unknown suite {t.suite}')
        else:
            ok, why = s['check'](t.oracle, t.oracle)
            if not ok:
                probs.append(f'the reference fails its own check: {why}')
            for name in t.meta.get('must_fail', []):
                if name not in s['trivial']:
                    probs.append(f'unknown simple system {name}')
                elif s['check'](s['trivial'][name](t.input), t.oracle)[0]:
                    probs.append(f'simple system "{name}" passes: the test is too weak')
        out.append({'task': t.id, 'suite': t.suite, 'problems': probs})
    groups = {}
    for t in tasks:
        groups.setdefault(t.meta.get('group'), set()).add(t.meta.get('split'))
    for g, sp in groups.items():
        if {'dev', 'test'} <= sp:
            out.append({'task': f'group {g}', 'suite': '-', 'problems': [f'person/site "{g}" is in both dev and test']})
    return out


def run(tasks: list[Task], split: str | None = None, system: str = 'solguard') -> dict:
    """Runs the system (or a simple system) on the tasks of one data group. Returns per-task results and totals."""
    rows = []
    for t in tasks:
        if split and t.meta['split'] != split:
            continue
        s = SUITES[t.suite]
        solve = s['solve'] if system == 'solguard' else s['trivial'][system]
        try:
            ok, why = s['check'](solve(t.input), t.oracle)
        except Exception as e:  # noqa: BLE001 - a crash is a failed task, recorded
            ok, why = False, f'error: {e}'
        rows.append({'task': t.id, 'suite': t.suite, 'kind': t.meta['kind'], 'split': t.meta['split'], 'passed': ok,
                     'detail': why})
    n = len(rows)
    k = sum(r['passed'] for r in rows)
    return {'system': system, 'split': split or 'all', 'tasks': n, 'passed': k, 'rows': rows}
