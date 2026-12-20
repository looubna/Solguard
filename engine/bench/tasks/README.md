# SOLGUARD-Bench tasks

One folder per task: `tasks/<suite>/<task name>/`.

| File | What it holds |
|---|---|
| `task.toml` | Description card (see below) |
| `instruction.md` | What is asked, in plain words |
| `input.json` | What goes into the system |
| `oracle.json` | The reference answer, from an independent source (official document, human label, measurement), never from the code being tested |

## Fields in `task.toml`

| Field | Meaning |
|---|---|
| `id` | Unique name, `suite/task` |
| `suite` | Which collection; says how the system answers and how answers are checked (`bench/tasks.py`, `SUITES`) |
| `version` | `x.y.z` of the task |
| `kind` | `capability` (new, hard; a low score is expected) or `regression` (passed before, must keep passing) |
| `split` | `dev` (free to use while improving), `test` (frozen, only before a release), `field` (real site data, never used to adjust anything) |
| `source` | `synthetic`, `public` (published dataset) or `field` (our sites) |
| `group` | The person or site the task comes from. A group is never in both `dev` and `test` (`bench.tasks.assign_split` gives the group) |
| `oracle_source` | Where the reference answer comes from |
| `must_fail` | Simple systems that must NOT pass this task, e.g. `empty` (answers nothing), `fixed_300w` (effort not measured) |

## Rules checked by `python -m bench check`

1. The format is complete.
2. The reference answer passes its own check (otherwise the task is broken).
3. Every simple system in `must_fail` fails (otherwise the test is too weak).
4. No person or site is in both `dev` and `test`.

## Version of the whole collection (`bench/__init__.py`)

| Change | Which number | What to do |
|---|---|---|
| New tasks | first | Re-run everything |
| A checking program fixed | second | Re-score old runs |
| Description only | third | Nothing |
