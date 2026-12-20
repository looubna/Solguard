"""  .venv/bin/python -m bench card                 report card of today's results (docs/bench/<version>/)
  .venv/bin/python -m bench check                every task: format, reference passes, simple systems fail, no leaks
  .venv/bin/python -m bench run [--split dev]    run the system on the tasks of one data group (and the simple systems)
"""
import argparse
import json
import sys

from bench import VERSION, card, tasks as T


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='bench')
    ap.add_argument('cmd', choices=['card', 'check', 'run'])
    ap.add_argument('--split', choices=T.SPLITS)
    a = ap.parse_args(argv)
    if a.cmd == 'card':
        card.main()
        return 0
    ts = T.all_tasks()
    if a.cmd == 'check':
        bad = [r for r in T.check(ts) if r['problems']]
        print(f'{len(ts)} tasks checked, {len(bad)} with problems')
        for r in bad:
            print(' ', r['task'], '->', '; '.join(r['problems']))
        return 1 if bad else 0
    out = card.OUT / 'runs'
    out.mkdir(parents=True, exist_ok=True)
    systems = ['solguard'] + sorted({n for s in T.SUITES.values() for n in s['trivial']})
    res = {s: T.run(ts, a.split, s) for s in systems}
    for s, r in res.items():
        print(f"{s:12s} {r['passed']}/{r['tasks']} tasks passed ({r['split']})")
    (out / f"run_{a.split or 'all'}.json").write_text(json.dumps({'version': VERSION, **res}, indent=1))
    return 0 if res['solguard']['passed'] == res['solguard']['tasks'] else 1


if __name__ == '__main__':
    sys.exit(main())
