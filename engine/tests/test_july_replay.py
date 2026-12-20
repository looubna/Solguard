"""Frozen regression: the July replay site (3 workers, 15 July 2026, 13:00-15:28) through the real dashboard path must
give exactly the stored answer for every worker (level, instruction, limit, used-to-heat status, reasons, rest minutes,
heat). A change here is either a bug or a deliberate change: then look at the difference and store the new answer with
UPDATE_REPLAY=1 .venv/bin/python -m pytest tests/test_july_replay.py (and say why in the change)."""
import json
import os
import shutil
from pathlib import Path

import pytest

from chain import eval_chain as E

SITE = Path(__file__).resolve().parents[1] / 'data' / 'test_sites' / 'site-8f0a-july-replay'
EXPECTED = Path(__file__).parent / 'fixtures' / 'july_replay_expected.json'


def _copy(dst: Path):
    """The replay's own files are copied; its links to the main site's maps point at the originals (only read)."""
    dst.mkdir()
    for p in SITE.iterdir():
        if p.is_symlink():
            (dst / p.name).symlink_to(p.resolve())
        elif p.is_dir():
            shutil.copytree(p, dst / p.name)
        else:
            shutil.copy2(p, dst / p.name)


def replay() -> dict:
    with E.Env() as env:
        _copy(env.api.ROOT / SITE.name)
        med = env.client.get(f'/analyses/{SITE.name}/workers', params={'detail': 'true'}).json()
        sup = env.client.get(f'/analyses/{SITE.name}/workers').json()
    out = {w['id']: E.summary(w) for w in med['workers']}
    for w in sup['workers']:
        out[w['id']]['privacy'] = E.privacy(w)
    return dict(sorted(out.items()))


@pytest.mark.skipif(not SITE.is_dir(), reason='the July replay site data is not in the public repository')
def test_july_replay_gives_the_stored_answer():
    got = replay()
    if os.environ.get('UPDATE_REPLAY'):
        EXPECTED.write_text(json.dumps(got, indent=1, sort_keys=True) + '\n')
    want = json.loads(EXPECTED.read_text())
    diff = {w: {k: (want.get(w, {}).get(k), v) for k, v in s.items() if want.get(w, {}).get(k) != v} for w, s in got.items()}
    assert set(got) == set(want) and not any(diff.values()), f'(stored, now): {diff}'
    assert all(not s['privacy'] for s in got.values())
