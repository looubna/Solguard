"""One clock for the engine: everything that asks "what time is it?" reads it here. Live, it is the computer's clock.
A test can set it (chain/eval_chain.Env sets mid-afternoon of today): the clock then runs on from that time at the
normal pace, so a generated shift never crosses midnight and the answers do not depend on the hour the tests are run
(before 14 Nov 2026 the whole-chain tests refused to run between 00:00 and 04:00).
Not used for login sessions (heatsim/auth.py) and the live camera loop (workload/live.py): those always need real time.
"""
import contextlib
import datetime as dt

import pandas as pd

_offset: pd.Timedelta | None = None  # added to the computer's clock while a test has set it


def now(tz=None) -> pd.Timestamp:
    """Like pd.Timestamp.now(tz)."""
    t = pd.Timestamp.now(tz=tz)
    return t + _offset if _offset is not None else t


def now_local() -> dt.datetime:
    """Like datetime.now().astimezone(): local time with its offset."""
    return now().to_pydatetime().astimezone()


def now_naive() -> dt.datetime:
    """Like datetime.now(): local time without an offset."""
    return now().to_pydatetime()


def today() -> dt.date:
    return now().date()


@contextlib.contextmanager
def set_to(t: pd.Timestamp):
    """Run the clock from local time t (naive) until the block ends."""
    global _offset
    saved = _offset
    _offset = pd.Timestamp(t) - pd.Timestamp.now()
    try:
        yield
    finally:
        _offset = saved
