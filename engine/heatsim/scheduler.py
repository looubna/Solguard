"""The one process that runs the engine's timed work when several engine copies serve users (they then run with
HEATSIM_LOOPS=0): morning runs, live stations and cameras, worker lifecycle, DJI link, resuming interrupted analyses.

  python -m heatsim.scheduler
"""
import threading

from .api import start_loops


def main():
    start_loops()
    print('scheduler running', flush=True)
    threading.Event().wait()


if __name__ == '__main__':
    main()
