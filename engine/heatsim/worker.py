"""A worker process for the shared job queue (heatsim/jobs.py): one per container in the cloud, any number of them.

  python -m heatsim.worker --pools heat=1            one heat simulation at a time (one container per SOLWEIG run)
  python -m heatsim.worker --pools photos=4          waits on WebODM / ClusterODM for up to 4 photo sets
Registers the job kinds by importing the engine's job handlers; serves no web requests.
"""
import argparse
import signal
import time

from . import analysis_api  # noqa: F401  registers the 'analysis' and 'assistant' handlers
from . import jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pools', default='photos=2,heat=1,assistant=1')
    a = ap.parse_args()
    w = jobs.Worker(jobs.parse_pools(a.pools)).start()
    print(f'worker {w.id} taking {w.pools}', flush=True)
    # container stopping (scale-in, update): take no new job, finish the one in hand (the cloud gives up to 10 min);
    # if the machine is killed anyway, the job goes back in line (jobs.recover)
    signal.signal(signal.SIGTERM, lambda *_: w.stop.set())
    try:
        while not w.stop.wait(5):
            pass
    except KeyboardInterrupt:
        w.stop.set()
    while w.busy:
        time.sleep(2)


if __name__ == '__main__':
    main()
