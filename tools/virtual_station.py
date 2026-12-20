"""Virtual weather station: replay a station file (one day of 10-min readings) as today's live data, streamed over a
WebSocket exactly as a real station does (or posted over HTTP with --http), to test the site's stations, the morning run
and its hourly updates without hardware.

The file's clock times are moved to today: readings up to now are sent at once (as a logger catching up from its
memory), then each reading when its time comes. --offset shifts the temperatures (e.g. +3 for a second station placed in
the sun, to see the disagreement warning). The values are the file's (e.g. Pully on 3 Aug 2017), not today's weather.

Usage (station and key from the dashboard: Site heat -> Details -> Weather stations -> Add station):
  engine/.venv/bin/python tools/virtual_station.py --site site-62ed --station s1 --key KEY \\
      --file ~/Downloads/heat-test-construction-site/station_pully_2017-08-03_hottest_day.csv --minutes 60
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx
import pandas as pd


def load(a) -> pd.DataFrame:
    d = pd.read_csv(Path(a.file).expanduser())
    t = pd.to_datetime(d.time)
    d['send_at'] = pd.Timestamp.now().normalize() + (t - t.dt.normalize())  # same clock time, today
    d['ta'] = d.ta + a.offset
    return d


def reading(r, cols) -> dict:
    return {'time': r.send_at.isoformat(timespec='seconds'), **{c: float(r[c]) for c in cols}}


async def stream(a, d: pd.DataFrame, cols: list[str]):
    """Stream as a real station should: reconnect after a dropped connection (engine restart, network) and resend
    whatever was not acknowledged; readings measured meanwhile are sent on reconnect."""
    import websockets
    url = a.engine.replace('http', 'ws', 1) + f'/analyses/{a.site}/stations/{a.station}/stream'
    sent = pd.Series(False, index=d.index)
    end = time.time() + a.minutes * 60
    wait = 2
    while time.time() < end:
        try:
            async with websockets.connect(url) as ws:
                await ws.send(json.dumps({'key': a.key}))
                hello = json.loads(await ws.recv())
                if 'error' in hello:
                    raise SystemExit(f'station refused: {hello["error"]}')
                print('connected:', hello, flush=True)
                wait = 2
                while True:
                    due = ~sent & (d.send_at <= pd.Timestamp.now())
                    if due.sum() > 1:  # catching up (start, or after a dropped connection)
                        await ws.send(json.dumps({'readings': [reading(r, cols) for _, r in d[due].iterrows()]}))
                        print(f'{pd.Timestamp.now():%H:%M:%S} sent {int(due.sum())} readings ->', await ws.recv(), flush=True)
                    elif due.any():
                        r = d[due].iloc[0]
                        await ws.send(json.dumps(reading(r, cols)))
                        print(f'{pd.Timestamp.now():%H:%M:%S} {r.send_at:%H:%M} {r.ta:.1f} °C ->', await ws.recv(), flush=True)
                    sent |= due
                    if time.time() >= end:
                        return
                    await asyncio.sleep(a.every)
        except (OSError, websockets.ConnectionClosed) as e:
            print(f'{pd.Timestamp.now():%H:%M:%S} connection lost ({e}); retrying in {wait} s', flush=True)
            await asyncio.sleep(wait)
            wait = min(60, wait * 2)


def post(a, d: pd.DataFrame, cols: list[str]):
    url = f'{a.engine}/analyses/{a.site}/stations/{a.station}/readings'

    def send(rows):
        if len(rows):
            res = httpx.post(url, json={'readings': [reading(r, cols) for _, r in rows.iterrows()]}, headers={'X-Device-Key': a.key}, timeout=30)
            print(f'{pd.Timestamp.now():%H:%M:%S} sent {len(rows)} readings -> {res.status_code} {res.text[:80]}', flush=True)
            res.raise_for_status()
    sent = d.send_at <= pd.Timestamp.now()
    send(d[sent])
    end = time.time() + a.minutes * 60
    while time.time() < end:
        time.sleep(a.every)
        due = ~sent & (d.send_at <= pd.Timestamp.now())
        send(d[due])
        sent |= due


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', default='http://localhost:8000')
    ap.add_argument('--site', required=True)
    ap.add_argument('--station', default='s1')
    ap.add_argument('--key', required=True)
    ap.add_argument('--file', required=True)
    ap.add_argument('--minutes', type=int, default=60, help='how long to keep sending live')
    ap.add_argument('--every', type=int, default=20, help='seconds between checks for readings that are due')
    ap.add_argument('--offset', type=float, default=0.0, help='°C added to the air temperature (a second station)')
    ap.add_argument('--http', action='store_true', help='post over HTTP instead of streaming over a WebSocket')
    a = ap.parse_args()
    d = load(a)
    cols = [c for c in ('ta', 'rh', 'ghi', 'ws') if c in d]
    post(a, d, cols) if a.http else asyncio.run(stream(a, d, cols))


if __name__ == '__main__':
    main()
