"""Virtual wristbands: replay a wristband file as live data to the dashboard's live endpoint (no hardware needed).

Each worker's readings are shifted so they line up with the clock: the first --backfill minutes are sent at once (as a
phone app uploading what it buffered), then readings are sent when their time comes, in batches every --every seconds,
as a gateway would. Battery drains slowly; --drop sends nothing for one worker after a while to show "No signal".
--gps adds simulated positions (the sample file has none): each worker walks slowly around a spot inside the site
boundary, so the map pins can be tested. They are not real positions.

Usage (key from the dashboard: Workers -> Connect live wristbands):
  engine/.venv/bin/python tools/virtual_wristband.py --site site-8f0a --key KEY \\
      --file ~/Downloads/heat-test-construction-site/wristband_crew_2023-11-07.csv --backfill 120 --minutes 30 --gps
"""
import argparse
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd


def inside(x, y, ring):
    """Point in polygon (ray casting); ring = [[lon, lat], ...]."""
    hit = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def simulated_walks(d: pd.DataFrame, ring: list, seed: int = 7) -> pd.DataFrame:
    """Each worker: a work spot inside the boundary, then a slow random walk (about 1 m per reading) kept inside it."""
    rng = np.random.default_rng(seed)
    lon0, lat0 = np.array(ring).min(axis=0)
    lon1, lat1 = np.array(ring).max(axis=0)
    m_lat, m_lon = 1 / 111320, 1 / (111320 * np.cos(np.radians((lat0 + lat1) / 2)))
    d = d.copy()
    d['lat'], d['lon'] = np.nan, np.nan
    for w, idx in d.groupby('worker').groups.items():
        while True:
            x, y = rng.uniform(lon0, lon1), rng.uniform(lat0, lat1)
            if inside(x, y, ring):
                break
        for i in sorted(idx, key=lambda i: d.at[i, 'time']):
            nx, ny = x + rng.normal(0, 1.2) * m_lon, y + rng.normal(0, 1.2) * m_lat
            if inside(nx, ny, ring):
                x, y = nx, ny
            d.at[i, 'lat'], d.at[i, 'lon'] = round(y, 7), round(x, 7)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', default='http://localhost:8000')
    ap.add_argument('--site', required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--file', required=True)
    ap.add_argument('--backfill', type=int, default=120, help='minutes of history sent at once')
    ap.add_argument('--minutes', type=int, default=30, help='how long to keep sending live')
    ap.add_argument('--every', type=int, default=20, help='seconds between batches')
    ap.add_argument('--drop', default='', help='worker whose wristband goes silent after 2 minutes of live sending')
    ap.add_argument('--gps', action='store_true', help='add simulated positions inside the site boundary')
    a = ap.parse_args()

    d = pd.read_csv(Path(a.file).expanduser())
    d['time'] = pd.to_datetime(d['time'])
    start = d.time.min() + pd.Timedelta(minutes=60)  # skip the first hour (wristbands being put on)
    now = pd.Timestamp.now().floor('s')
    d['send_at'] = now + (d.time - start) - pd.Timedelta(minutes=a.backfill)
    d = d[(d.send_at >= now - pd.Timedelta(minutes=a.backfill)) & (d.send_at <= now + pd.Timedelta(minutes=a.minutes))]
    if a.gps:
        ring = httpx.get(f'{a.engine}/analyses/{a.site}', timeout=30).json()['boundary']['geometry']['coordinates'][0][:-1]
        d = simulated_walks(d, ring)
    d['battery'] = (90 - (d.send_at - d.send_at.min()).dt.total_seconds() / 3600 * 6).clip(5, 100).round()
    cols = [c for c in ('worker', 'hr', 'temp', 'steps', 'lat', 'lon', 'lang') if c in d]
    url = f'{a.engine}/analyses/{a.site}/live/readings'
    head = {'X-Device-Key': a.key}

    def send(rows):
        if rows.empty:
            return
        batch = [{**{c: (None if pd.isna(r[c]) else r[c]) for c in cols}, 'time': r.send_at.isoformat(), 'battery': r.battery}
                 for _, r in rows.iterrows()]
        res = httpx.post(url, json={'readings': batch}, headers=head, timeout=30)
        print(f'{pd.Timestamp.now():%H:%M:%S} sent {len(batch)} readings -> {res.status_code} {res.text[:80]}', flush=True)
        res.raise_for_status()

    sent = d.send_at <= now
    send(d[sent])  # backfill
    t_end = time.time() + a.minutes * 60
    live_start = pd.Timestamp.now()
    while time.time() < t_end:
        time.sleep(a.every)
        due = (~sent) & (d.send_at <= pd.Timestamp.now())
        if a.drop and pd.Timestamp.now() - live_start > pd.Timedelta(minutes=2):
            due &= d.worker != a.drop
        send(d[due])
        sent |= due


if __name__ == '__main__':
    main()
