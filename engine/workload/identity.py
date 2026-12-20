"""Who is who: link camera tracks to registered workers automatically from their wristbands' GPS.

A calibrated camera puts each tracked person on the site map (geometry.Ground: image -> site metres -> lon/lat).
Each wristband reports its GPS position. A track belongs to the worker whose GPS trail stays closest to it over
the time both exist. GPS on a wrist errs by a few metres and the error drifts slowly, so the score treats nearby
fixes as partly dependent (an effective sample count), and a link is made only when one worker is clearly more
likely than the others (posterior >= MIN_CONF) and no other track seen at the same time already has that worker.
Tracks break (occlusion, leaving the view); each piece is linked on its own, so a worker keeps their identity
across pieces and across cameras. Manual links in the dashboard always win.

Run the simulation study:  cd engine && .venv/bin/python -m workload.identity
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from heatsim.fileio import save_json

GPS_SIGMA_M = 5.0      # typical wrist GPS error (1 sigma, metres); configurable per device type
GPS_CORR_S = 10.0      # GPS errors are correlated over about this long: fixes closer in time count as one
MAX_GAP_S = 15.0       # interpolate between GPS fixes at most this far apart from the moment (each side)
MIN_OVERLAP_S = 10.0   # need at least this much shared time to decide
MIN_CONF = 0.8         # posterior probability needed to link automatically


def _to_m(lat, lon, lat0, lon0):
    """Local metres east/north of (lat0, lon0) (equirectangular; exact enough over a site)."""
    k = 111_320.0
    return np.c_[(np.asarray(lon) - lon0) * k * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * k]


def score(track: pd.DataFrame, gps: pd.DataFrame, sigma: float = GPS_SIGMA_M) -> dict | None:
    """Log-likelihood that one camera track (t [s], x, y metres) and one worker's GPS (t, x, y) are the same person.
    Returns None when they don't overlap long enough."""
    g = gps.sort_values('t')
    tt = track['t'].to_numpy(float)
    gt = g['t'].to_numpy(float)
    if len(gt) == 0:
        return None
    # GPS position at each track time, interpolated between the fixes before and after it, both near enough in time
    # (never extrapolated past the ends of the GPS trail)
    j = np.searchsorted(gt, tt)
    inside = (j > 0) & (j < len(gt))
    jj = np.clip(j, 1, len(gt) - 1)
    exact = np.isin(tt, gt)
    near = (inside & (tt - gt[jj - 1] <= MAX_GAP_S) & (gt[jj] - tt <= MAX_GAP_S)) | exact
    if near.sum() < 2 or tt[near].max() - tt[near].min() < MIN_OVERLAP_S:
        return None
    gx = np.interp(tt[near], gt, g['x'].to_numpy(float))
    gy = np.interp(tt[near], gt, g['y'].to_numpy(float))
    d2 = (track['x'].to_numpy(float)[near] - gx) ** 2 + (track['y'].to_numpy(float)[near] - gy) ** 2
    span = tt[near].max() - tt[near].min()
    n_eff = max(1.0, span / GPS_CORR_S)            # independent pieces of evidence
    # robust Gaussian: one wild fix (multipath) cannot sink a true match
    ll = -np.minimum(d2 / (2 * sigma ** 2), 8.0)
    return {'ll': float(ll.mean() * n_eff), 'median_m': float(np.sqrt(np.median(d2))), 'overlap_s': float(span), 'n': int(near.sum())}


STITCH_GAP_S = 30.0    # a track piece can continue another that ended at most this long before ...
STITCH_SPEED = 1.5     # ... within walking distance (m/s) ...
STITCH_SLACK_M = 1.5   # ... plus this, and only when no other piece could be the continuation


def stitch(tracks: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    """Chains of track pieces that clearly belong to one person (the camera lost them briefly): {chain id: [piece ids]}.
    A piece joins the end of another only if exactly one candidate is within reach; ambiguous cases (two people
    near each other) stay separate, so stitching never merges two people."""
    ends = {k: (v['t'].iloc[-1], v[['x', 'y']].iloc[-1].to_numpy()) for k, v in tracks.items()}
    starts = {k: (v['t'].iloc[0], v[['x', 'y']].iloc[0].to_numpy()) for k, v in tracks.items()}
    nxt, prev = {}, {}
    for b, (tb, pb) in sorted(starts.items(), key=lambda kv: kv[1][0]):
        cands = [a for a, (ta, pa) in ends.items() if a != b and a not in nxt and 0 <= tb - ta <= STITCH_GAP_S
                 and np.linalg.norm(pb - pa) <= STITCH_SPEED * (tb - ta) + STITCH_SLACK_M]
        # someone else visible at that moment and as close to the junction as the candidate makes it ambiguous
        reach = min((np.linalg.norm(pb - ends[a][1]) for a in cands), default=0.0) + STITCH_SLACK_M
        rivals = [k for k, v in tracks.items() if k != b and k not in cands and v['t'].iloc[0] <= tb <= v['t'].iloc[-1]
                  and np.linalg.norm(v[['x', 'y']].to_numpy()[np.argmin(np.abs(v['t'].to_numpy() - tb))] - pb) <= reach]
        if len(cands) == 1 and not rivals:
            nxt[cands[0]], prev[b] = b, cands[0]
    chains = {}
    for k in tracks:
        if k in prev:
            continue
        c = [k]
        while c[-1] in nxt:
            c.append(nxt[c[-1]])
        chains[k] = c
    return chains


def link(tracks: dict[str, pd.DataFrame], workers: dict[str, pd.DataFrame], sigma: float = GPS_SIGMA_M,
         min_conf: float = MIN_CONF, use_stitch: bool = True) -> dict[str, dict]:
    """Automatic links {track id: {'worker', 'confidence', 'median_m', 'overlap_s'}} (only confident ones).
    tracks / workers: DataFrames with columns t (s, shared clock), x, y (site metres). Pieces stitched into one chain
    are decided together (more shared time, more evidence) and all get the chain's link."""
    chains = stitch(tracks) if use_stitch else {k: [k] for k in tracks}
    joined = {c: pd.concat([tracks[p] for p in ps], ignore_index=True) for c, ps in chains.items()}
    out = _link(joined, workers, sigma, min_conf)
    return {p: {**out[c], 'chain': c if len(chains[c]) > 1 else None} for c, ps in chains.items() if c in out for p in ps}


def _link(tracks, workers, sigma, min_conf):
    cand = {}
    for tid, tr in tracks.items():
        s = {w: score(tr, g, sigma) for w, g in workers.items()}
        s = {w: v for w, v in s.items() if v is not None}
        if not s:
            continue
        ll = np.array([v['ll'] for v in s.values()])
        # "none of these" (an unregistered person, or a worker without a band): a flat alternative at 3 sigma
        none_ll = -min(9.0 / 2, 8.0) * max(1.0, max(v['overlap_s'] for v in s.values()) / GPS_CORR_S)
        p = np.exp(np.r_[ll, none_ll] - max(ll.max(), none_ll))
        p /= p.sum()
        best = int(np.argmax(p[:-1]))
        w = list(s)[best]
        cand[tid] = {'worker': w, 'confidence': round(float(p[best]), 3), 'median_m': round(s[w]['median_m'], 1),
                     'overlap_s': round(s[w]['overlap_s'], 1), 't0': float(tracks[tid]['t'].min()), 't1': float(tracks[tid]['t'].max())}
    # most confident first; a worker cannot be two tracks seen at the same time
    out = {}
    for tid, c in sorted(cand.items(), key=lambda kv: -kv[1]['confidence']):
        if c['confidence'] < min_conf:
            continue
        clash = any(cand[o]['worker'] == c['worker'] and cand[o]['t0'] < c['t1'] and c['t0'] < cand[o]['t1'] for o in out)
        if not clash:
            out[tid] = {k: c[k] for k in ('worker', 'confidence', 'median_m', 'overlap_s')}
    return out


def frames_from_lonlat(rows: pd.DataFrame, key: str, origin: tuple[float, float], t_ref: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """rows with columns key, time (timestamp), lat, lon -> {key: DataFrame(t s since t_ref, x, y metres)}."""
    out = {}
    d = rows.dropna(subset=['lat', 'lon'])
    for k, g in d.groupby(key):
        xy = _to_m(g['lat'], g['lon'], *origin)
        t = (pd.to_datetime(g['time']) - t_ref).dt.total_seconds().to_numpy()
        out[str(k)] = pd.DataFrame({'t': t, 'x': xy[:, 0], 'y': xy[:, 1]})
    return out


# ------------------------------------------------------------------ simulation study (no synchronised field data yet)

def _simulate(rng, n_workers=8, minutes=20, site=(60.0, 40.0), sigma=5.0, gps_every=5.0, close_pairs=2,
              cam_noise=0.3, seg=(20, 120)):
    """Workers walk between work spots and stay there; some pairs work side by side. GPS = truth + slowly drifting
    error (AR(1), correlation ~GPS_CORR_S); camera = truth + small noise, cut into track pieces with new IDs."""
    T = int(minutes * 60)
    truth = {}
    spots = rng.uniform([0, 0], site, size=(n_workers, 2))
    for k in range(close_pairs):  # side-by-side work: second worker 1.5-4 m from the first's spot
        a, b = 2 * k, 2 * k + 1
        if b < n_workers:
            spots[b] = spots[a] + rng.uniform(1.5, 4.0) * np.array([np.cos(th := rng.uniform(0, 6.3)), np.sin(th)])
    for w in range(n_workers):
        pos, out, t = spots[w].copy(), [], 0
        while t < T:
            stay = int(rng.uniform(60, 300))  # work at the spot
            jitter = pos + rng.normal(0, 0.5, size=(stay, 2))
            out.append(jitter)
            t += stay
            target = spots[w] + rng.normal(0, 6, 2) if rng.random() < 0.7 else rng.uniform([0, 0], site)
            steps = int(np.linalg.norm(target - pos) / 1.2) + 1  # walk at 1.2 m/s
            out.append(np.linspace(pos, target, steps))
            pos = target
            t += steps
        truth[w] = np.vstack(out)[:T]
    a = np.exp(-1 / GPS_CORR_S)
    gps, tracks, owner = {}, {}, {}
    for w, xy in truth.items():
        e = np.zeros((T, 2))
        e[0] = rng.normal(0, sigma, 2)
        for t in range(1, T):
            e[t] = a * e[t - 1] + np.sqrt(1 - a * a) * rng.normal(0, sigma, 2)
        ts = np.arange(0, T, gps_every).astype(int)
        gps[f'W{w}'] = pd.DataFrame({'t': ts, 'x': xy[ts, 0] + e[ts, 0], 'y': xy[ts, 1] + e[ts, 1]})
        t = 0
        while t < T:
            L = int(rng.uniform(*seg))
            gap = int(rng.uniform(0, 30)) if rng.random() < 0.5 else 0  # unseen for a while
            sl = slice(t, min(T, t + L))
            tid = f'c{len(tracks)}'
            tt = np.arange(sl.start, sl.stop)
            tracks[tid] = pd.DataFrame({'t': tt, 'x': xy[sl, 0] + rng.normal(0, cam_noise, len(tt)),
                                        'y': xy[sl, 1] + rng.normal(0, cam_noise, len(tt))})
            owner[tid] = f'W{w}'
            t += L + gap
    return tracks, gps, owner


def study(runs: int = 20, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    res = {}
    for sigma in (3.0, 5.0, 8.0, 12.0):
        for gps_every in (1.0, 5.0, 30.0):
            right = wrong = unl = 0.0
            for _ in range(runs):
                tracks, gps, owner = _simulate(rng, sigma=sigma, gps_every=gps_every)
                links = link(tracks, gps, sigma=sigma)
                for tid, tr in tracks.items():
                    dur = tr['t'].max() - tr['t'].min()
                    if tid not in links:
                        unl += dur
                    elif links[tid]['worker'] == owner[tid]:
                        right += dur
                    else:
                        wrong += dur
            tot = right + wrong + unl
            res[f'sigma{sigma:g}m_every{gps_every:g}s'] = {'linked_right': round(right / tot, 3), 'linked_wrong': round(wrong / tot, 3),
                                                           'not_linked': round(unl / tot, 3),
                                                           'precision': round(right / max(right + wrong, 1e-9), 3)}
            print(sigma, gps_every, res[f'sigma{sigma:g}m_every{gps_every:g}s'])
    return res


if __name__ == '__main__':
    out = Path(__file__).resolve().parents[2] / 'docs' / 'agents' / 'agent1-results.json'
    r = json.loads(out.read_text()) if out.exists() else {'results': {}}
    r['results']['G_gps_identity_simulation'] = {
        'setup': '8 workers on a 60 x 40 m site for 20 min, 2 pairs working side by side 1.5-4 m apart; camera tracks cut '
                 'into 20-120 s pieces with new IDs and gaps; wrist GPS = truth + drifting error (AR(1), ~10 s); '
                 'share of track time linked right / wrong / not linked (link threshold 0.8)', 'by_setting': study()}
    save_json(out, r, indent=1)
    print('wrote', out)
