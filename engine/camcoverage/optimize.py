"""Camera placement optimization: objective, greedy baseline and genetic algorithm. Deterministic for a given seed.

Objective (maximize)   J = a*Cw - b*N - g*O - d*K - l*B + m*D2
  Cw  weighted coverage ratio (Kim et al. 2019 Eq. 1 / 8, WVCR) at the chosen level (default: worker detectable)
  N   number of cameras
  O   overlap on normal and medium cells: sum w*max(n-1, 0) / sum w (Tran et al. 2024 Eq. 4, weighted)
  K   cost / reference cost (Kim Eq. 2: unit price x N + installation cost of each spot)
  B   share of high-priority weight left uncovered (critical blind spots)
  D2  share of high-priority weight seen by two cameras or more (SOLGUARD addition: workers hide each other)
Constraints: one camera per spot (Kim Eq. 6), budget (Kim Eq. 3), optional minimum coverage of high zones.
The greedy and the GA are kept as baselines; the plan itself comes from the exact MILP below (`solve`).
"""
import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass
class Problem:
    M: sparse.csr_matrix      # configs x cells, 1 = covered at the optimized level
    w: np.ndarray             # cell weights
    high: np.ndarray          # bool: high-priority cells
    spot: np.ndarray          # config -> spot index
    cost: np.ndarray          # config -> camera price + installation cost of its spot
    pan_i: np.ndarray         # config -> pan step index
    tilt_i: np.ndarray        # config -> tilt index
    n_pan: int
    n_tilt: int
    cfg: dict

    def __post_init__(self):
        self.high = np.asarray(self.high, bool)
        self.W = max(float(self.w.sum()), 1e-9)
        self.WH = float(self.w[self.high].sum())
        self.w_low = np.where(self.high, 0.0, self.w)
        self.w_high = np.where(self.high, self.w, 0.0)
        budget = self.cfg.get('budget')
        self.Kref = float(budget) if budget else max(float(np.max(self.cost)) * (self.cfg.get('max_cameras') or 8), 1.0)
        self.rows = [self.M.indices[self.M.indptr[i]:self.M.indptr[i + 1]] for i in range(self.M.shape[0])]
        # config lookup by (spot, pan, tilt) for local moves
        self.key = {(int(s), int(p), int(t)): i for i, (s, p, t) in enumerate(zip(self.spot, self.pan_i, self.tilt_i))}

    def counts(self, sel) -> np.ndarray:
        if len(sel) == 0:
            return np.zeros(len(self.w), np.int32)
        return np.bincount(np.concatenate([self.rows[i] for i in sel]), minlength=len(self.w))

    def metrics(self, sel) -> dict:
        sel = list(sel)
        cnt = self.counts(sel)
        cov = cnt > 0
        o = self.cfg['objective']
        cw = float((self.w * cov).sum() / self.W)
        ov = float((self.w_low * np.maximum(cnt - 1, 0)).sum() / self.W)
        k = float(self.cost[sel].sum()) if sel else 0.0
        b = float((self.w_high * ~cov).sum() / self.WH) if self.WH else 0.0
        d2 = float((self.w_high * (cnt >= 2)).sum() / self.WH) if self.WH else 0.0
        j = o['alpha'] * cw - o['beta'] * len(sel) - o['gamma'] * ov - o['delta'] * k / self.Kref - o['lambda'] * b + o['mu'] * d2
        feasible = True
        if self.cfg.get('budget') and k > self.cfg['budget']:
            feasible, j = False, j - 10.0
        mc = self.cfg.get('min_critical_coverage')
        if mc and self.WH and (1 - b) < mc:
            feasible, j = False, j - 1.0 * (mc - (1 - b))
        if len(set(self.spot[sel].tolist())) < len(sel):
            feasible, j = False, j - 10.0
        return {'J': round(j, 5), 'weightedCoverage': round(cw, 4), 'criticalCoverage': round(1 - b, 4) if self.WH else None,
                'criticalDouble': round(d2, 4) if self.WH else None, 'overlap': round(ov, 4), 'cameras': len(sel),
                'cost': round(k), 'feasible': feasible}

    def J(self, sel) -> float:
        return self.metrics(sel)['J']


def greedy(P: Problem, max_n: int | None = None) -> dict:
    """Add the camera with the largest objective gain until no camera improves it (or the limit / budget is reached);
    keeps going while a required minimum coverage of high zones is not met. Records the curve (one point per N)."""
    t0 = time.perf_counter()
    max_n = max_n or P.cfg.get('max_cameras') or int(P.spot.max()) + 1
    o = P.cfg['objective']
    sel, curve = [], []
    used = np.zeros(P.spot.max() + 1, bool)
    budget = P.cfg.get('budget')
    while len(sel) < max_n:
        cnt = P.counts(sel)
        cov = cnt > 0
        gain = o['alpha'] * (P.M @ (P.w * ~cov)) / P.W
        gain -= o['gamma'] * (P.M @ (P.w_low * cov)) / P.W
        if P.WH:
            gain += o['lambda'] * (P.M @ (P.w_high * ~cov)) / P.WH + o['mu'] * (P.M @ (P.w_high * (cnt == 1))) / P.WH
        gain -= o['beta'] + o['delta'] * P.cost / P.Kref
        bad = used[P.spot]
        if budget:
            bad |= (P.cost[sel].sum() if sel else 0) + P.cost > budget
        gain[bad] = -np.inf
        best = int(np.argmax(gain))
        need = P.cfg.get('min_critical_coverage') and P.WH and (P.metrics(sel)['criticalCoverage'] or 0) < P.cfg['min_critical_coverage']
        if not np.isfinite(gain[best]) or (gain[best] <= 0 and not need):
            break
        sel.append(best)
        used[P.spot[best]] = True
        curve.append({'n': len(sel), **P.metrics(sel)})
    return {'method': 'greedy', 'selection': sel, 'curve': curve, **P.metrics(sel), 'seconds': round(time.perf_counter() - t0, 2)}


def _repair(P: Problem, genes: np.ndarray, rng) -> np.ndarray:
    """One camera per spot: a repeated spot gets a random configuration on a free spot."""
    seen = set()
    for i, g in enumerate(genes):
        s = int(P.spot[g])
        if s in seen:
            free = np.flatnonzero(~np.isin(P.spot, list(seen | {int(P.spot[x]) for x in genes})))
            if len(free):
                genes[i] = rng.choice(free)
            s = int(P.spot[genes[i]])
        seen.add(s)
    return genes


def _local(P: Problem, g: int, rng) -> int:
    """Same spot, neighbouring pan or tilt."""
    s, p, t = int(P.spot[g]), int(P.pan_i[g]), int(P.tilt_i[g])
    if rng.random() < 0.6:
        p = (p + rng.choice([-1, 1])) % P.n_pan
    else:
        t = int(np.clip(t + rng.choice([-1, 1]), 0, P.n_tilt - 1))
    return P.key.get((s, p, t), g)


def genetic(P: Problem, n: int, seed: int = 1, init: list | None = None) -> dict:
    """Kim et al. 2019 settings: random feasible start, stochastic uniform selection, 5 % elite, 80 % crossover / 20 %
    mutation of the rest, crossover never splits a camera's location from its orientation, mutation = small step
    (pan/tilt) or a fresh random configuration; stop after `stall` unchanged generations or `generations`."""
    t0 = time.perf_counter()
    g = P.cfg['ga']
    rng = np.random.default_rng(seed)
    C = P.M.shape[0]
    pop = [_repair(P, rng.choice(C, n, replace=False), rng) for _ in range(g['population'])]
    if init:
        pop[0] = _repair(P, np.array(init[:n] + list(rng.choice(C, max(0, n - len(init)), replace=False))), rng)
    fit = np.array([P.J(x) for x in pop])
    best, best_fit, stall, gens, history = pop[int(fit.argmax())].copy(), fit.max(), 0, 0, []
    n_elite = max(1, int(round(g['elite'] * g['population'])))
    while gens < g['generations'] and stall < g['stall']:
        gens += 1
        order = np.argsort(-fit)
        new = [pop[i].copy() for i in order[:n_elite]]
        # stochastic uniform selection (fitness-proportional, shifted to positive)
        f = fit - fit.min() + 1e-6
        k = g['population'] - n_elite
        step = f.sum() / k
        pts = rng.random() * step + step * np.arange(k)
        parents = np.searchsorted(np.cumsum(f), pts).clip(0, len(pop) - 1)
        n_cross = int(round(g['crossover'] * k))
        for j in range(k):
            a = pop[parents[j]].copy()
            if j < n_cross:
                b = pop[parents[rng.integers(k)]]
                mask = rng.random(n) < 0.5  # whole cameras swap: location and orientation stay together
                a[mask] = b[mask]
            else:
                for i in range(n):
                    if rng.random() < max(1.0 / n, 0.3):
                        a[i] = _local(P, int(a[i]), rng) if rng.random() < 0.5 else rng.integers(C)
            new.append(_repair(P, a, rng))
        pop = new
        fit = np.array([P.J(x) for x in pop])
        if fit.max() > best_fit + 1e-9:
            best, best_fit, stall = pop[int(fit.argmax())].copy(), fit.max(), 0
        else:
            stall += 1
        history.append(round(float(best_fit), 5))
    sel = [int(x) for x in best]
    return {'method': 'genetic', 'seed': seed, 'selection': sel, 'generations': gens, 'history': history, **P.metrics(sel),
            'seconds': round(time.perf_counter() - t0, 2)}


def compare(P: Problem) -> dict:
    """Greedy, then the GA at the greedy camera count (several seeds: stability), and the GA started from the greedy
    answer; the better feasible answer is recommended."""
    gr = greedy(P)
    n = max(gr['cameras'], 1)
    runs = [genetic(P, n, seed=s) for s in P.cfg['ga']['seeds']]
    seeded = genetic(P, n, seed=P.cfg['ga']['seeds'][0], init=gr['selection'])
    js = [r['J'] for r in runs]
    ga_best = max(runs + [seeded], key=lambda r: (r['feasible'], r['J']))
    best = max([gr, ga_best], key=lambda r: (r['feasible'], r['J']))
    return {'greedy': gr, 'genetic': {'runs': [{k: r[k] for k in ('seed', 'J', 'weightedCoverage', 'criticalCoverage', 'overlap',
                                                                   'cameras', 'generations', 'seconds', 'feasible')} for r in runs],
                                       'seededWithGreedy': {k: seeded[k] for k in ('J', 'weightedCoverage', 'criticalCoverage', 'overlap', 'generations', 'seconds')},
                                       'stability': {'meanJ': round(float(np.mean(js)), 5), 'sdJ': round(float(np.std(js)), 5)}},
            'recommended': {'method': best['method'] + (' (seeded with greedy)' if best is seeded else ''), 'selection': best['selection'],
                            **P.metrics(best['selection'])}}


# ------------------------------------------------------------------------------------------------------------------
# Exact optimization: mixed-integer linear program (MILP), solved by HiGHS through scipy.optimize.milp.
#
# Variables   x_c in {0, 1}   configuration c is used (a new camera of one type at one spot, height, pan, tilt and zoom,
#                             or an existing camera at its current or at an allowed new orientation)
#             y_j in [0, 1]   cell group j is covered at the level its requirement asks for
# Constraints sum_{c in g} x_c <= 1           one camera per mounting spot / per existing camera (Kim Eq. 6)
#             y_j <= sum_c A_cj x_c          a cell counts as covered only if a chosen configuration covers it
#             sum_{c new} x_c <= N_max       optional
#             sum_c cost_c x_c <= budget     optional (Kim Eq. 3)
# Phases (lexicographic: an earlier goal is never traded for a later one; each optimum is then kept as a constraint)
#   1. high-priority cells at the activity level: maximize min(covered weight, share x total)    (goals 1-3);
#      if the target cannot be reached, the next steps may stay up to coverage_slack below the best possible
#   2. medium-priority cells at the detection level: the same
#   3. minimize cost of new cameras + re-aiming + count_cost per new camera                     (goals 4 and 6:
#      existing cameras cost nothing, so they are used before anything is bought)
#   4. with the cost of phase 3: maximize extra coverage (all cells, detection level) minus overlap_weight x overlap
#      on normal / medium cells, minus a tiny weight per camera so a camera that adds nothing is left out (goal 5)
# Identical cells (covered by exactly the same configurations) are merged into one row with their summed weight:
# this changes nothing in the optimum and keeps the program small.
# ------------------------------------------------------------------------------------------------------------------

def _groups(A: sparse.csr_matrix, w: np.ndarray):
    """Merge cells (columns of A) covered by the same set of configurations. Returns (B: configs x groups, weight per
    group, group index per cell; -1 = no configuration covers the cell)."""
    At = A.T.tocsr()
    key, gid, out_w, cols = {}, np.full(At.shape[0], -1), [], []
    for i in range(At.shape[0]):
        r = At.indices[At.indptr[i]:At.indptr[i + 1]]
        if len(r) == 0:
            continue
        k = r.tobytes()
        j = key.get(k)
        if j is None:
            j = key[k] = len(out_w)
            out_w.append(0.0)
            cols.append(r)
        out_w[j] += w[i]
        gid[i] = j
    if not cols:
        return sparse.csr_matrix((A.shape[0], 0)), np.zeros(0), gid
    ind = np.concatenate(cols)
    ptr = np.r_[0, np.cumsum([len(c) for c in cols])]
    B = sparse.csc_matrix((np.ones(len(ind)), ind, ptr), shape=(A.shape[0], len(cols))).tocsr()
    return B, np.array(out_w), gid


def prune(levels: dict, cost: np.ndarray, group: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """Configurations worth giving to the solver: drop those that cover nothing, and those whose coverage (at every
    level) is contained in another configuration of the same spot that costs no more. Never changes the optimum."""
    stack = sparse.hstack([levels[k] for k in sorted(levels)]).tocsr().astype(np.float32)
    size = np.asarray(stack.sum(1)).ravel()
    alive = size > 0
    if keep is not None:
        alive |= keep
    for g in np.unique(group):
        idx = np.flatnonzero((group == g) & alive)
        if len(idx) < 2:
            continue
        S = (stack[idx] @ stack[idx].T).toarray()
        sz = size[idx]
        for a in range(len(idx)):
            if keep is not None and keep[idx[a]]:
                continue
            inside = (S[a] >= sz[a] - 1e-6) & (cost[idx] <= cost[idx[a]] + 1e-9)
            inside[a] = False
            # equal sets: keep the first of them only
            same = inside & (sz <= sz[a] + 1e-6)
            if (inside & ~same).any() or (same & (np.arange(len(idx)) < a)).any():
                alive[idx[a]] = False
    return np.flatnonzero(alive)


def _milp(c, A_rows, lb, ub, integrality, bounds, opts):
    from scipy.optimize import Bounds, LinearConstraint, milp
    cons = [LinearConstraint(sparse.vstack(A_rows).tocsr(), np.array(lb, float), np.array(ub, float))] if A_rows else []
    t0 = time.perf_counter()
    r = milp(c, integrality=integrality, bounds=Bounds(*bounds), constraints=cons,
             options={'time_limit': opts['time_limit_s'], 'mip_rel_gap': opts['mip_rel_gap'], 'disp': False})
    return r, round(time.perf_counter() - t0, 2)


def solve(levels: dict, w: np.ndarray, cls: np.ndarray, cost: np.ndarray, group: np.ndarray, is_new: np.ndarray, cfg: dict,
          p4: np.ndarray | None = None, progress=lambda m: None) -> dict:
    """levels: {'detect': csr, 'recognize': csr} (configs x cells). cls: 0 normal, 1 medium, 2 high. Returns the
    selection (configuration indices), what each phase reached and whether each requirement is met.
    p4: optional weights of the cells used in phase 4 (the tie-break on extra coverage and overlap), e.g. a sampled
    grid with each sample standing for its neighbours; phases 1-3 always use every cell."""
    so = cfg['solver']
    n = len(cost)
    req = cfg.get('requirements') or {}
    tiers = []
    for name, cid in (('high', 2), ('medium', 1), ('normal', 0)):
        r = req.get(name)
        m = cls == cid
        if not r or not m.any():
            continue
        A = levels[r['level']][:, np.flatnonzero(m)]
        B, wg, gid = _groups(A, w[m])
        W = float(w[m].sum())
        tiers.append({'name': name, 'level': r['level'], 'share': float(r['share']), 'B': B, 'w': wg, 'W': W,
                      'target': float(r['share']) * W, 'reachable': float(wg.sum()), 'cells': int(m.sum()),
                      'unreachableCells': int((gid < 0).sum())})
    # phase-4 rows: cells at the detection level (and their overlap on normal / medium cells), sampled when p4 is given
    w4 = w if p4 is None else np.asarray(p4, float)
    on = np.flatnonzero(w4 > 0)
    Bd, wd, _ = _groups(levels['detect'][:, on], w4[on])
    low = on[cls[on] < 2]
    Bo, wo, _ = _groups(levels['detect'][:, low], w4[low])

    # variable layout: x (n) | y per tier | z per tier | y_d | o (overlap)
    sizes = [n] + [t['B'].shape[1] for t in tiers] + [1] * len(tiers) + [Bd.shape[1], Bo.shape[1]]
    off = np.r_[0, np.cumsum(sizes)]
    N = int(off[-1])
    T = len(tiers)
    yo = lambda k: off[1 + k]
    zo = lambda k: off[1 + T + k]
    ydo, oo = off[1 + 2 * T], off[2 + 2 * T]
    rows, lb, ub = [], [], []

    def row(cols, vals, lo, hi):
        rows.append(sparse.csr_matrix((vals, (np.zeros(len(cols), int), cols)), shape=(1, N)))
        lb.append(lo)
        ub.append(hi)

    def block(B, yoff):  # y_j - sum_c B_cj x_c <= 0
        m = B.shape[1]
        if m == 0:
            return
        Bt = B.T.tocoo()
        M = sparse.coo_matrix((np.r_[np.ones(m), -Bt.data], (np.r_[np.arange(m), Bt.row], np.r_[yoff + np.arange(m), Bt.col])), shape=(m, N))
        rows.append(M.tocsr())
        lb.extend([-np.inf] * m)
        ub.extend([0.0] * m)

    for g in np.unique(group):
        idx = np.flatnonzero(group == g)
        if len(idx) > 1:
            row(idx, np.ones(len(idx)), -np.inf, 1)
    for k, t in enumerate(tiers):
        block(t['B'], yo(k))
        # z_k <= sum w y   (z_k is capped at the target by its bounds)
        m = t['B'].shape[1]
        row(np.r_[zo(k), yo(k) + np.arange(m)], np.r_[1.0, -t['w']], -np.inf, 0)
    def phase4_rows():
        block(Bd, ydo)
        if Bo.shape[1]:  # o_j >= sum_c B_cj x_c - 1
            m = Bo.shape[1]
            Bt = Bo.T.tocoo()
            M = sparse.coo_matrix((np.r_[-np.ones(m), Bt.data], (np.r_[np.arange(m), Bt.row], np.r_[oo + np.arange(m), Bt.col])), shape=(m, N))
            rows.append(M.tocsr())
            lb.extend([-np.inf] * m)
            ub.extend([1.0] * m)
    if cfg.get('max_cameras') is not None:
        row(np.flatnonzero(is_new), np.ones(int(is_new.sum())), -np.inf, int(cfg['max_cameras']))
    if cfg.get('budget') is not None:
        row(np.arange(n), cost, -np.inf, float(cfg['budget']))

    integ = np.zeros(N)
    integ[:n] = 1
    lo_b, hi_b = np.zeros(N), np.ones(N)
    for k, t in enumerate(tiers):
        hi_b[zo(k)] = t['target']
    hi_b[oo:] = np.inf
    lo_b[ydo:] = 0.0
    hi_b[ydo:oo] = 0.0                     # y_d / o are not used before phase 4
    phases, x = [], None

    def run(name, c):
        nonlocal x
        progress(f'optimizing: {name}')
        r, sec = _milp(c, rows, lb, ub, integ, (lo_b, hi_b), so)
        ok = r.x is not None
        phases.append({'phase': name, 'status': 'optimal' if r.status == 0 else ('time limit, best found' if ok else 'no solution'),
                       'gap': None if getattr(r, 'mip_gap', None) is None else round(float(r.mip_gap), 4), 'seconds': sec,
                       'objective': None if not ok else round(float(c @ r.x), 6)})
        if not ok:
            raise RuntimeError(f'The optimizer found no solution in phase "{name}" ({r.message}).')
        x = r.x
        return float(c @ r.x)

    for k, t in enumerate(tiers):
        c = np.zeros(N)
        c[zo(k)] = -1.0 / max(t['W'], 1e-9)
        v = -run(f"{t['name']}-priority coverage ({t['level']})", c) * t['W']
        # target reached: keep it exactly; not reachable: allow `coverage_slack` (share of the zone) below the best
        # possible, so that later steps do not buy a camera for the last few square metres
        slack = 0.0 if v >= t['target'] * (1 - 1e-6) else float(so.get('coverage_slack', 0.0)) * t['W']
        row([zo(k)], [1.0], v - slack - 1e-6 * max(1.0, abs(v)), np.inf)
    c = np.zeros(N)
    c[:n] = cost + so['count_cost'] * is_new
    best_cost = run('lowest cost', c)
    row(np.arange(n), cost + so['count_cost'] * is_new, -np.inf, best_cost * (1 + so['cost_slack']) + 1e-6 * max(1.0, abs(best_cost)))
    phase4_rows()
    hi_b[ydo:oo] = 1.0
    hi_b[oo:] = np.inf
    c = np.zeros(N)
    Wd = max(float(w4.sum()), 1e-9)
    c[ydo:ydo + Bd.shape[1]] = -wd / Wd
    c[oo:oo + Bo.shape[1]] = so['overlap_weight'] * wo / Wd
    c[:n] = 1e-6
    x3 = x.copy()
    try:
        run('extra coverage, less overlap', c)
    except RuntimeError:
        # too large for the time limit: improve only at the spots step 3 chose (other lenses / directions there),
        # and if even that finds nothing, keep the step-3 plan (all targets and the cost are already decided)
        used = set(group[np.flatnonzero(x3[:n] > 0.5)].tolist())
        saved = hi_b[:n].copy()
        hi_b[:n] = np.isin(group, list(used)).astype(float)
        try:
            run('extra coverage, less overlap, at the chosen spots', c)
        except RuntimeError:
            x = x3
            phases.append({'phase': 'kept the lowest-cost plan', 'status': 'tie-break skipped (time limit)', 'gap': None, 'seconds': 0, 'objective': None})
        hi_b[:n] = saved

    sel = [int(i) for i in np.flatnonzero(x[:n] > 0.5)]
    reqs = []
    for k, t in enumerate(tiers):
        got = float(t['w'] @ (np.asarray(t['B'][sel].sum(0)).ravel() > 0)) if sel and t['B'].shape[1] else 0.0
        reqs.append({'zone': t['name'], 'level': t['level'], 'targetShare': t['share'], 'achievedShare': round(got / t['W'], 4) if t['W'] else None,
                     'met': got >= t['target'] * (1 - 1e-6), 'reachableShare': round(t['reachable'] / t['W'], 4) if t['W'] else None,
                     'cells': t['cells'], 'unreachableCells': t['unreachableCells']})
    return {'method': 'MILP (HiGHS)', 'selection': sel, 'phases': phases, 'requirements': reqs,
            'cost': round(float(cost[sel].sum())), 'newCameras': int(is_new[sel].sum()),
            'size': {'configurations': n, 'variables': N, 'constraints': int(sum(r.shape[0] for r in rows))}}
