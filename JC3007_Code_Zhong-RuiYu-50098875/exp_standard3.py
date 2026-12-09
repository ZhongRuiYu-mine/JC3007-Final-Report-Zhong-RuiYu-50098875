"""Standard-corpus rerun, 2-D: the three channels and the online observables.

This replaces the synthetic corpus as the primary evidence. It measures, on the
MovingAI 512x512 benchmark families:

  per rate r: cumulative expansions per query for
      base    -- unweighted A* from scratch
      weight  -- A* with the heuristic inflated by (1+lambda)
      mask    -- the weighted search restricted to the previous solution's band
      reuse   -- D* Lite, repaired after each perturbation
    with BOTH the setup cost and every repair charged (the accounting rule fixed
    after the main report's section-12 error)

  the online observables that a coupled scheduler could read for free:
      d, r, |V| (grid cells), E0 (baseline width at r=0)

  and the relationships that make a formal cost model possible:
      weight gain vs E0          -- is the gain a function of the baseline width?
      crossing rate r* vs E0     -- does the boundary move with the baseline width?
      both against the obstacle fraction, as the control

Endpoints are drawn from the largest connected free component, so an unsolvable pair is
never counted as a search failure.

Usage: python exp_standard3.py [--size 64] [--per-family 3] [--queries 8]
"""
import argparse
import heapq
import itertools
import json
import os
import time
import zipfile

import numpy as np

import mapio

ROOT = os.path.abspath(os.path.dirname(__file__))
os.chdir(ROOT)
OUT_DIR = os.path.join('theory', 'exp_standard')
BASE = os.path.join('_lit', 'movingai')
INF = float('inf')
NB8 = [(o, float(np.sqrt(o[0] ** 2 + o[1] ** 2)))
       for o in itertools.product((-1, 0, 1), repeat=2) if o != (0, 0)]


def subregion(grid, size, rng):
    H = len(grid)
    W = len(grid[0]) if H else 0
    if H < size or W < size:
        return None
    y = int(rng.integers(0, H - size + 1))
    x = int(rng.integers(0, W - size + 1))
    return np.array([[grid[i][j] for j in range(x, x + size)]
                     for i in range(y, y + size)], dtype=np.uint8)


def largest_component(obs):
    from collections import deque
    shape = obs.shape
    seen = np.zeros(shape, dtype=bool)
    best = []
    for idx in np.argwhere(obs == 0):
        s = (int(idx[0]), int(idx[1]))
        if seen[s]:
            continue
        comp = [s]
        seen[s] = True
        q = deque([s])
        while q:
            u = q.popleft()
            for off, _ in NB8:
                v = (u[0] + off[0], u[1] + off[1])
                if 0 <= v[0] < shape[0] and 0 <= v[1] < shape[1] \
                        and obs[v] == 0 and not seen[v]:
                    seen[v] = True
                    comp.append(v)
                    q.append(v)
        if len(comp) > len(best):
            best = comp
    return best


def astar(start, goal, obs, h, mask=None, want_closed=False):
    shape = obs.shape
    g = {start: 0.0}
    heap = [(h(start), 0.0, start)]
    closed = set()
    E = 0
    while heap:
        f, gc, p = heapq.heappop(heap)
        if p in closed:
            continue
        closed.add(p)
        E += 1
        if p == goal:
            return True, float(gc), E, closed
        for off, w in NB8:
            q = (p[0] + off[0], p[1] + off[1])
            if not (0 <= q[0] < shape[0] and 0 <= q[1] < shape[1]):
                continue
            if obs[q] or q in closed:
                continue
            if mask is not None and q not in mask:
                continue
            ng = gc + w
            if ng < g.get(q, INF):
                g[q] = ng
                heapq.heappush(heap, (ng + h(q), ng, q))
    return False, INF, E, closed


class DL:
    def __init__(self, start, goal, obs, h):
        self.start, self.goal, self.obs, self.h = start, goal, obs, h
        self.shape = obs.shape
        self.g, self.rhs, self.key, self.U = {}, {}, {}, []
        self.rhs[goal] = 0.0
        self.key[goal] = (0.0, 0.0)
        heapq.heappush(self.U, (0.0, 0.0, goal))

    def _nbr(self, s):
        for off, w in NB8:
            q = (s[0] + off[0], s[1] + off[1])
            if 0 <= q[0] < self.shape[0] and 0 <= q[1] < self.shape[1]:
                yield q, w

    def _k(self, u):
        m = min(self.g.get(u, INF), self.rhs.get(u, INF))
        return (m + self.h(u), m)

    def _push(self, u):
        if self.g.get(u, INF) != self.rhs.get(u, INF):
            k = self._k(u)
            self.key[u] = k
            heapq.heappush(self.U, (k[0], k[1], u))
        else:
            self.key.pop(u, None)

    def _upd(self, u):
        if u != self.goal:
            best = INF
            for v, w in self._nbr(u):
                if self.obs[v]:
                    continue
                c = w + self.g.get(v, INF)
                if c < best:
                    best = c
            self.rhs[u] = best
        self._push(u)

    def compute(self, cap=3_000_000):
        E = 0
        while self.U:
            k1, k2, u = self.U[0]
            ks = self.key.get(self.start, (INF, INF))
            if (k1, k2) >= ks and self.rhs.get(self.start, INF) == \
                    self.g.get(self.start, INF):
                break
            heapq.heappop(self.U)
            if (k1, k2) != self.key.get(u):
                continue
            E += 1
            if E > cap:
                raise RuntimeError('no convergence')
            kn = self._k(u)
            if k1 < kn[0]:
                self._push(u)
            elif self.g.get(u, INF) > self.rhs.get(u, INF):
                self.g[u] = self.rhs[u]
                self.key.pop(u, None)
                for v, _ in self._nbr(u):
                    if not self.obs[v]:
                        self._upd(v)
            else:
                self.g[u] = INF
                self._upd(u)
                for v, _ in self._nbr(u):
                    if not self.obs[v]:
                        self._upd(v)
        return self.g.get(self.start, INF), E

    def changes(self, ch):
        for c in ch:
            if c == self.goal:
                continue
            self.rhs[c] = INF
            self.g[c] = INF
            self.key.pop(c, None)
        for c in ch:
            for v, _ in self._nbr(c):
                if not self.obs[v]:
                    self._upd(v)
            if c != self.goal:
                self._upd(c)
        self.rhs[self.goal] = 0.0
        self._push(self.goal)


def dilate(states):
    out = set()
    for s in states:
        for off in itertools.product((-1, 0, 1), repeat=2):
            out.add((s[0] + off[0], s[1] + off[1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=64)
    ap.add_argument('--per-family', type=int, default=3)
    ap.add_argument('--queries', type=int, default=8)
    ap.add_argument('--lam', type=float, default=0.2)
    ap.add_argument('--out', default='results_std3.json')
    args = ap.parse_args()

    rates = [0.0, 0.001, 0.002, 0.005, 0.02]
    Q, lam = args.queries, args.lam
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    t0 = time.time()
    for name in sorted(os.listdir(BASE)):
        if not name.endswith('.zip'):
            continue
        fam = name.split('_')[0]
        taken = 0
        with zipfile.ZipFile(os.path.join(BASE, name)) as z:
            entries = [e for e in sorted(z.namelist()) if e.lower().endswith('.map')]
            for entry in entries:
                if taken >= args.per_family:
                    break
                grid, _ = mapio.parse_map_bytes(z.read(entry))
                rng = np.random.default_rng(abs(hash(('s3', name, entry))) % (2 ** 31))
                obs = subregion(grid, args.size, rng)
                if obs is None:
                    break
                comp = largest_component(obs)
                if len(comp) < 200:
                    continue
                arr = np.array(comp)
                span = float((arr.max(axis=0) - arr.min(axis=0)).max())
                pair = None
                for _ in range(400):
                    a = comp[rng.integers(len(comp))]
                    b = comp[rng.integers(len(comp))]
                    if max(abs(a[0] - b[0]), abs(a[1] - b[1])) >= 0.7 * span:
                        pair = (a, b)
                        break
                if pair is None:
                    continue
                start = (int(pair[0][0]), int(pair[0][1]))
                goal = (int(pair[1][0]), int(pair[1][1]))

                def h(s, goal=goal):
                    return float(np.hypot(s[0] - goal[0], s[1] - goal[1]))

                def hw(s, h=h, lam=lam):
                    return (1.0 + lam) * h(s)

                # observables available before any decision
                ok, C0, E0, closed0 = astar(start, goal, obs, h)
                if not ok:
                    continue
                per_rate = []
                for rate in rates:
                    o = obs.copy()
                    dl = DL(start, goal, o, h)
                    _, e_setup = dl.compute()
                    cb = ce = cm = cr = 0
                    cr += e_setup
                    prev_closed = None
                    for q in range(Q):
                        if q > 0 and rate > 0:
                            k = max(1, int(round(rate * o.size)))
                            idx = rng.choice(o.size, size=k, replace=False)
                            xyz = np.transpose(np.unravel_index(idx, o.shape))
                            cells = [tuple(int(v) for v in c) for c in xyz]
                            for c in cells:
                                o[c] = 1 - o[c]
                            o[start] = o[goal] = 0
                            dl.obs = o.copy()
                            dl.changes(cells)
                        okb, _, Eb, closedb = astar(start, goal, o, h)
                        if not okb:
                            prev_closed = None
                            continue
                        cb += Eb
                        _, _, Ew, _ = astar(start, goal, o, hw)
                        ce += Ew
                        if prev_closed is not None:
                            m = dilate(prev_closed) | {start, goal}
                            _, _, Em, _ = astar(start, goal, o, hw, m)
                            cm += Em
                        else:
                            cm += Ew
                        _, Er = dl.compute()
                        cr += Er
                        prev_closed = closedb
                    per_rate.append({'rate': rate, 'base': cb, 'weight': ce,
                                     'mask': cm, 'reuse': cr,
                                     'reuse_wins': bool(cr < ce),
                                     'mask_wins': bool(cm < ce)})
                rows.append({'family': fam, 'entry': entry, 'blocked': float(obs.mean()),
                             'n_cells': int(obs.size), 'E0': E0 / 1.0,
                             'E0_per_q': E0, 'rates': per_rate})
                taken += 1
                d0 = per_rate[0]
                print(f'  {fam:>8} {entry[:26]:<26} blocked {obs.mean():.3f} '
                      f'E0 {E0:>5}  w/m {d0["weight"]/Q:6.1f}/{d0["mask"]/Q:6.1f}  '
                      f'({time.time()-t0:.0f}s)', flush=True)

    with open(os.path.join(OUT_DIR, args.out), 'w', encoding='utf-8') as fh:
        json.dump({'rates': rates, 'queries': Q, 'lam': lam, 'size': args.size,
                   'rows': rows}, fh, indent=1)
    print(f'\n{len(rows)} instances -> theory/exp_standard/{args.out}\n')

    print('=' * 96)
    print('STANDARD 2-D: reuse and mask versus weight, by change rate')
    print('=' * 96)
    print(f'{"family":>8} {"n":>3} {"blocked":>8} {"E0":>7} | '
          + ' '.join(f'{r:>6.4f}' for r in rates)
          + ' | reuse wins / mask wins')
    for fam in sorted(set(r['family'] for r in rows)):
        R = [r for r in rows if r['family'] == fam]
        rw, mw = [], []
        for rate in rates:
            rw.append(sum(1 for r in R
                          if [x for x in r['rates'] if x['rate'] == rate][0]
                          ['reuse_wins']))
            mw.append(sum(1 for r in R
                          if [x for x in r['rates'] if x['rate'] == rate][0]
                          ['mask_wins']))
        print(f'{fam:>8} {len(R):>3} {np.mean([r["blocked"] for r in R]):>8.3f} '
              f'{np.mean([r["E0_per_q"] for r in R]):>7.0f} | '
              + ' '.join(f'{a}/{b:>1}' for a, b in zip(rw, mw))
              + f' | {(sum(rw))}/{sum(mw)}')

    print()
    print('=' * 96)
    print('the online observables: does the baseline width E0 control the gains?')
    print('=' * 96)
    E0 = np.array([r['E0_per_q'] for r in rows], float)
    bl = np.array([r['blocked'] for r in rows], float)
    wgain = []
    for r in rows:
        d = {x['rate']: x for x in r['rates']}
        wgain.append(d[0.0]['base'] / max(d[0.0]['weight'], 1))
    wgain = np.array(wgain, float)
    lastwin = np.array([max([x['rate'] for x in r['rates'] if x['reuse_wins']],
                            default=-1.0) for r in rows], float)
    print(f'  n = {len(rows)}')
    print(f'  corr(E0, weight gain)        = {np.corrcoef(E0, wgain)[0,1]:+.3f}')
    print(f'  corr(blocked, weight gain)   = {np.corrcoef(bl, wgain)[0,1]:+.3f}')
    print(f'  corr(E0, last reuse-winning r) = '
          f'{np.corrcoef(E0, lastwin)[0,1]:+.3f}')
    print(f'  corr(blocked, last reuse-winning r) = '
          f'{np.corrcoef(bl, lastwin)[0,1]:+.3f}')
    print()
    print('  the first pair says which observable predicts the WEIGHT gain;')
    print('  the second pair says which predicts where REUSE stops paying.')
    print('  Both are needed to write a cost model over observable quantities.')


if __name__ == '__main__':
    main()
