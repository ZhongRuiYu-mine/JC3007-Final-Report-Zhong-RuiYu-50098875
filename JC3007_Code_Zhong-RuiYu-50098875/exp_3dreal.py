"""Boundary measurement on the REAL 3-D voxel maps.

The synthetic 3-D result said reuse never beats weight above rate 0. It rested on
20%-uniform random grids, which the standard 2-D maps already showed to be
unrepresentative (there the crossing sat at 0.002-0.005, two to five times higher than
the synthetic estimate). So the 3-D conclusion needs the same treatment.

Data: the local .3dmap corpus -- real 3-D occupancy volumes, 44 files. An instance is a
size^3 sub-volume around a dense cluster of passable voxels, restricted to the largest
connected component so that an unsolvable pair can never masquerade as a search failure.

Motion: 26-connected, edge cost = Euclidean step (1, sqrt2, sqrt3), matching the
synthetic 3-D study so the numbers are comparable.

Both mechanisms pay their setup inside the measurement (the accounting rule established
after the section-12 error).

Usage: python exp_3dreal.py [--size 32] [--maps 8] [--queries 6]
"""
import argparse
import glob
import heapq
import itertools
import json
import os
import time

import numpy as np

import map3d

ROOT = os.path.abspath(os.path.dirname(__file__))
os.chdir(ROOT)
OUT_DIR = os.path.join('theory', 'exp_standard')
INF = float('inf')
NB26 = [(o, float(np.sqrt(sum(x * x for x in o))))
        for o in itertools.product((-1, 0, 1), repeat=3) if any(o)]


def astar(start, goal, free, h):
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
            return True, float(gc), E
        sh = free.shape
        for off, w in NB26:
            q = (p[0] + off[0], p[1] + off[1], p[2] + off[2])
            if not (0 <= q[0] < sh[0] and 0 <= q[1] < sh[1] and 0 <= q[2] < sh[2]):
                continue
            if not free[q] or q in closed:
                continue
            ng = gc + w
            if ng < g.get(q, INF):
                g[q] = ng
                heapq.heappush(heap, (ng + h(q), ng, q))
    return False, INF, E


class DL3:
    def __init__(self, start, goal, free, h):
        self.start, self.goal, self.free, self.h = start, goal, free, h
        self.g, self.rhs, self.key, self.U = {}, {}, {}, []
        self.rhs[goal] = 0.0
        self.key[goal] = (0.0, 0.0)
        heapq.heappush(self.U, (0.0, 0.0, goal))

    def _nbr(self, s):
        sh = self.free.shape
        for off, w in NB26:
            q = (s[0] + off[0], s[1] + off[1], s[2] + off[2])
            if 0 <= q[0] < sh[0] and 0 <= q[1] < sh[1] and 0 <= q[2] < sh[2] \
                    and self.free[q]:
                yield q, w

    def _upd(self, u):
        if u != self.goal:
            best = INF
            for v, w in self._nbr(u):
                c = w + self.g.get(v, INF)
                if c < best:
                    best = c
            self.rhs[u] = best
        self._push(u)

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

    def compute(self, cap=4_000_000):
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
                    self._upd(v)
            else:
                self.g[u] = INF
                self._upd(u)
                for v, _ in self._nbr(u):
                    self._upd(v)
        return self.g.get(self.start, INF), E

    def changes(self, cells):
        for c in cells:
            if c == self.goal:
                continue
            self.rhs[c] = 0 if self.free[c] else INF
            self.g[c] = INF
            self.key.pop(c, None)
        for c in cells:
            for v, _ in self._nbr(c):
                self._upd(v)
            if c != self.goal:
                self._upd(c)
        self.rhs[self.goal] = 0.0
        self._push(self.goal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=32)
    ap.add_argument('--maps', type=int, default=8)
    ap.add_argument('--queries', type=int, default=6)
    ap.add_argument('--lam', type=float, default=0.2)
    ap.add_argument('--out', default='results_3dreal.json')
    args = ap.parse_args()

    rates = [0.0, 0.001, 0.002, 0.005, 0.02]
    Q, lam = args.queries, args.lam
    os.makedirs(OUT_DIR, exist_ok=True)

    files = sorted(glob.glob(os.path.join('3dmap', '*.3dmap')),
                   key=lambda s: os.path.getsize(s))
    # prefer mid-sized dense files so a sub-volume actually contains structure
    picked = []
    for p in files:
        if 300_000 < os.path.getsize(p) < 6_000_000:
            picked.append(p)
    picked = picked[:args.maps * 2]
    print(f'candidate files: {len(picked)}')

    rows = []
    t0 = time.time()
    for p in picked:
        if len(rows) >= args.maps:
            break
        try:
            sizes, coords = map3d.read_3dmap(p)
        except Exception as e:
            print(f'  {p}: parse failed {e!r}')
            continue
        rng = np.random.default_rng(abs(hash(p)) % (2 ** 31))
        got = map3d.extract_box(coords, args.size, rng)
        if got is None:
            print(f'  {p}: no usable box')
            continue
        free_arr, origin, comp = got
        free = np.zeros((args.size + 4,) * 3, dtype=bool)
        free[2:-2, 2:-2, 2:-2] = free_arr.astype(bool)
        # keep only the largest connected component, so endpoints drawn from `cells`
        # are guaranteed to be connected (two maps were skipped for this before)
        from collections import deque
        seen = np.zeros(free.shape, dtype=bool)
        best = []
        for s in np.argwhere(free):
            s = tuple(int(v) for v in s)
            if seen[s]:
                continue
            comp_cells, q = [s], deque([s])
            seen[s] = True
            while q:
                u = q.popleft()
                for off, _ in NB26:
                    v = (u[0] + off[0], u[1] + off[1], u[2] + off[2])
                    if 0 <= v[0] < free.shape[0] and 0 <= v[1] < free.shape[1] \
                            and 0 <= v[2] < free.shape[2] \
                            and free[v] and not seen[v]:
                        seen[v] = True
                        comp_cells.append(v)
                        q.append(v)
            if len(comp_cells) > len(best):
                best = comp_cells
        keep = np.zeros(free.shape, dtype=bool)
        if best:
            kb = np.array(best)
            keep[kb[:, 0], kb[:, 1], kb[:, 2]] = True
        free = keep
        cells = np.argwhere(free)
        if len(cells) < 300:
            continue
        # pick endpoints inside the largest component
        d = np.array(cells)
        span = float((d.max(axis=0) - d.min(axis=0)).max())
        pair = None
        for _ in range(500):
            a = cells[rng.integers(len(cells))]
            b = cells[rng.integers(len(cells))]
            if max(abs(a[i] - b[i]) for i in range(3)) >= 0.7 * span:
                pair = (a, b)
                break
        if pair is None:
            continue
        start = tuple(int(x) for x in pair[0])
        goal = tuple(int(x) for x in pair[1])
        if not free[start] or not free[goal]:
            continue

        def h(s, goal=goal):
            return float(np.sqrt(sum((s[i] - goal[i]) ** 2 for i in range(3))))

        def hw(s, h=h, lam=lam):
            return (1.0 + lam) * h(s)

        ok, _, E0 = astar(start, goal, free, h)
        if not ok:
            print(f'  {p}: endpoints not connected, skipped')
            continue

        entry = {'file': os.path.basename(p), 'component': comp,
                 'fill': float(free.mean()), 'rates': []}
        tm = time.time()
        for rate in rates:
            f2 = free.copy()
            dl = DL3(start, goal, f2, h)
            _, e0 = dl.compute()
            cw = cr = e0                      # reuse pays setup inside the measurement
            for q in range(Q):
                if q > 0 and rate > 0:
                    k = max(1, int(round(rate * f2.size)))
                    idx = rng.choice(f2.size, size=k, replace=False)
                    xyz = np.transpose(np.unravel_index(idx, f2.shape))
                    cells_ch = [tuple(int(v) for v in c) for c in xyz]
                    for c in cells_ch:
                        f2[c] = not f2[c]
                    f2[start] = f2[goal] = True
                    dl.free = f2
                    dl.changes(cells_ch)
                ok2, _, Ew = astar(start, goal, f2, h)
                if not ok2:
                    continue
                cw += Ew
                _, Er = dl.compute()
                cr += Er
            entry['rates'].append({'rate': rate, 'weight': cw, 'reuse': cr,
                                   'reuse_wins': bool(cr < cw)})
        rows.append(entry)
        wins = [r['rate'] for r in entry['rates'] if r['reuse_wins']]
        print(f'  {entry["file"]:>16} fill {entry["fill"]:.4f} comp {comp:>6}  '
              f'wins at {wins}  [{time.time()-tm:.0f}s, total {time.time()-t0:.0f}s]',
              flush=True)

    with open(os.path.join(OUT_DIR, args.out), 'w', encoding='utf-8') as fh:
        json.dump({'rates': rates, 'queries': Q, 'lam': lam,
                   'size': args.size, 'rows': rows}, fh, indent=1)

    print()
    print('=' * 88)
    print('REAL 3-D VOXEL MAPS: reuse vs weight')
    print('=' * 88)
    if not rows:
        print('  no usable instances')
        return
    print(f'{"file":>16} {"fill":>7} {"comp":>7} | '
          + ' '.join(f'{r:>7.4f}' for r in rates) + ' | wins at')
    for r in rows:
        marks = []
        for rate in rates:
            d = [x for x in r['rates'] if x['rate'] == rate]
            marks.append('R' if (d and d[0]['reuse_wins']) else 'W')
        wins = [x['rate'] for x in r['rates'] if x['reuse_wins']]
        print(f'{r["file"]:>16} {r["fill"]:>7.4f} {r["component"]:>7} | '
              + ' '.join(f'{m:>7}' for m in marks) + f' | {wins}')
    nwin0 = sum(1 for r in rows
                if any(x['rate'] == 0.0 and x['reuse_wins'] for x in r['rates']))
    print(f'\n  reuse beats weight at rate 0 on {nwin0}/{len(rows)} instances')

    def last_win(r):
        w = [x['rate'] for x in r['rates'] if x['reuse_wins']]
        return max(w) if w else -1.0
    lw = np.array([last_win(r) for r in rows], float)
    comp = np.array([r['component'] for r in rows], float)
    fill = np.array([r['fill'] for r in rows], float)
    print(f'  last winning rate vs component size : '
          f'{np.corrcoef(comp, lw)[0,1]:+.3f}')
    print(f'  last winning rate vs fill fraction  : '
          f'{np.corrcoef(fill, lw)[0,1]:+.3f}')
    print('  (the 2-D standard maps showed the crossing tracks the baseline width,')
    print('   not the obstacle fraction; this checks the same in 3-D)')


if __name__ == '__main__':
    main()
