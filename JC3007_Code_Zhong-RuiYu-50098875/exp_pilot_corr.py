"""Pilot: correlated change, averaged over draws on the same region.

Both arms block two cells. The released protocol draws them independently and uniformly,
which is the isolated arm; the correlated arm draws one cell and then a free neighbour of
it, which is what a moving obstacle looks like. Five draws per arm per region, so the
lottery of whether a change lands on the optimal path averages out and only the
correlation differs.

Output: theory/exp_standard/pilot_corr.json

Usage: C:\\Users\\Lenovo\\anaconda3\\python.exe exp_pilot_corr.py
"""
import json
import os

import numpy as np

import exp_rigor as E
from dl_engine import ReuseChannel

OUT = os.path.join('theory', 'exp_standard')
SIZES = (16, 32, 48)
LAM = 0.2
K = 2
DRAWS = 5


def cells_isolated(free, rng, k=K, tries=200):
    out = []
    for _ in range(tries):
        if len(out) == k:
            return out
        c = free[int(rng.integers(len(free)))]
        if c in out:
            continue
        out.append(c)
    return out


def cells_correlated(obs, free, rng, k=K, tries=200):
    out = [free[int(rng.integers(len(free)))]]
    for _ in range(tries):
        if len(out) == k:
            return out
        base = out[int(rng.integers(len(out)))]
        dy, dx = int(rng.integers(-1, 2)), int(rng.integers(-1, 2))
        if (dy, dx) == (0, 0):
            continue
        c = (base[0] + dy, base[1] + dx)
        if c in out or c not in free:
            continue
        out.append(c)
    return out


def main():
    rows = []
    for fam in ('street', 'maze', 'room'):
        for name, grid in E.load_maps(fam, 1):
            for size in SIZES:
                inst = E.instance(fam, name, grid, size, LAM)
                if inst is None:
                    continue
                obs, sp, gp, h = inst['obs'], inst['start'], inst['goal'], inst['h']
                ch = ReuseChannel(obs, sp, gp, h)
                S = float(ch.setup)
                B = float(inst['B'])
                free = [tuple(int(v) for v in c) for c in np.argwhere(~obs)]
                free = [c for c in free if c not in (sp, gp)]
                for tag, sampler in (('isolated', cells_isolated),
                                     ('correlated', cells_correlated)):
                    rs = []
                    for d in range(DRAWS):
                        rng = np.random.default_rng(
                            E.seed_of('pilot_corr3', fam, name, size, tag, d))
                        cells = (sampler(free, rng) if sampler is cells_isolated
                                 else sampler(obs, free, rng))
                        if len(cells) < K:
                            continue
                        o2 = obs.copy()
                        for c in cells:
                            o2[c] = True
                        rs.append(float(ch.repair(o2, cells)))
                    if not rs:
                        continue
                    rows.append({'fam': fam, 'map': name, 'size': size, 'kind': tag,
                                 'S': S, 'B': B, 'R': float(np.mean(rs)),
                                 'R_all': rs,
                                 'Q_star': None if np.mean(rs) >= B else
                                 (S - np.mean(rs)) / (B - np.mean(rs))})
                print(f'  {fam}/{name} side {size}', flush=True)

    out = {'lam': LAM, 'k': K, 'draws': DRAWS, 'rows': rows}
    path = os.path.join(OUT, 'pilot_corr.json')
    json.dump(out, open(path, 'w', encoding='utf-8'), indent=1)
    print('->', path)

    ratios = []
    for r in rows:
        if r['kind'] != 'correlated':
            continue
        m = [q for q in rows if q['fam'] == r['fam'] and q['size'] == r['size']
             and q['kind'] == 'isolated']
        if m:
            ratios.append((r['fam'], r['size'], r['R'] / max(m[0]['R'], 1e-9),
                           r['R'], m[0]['R'], r['Q_star'], m[0]['Q_star']))
    for fam, size, ratio, rc, ri, qc, qi in ratios:
        print(f'  {fam:7s} side {size}: R {ri:5.1f} -> {rc:5.1f} ({ratio:4.2f}x), '
              f'Q* {qi if qi is None else round(qi, 1)} -> '
              f'{qc if qc is None else round(qc, 1)}')
    if ratios:
        nums = [x[2] for x in ratios]
        print(f'  median ratio {np.median(nums):.2f}, range {min(nums):.2f}-{max(nums):.2f}, '
              f'n={len(nums)}')


if __name__ == '__main__':
    main()
