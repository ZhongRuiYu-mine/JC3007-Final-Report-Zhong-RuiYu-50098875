"""Resolving a contradiction that the whole-map run exposed.

At 16x16, instances with detour in [1.05, 1.16] showed reuse losing every time. At
192x192, instances with detour in [1.02, 1.16] showed reuse winning every time. The
criterion did not move; the outcome flipped. Something other than detour is deciding.

The obvious suspect is my own rate convention. `rate` was defined as a fraction of the
GRID (`k = rate * free.size`), so at 192x192 the absolute perturbation is 144x larger
than at 16x16 for the same rate. Since E0 grows much more slowly than the grid (16x16
closed ~200 cells, 192x192 closed ~3000), the two experiments did not test the same
regime at all.

This script separates the two candidate explanations by holding the perturbation
BURDEN fixed and varying only the region size:

  exp A: rate normalized to the grid      (the convention used everywhere so far)
  exp B: rate normalized to E0, the size of the initial search -- i.e. the change is
         a fixed FRACTION OF THE PREVIOUS SOLUTION'S CLOSED SET
  exp C: fixed ABSOLUTE number of changed cells, identical at both sizes

exp B is the physically meaningful one. D* Lite's cost is "setup + repairs", and a
repair's size is set by how much of the existing search tree the change invalidates --
a quantity proportional to the change relative to E0, not relative to the map area. If
exp B is what predicts the crossover, then reuse's applicability is PARAMETRIC after
all and detour alone is not the criterion; it is (detour, change burden).

Runs both sizes in one pass so the comparison is exact.

Usage: python exp_scale.py [--small 16] [--big 192] [--maps 5] [--queries 3]
"""
import argparse
import json
import os
import time

import numpy as np

import mapio
from exp_standard3 import astar, DL, largest_component
from exp_fullmap import ZIPS, load_maps, carve, dilate2

ROOT = os.path.abspath(os.path.dirname(__file__))
os.chdir(ROOT)
OUT_DIR = os.path.join('theory', 'exp_standard')
INF = float('inf')


def build(grid, size, seed):
    rng = np.random.default_rng(seed)
    win = carve(grid, size, rng)
    if win is None or win.mean() < 0.25:
        return None
    comp_cells = largest_component(win)
    if len(comp_cells) < 0.2 * size * size:
        return None
    comp = np.zeros_like(win)
    cc = np.array(comp_cells)
    comp[cc[:, 0], cc[:, 1]] = True
    obs = ~comp
    cells = np.argwhere(comp)
    span = float(max(cells[:, 0].max() - cells[:, 0].min(),
                     cells[:, 1].max() - cells[:, 1].min()))
    for _ in range(400):
        a = cells[rng.integers(len(cells))]
        b = cells[rng.integers(len(cells))]
        if max(abs(a[0] - b[0]), abs(a[1] - b[1])) >= 0.7 * span:
            return obs, (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
    return None


def run(obs, start, goal, h, hw, changes, rng):
    """Return (weighted expansions, reuse expansions incl. setup)."""
    cw = 0
    o2 = obs.copy()
    dl = DL(start, goal, o2, h)
    _, setup = dl.compute()
    cr = setup
    for k in changes:
        if k > 0:
            idx = rng.choice(o2.size, size=min(k, int((~o2).sum() - 2)),
                             replace=False)
            xy = np.transpose(np.unravel_index(idx, o2.shape))
            cc = [tuple(int(v) for v in c) for c in xy]
            for c in cc:
                o2[c] = not o2[c]
            o2[start] = o2[goal] = False
            dl.obs = o2
            dl.changes(cc)
        okw, _, Ew, _ = astar(start, goal, o2, hw)
        if not okw:
            return None, None
        cw += Ew
        _, Er = dl.compute()
        cr += Er
    return cw, cr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--small', type=int, default=16)
    ap.add_argument('--big', type=int, default=192)
    ap.add_argument('--maps', type=int, default=5)
    ap.add_argument('--queries', type=int, default=3)
    ap.add_argument('--lam', type=float, default=0.2)
    ap.add_argument('--out', default='results_scale.json')
    args = ap.parse_args()
    Q, lam = args.queries, args.lam
    os.makedirs(OUT_DIR, exist_ok=True)

    # burden levels, expressed as a fraction of E0 (exp B's convention)
    burdens = [0.0, 0.002, 0.01, 0.05]
    rows = []
    t0 = time.time()
    for fam in ZIPS:
        for name, grid in load_maps(fam, args.maps):
            built = {}
            for size in (args.small, args.big):
                got = build(grid, size, abs(hash((fam, name, size))) % (2 ** 31))
                if got is None:
                    print(f'  {fam}/{name[:18]} @{size}: unusable, skipped')
                    continue
                built[size] = got
            for size, (obs, start, goal) in built.items():

                def h(s, goal=goal):
                    return float(np.hypot(s[0] - goal[0], s[1] - goal[1]))

                def hw(s, h=h, lam=lam):
                    return (1.0 + lam) * h(s)

                ok, Cstar, E0, _ = astar(start, goal, obs, h, want_closed=True)
                if not ok:
                    continue
                detour = float(Cstar / max(h(start), 1e-9))
                _, _, Ew0, _ = astar(start, goal, obs, hw)

                # exp C: one fixed absolute burden, comparable across sizes
                abs_cells = 4
                rec = {'fam': fam, 'map': name, 'size': size, 'detour': detour,
                       'E0': E0, 'weight_gain': E0 / max(Ew0, 1), 'by': {}}

                for tag, mk in (
                        ('A_grid', lambda rate, E0: int(round(rate * size * size))),
                        ('B_rel', lambda rate, E0: int(round(rate * E0))),
                        ('C_abs', lambda rate, E0: abs_cells)):
                    out = []
                    for b in burdens:
                        rng = np.random.default_rng(
                            abs(hash((fam, name, size, tag, b))) % (2 ** 31))
                        k = mk(b, E0)
                        cw, cr = run(obs, start, goal, h, hw, [0] + [k] * (Q - 1),
                                     rng)
                        out.append(None if cw is None else
                                   {'burden': b, 'k': k, 'cw': cw, 'cr': cr,
                                    'reuse_wins': bool(cr < cw),
                                    'ratio': cr / max(cw, 1)})
                    rec['by'][tag] = out

                rows.append(rec)
                bA = rec['by']['A_grid']
                bB = rec['by']['B_rel']
                print(f'  {fam:>7}/{name[:16]:<16} @{size:>3} detour {detour:5.3f} '
                      f'E0 {E0:>5} wg {rec["weight_gain"]:5.2f}x | '
                      f'grid-norm wins {[r and r["reuse_wins"] for r in bA]} | '
                      f'E0-norm wins {[r and r["reuse_wins"] for r in bB]}'
                      f'  ({time.time()-t0:.0f}s)', flush=True)

    with open(os.path.join(OUT_DIR, args.out), 'w', encoding='utf-8') as fh:
        json.dump({'burdens': burdens, 'queries': Q, 'lam': lam,
                   'small': args.small, 'big': args.big, 'rows': rows},
                  fh, indent=1)

    print()
    print('=' * 100)
    print('IS THE CROSSOVER PARAMETRIC?  same maps, two sizes, three rate conventions')
    print('=' * 100)
    for tag, label in (('A_grid', 'rate = fraction of GRID (used everywhere so far)'),
                       ('B_rel', 'rate = fraction of E0  (change burden, size-free)'),
                       ('C_abs', 'rate = 4 cells, fixed absolute')):
        print(f'\n  {tag}: {label}')
        print(f'    {"size":>5} {"n":>4} {"burden":>8} | {"win rate":>8} '
              f'{"mean cr/cw":>11} {"mean k":>7}')
        for size in (args.small, args.big):
            sub = [r for r in rows if r['size'] == size]
            if not sub:
                continue
            for j, b in enumerate(burdens):
                cells = [r['by'][tag][j] for r in sub if r['by'][tag][j]]
                if not cells:
                    continue
                wr = np.mean([c['reuse_wins'] for c in cells])
                mr = np.mean([c['ratio'] for c in cells])
                mk = np.mean([c['k'] for c in cells])
                print(f'    {size:>5} {len(cells):>4} {b:>8.3f} | {wr:>8.2f} '
                      f'{mr:>11.2f} {mk:>7.0f}')

    print('\n  Reading: if the win rate tracks the burden column and is the SAME at')
    print('  16x16 and 192x192 for equal burden, then reuse applicability is')
    print('  parametric and detour alone was the wrong summary. If the win rates')
    print('  differ at equal burden, the setup cost of the search dominates and')
    print('  there is a genuine size effect on top of it.')


if __name__ == '__main__':
    main()
