"""Change 3: the criterion and the channels on WHOLE standard maps.

Every measurement so far used 16x16 (and later 24-32) subregions carved out of the
standard maps. That is a real limitation: the criterion's cut, the fraction of
instances where reuse can win, and the channel gains could all be size-dependent. A
reviewer's first objection to a 16x16 study is that the numbers say nothing about a
512x512 map.

This runs the same measurements on large subregions (default 192x192, i.e. 144x more
cells than the original 16x16) drawn from the same MovingAI families, so the size
dependence is measured rather than assumed.

Measured per instance:
  detour = C*/straight-line      (the criterion)
  E0, and the gains of the weight channel and the solution-band mask channel
  whether reuse (D* Lite, correct incremental accounting) beats weighting, per rate

Cost note: a 192x192 search closes ~10^4-10^5 cells and D* Lite in pure Python is slow,
so queries are kept small and rates are chosen to keep the total affordable.

Usage: python exp_fullmap.py [--size 192] [--maps 8] [--queries 3] [--lam 0.2]
"""
import argparse
import glob
import itertools
import json
import os
import time
import zipfile
from collections import deque

import numpy as np

import mapio
from exp_standard3 import astar, DL, largest_component

ROOT = os.path.abspath(os.path.dirname(__file__))
os.chdir(ROOT)
OUT_DIR = os.path.join('theory', 'exp_standard')
ZIPS = {
    'dao': 'dao_dao-map.zip',
    'sc1': 'sc1_sc1-map.zip',
    'wc3': 'wc3maps512_wc3maps512-map.zip',
    'bg512': 'bg512_bg512-map.zip',
    'street': 'street_street-map.zip',
    'maze': 'maze_maze-map.zip',
    'room': 'room_room-map.zip',
    'random': 'random_random-map.zip',
}
INF = float('inf')


def dilate2(states):
    out = set()
    for s in states:
        for off in itertools.product((-1, 0, 1), repeat=2):
            out.add((s[0] + off[0], s[1] + off[1]))
    return out


def load_maps(fam, want):
    path = os.path.join('_lit', 'movingai', ZIPS[fam])
    got = []
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith('.map')]
        names.sort(key=lambda n: z.getinfo(n).file_size)
        mid = names[len(names) // 3: len(names) // 3 + want]
        for n in mid:
            try:
                g, _ = mapio.parse_map_bytes(z.read(n))
            except Exception:
                continue
            got.append((n, g))
    return got


def carve(grid, size, rng):
    """Pick a window whose free fraction sits near 0.65.

    `grid` follows mapio: 1 = blocked.  The return value is a free-cell mask
    (1 = free), matching what largest_component and exp_standard3.astar expect.

    The first version of this scored `win.mean()` (blocked fraction) against 0.65,
    which selected the DENSEST window: on room/maze/street maps at 192x192 the free
    space then shattered into components of a few thousand cells and every family
    except wc3/bg512 was skipped.  Free fraction is what has to be targeted.
    """
    H = len(grid)
    W = len(grid[0])
    if H < size or W < size:
        return None
    blocked = np.array(grid, dtype=bool)
    best, best_score = None, -1.0
    for _ in range(60):
        y = int(rng.integers(0, H - size + 1))
        x = int(rng.integers(0, W - size + 1))
        win = blocked[y:y + size, x:x + size]
        free_frac = 1.0 - float(win.mean())
        score = -abs(free_frac - 0.65)
        if score > best_score:
            best, best_score = ~win.copy(), score
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=192)
    ap.add_argument('--maps', type=int, default=2)
    ap.add_argument('--queries', type=int, default=2)
    ap.add_argument('--lam', type=float, default=0.2)
    ap.add_argument('--out', default='results_fullmap.json')
    args = ap.parse_args()

    rates = [0.0, 0.0002, 0.001]
    Q, lam, size = args.queries, args.lam, args.size
    os.makedirs(OUT_DIR, exist_ok=True)

    rows = []
    t0 = time.time()
    for fam in ZIPS:
        maps = load_maps(fam, args.maps)
        for name, grid in maps:
            H = len(grid)
            W = len(grid[0])
            if H < size or W < size:
                print(f'  {fam}/{name}: {H}x{W} smaller than {size}, skipped')
                continue
            rng = np.random.default_rng(abs(hash((fam, name, size))) % (2 ** 31))
            win = carve(grid, size, rng)
            if win is None or win.mean() < 0.25:
                print(f'  {fam}/{name}: window too dense, skipped')
                continue
            comp_cells = largest_component(win)
            if len(comp_cells) < 0.2 * size * size:
                print(f'  {fam}/{name}: largest component too small '
                      f'({len(comp_cells)} of {size*size}), skipped')
                continue
            comp = np.zeros_like(win)
            cc_arr = np.array(comp_cells)
            comp[cc_arr[:, 0], cc_arr[:, 1]] = True
            obs = ~comp
            cells = np.argwhere(comp)
            span = float(max(cells[:, 0].max() - cells[:, 0].min(),
                             cells[:, 1].max() - cells[:, 1].min()))
            pair = None
            for _ in range(300):
                a = cells[rng.integers(len(cells))]
                b = cells[rng.integers(len(cells))]
                if max(abs(a[0] - b[0]), abs(a[1] - b[1])) >= 0.75 * span:
                    pair = (tuple(int(v) for v in a), tuple(int(v) for v in b))
                    break
            if pair is None:
                continue
            start, goal = pair

            def h(s, goal=goal):
                return float(np.hypot(s[0] - goal[0], s[1] - goal[1]))

            def hw(s, h=h, lam=lam):
                return (1.0 + lam) * h(s)

            ok, Cstar, E0, closed0 = astar(start, goal, obs, h, want_closed=True)
            if not ok:
                continue
            detour = float(Cstar / max(h(start), 1e-9))
            _, _, Ew, _ = astar(start, goal, obs, hw)

            mask = dilate2(closed0)
            mask.add(start); mask.add(goal)
            fm = np.zeros_like(obs)
            for c in mask:
                if 0 <= c[0] < size and 0 <= c[1] < size:
                    fm[c] = True
            fm &= ~obs
            fm[start] = fm[goal] = True
            okm, _, Em, _ = astar(start, goal, fm, h)
            # a solution-band mask can make the goal unreachable when the band forces a
            # detour the band itself does not contain; that is a real property of the
            # construction and is counted, not silently dropped
            mask_infeasible = not okm

            wins = []
            for rate in rates:
                o2 = obs.copy()
                dl = DL(start, goal, o2, h)
                _, setup = dl.compute()
                cw = cr = setup
                for q in range(Q):
                    if q > 0 and rate > 0:
                        k = max(1, int(round(rate * o2.size)))
                        idx = rng.choice(o2.size, size=k, replace=False)
                        rc = np.transpose(np.unravel_index(idx, o2.shape))
                        cc = [tuple(int(v) for v in c) for c in rc]
                        for c in cc:
                            o2[c] = not o2[c]
                        o2[start] = o2[goal] = False
                        dl.obs = o2
                        dl.changes(cc)
                    okw, _, Ewf, _ = astar(start, goal, o2, hw)
                    if not okw:
                        continue
                    cw += Ewf
                    _, Er = dl.compute()
                    cr += Er
                wins.append(bool(cr < cw))
            rows.append({'fam': fam, 'map': name, 'size': size, 'detour': detour,
                         'E0': E0, 'weight_gain': E0 / max(Ew, 1),
                         'mask_gain': E0 / max(Em, 1) if okm else None,
                         'mask_infeasible': mask_infeasible,
                         'ever_wins': bool(any(wins)), 'wins': wins})
            print(f'  {fam:>7}/{name[:22]:<22} detour {detour:6.3f} E0 {E0:>7} '
                  f'w-gain {E0/max(Ew,1):>6.2f}x mask-gain '
                  f'{(f"{E0/max(Em,1):.2f}" if okm else "infeas"):>6}x '
                  f'reuse {any(wins)}  ({time.time()-t0:.0f}s)', flush=True)

    with open(os.path.join(OUT_DIR, args.out), 'w', encoding='utf-8') as fh:
        json.dump({'rates': rates, 'queries': Q, 'lam': lam, 'size': size,
                   'rows': rows}, fh, indent=1)

    print()
    print('=' * 96)
    print(f'WHOLE-MAP ({size}x{size}) standard 2-D: does the 16x16 picture survive?')
    print('=' * 96)
    if not rows:
        print('  no usable instances')
        return
    d = np.array([r['detour'] for r in rows], float)
    lab = np.array([r['ever_wins'] for r in rows], bool)
    wg = np.array([r['weight_gain'] for r in rows], float)
    mg = np.array([r['mask_gain'] for r in rows if r['mask_gain'] is not None], float)
    print(f'  n = {len(rows)}   reuse ever wins = {int(lab.sum())}/{len(rows)}')
    print(f'  detour  mean {d.mean():.3f}  range {d.min():.3f}-{d.max():.3f}')
    print(f'  weight gain (lam={lam}) mean {wg.mean():.2f}x  '
          f'range {wg.min():.2f}-{wg.max():.2f}')
    ninf = sum(1 for r in rows if r.get('mask_infeasible'))
    if len(mg):
        print(f'  mask gain (same admissible h) mean {mg.mean():.2f}x  '
              f'range {mg.min():.2f}-{mg.max():.2f}   '
              f'unreachable under band: {ninf}/{len(rows)}')
    else:
        print(f'  mask: unreachable under the solution band in all {len(rows)} '
              f'instances -- the band is not a usable channel at this size')
    if 0 < lab.sum() < len(rows):
        ranks = np.argsort(np.argsort(d)).astype(float)
        npos, nneg = int(lab.sum()), int((~lab).sum())
        a = (ranks[lab].sum() - npos * (npos - 1) / 2) / (npos * nneg)
        print(f'  detour AUC {a:.3f}   positives {d[lab].mean():.3f} vs '
              f'negatives {d[~lab].mean():.3f}')
        print(f'  cut 1.169 (calibrated on 16x16): '
              f'acc {(np.array([x > 1.169 for x in d]) == lab).mean():.3f}   '
              f'FN {int(((d <= 1.169) & lab).sum())}  '
              f'FP {int(((d > 1.169) & ~lab).sum())}')
    else:
        print('  all instances one class, no separation computable')
    print()
    print(f'  per-instance:')
    print(f'  {"fam":>8} {"map":>24} {"detour":>7} {"E0":>8} {"w-gain":>7} '
          f'{"m-gain":>7} {"reuse":>6}')
    for r in rows:
        print(f'  {r["fam"]:>8} {r["map"][:24]:>24} {r["detour"]:>7.3f} '
              f'{r["E0"]:>8} {r["weight_gain"]:>6.2f}x '
              f'{(r["mask_gain"] if r["mask_gain"] else float("nan")):>6.2f}x '
              f'{str(r["ever_wins"]):>6}')


if __name__ == '__main__':
    main()
