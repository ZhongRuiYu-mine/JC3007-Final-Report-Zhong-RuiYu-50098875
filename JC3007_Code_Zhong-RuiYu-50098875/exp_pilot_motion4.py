"""Pilot: does the threshold survive a change of move model?

The released study is eight-connected and holonomic. The cheapest honest probe of the
motion-model boundary is to keep the same engine and the same regions and change the
neighbour set to four-connected (no diagonal slip), then re-measure the three cost terms
and the threshold. Four-connected moves are a coarse stand-in for a non-holonomic
constraint, and the pilot says so.

Output: theory/exp_standard/pilot_motion4.json

Usage: C:\\Users\\Lenovo\\anaconda3\\python.exe exp_pilot_motion4.py
"""
import json
import os

import numpy as np

import bora_planner as BP
import exp_standard3 as S3
import exp_rigor as E
from dl_engine import ReuseChannel

OUT = os.path.join('theory', 'exp_standard')
NB8 = list(BP.NB8)
NB4 = [((1, 0), 1.0), ((-1, 0), 1.0), ((0, 1), 1.0), ((0, -1), 1.0)]
SIZES = (16, 32, 48)
LAM = 0.2


def measure(inst, nb):
    """S, R and B for one region under one neighbour set."""
    BP.NB8 = nb
    S3.NB8 = nb
    try:
        obs, sp, gp, h = inst['obs'], inst['start'], inst['goal'], inst['h']
        hw = lambda s: (1.0 + LAM) * h(s)          # noqa: E731
        ch = ReuseChannel(obs, sp, gp, h)
        S = float(ch.setup)
        rng = np.random.default_rng(E.seed_of('pilot_nb', inst['fam'], inst['map'],
                                              inst['size']))
        free = [tuple(int(v) for v in c) for c in np.argwhere(~obs)
                if tuple(int(v) for v in c) not in (sp, gp)]
        cell = free[int(rng.integers(len(free)))]
        o2 = obs.copy()
        o2[cell] = True
        R = float(ch.repair(o2, [cell]))
        ok, Cstar, E0, _, _ = BP.astar_full(obs, sp, gp, h)
        okw, Cw, B, _, _ = BP.astar_full(obs, sp, gp, hw)
        if not (ok and okw):
            return None
        return {'S': S, 'R': R, 'B': float(B), 'Cstar': float(Cstar),
                'Cw': float(Cw), 'excess': float(Cw / Cstar - 1.0)}
    finally:
        BP.NB8 = NB8
        S3.NB8 = NB8


def main():
    rows = []
    for fam in ('street', 'maze', 'room'):
        for name, grid in E.load_maps(fam, 1):
            for size in SIZES:
                inst = E.instance(fam, name, grid, size, LAM)
                if inst is None:
                    continue
                for tag, nb in (('eight-connected', NB8), ('four-connected', NB4)):
                    m = measure(inst, nb)
                    if m is None:
                        continue
                    q = None if m['R'] >= m['B'] else (m['S'] - m['R']) / (m['B'] - m['R'])
                    rows.append({'fam': fam, 'map': name, 'size': size, 'motion': tag,
                                 **{k: m[k] for k in ('S', 'R', 'B', 'Cstar', 'excess')},
                                 'Q_star': q})
                print(f'  {fam}/{name} side {size}', flush=True)
    out = {'lam': LAM, 'rows': rows}
    path = os.path.join(OUT, 'pilot_motion4.json')
    json.dump(out, open(path, 'w', encoding='utf-8'), indent=1)
    print('->', path)

    for fam in ('street', 'maze', 'room'):
        for size in SIZES:
            e = [r for r in rows if r['fam'] == fam and r['size'] == size
                 and r['motion'] == 'eight-connected']
            f = [r for r in rows if r['fam'] == fam and r['size'] == size
                 and r['motion'] == 'four-connected']
            if e and f:
                e, f = e[0], f[0]
                print(f"  {fam:7s} side {size}: Q* {e['Q_star']:.1f} -> {f['Q_star']:.1f}, "
                      f"S/B {e['S']/e['B']:.2f} -> {f['S']/f['B']:.2f}, "
                      f"R/B {e['R']/e['B']:.3f} -> {f['R']/f['B']:.3f}, "
                      f"excess {100*e['excess']:.2f}% -> {100*f['excess']:.2f}%")


if __name__ == '__main__':
    main()
