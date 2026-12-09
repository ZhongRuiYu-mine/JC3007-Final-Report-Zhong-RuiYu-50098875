"""Calibrate the quality budget against the batch weight, on the released instance set.

Two facts make this both cheap and exact. The setup cost S and the mean repair cost R do
not depend on the batch weight -- the reuse channel searches with the admissible
heuristic throughout -- so the threshold Q* = (S-R)/(B-R) moves with the budget only
through B, the cost of one batched search at that weight. And the instance set is the one
the released sweep used, so at the released weight lam = 0.2 this script reproduces
Table 10 row for row.

The other half is the audit: a budget eps is met by choosing the weight, so eps = 0.02 is
a statement about which weights keep every returned path inside 2 percent. That is
measured by rerunning the released budget stage at each weight.

Output: theory/exp_standard/rigor_budget_cal.json

Usage: C:\\Users\\Lenovo\\anaconda3\\python.exe exp_budget_cal.py
"""
import json
import os
import shutil
import tempfile

import numpy as np

import exp_rigor as E

LAMS = (0.02, 0.05, 0.1, 0.2)
RES = os.path.join('theory', 'exp_standard')


def audit_at(lam):
    """The released budget audit, rerun at one weight."""
    tmp = tempfile.mkdtemp(prefix='cal_')
    old = E.OUT
    try:
        E.OUT = tmp
        E.stage_budget(lam=lam)
        rows = json.load(open(os.path.join(tmp, 'rigor_budget.json'),
                              encoding='utf-8'))['rows']
    finally:
        E.OUT = old
        shutil.rmtree(tmp, ignore_errors=True)
    w = np.array([r['max_excess_weighted'] for r in rows], float)
    return {'n': len(rows), 'max': float(w.max()), 'mean': float(w.mean()),
            'share_2pct': float(np.mean(w <= 0.02)),
            'share_5pct': float(np.mean(w <= 0.05)),
            'over_2pct': int(np.sum(w > 0.02)),
            'over_1pct': int(np.sum(w > 0.01)),
            'n_queries': int(sum(r['n_queries'] for r in rows))}


def main():
    import rigor_stats as S_

    sweep = json.load(open(os.path.join(RES, 'rigor_sweep.json'),
                           encoding='utf-8'))['rows']
    k1 = [r for r in sweep if r['k'] == 1]
    keys = sorted({(r['fam'], r['map'], r['size'], r['seed']) for r in k1})
    grids = {}
    for fam in E.ALL_FAMILIES:
        for name, grid in E.load_maps(fam, 3):
            grids[(fam, name)] = grid

    out = {'lams': list(LAMS), 'n_instances': len(keys), 'n_rows': len(k1),
           'by_lam': {}}
    for lam in LAMS:
        B = {}
        for (fam, name, size, seed) in keys:
            inst = E.instance(fam, name, grids[(fam, name)], size, lam)
            assert inst is not None, f'{name} no longer carves at lam={lam}'
            B[(fam, name, size, seed)] = float(inst['B'])
        rec = {'audit': audit_at(lam), 'sides': {}}
        for size in (16, 32, 48):
            rows = [r for r in k1 if r['size'] == size]
            if not rows:
                continue
            S = float(np.mean([r['S'] for r in rows]))
            R = float(np.mean([r['R'] for r in rows]))
            Bm = float(np.mean([B[(r['fam'], r['map'], r['size'], r['seed'])]
                                for r in rows]))
            rec['sides'][size] = {
                'n': len(rows), 'S': S, 'R': R, 'B': Bm,
                'S/B': S / Bm, 'R/B': R / Bm,
                'Q_star': None if R >= Bm else (S - R) / (Bm - R),
            }
        out['by_lam'][lam] = rec
        a = rec['audit']
        line = (f"lam={lam:4.2f}  excess max {100 * a['max']:5.2f}%  "
                f"over 2% {a['over_2pct']}/{a['n']}  "
                f"over 1% {a['over_1pct']}/{a['n']}")
        for size, d in rec['sides'].items():
            q = '--' if d['Q_star'] is None else f"{d['Q_star']:5.1f}"
            line += (f"  | side {size}: S/B {d['S/B']:5.2f} R/B {d['R/B']:5.3f} "
                     f"Q* {q}")
        print(line, flush=True)

    # the released weight must reproduce Table 10 row for row
    rel = S_.sweep_stats()['sizes']
    ok = True
    for size, d in out['by_lam'][0.2]['sides'].items():
        for f in ('S/B', 'R/B', 'Q*'):
            mine = d['Q_star'] if f == 'Q*' else d[f]
            a, b = mine, rel[size][f]
            if a is None or b is None:
                continue
            if abs(a - b) > 1e-6:
                ok = False
                print(f'  MISMATCH side {size} {f}: {a} against released {b}')
    print('released weight reproduces Table 10:', 'yes' if ok else 'no')

    path = os.path.join(RES, 'rigor_budget_cal.json')
    json.dump(out, open(path, 'w', encoding='utf-8'), indent=1)
    print('->', path)


if __name__ == '__main__':
    main()
