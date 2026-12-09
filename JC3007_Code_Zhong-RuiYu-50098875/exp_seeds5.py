"""Re-run the main comparison with five perturbation draws instead of three.

The arguments mirror the released run exactly (four maps per family, sides 16/32/48,
change sizes 1/4/16, horizons 4/8/16/32), so the five-draw corpus is the released
corpus plus two new draws: seeds 0-2 are reproducible by construction, since the seed
is crc32 over the identifying fields.

The output goes to theory/exp_standard/seeds5/ so nothing released is overwritten.

Usage: C:\\Users\\Lenovo\\anaconda3\\python.exe exp_seeds5.py
"""
import os

import exp_rigor as E

OUT = os.path.join('theory', 'exp_standard', 'seeds5')
os.makedirs(OUT, exist_ok=True)
E.OUT = OUT

ARGS = dict(maps=4, sizes=(16, 32, 48), ks=(1, 4, 16), qs=(4, 8, 16, 32),
            seeds=(0, 1, 2, 3, 4), lam=0.2)

if __name__ == '__main__':
    # the predictor is frozen, not refitted: copy the released one into place
    src = os.path.join('theory', 'exp_standard', 'rigor_predictor.json')
    dst = os.path.join(OUT, 'rigor_predictor.json')
    if not os.path.exists(dst):
        with open(src, 'rb') as fh, open(dst, 'wb') as out:
            out.write(fh.read())
    rows = E.stage_planners(**ARGS)
    print('rows:', len(rows), '->', OUT)
