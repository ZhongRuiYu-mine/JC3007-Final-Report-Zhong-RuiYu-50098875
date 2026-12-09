"""One command for the full evidence set, with every corpus size in one place."""
import time

import exp_rigor as R

t0 = time.time()
R.fit_predictor()
print(f'[features] {time.time() - t0:.0f}s', flush=True)

t1 = time.time()
R.stage_planners(maps=4, sizes=(16, 32, 48), ks=(1, 4, 16), qs=(4, 8, 16, 32),
                 seeds=(0, 1, 2))
print(f'[planners] {time.time() - t1:.0f}s', flush=True)

t1 = time.time()
R.stage_factorial(maps=3, sizes=(16, 48), ks=(1, 4), qs=(8, 32), seeds=(0, 1, 2))
print(f'[factorial] {time.time() - t1:.0f}s', flush=True)

t1 = time.time()
R.stage_ablation(maps=4, sizes=(16, 48), ks=(1, 4), qs=(8, 32), seeds=(0, 1, 2))
print(f'[ablation] {time.time() - t1:.0f}s', flush=True)

t1 = time.time()
R.stage_sweep(maps=3, sizes=(16, 32, 48), ks=(1, 4, 16), qs=(2, 4, 8, 16, 32, 64),
              seeds=(0, 1, 2))
print(f'[sweep] {time.time() - t1:.0f}s', flush=True)

t1 = time.time()
R.stage_lambda()
print(f'[lambda] {time.time() - t1:.0f}s', flush=True)

t1 = time.time()
R.stage_budget()
print(f'[budget] {time.time() - t1:.0f}s', flush=True)

t1 = time.time()
R.stage_timing()
print(f'[timing] {time.time() - t1:.0f}s', flush=True)

t1 = time.time()
R.stage_repro()
print(f'[repro] {time.time() - t1:.0f}s', flush=True)
print(f'ALL DONE {time.time() - t0:.0f}s')
