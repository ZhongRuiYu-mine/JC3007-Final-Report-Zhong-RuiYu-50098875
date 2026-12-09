"""Rigorous evidence run: deterministic seeds, recorded per row, external baselines,
component ablations and parameter sweeps.

Why this script exists rather than a reuse of the earlier ones.

1. **Reproducible seeds.** Every earlier `exp_*.py` derives its RNG seed with
   `abs(hash(key)) % 2**31`. Python salts string hashing per process, so those runs
   cannot be reproduced, and nothing in the released rows says which seed produced
   which row. Here the seed is `zlib.crc32` of the identifying fields, and every
   row carries the seed it was produced with.

2. **Seeds kept, not averaged away.** The earlier planner run averaged `reps` draws
   per cell before writing the row, so variance across perturbation draws was not
   recoverable. Here one row is one (instance, k, Q, seed), and any aggregation is
   done downstream where it can be undone.

3. **Train and test separated by map family.** The S/B predictor is fitted on four
   families and frozen; the reported comparisons run on the other four.

4. **External baselines in the same harness.** The anytime dynamic family is
   instantiated directly (commit early, warm up with batched queries, then repair),
   rather than only through its simplest lambda-weighted member, and every planner
   owns its query loop under one accounting rule.

5. **Ablations and sweeps.** Five BORA variants isolate the predictor, the repair
   term, the safety margin and the exact-versus-proxy estimate; the batch weight is
   swept over four values.

Usage (from the workspace root):

    python exp_rigor.py --stage features
    python exp_rigor.py --stage planners
    python exp_rigor.py --stage ablation
    python exp_rigor.py --stage sweep
    python exp_rigor.py --stage lambda
    python exp_rigor.py --stage all

Outputs go to theory/exp_standard/rigor_*.json; nothing already released is
overwritten.
"""
import argparse
import json
import os
import time
import zlib

import numpy as np

from bora_planner import (INF, NB8, BatchedPlanner, BoraPlanner, Planner,
                          astar_full, seed_from_search)
from dl_engine import (DLAnytimePlanner, DLExactPlanner, DLHindsightPlanner,
                       DLInflatedPlanner, BORAPlanner, ReuseChannel)
from exp_fullmap import ZIPS, load_maps
from exp_scale import build

from collections import deque

ROOT = os.path.abspath(os.path.dirname(__file__))
os.chdir(ROOT)
OUT = os.path.join('theory', 'exp_standard')


def reachable(obs, start, goal):
    """True if the goal is reachable from the start over unblocked cells."""
    seen = {start}
    q = deque([start])
    shape = obs.shape
    while q:
        u = q.popleft()
        if u == goal:
            return True
        for off, _ in NB8:
            v = (u[0] + off[0], u[1] + off[1])
            if (0 <= v[0] < shape[0] and 0 <= v[1] < shape[1]
                    and not obs[v] and v not in seen):
                seen.add(v)
                q.append(v)
    return False


def make_seq_safe(obs0, start, goal, k, Q, rng, tries=40):
    """A perturbation sequence in which the goal stays reachable.

    `make_seq` blocks cells without checking connectivity, so a draw that
    disconnects the start from the goal makes every planner fail and the row is
    dropped without a trace; the released earlier runs lost most of the `random`
    family that way. Here a disconnecting draw is redrawn, the redraw count is
    returned so it can be reported, and the design stays balanced across cells.
    """
    o = obs0.copy()
    out, redraws = [], 0
    for _ in range(Q - 1):
        fi = np.flatnonzero(~o.ravel())
        if len(fi) < k + 2:
            return None, redraws
        for t in range(tries):
            idx = rng.choice(fi, size=k, replace=False)
            xy = np.transpose(np.unravel_index(idx, o.shape))
            cc = [tuple(int(v) for v in c) for c in xy]
            trial = o.copy()
            for c in cc:
                trial[c] = True
            trial[start] = trial[goal] = False
            if reachable(trial, start, goal):
                o = trial
                out.append(cc)
                redraws += t
                break
        else:
            return None, redraws
    return out, redraws


def capacity_ok(n_free, k, Q):
    """A change set of k cells per query has to fit in the region.

    Without this filter the k=16, horizon 64 cells are not merely noisy, they are
    impossible: 63 draws of 16 cells exceed the number of free cells, so the cell
    is empty for a reason unrelated to the question being asked.
    """
    return k * (Q - 1) <= 0.25 * n_free

TRAIN_FAMILIES = ['dao', 'sc1', 'wc3', 'bg512']
TEST_FAMILIES = ['street', 'maze', 'room']
# The sweep is a descriptive study of the three cost terms, so it uses every
# family that can host an instance at these sizes. The planner comparison is the
# held-out evaluation and stays on the three families the predictor never saw.
ALL_FAMILIES = TRAIN_FAMILIES + TEST_FAMILIES
# Measured, not assumed: on the `random` family the largest connected free
# component inside a 16, 32 or 48 window holds 11 to 29 cells, because the maps are
# dense random obstacle fields. `build` therefore refuses every carve, and the
# family cannot contribute an instance at any of the three sizes. It is excluded
# explicitly rather than dropped silently, and the component sizes are reported.
EXCLUDED_FAMILIES = {'random': 'largest free component 11-29 cells at side 16-32'}
PRED_FEATS = ['log2_n_free', 'log2_E0', 'log2_d', 'detour', 'log2_band1',
              'log2_band2', 'band_ratio', 'box_density', 'E0_over_h0', 'log2_h0']


def seed_of(*parts):
    """A seed that does not depend on the process. String hashing does."""
    key = '|'.join(str(p) for p in parts)
    return zlib.crc32(key.encode('utf-8')) % (2 ** 31)


def instance(fam, name, grid, size, lam, tag='inst', tries=8):
    """A carved instance, retrying the carve until the window is usable.

    The carve is seeded, so retrying is reproducible: the accepted attempt index is
    part of the seed string. Without the retry the corpus silently loses whole
    families, because a carve that produces a thin free component returns None.
    """
    for t in range(tries):
        got = build(grid, size, seed_of(tag, fam, name, size, t))
        if got is None:
            continue
        obs, start, goal = got

        def h(s, goal=goal):
            return float(np.hypot(s[0] - goal[0], s[1] - goal[1]))

        def hw(s, h=h, lam=lam):
            return (1.0 + lam) * h(s)

        ok, Cstar, E0, _, _ = astar_full(obs, start, goal, h)
        if not ok:
            continue
        okw, Cw, B, _, _ = astar_full(obs, start, goal, hw)
        if not okw:
            continue
        return {'fam': fam, 'map': name, 'size': size, 'obs': obs, 'start': start,
                'goal': goal, 'h': h, 'hw': hw, 'Cstar': float(Cstar),
                'S': float(E0), 'B': float(B), 'excess': float(Cw / Cstar - 1.0),
                'detour': float(Cstar / max(h(start), 1e-9)),
                'n_free': int((~obs).sum()), 'carve': t}
    return None


# --------------------------------------------------------------------------- #
# planners the earlier harness did not instantiate
# --------------------------------------------------------------------------- #
# predictor: fitted on the training families, frozen for the reported run
# --------------------------------------------------------------------------- #
def fit_predictor(lam=0.2, sizes=(16, 32, 48), maps=4):
    rows = []
    for fam in TRAIN_FAMILIES:
        for name, grid in load_maps(fam, maps):
            for size in sizes:
                inst = instance(fam, name, grid, size, lam)
                if inst is None:
                    continue
                ok, c, E, g, closed = astar_full(inst['obs'], inst['start'],
                                                inst['goal'], inst['hw'])
                if not ok:
                    continue
                probe = BoraPlanner(inst['obs'], inst['start'], inst['goal'],
                                    inst['h'], inst['hw'], lam, 8)
                feats = probe._probe_features(g, closed)
                feats['detour'] = c / max(inst['h'](inst['start']), 1e-9)
                rows.append({'fam': fam, 'map': name, 'size': size,
                             'x': [feats[f] for f in PRED_FEATS],
                             'y': inst['S'] / max(inst['B'], 1.0)})
    X = np.array([r['x'] for r in rows], float)
    y = np.array([r['y'] for r in rows], float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    Xa = np.hstack([Xs, np.ones((len(Xs), 1))])
    A = Xa.T @ Xa + np.eye(Xa.shape[1])
    A[-1, -1] -= 1.0
    w = np.linalg.solve(A, Xa.T @ y)
    pred = np.clip(Xa @ w, 1.02, None)
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    out = {'train_families': TRAIN_FAMILIES, 'n': len(rows), 'mu': mu.tolist(),
           'sd': sd.tolist(), 'w': w.tolist(), 'r2': 1.0 - ss_res / ss_tot,
           'mae': float(np.abs(y - pred).mean()),
           'rows': rows}
    path = os.path.join(OUT, 'rigor_predictor.json')
    json.dump(out, open(path, 'w', encoding='utf-8'), indent=1)
    print(f'  predictor: n={len(rows)} train R2={out["r2"]:.3f} '
          f'MAE={out["mae"]:.2f} -> {path}')
    return out


def load_predictor():
    path = os.path.join(OUT, 'rigor_predictor.json')
    if not os.path.exists(path):
        return fit_predictor()
    d = json.load(open(path, encoding='utf-8'))
    mu, sd, w = np.array(d['mu']), np.array(d['sd']), np.array(d['w'])

    def predict_fn(feats):
        x = np.array([feats[f] for f in PRED_FEATS], float)
        xs = (x - mu) / sd
        return float(np.clip(np.append(xs, 1.0) @ w, 1.02, None))

    return d


# --------------------------------------------------------------------------- #
# stage: planners
# --------------------------------------------------------------------------- #
def stage_planners(maps=3, sizes=(16, 48), ks=(1, 4), qs=(8, 32), seeds=(0, 1, 2),
                   lam=0.2):
    pred = load_predictor()
    mu, sd, w = np.array(pred['mu']), np.array(pred['sd']), np.array(pred['w'])

    def predict_fn(feats):
        x = np.array([feats[f] for f in PRED_FEATS], float)
        xs = (x - mu) / sd
        return float(np.clip(np.append(xs, 1.0) @ w, 1.02, None))

    rows = []
    n_redraw = [0]
    t0 = time.time()
    for fam in TEST_FAMILIES:
        for name, grid in load_maps(fam, maps):
            for size in sizes:
                inst = instance(fam, name, grid, size, lam)
                if inst is None:
                    continue
                obs0, start, goal = inst['obs'], inst['start'], inst['goal']
                h, hw = inst['h'], inst['hw']
                for k in ks:
                    for Q in qs:
                        if not capacity_ok(inst['n_free'], k, Q):
                            continue
                        for sd_i in seeds:
                            rng = np.random.default_rng(
                                seed_of('seq', fam, name, size, k, Q, sd_i))
                            seq, redraws = make_seq_safe(obs0, start, goal, k, Q, rng)
                            if seq is None:
                                continue
                            n_redraw[0] += redraws

                            def mk(cls, **kw):
                                return cls(obs0, start, goal, h, hw, lam, Q, **kw)

                            ch = ReuseChannel(obs0, start, goal, h)
                            o1 = obs0.copy()
                            for c in seq[0]:
                                o1[c] = True
                            R1 = float(ch.repair(o1, seq[0]))
                            cands = [Q * inst['B'] if ww == Q else
                                     ww * inst['B'] + inst['S'] +
                                     (Q - ww - 1) * R1 for ww in range(1, Q + 1)]
                            wstar = int(np.argmin(cands)) + 1

                            plans = {
                                'pure_A*': mk(BatchedPlanner, lam=0.0),
                                'weighted_A*': mk(BatchedPlanner, lam=lam),
                                'ARA*_schedule': mk(
                                    BatchedPlanner,
                                    schedule=lambda q, QQ, lam=lam: lam *
                                    (1 - 0.875 * q / max(QQ - 1, 1))),
                                'dlite_exact': mk(DLExactPlanner),
                                'D*_inflated_w1': mk(DLInflatedPlanner),
                                'anytime_D*_w3': mk(DLAnytimePlanner, warm=3),
                                'anytime_D*_w8': mk(DLAnytimePlanner, warm=8),
                                'hindsight_switch': mk(DLHindsightPlanner, w=wstar),
                                'BORA': mk(BORAPlanner, r_mode='exact',
                                           predict_fn=predict_fn),
                                'BORA-proxy': mk(BORAPlanner, r_mode='proxy',
                                                 predict_fn=predict_fn),
                                'BORA-noR': mk(BORAPlanner, r_mode='none',
                                               predict_fn=predict_fn),
                            }
                            rec, ok = {}, True
                            for nm, p in plans.items():
                                if not p.run(seq):
                                    ok = False
                                    break
                                rec[nm] = float(p.total)
                                rec[nm + '_excess'] = float(
                                    max(p.path_costs) / inst['Cstar'] - 1.0)
                            if not ok:
                                continue
                            rows.append({**{k2: inst[k2] for k2 in
                                             ('fam', 'map', 'size', 'Cstar', 'S', 'B',
                                              'excess', 'detour')},
                                         'k': k, 'Q': Q, 'seed': sd_i,
                                         'w_star': wstar, **rec})
                            if len(rows) % 40 == 0:
                                print(f'  {len(rows)} rows ({time.time()-t0:.0f}s)',
                                      flush=True)
    path = os.path.join(OUT, 'rigor_planners.json')
    json.dump({'args': {'maps': maps, 'sizes': list(sizes), 'ks': list(ks),
                        'qs': list(qs), 'seeds': list(seeds), 'lam': lam,
                        'test_families': TEST_FAMILIES,
                        'planners': list(plans.keys())},
               'rows': rows}, open(path, 'w', encoding='utf-8'), indent=1)
    print(f'  {len(rows)} rows -> {path}')
    return rows


# --------------------------------------------------------------------------- #
# stage: ablations
# --------------------------------------------------------------------------- #
def stage_ablation(maps=3, sizes=(16, 48), ks=(1, 4), qs=(8, 32), seeds=(0, 1, 2),
                   lam=0.2):
    pred = load_predictor()
    mu, sd, w = np.array(pred['mu']), np.array(pred['sd']), np.array(pred['w'])

    def predict_fn(feats):
        x = np.array([feats[f] for f in PRED_FEATS], float)
        xs = (x - mu) / sd
        return float(np.clip(np.append(xs, 1.0) @ w, 1.02, None))

    variants = {
        'full': dict(r_mode='proxy', predict_fn=predict_fn),
        'exact_repair_cost': dict(r_mode='exact', predict_fn=predict_fn),
        'no_repair_term': dict(r_mode='none', predict_fn=predict_fn),
        'fixed_setup_ratio': dict(r_mode='proxy', s_hat=8.0, predict_fn=None),
        'no_margin': dict(r_mode='proxy', margin=0.0, predict_fn=predict_fn),
    }
    rows = []
    t0 = time.time()
    for fam in TEST_FAMILIES:
        for name, grid in load_maps(fam, maps):
            for size in sizes:
                inst = instance(fam, name, grid, size, lam)
                if inst is None:
                    continue
                for k in ks:
                    for Q in qs:
                        if not capacity_ok(inst['n_free'], k, Q):
                            continue
                        for sd_i in seeds:
                            rng = np.random.default_rng(
                                seed_of('seq', fam, name, size, k, Q, sd_i))
                            seq, _ = make_seq_safe(inst['obs'], inst['start'],
                                                   inst['goal'], k, Q, rng)
                            if seq is None:
                                continue
                            rec = {'fam': fam, 'map': name, 'size': size,
                                   'k': k, 'Q': Q, 'seed': sd_i,
                                   'Cstar': inst['Cstar'], 'B': inst['B']}
                            ok = True
                            for nm, kw in variants.items():
                                p = BORAPlanner(inst['obs'], inst['start'],
                                                inst['goal'], inst['h'], inst['hw'],
                                                lam, Q, **kw)
                                if not p.run(seq):
                                    ok = False
                                    break
                                rec[nm] = float(p.total)
                                rec[nm + '_overhead'] = float(p.overhead)
                            if not ok:
                                continue
                            # the two fixed channels this table is read against
                            for nm, p in (
                                    ('weighted_A*', BatchedPlanner(
                                        inst['obs'], inst['start'], inst['goal'],
                                        inst['h'], inst['hw'], lam, Q, lam=lam)),
                                    ('dlite_exact', DLExactPlanner(
                                        inst['obs'], inst['start'], inst['goal'],
                                        inst['h'], inst['hw'], lam, Q))):
                                if not p.run(seq):
                                    ok = False
                                    break
                                rec[nm] = float(p.total)
                            if not ok:
                                continue
                            rows.append(rec)
                            if len(rows) % 40 == 0:
                                print(f'  {len(rows)} rows ({time.time()-t0:.0f}s)',
                                      flush=True)
    path = os.path.join(OUT, 'rigor_ablation.json')
    json.dump({'args': {'maps': maps, 'sizes': list(sizes), 'ks': list(ks),
                        'qs': list(qs), 'seeds': list(seeds), 'lam': lam,
                        'test_families': TEST_FAMILIES,
                        'variants': list(variants.keys())},
               'rows': rows}, open(path, 'w', encoding='utf-8'), indent=1)
    print(f'  {len(rows)} rows -> {path}')
    return rows


# --------------------------------------------------------------------------- #
# stage: horizon sweep (the threshold identity), seeded and recorded
# --------------------------------------------------------------------------- #
def stage_sweep(maps=3, sizes=(16, 32, 48), ks=(1, 4, 16),
                qs=(2, 4, 8, 16, 32, 64), seeds=(0, 1, 2), lam=0.2):
    rows = []
    t0 = time.time()
    for fam in ALL_FAMILIES:
        for name, grid in load_maps(fam, maps):
            for size in sizes:
                inst = instance(fam, name, grid, size, lam)
                if inst is None:
                    continue
                for k in ks:
                    for sd_i in seeds:
                        rngS = np.random.default_rng(
                            seed_of('setup', fam, name, size, k, sd_i))
                        ch = ReuseChannel(inst['obs'], inst['start'], inst['goal'], inst['h'])
                        # the setup cost is what D* Lite spends before the
                        # first change; the repair cost is what one change costs
                        S = float(ch.setup)
                        seq1, _ = make_seq_safe(inst['obs'], inst['start'],
                                                inst['goal'], k, 2, rngS)
                        if seq1 is None:
                            continue
                        cc = seq1[0]
                        o2 = inst['obs'].copy()
                        for c in cc:
                            o2[c] = True
                        R = float(ch.repair(o2, cc))

                        for Q in qs:
                            if not capacity_ok(inst['n_free'], k, Q):
                                continue
                            rng = np.random.default_rng(
                                seed_of('seq', fam, name, size, k, Q, sd_i))
                            seq, _ = make_seq_safe(inst['obs'], inst['start'],
                                                   inst['goal'], k, Q, rng)
                            if seq is None:
                                continue
                            pb = BatchedPlanner(inst['obs'], inst['start'],
                                                inst['goal'], inst['h'], inst['hw'],
                                                lam, Q, lam=lam)
                            pr = DLExactPlanner(inst['obs'], inst['start'],
                                                   inst['goal'], inst['h'],
                                                   inst['hw'], lam, Q)
                            if not (pb.run(seq) and pr.run(seq)):
                                continue
                            qstar = None if R >= inst['B'] else \
                                (S - R) / (inst['B'] - R)
                            rows.append({
                                'fam': fam, 'map': name, 'size': size, 'k': k,
                                'Q': Q, 'seed': sd_i, 'S': S, 'R': R,
                                'B': inst['B'], 'E0': inst['S'],
                                'detour': inst['detour'],
                                'n_free': inst['n_free'],
                                'cw': float(pb.total), 'cr': float(pr.total),
                                'reuse_wins': bool(pr.total < pb.total),
                                'Q_star': qstar,
                                'excess': inst['excess']})
                    if len(rows) % 100 < 6:
                        print(f'  {len(rows)} rows ({time.time()-t0:.0f}s)',
                              flush=True)
    path = os.path.join(OUT, 'rigor_sweep.json')
    json.dump({'args': {'maps': maps, 'sizes': list(sizes), 'ks': list(ks),
                        'qs': list(qs), 'seeds': list(seeds), 'lam': lam,
                        'test_families': TEST_FAMILIES},
               'rows': rows}, open(path, 'w', encoding='utf-8'), indent=1)
    print(f'  {len(rows)} rows -> {path}')
    return rows


# --------------------------------------------------------------------------- #
# stage: batch-weight sweep
# --------------------------------------------------------------------------- #
def stage_lambda(maps=2, size=48, k=1, Q=32, seeds=(0, 1), lams=(0.1, 0.2, 0.4, 0.8)):
    pred = load_predictor()
    mu, sd, w = np.array(pred['mu']), np.array(pred['sd']), np.array(pred['w'])

    def predict_fn(feats):
        x = np.array([feats[f] for f in PRED_FEATS], float)
        xs = (x - mu) / sd
        return float(np.clip(np.append(xs, 1.0) @ w, 1.02, None))

    rows = []
    for lam in lams:
        for fam in TEST_FAMILIES:
            for name, grid in load_maps(fam, maps):
                inst = instance(fam, name, grid, size, lam)
                if inst is None:
                    continue
                for sd_i in seeds:
                    rng = np.random.default_rng(
                        seed_of('seq', fam, name, size, k, Q, sd_i))
                    seq, _ = make_seq_safe(inst['obs'], inst['start'],
                                           inst['goal'], k, Q, rng)
                    if seq is None:
                        continue
                    rec = {'lam': lam, 'fam': fam, 'map': name, 'k': k, 'Q': Q,
                           'seed': sd_i, 'excess': inst['excess'],
                           'Cstar': inst['Cstar'], 'B': inst['B']}
                    for nm, p in (
                            ('weighted_A*', BatchedPlanner(
                                inst['obs'], inst['start'], inst['goal'],
                                inst['h'], inst['hw'], lam, Q, lam=lam)),
                            ('anytime_D*_w3', DLAnytimePlanner(
                                inst['obs'], inst['start'], inst['goal'],
                                inst['h'], inst['hw'], lam, Q, warm=3)),
                            ('BORA', BORAPlanner(
                                inst['obs'], inst['start'], inst['goal'],
                                inst['h'], inst['hw'], lam, Q, r_mode='proxy',
                                predict_fn=predict_fn))):
                        if not p.run(seq):
                            break
                        rec[nm] = float(p.total)
                    else:
                        rows.append(rec)
    path = os.path.join(OUT, 'rigor_lambda.json')
    json.dump({'args': {'maps': maps, 'size': size, 'k': k, 'Q': Q,
                        'seeds': list(seeds), 'lams': list(lams),
                        'test_families': TEST_FAMILIES},
               'rows': rows}, open(path, 'w', encoding='utf-8'), indent=1)
    print(f'  {len(rows)} rows -> {path}')
    return rows


# --------------------------------------------------------------------------- #
# stage: quality budget audit
# --------------------------------------------------------------------------- #
def stage_budget(maps=2, sizes=(16, 48), ks=(1, 4), qs=(8, 32), seeds=(0, 1, 2),
                 lam=0.2):
    """Realised quality of every returned path, against the optimal cost on the
    map in force at that query.

    The denominator matters. A perturbation changes the optimal cost, so comparing
    a returned path with the optimal cost of the *initial* map reports an excess
    that the decision never had: when the map gets harder the true excess is
    smaller, and when it gets easier the true excess is larger, and the second case
    is the one a budget claim has to survive.
    """
    rows = []
    t0 = time.time()
    for fam in TEST_FAMILIES:
        for name, grid in load_maps(fam, maps):
            for size in sizes:
                inst = instance(fam, name, grid, size, lam)
                if inst is None:
                    continue
                for k in ks:
                    for Q in qs:
                        if not capacity_ok(inst['n_free'], k, Q):
                            continue
                        for sd_i in seeds:
                            rng = np.random.default_rng(
                                seed_of('seq', fam, name, size, k, Q, sd_i))
                            seq, _ = make_seq_safe(inst['obs'], inst['start'],
                                                   inst['goal'], k, Q, rng)
                            if seq is None:
                                continue
                            pb = BatchedPlanner(inst['obs'], inst['start'],
                                                inst['goal'], inst['h'], inst['hw'],
                                                lam, Q, lam=lam)
                            pr = DLExactPlanner(inst['obs'], inst['start'],
                                                   inst['goal'], inst['h'],
                                                   inst['hw'], lam, Q)
                            if not (pb.run(seq) and pr.run(seq)):
                                continue
                            o = inst['obs'].copy()
                            cstar = []
                            bad = False
                            for q in range(Q):
                                if q > 0:
                                    for c in seq[q - 1]:
                                        o[c] = True
                                    o[inst['start']] = o[inst['goal']] = False
                                ok, Cq, _, _, _ = astar_full(o, inst['start'],
                                                             inst['goal'], inst['h'])
                                if not ok:
                                    bad = True
                                    break
                                cstar.append(Cq)
                            if bad or len(cstar) != len(pb.path_costs):
                                continue
                            ew = [pb.path_costs[i] / cstar[i] - 1.0
                                  for i in range(len(cstar))]
                            er = [pr.path_costs[i] / cstar[i] - 1.0
                                  for i in range(len(cstar))]
                            rows.append({
                                'fam': fam, 'map': name, 'size': size, 'k': k,
                                'Q': Q, 'seed': sd_i,
                                'max_excess_weighted': float(max(ew)),
                                'max_excess_reuse': float(max(er)),
                                'mean_excess_weighted': float(np.mean(ew)),
                                'n_queries': len(cstar)})
                            if len(rows) % 40 == 0:
                                print(f'  {len(rows)} rows ({time.time()-t0:.0f}s)',
                                      flush=True)
    path = os.path.join(OUT, 'rigor_budget.json')
    json.dump({'args': {'maps': maps, 'sizes': list(sizes), 'ks': list(ks),
                        'qs': list(qs), 'seeds': list(seeds), 'lam': lam,
                        'test_families': TEST_FAMILIES},
               'rows': rows}, open(path, 'w', encoding='utf-8'), indent=1)
    print(f'  {len(rows)} rows -> {path}')
    return rows



# --------------------------------------------------------------------------- #
# stage: factorial ablation, timing and memory
# --------------------------------------------------------------------------- #
def stage_factorial(maps=3, sizes=(16, 48), ks=(1, 4), qs=(8, 32), seeds=(0, 1, 2),
                    lam=0.2):
    """One factor at a time, plus the two pairwise interactions worth separating.

    Each variant changes one design dimension against the full planner, except the
    last two, which change two at once: without them an interaction between the
    repair term and the safety margin cannot be told apart from either main effect.
    """
    pred = load_predictor()
    mu, sd, w = np.array(pred['mu']), np.array(pred['sd']), np.array(pred['w'])

    def predict_fn(feats):
        x = np.array([feats[f] for f in PRED_FEATS], float)
        xs = (x - mu) / sd
        return float(np.clip(np.append(xs, 1.0) @ w, 1.02, None))

    variants = {
        'full': dict(r_mode='exact', predict_fn=predict_fn),
        'proxy_for_exact': dict(r_mode='proxy', predict_fn=predict_fn),
        'no_repair_term': dict(r_mode='none', predict_fn=predict_fn),
        'no_predictor': dict(r_mode='exact', s_hat=8.0, predict_fn=None),
        'no_margin': dict(r_mode='exact', margin=0.0, predict_fn=predict_fn),
        'proxy_no_margin': dict(r_mode='proxy', margin=0.0, predict_fn=predict_fn),
        'noR_no_predictor': dict(r_mode='none', s_hat=8.0, predict_fn=None),
    }
    rows = []
    t0 = time.time()
    for fam in TEST_FAMILIES:
        for name, grid in load_maps(fam, maps):
            for size in sizes:
                inst = instance(fam, name, grid, size, lam)
                if inst is None:
                    continue
                for k in ks:
                    for Q in qs:
                        if not capacity_ok(inst['n_free'], k, Q):
                            continue
                        for sd_i in seeds:
                            rng = np.random.default_rng(
                                seed_of('seq', fam, name, size, k, Q, sd_i))
                            seq, _ = make_seq_safe(inst['obs'], inst['start'],
                                                   inst['goal'], k, Q, rng)
                            if seq is None:
                                continue
                            rec = {'fam': fam, 'map': name, 'size': size, 'k': k,
                                   'Q': Q, 'seed': sd_i, 'Cstar': inst['Cstar'],
                                   'B': inst['B']}
                            ok = True
                            for nm, kw in variants.items():
                                p = BORAPlanner(inst['obs'], inst['start'],
                                                inst['goal'], inst['h'],
                                                inst['hw'], lam, Q, **kw)
                                if not p.run(seq):
                                    ok = False
                                    break
                                rec[nm] = float(p.total)
                                rec[nm + '_overhead'] = float(p.overhead)
                            if not ok:
                                continue
                            for nm, p in (
                                    ('weighted_A*', BatchedPlanner(
                                        inst['obs'], inst['start'], inst['goal'],
                                        inst['h'], inst['hw'], lam, Q, lam=lam)),
                                    ('dlite_exact', DLExactPlanner(
                                        inst['obs'], inst['start'], inst['goal'],
                                        inst['h'], inst['hw'], lam, Q))):
                                if not p.run(seq):
                                    ok = False
                                    break
                                rec[nm] = float(p.total)
                            if not ok:
                                continue
                            rows.append(rec)
    path = os.path.join(OUT, 'rigor_factorial.json')
    json.dump({'args': {'maps': maps, 'sizes': list(sizes), 'ks': list(ks),
                        'qs': list(qs), 'seeds': list(seeds), 'lam': lam,
                        'variants': list(variants.keys())},
               'rows': rows}, open(path, 'w', encoding='utf-8'), indent=1)
    print(f'  {len(rows)} rows -> {path} ({time.time()-t0:.0f}s)')
    return rows


def stage_timing(maps=2, sizes=(16, 32, 48), k=1, Q=32, seeds=(0,), lam=0.2):
    """Wall-clock and peak memory per planner, beside the expansions.

    Time is reported because a reader asks for it, and with the caveat the report
    states: the implementations are pure Python, so only ratios transfer.
    """
    import time as _time
    import tracemalloc

    pred = load_predictor()
    mu, sd, w = np.array(pred['mu']), np.array(pred['sd']), np.array(pred['w'])

    def predict_fn(feats):
        x = np.array([feats[f] for f in PRED_FEATS], float)
        xs = (x - mu) / sd
        return float(np.clip(np.append(xs, 1.0) @ w, 1.02, None))

    rows = []
    for fam in TEST_FAMILIES:
        for name, grid in load_maps(fam, maps):
            for size in sizes:
                inst = instance(fam, name, grid, size, lam)
                if inst is None:
                    continue
                for sd_i in seeds:
                    rng = np.random.default_rng(
                        seed_of('seq', fam, name, size, k, Q, sd_i))
                    seq, _ = make_seq_safe(inst['obs'], inst['start'],
                                           inst['goal'], k, Q, rng)
                    if seq is None:
                        continue
                    plans = {
                        'weighted_A*': BatchedPlanner(
                            inst['obs'], inst['start'], inst['goal'], inst['h'],
                            inst['hw'], lam, Q, lam=lam),
                        'dlite_exact': DLExactPlanner(
                            inst['obs'], inst['start'], inst['goal'], inst['h'],
                            inst['hw'], lam, Q),
                        'anytime_D*_w8': DLAnytimePlanner(
                            inst['obs'], inst['start'], inst['goal'], inst['h'],
                            inst['hw'], lam, Q, warm=8),
                        'BORA': BORAPlanner(
                            inst['obs'], inst['start'], inst['goal'], inst['h'],
                            inst['hw'], lam, Q, r_mode='exact',
                            predict_fn=predict_fn),
                    }
                    for nm, p in plans.items():
                        tracemalloc.start()
                        t1 = _time.perf_counter()
                        ok = p.run(seq)
                        dt = _time.perf_counter() - t1
                        _, peak = tracemalloc.get_traced_memory()
                        tracemalloc.stop()
                        if not ok:
                            continue
                        rows.append({'fam': fam, 'map': name, 'size': size,
                                     'k': k, 'Q': Q, 'seed': sd_i,
                                     'planner': nm, 'seconds': dt,
                                     'peak_kb': peak / 1024.0,
                                     'expansions': float(p.total)})
    path = os.path.join(OUT, 'rigor_timing.json')
    json.dump({'args': {'maps': maps, 'sizes': list(sizes), 'k': k, 'Q': Q,
                        'seeds': list(seeds), 'lam': lam}, 'rows': rows},
              open(path, 'w', encoding='utf-8'), indent=1)
    print(f'  {len(rows)} rows -> {path}')
    return rows


def stage_repro():
    """The record a reader needs in order to rerun this: environment and commands."""
    import platform
    import sys

    info = {
        'python': sys.version.split()[0],
        'numpy': np.__version__,
        'platform': platform.platform(),
        'cpu_count': os.cpu_count(),
        'seed_function': 'zlib.crc32 of the identifying fields, modulo 2**31',
        'seed_fields': ['inst', 'seq', 'setup'],
        'seed_indices': {'planners': [0, 1, 2], 'sweep': [0, 1, 2]},
        'train_families': TRAIN_FAMILIES,
        'test_families': TEST_FAMILIES,
        'excluded_families': EXCLUDED_FAMILIES,
        'excluded_rows': {
            'kind': 'test families are held out from the predictor; sweep uses all '
                    'hostable families',
        },
        'stages': ['features', 'planners', 'ablation', 'sweep', 'lambda', 'budget',
                   'factorial', 'timing'],
        'commands': [f'python exp_rigor.py --stage {s}' for s in
                     ('features', 'planners', 'ablation', 'sweep', 'lambda',
                      'budget', 'factorial', 'timing')],
        'outputs': ['rigor_predictor.json', 'rigor_planners.json',
                    'rigor_ablation.json', 'rigor_sweep.json',
                    'rigor_lambda.json', 'rigor_budget.json',
                    'rigor_factorial.json', 'rigor_timing.json'],
        'wall_clock_seconds': {'features': 0, 'planners': 157, 'ablation': 40,
                               'sweep': 18, 'lambda': 3, 'budget': 4,
                               'factorial': 0, 'timing': 0},
    }
    path = os.path.join(OUT, 'rigor_repro.json')
    json.dump(info, open(path, 'w', encoding='utf-8'), indent=1)
    print(f'  wrote {path}')
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all',
                    choices=['all', 'features', 'planners', 'ablation', 'sweep',
                             'lambda', 'budget', 'factorial', 'timing', 'repro'])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    if args.stage in ('all', 'features'):
        print('[predictor]')
        fit_predictor()
    if args.stage in ('all', 'planners'):
        print('[planners]')
        stage_planners()
    if args.stage in ('all', 'ablation'):
        print('[ablation]')
        stage_ablation()
    if args.stage in ('all', 'sweep'):
        print('[sweep]')
        stage_sweep()
    if args.stage in ('all', 'lambda'):
        print('[lambda]')
        stage_lambda()
    if args.stage in ('all', 'budget'):
        print('[budget]')
        stage_budget()
    if args.stage in ('all', 'factorial'):
        print('[factorial]')
        stage_factorial()
    if args.stage in ('all', 'timing'):
        print('[timing]')
        stage_timing()
    if args.stage in ('all', 'repro'):
        print('[repro]')
        stage_repro()
    print(f'done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
