"""Two questions the evaluation asks that the released run does not answer.

(a) The budget sensitivity. A quality budget eps is met by choosing the batch weight
    lam, so the two are one knob seen from two sides: a tighter budget forces a smaller
    weight, the weight raises the cost of one batched search, and Q* = (S-R)/(B-R)
    moves. This stage measures S, R, B, Q* and the realised excess for several weights
    on the same instances Table 10 uses, so the movement of Q* is measured and not
    asserted.

(b) The learned-threshold comparison. The analytic threshold uses three measured terms;
    the natural competitor estimates the threshold from features instead. Both are
    fitted on the four training families and scored on the three held-out families by
    decision accuracy and by regret against the hindsight-best channel.

Outputs
    theory/exp_standard/rigor_budget_sens.json
    theory/exp_standard/rigor_learned.json

Usage: C:\\Users\\Lenovo\\anaconda3\\python.exe exp_budget_learned.py
"""
import json
import os

import numpy as np

import exp_rigor as E
from dl_engine import ReuseChannel

LAMS = (0.02, 0.05, 0.1, 0.2)
SIZES = (16, 32, 48)
KS = (1, 4, 16)
SEEDS = (0, 1, 2)


def budget_sensitivity():
    rows = []
    for lam in LAMS:
        for fam in E.ALL_FAMILIES:
            for name, grid in E.load_maps(fam, 3):
                for size in SIZES:
                    inst = E.instance(fam, name, grid, size, lam)
                    if inst is None:
                        continue
                    for k in KS:
                        for sd_i in SEEDS:
                            rngS = np.random.default_rng(
                                E.seed_of('setup', fam, name, size, k, sd_i))
                            ch = ReuseChannel(inst['obs'], inst['start'],
                                              inst['goal'], inst['h'])
                            S = float(ch.setup)
                            if not E.capacity_ok(inst['n_free'], k, 2):
                                continue
                            seq1, _ = E.make_seq_safe(inst['obs'], inst['start'],
                                                      inst['goal'], k, 2, rngS)
                            if seq1 is None:
                                continue
                            cc = seq1[0]
                            o2 = inst['obs'].copy()
                            for c in cc:
                                o2[c] = True
                            R = float(ch.repair(o2, cc))
                            B = float(inst['B'])
                            rows.append({
                                'lam': lam, 'fam': fam, 'map': name, 'size': size,
                                'k': k, 'seed': sd_i, 'S': S, 'R': R, 'B': B,
                                'Q_star': None if R >= B else (S - R) / (B - R),
                                'excess': float(inst['excess']),
                            })
        print(f'  lam={lam}: {sum(1 for r in rows if r["lam"] == lam)} rows',
              flush=True)
    path = os.path.join(E.OUT, 'rigor_budget_sens.json')
    json.dump({'args': {'lams': list(LAMS), 'sizes': list(SIZES), 'ks': list(KS),
                        'seeds': list(SEEDS), 'maps': 3},
               'rows': rows}, open(path, 'w', encoding='utf-8'), indent=1)
    print('  ->', path)
    return rows


FEATS = ('log_sb', 'log_rb', 'log_detour', 'log_free')


def features(S, R, B, detour, n_free):
    return np.array([np.log(max(S / max(B, 1.0), 1e-9)),
                     np.log(max(R / max(B, 1.0), 1e-9)),
                     np.log(max(detour, 1e-9)),
                     np.log(max(n_free, 1.0))], float)


def learned_vs_analytic():
    data = json.load(open(os.path.join(E.OUT, 'rigor_sweep.json'), encoding='utf-8'))
    rows = [r for r in data['rows'] if r['Q_star'] is not None]
    train = [r for r in rows if r['fam'] in E.TRAIN_FAMILIES]
    test = [r for r in rows if r['fam'] in E.TEST_FAMILIES]

    Xtr = np.array([features(r['S'], r['R'], r['B'], r['detour'], r['n_free'])
                    for r in train])
    ytr = np.array([r['Q_star'] for r in train], float)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A = np.hstack([(Xtr - mu) / sd, np.ones((len(Xtr), 1))])
    w, *_ = np.linalg.lstsq(A, ytr, rcond=None)

    def learned_qhat(r):
        x = (features(r['S'], r['R'], r['B'], r['detour'], r['n_free']) - mu) / sd
        return float(np.append(x, 1.0) @ w)

    out = {'n_train': len(train), 'n_test': len(test), 'coef': w.tolist(),
           'features': list(FEATS), 'train_r2': None, 'test': {}}
    pred_tr = A @ w
    ss = np.sum((ytr - ytr.mean()) ** 2)
    out['train_r2'] = float(1 - np.sum((ytr - pred_tr) ** 2) / ss)

    for rule in ('analytic', 'learned'):
        hit, regret, chosen = 0, [], []
        for r in test:
            qhat = r['Q_star'] if rule == 'analytic' else learned_qhat(r)
            take_reuse = r['Q'] > qhat
            cost = r['cr'] if take_reuse else r['cw']
            best = min(r['cr'], r['cw'])
            regret.append(cost / max(best, 1e-9) - 1.0)
            chosen.append(1.0 if take_reuse else 0.0)
            hit += int(take_reuse == r['reuse_wins'])
        out['test'][rule] = {
            'accuracy': hit / len(test),
            'mean_regret': float(np.mean(regret)),
            'worst_regret': float(np.max(regret)),
            'reuse_rate': float(np.mean(chosen)),
        }
    out['test']['hindsight'] = {
        'accuracy': 1.0, 'mean_regret': 0.0,
        'reuse_rate': float(np.mean([1.0 if r['cr'] < r['cw'] else 0.0
                                     for r in test])),
    }
    out['test']['always_batch'] = {
        'accuracy': float(np.mean([not r['reuse_wins'] for r in test])),
        'mean_regret': float(np.mean([r['cw'] / max(min(r['cr'], r['cw']), 1e-9) - 1.0
                                      for r in test])),
        'reuse_rate': 0.0,
    }
    path = os.path.join(E.OUT, 'rigor_learned.json')
    json.dump(out, open(path, 'w', encoding='utf-8'), indent=1)
    print('  ->', path, json.dumps(out['test'], indent=1))
    return out


if __name__ == '__main__':
    print('stage: budget sensitivity')
    budget_sensitivity()
    print('stage: learned threshold')
    learned_vs_analytic()
