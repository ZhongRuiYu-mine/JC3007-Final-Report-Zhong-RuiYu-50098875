"""Statistics over the rigorous run, shared by the table generator and the checker.

One place computes every quantity the report states, so a table and a sentence
cannot disagree: `make_tables.py` renders these numbers into LaTeX and
`verify_report.py` recomputes them from the same released rows and asserts they
appear in `report.tex`.

Inputs (written by exp_rigor.py into theory/exp_standard/):
    rigor_planners.json   one row per (instance, k, Q, seed); all planners
    rigor_ablation.json   the same, for the BORA variants and two fixed channels
    rigor_sweep.json      the horizon sweep, seeded, with S, R, B per row
    rigor_lambda.json     the batch-weight sweep
    rigor_predictor.json  the frozen S/B predictor and its training fit

Conventions:
  * the *fixed channels* are pure A*, weighted A*, exact D* Lite and inflated
    D* Lite; the per-row reference is the cheapest of them on that row;
  * a ratio below one beats the reference; "beats" counts rows where a planner is
    strictly cheaper than the reference;
  * every interval is a paired bootstrap over instances (not rows), 2000 resamples,
    seed BOOT_SEED, so re-running this file reproduces the interval exactly.
"""
import json
import os

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
RES = os.path.join(HERE, 'theory', 'exp_standard')

FIXED = ['pure_A*', 'weighted_A*', 'dlite_exact', 'D*_inflated_w1']
ORDER = ['pure_A*', 'weighted_A*', 'ARA*_schedule', 'dlite_exact', 'D*_inflated_w1',
         'anytime_D*_w3', 'anytime_D*_w8', 'hindsight_switch', 'BORA',
         'BORA-proxy', 'BORA-noR']
LABELS = {
    'pure_A*': 'pure A*, no adaptation',
    'weighted_A*': 'weighted A* at the budget weight',
    'ARA*_schedule': 'ARA*-style decreasing weight',
    'dlite_exact': 'D* Lite, exact',
    'D*_inflated_w1': 'inflated D* Lite, AD* family',
    'anytime_D*_w3': 'anytime D*, warm-up 3',
    'anytime_D*_w8': 'anytime D*, warm-up 8',
    'hindsight_switch': 'fixed switch point, hindsight',
    'BORA': 'BORA, exact repair cost',
    'BORA-proxy': 'BORA, free proxy',
    'BORA-noR': 'BORA, no repair term',
}
VARIANTS = ['full', 'exact_repair_cost', 'no_repair_term', 'fixed_setup_ratio',
            'no_margin']
VARIANT_LABELS = {
    'full': 'full planner',
    'exact_repair_cost': 'exact repair cost, no proxy',
    'no_repair_term': 'no repair term',
    'fixed_setup_ratio': 'fixed setup ratio, no predictor',
    'no_margin': 'no safety margin',
}
BOOT_SEED = 20261211
BOOT_N = 2000
PERM_N = 10000


def load(name):
    path = os.path.join(RES, name)
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def instance_key(r):
    return (r['fam'], r['map'], r['size'])


def best_fixed(rows, names=None):
    """The cheapest fixed channel on each row.

    A table that does not run every fixed channel (the ablation runs two of them)
    uses the ones it has; the reference is named in the caption either way.
    """
    names = names or [n for n in FIXED if n in rows[0]]
    return np.min(np.vstack([np.array([r[n] for r in rows], float) for n in names]),
                  axis=0)


def bootstrap_ci(values, groups, rng, n=BOOT_N):
    """Mean of `values`, resampling `groups` (instances) with replacement.

    The resampling unit is the instance, not the row, because rows of the same
    instance share a map and a carve and are therefore not independent.
    """
    keys = sorted(set(groups))
    idx = {k: np.array([i for i, g in enumerate(groups) if g == k]) for k in keys}
    out = np.empty(n)
    for b in range(n):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        sel = np.concatenate([idx[keys[p]] for p in pick])
        out[b] = values[sel].mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def bootstrap_stat(values, groups, rng, stat, n=BOOT_N):
    """Percentile interval of an arbitrary statistic, resampling instances."""
    keys = sorted(set(groups))
    idx = {k: np.array([i for i, g in enumerate(groups) if g == k]) for k in keys}
    out = np.empty(n)
    for b in range(n):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        sel = np.concatenate([idx[keys[p]] for p in pick])
        out[b] = stat(values[sel])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def dz(values):
    """Paired standardised mean difference: mean over the standard deviation."""
    sd = float(values.std(ddof=1))
    return float(values.mean() / sd) if sd > 0 else float('nan')


def planner_stats(fname='rigor_planners.json'):
    d = load(fname)
    rows = d['rows']
    ref = best_fixed(rows)
    groups = [instance_key(r) for r in rows]
    seeds = sorted({r['seed'] for r in rows})
    out = {'n_rows': len(rows), 'n_instances': len(set(groups)),
           'n_seeds': len(seeds), 'seeds': seeds,
           'n_families': len({r['fam'] for r in rows}),
           'args': d['args'], 'planners': {}}
    rng = np.random.default_rng(BOOT_SEED)
    for nm in ORDER:
        if nm not in rows[0]:
            continue
        tot = np.array([r[nm] for r in rows], float)
        ratio = tot / ref
        lo, hi = bootstrap_ci(ratio, groups, rng)
        per_seed = {s: float(np.mean([ratio[i] for i in range(len(rows))
                                      if rows[i]['seed'] == s])) for s in seeds}
        out['planners'][nm] = {
            'ratio': float(ratio.mean()), 'lo': lo, 'hi': hi,
            'worst': float(ratio.max()), 'mean_exp': float(tot.mean()),
            'beats': float(np.mean(tot < ref * (1 - 1e-9))),
            'per_seed': per_seed,
            'seed_spread': float(max(per_seed.values()) - min(per_seed.values())),
            'label': LABELS[nm], 'fixed': nm in FIXED,
        }
    out['ref_mean_exp'] = float(ref.mean())
    out['max_excess'] = float(max(r['excess'] for r in rows))
    out['max_path_excess'] = float(max(r['BORA_excess'] for r in rows))
    best = min((v['ratio'], k) for k, v in out['planners'].items())
    out['best_planner'] = best[1]

    # dispersion across seeds, because a mean without it is not a result
    for nm in ORDER:
        if nm not in rows[0]:
            continue
        per_seed = out['planners'][nm]['per_seed']
        vals = np.array(list(per_seed.values()), float)
        out['planners'][nm]['seed_sd'] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

    # per-family breakdown, so a claim is not carried by one map family
    fams = sorted({r['fam'] for r in rows})
    out['families'] = fams
    out['per_family'] = {}
    for nm in ORDER:
        if nm not in rows[0]:
            continue
        tot = np.array([r[nm] for r in rows], float)
        ratio = tot / ref
        out['per_family'][nm] = {
            fam: float(np.mean([ratio[i] for i in range(len(rows))
                                if rows[i]['fam'] == fam])) for fam in fams}

    # paired comparisons, with a sign-flip permutation p-value beside the interval:
    # the permutation makes no distributional assumption and is conservative at
    # three seeds, which is the honest setting for this corpus
    bora = np.array([r['BORA'] for r in rows], float)
    rng_p = np.random.default_rng(BOOT_SEED)
    for other in ('weighted_A*', 'hindsight_switch', 'anytime_D*_w8', 'BORA-proxy',
                  'BORA-noR'):
        o = np.array([r[other] for r in rows], float)
        d = bora / o - 1.0
        lo, hi = bootstrap_ci(d, groups, np.random.default_rng(BOOT_SEED))
        obs = abs(d.mean())
        hits = 0
        for _ in range(PERM_N):
            signs = rng_p.choice((-1.0, 1.0), size=len(d))
            if abs((d * signs).mean()) >= obs:
                hits += 1
        dlog = np.log(bora) - np.log(o)
        dz_lo, dz_hi = bootstrap_stat(dlog, groups, np.random.default_rng(BOOT_SEED),
                                      dz)
        out.setdefault('paired', {})[other] = {
            'mean': float(d.mean()), 'lo': lo, 'hi': hi,
            'win': float(np.mean(bora < o)),
            'lose': float(np.mean(bora > o)),
            'equal': float(np.mean(bora == o)),
            'p_perm': (hits + 1) / (PERM_N + 1),
            'dz': dz(dlog), 'dz_lo': dz_lo, 'dz_hi': dz_hi,
        }

    # multiplicity. One comparison is primary and pre-specified (the best fixed
    # channel); the other four are one family, corrected with Holm-Bonferroni so the
    # family-wise error rate over the secondary claims is at most five percent.
    # Holm is uniformly more powerful than Bonferroni and needs no independence.
    primary = 'weighted_A*'
    secondary = [k for k in out['paired'] if k != primary]
    ranked = sorted(secondary, key=lambda k: out['paired'][k]['p_perm'])
    running = 0.0
    for i, k in enumerate(ranked):
        running = max(running, min(1.0, (len(ranked) - i) * out['paired'][k]['p_perm']))
        out['paired'][k]['p_holm'] = running
        out['paired'][k]['family'] = 'secondary'
    out['paired'][primary]['p_holm'] = out['paired'][primary]['p_perm']
    out['paired'][primary]['family'] = 'primary'
    out['multiplicity'] = {'primary': primary, 'n_secondary': len(secondary),
                           'alpha': 0.05, 'method': 'Holm-Bonferroni'}

    # how far the headline advantage moves when one perturbation draw is dropped:
    # with three seeds this bounds how much of the effect rides on a single draw
    w = np.array([r['weighted_A*'] for r in rows], float)
    sd_list = sorted({r['seed'] for r in rows})
    loo = {}
    for s in sd_list:
        keep = np.array([r['seed'] != s for r in rows], bool)
        loo[s] = float(np.mean(bora[keep] / w[keep] - 1.0))
    out['loo_seed'] = {'drop': loo, 'min': min(loo.values()),
                       'max': max(loo.values()),
                       'seed_sd_BORA': out['planners']['BORA']['seed_sd'],
                       'seed_sd_weighted': out['planners']['weighted_A*']['seed_sd']}
    return out


def ablation_stats():
    d = load('rigor_ablation.json')
    rows = d['rows']
    ref = best_fixed(rows)
    groups = [instance_key(r) for r in rows]
    full = np.array([r['full'] for r in rows], float)
    rng = np.random.default_rng(BOOT_SEED)
    out = {'n_rows': len(rows), 'n_instances': len(set(groups)), 'variants': {}}
    for nm in VARIANTS:
        tot = np.array([r[nm] for r in rows], float)
        ratio = tot / ref
        lo, hi = bootstrap_ci(ratio, groups, rng)
        delta = float(np.mean(tot / full - 1.0))
        out['variants'][nm] = {
            'ratio': float(ratio.mean()), 'lo': lo, 'hi': hi,
            'worst': float(ratio.max()), 'delta_vs_full': delta,
            'overhead': float(np.mean([r[nm + '_overhead'] for r in rows])),
            'beats': float(np.mean(tot < ref * (1 - 1e-9))),
            'label': VARIANT_LABELS[nm],
        }
    out['ref_mean_exp'] = float(ref.mean())
    out['reference'] = {}
    for nm in ('weighted_A*', 'dlite_exact'):
        tot = np.array([r[nm] for r in rows], float)
        out['reference'][nm] = {'ratio': float(np.mean(tot / ref)),
                                'label': LABELS[nm]}
    return out


def _fmt_win_rate(rows, size, k, Q):
    sub = [r for r in rows if r['size'] == size and r['k'] == k and r['Q'] == Q]
    return float(np.mean([r['reuse_wins'] for r in sub])) if sub else float('nan')


def sweep_stats():
    d = load('rigor_sweep.json')
    rows = d['rows']
    out = {'n_rows': len(rows),
           'n_instances': len({instance_key(r) for r in rows}),
           'n_seeds': len({r['seed'] for r in rows}), 'args': d['args'],
           'sizes': {}, 'win_rates': {}}
    for size in sorted({r['size'] for r in rows}):
        sub = [r for r in rows if r['size'] == size and r['k'] == 1]
        S = float(np.mean([r['S'] for r in sub]))
        R = float(np.mean([r['R'] for r in sub]))
        B = float(np.mean([r['B'] for r in sub]))
        sb = np.array([r['S'] / max(r['B'], 1.0) for r in sub], float)
        out['sizes'][size] = {
            'n': len(sub), 'S/B': S / B, 'R/B': R / B,
            'Q*': (S - R) / (B - R) if R < B else None,
            'median_S/B': float(np.median(sb)),
            'q1': float(np.percentile(sb, 25)), 'q3': float(np.percentile(sb, 75)),
            'S': S}
    fin = [r for r in rows if r['Q_star'] is not None]
    hit = [r for r in fin if (r['Q'] > r['Q_star']) == r['reuse_wins']]
    bad = [r for r in fin if (r['Q'] > r['Q_star']) != r['reuse_wins']]

    def margin(r):
        lo = min(r['cr'], r['cw'])
        return max(r['cr'], r['cw']) / max(lo, 1.0) - 1.0

    out['identity'] = {
        'n': len(fin), 'hit': len(hit), 'acc': len(hit) / len(fin) if fin else None,
        'disagree': len(bad),
        'margin_disagree': float(np.median([margin(r) for r in bad])) if bad else None,
        'margin_agree': float(np.median([margin(r) for r in hit])) if hit else None,
    }
    sizes = sorted({r['size'] for r in rows})
    ks = sorted({r['k'] for r in rows})
    qs = sorted({r['Q'] for r in rows})
    for k in ks:
        out['win_rates'][k] = {}
        for size in sizes:
            out['win_rates'][k][size] = {Q: _fmt_win_rate(rows, size, k, Q)
                                         for Q in qs}
    # the small-corpus effect: the win rate at k=1 by horizon
    out['win_rates_k1_16'] = out['win_rates'].get(1, {}).get(16, {})
    out['win_rates_k1_48'] = out['win_rates'].get(1, {}).get(48, {})
    out['max_k16_cell'] = max(v for k, d2 in out['win_rates'].items() if k == 16
                              for s2 in d2.values() for v in s2.values())

    # detour: does a fixed geometric criterion order the instances within a
    # horizon, and does the order survive a horizon change?
    sub = [r for r in rows if r['k'] == 1 and r['Q'] == 8]
    lab = np.array([bool(r['reuse_wins']) for r in sub])
    det = np.array([r['detour'] for r in sub], float)
    npos, nneg = int(lab.sum()), int((~lab).sum())
    ranks = np.argsort(np.argsort(det, kind='stable')).astype(float)
    auc = ((ranks[lab].sum() - npos * (npos - 1) / 2) / (npos * nneg)
           if npos and nneg else None)
    out['detour'] = {
        'n': len(sub), 'pos': npos, 'neg': nneg,
        'mean_pos': float(det[lab].mean()) if npos else None,
        'mean_neg': float(det[~lab].mean()) if nneg else None,
        'auc': auc, 'cliff': 2 * auc - 1 if auc is not None else None,
    }
    # split the smallest regions at the median detour and follow the same
    # instances across three horizons
    small = [r for r in rows if r['k'] == 1 and r['size'] == 16]
    by_inst = {}
    for r in small:
        by_inst.setdefault(instance_key(r), {'detour': r['detour'], 'wins': {}})
        by_inst[instance_key(r)]['wins'][r['Q']] = r['reuse_wins']
    qs_small = sorted({r['Q'] for r in small})
    if by_inst:
        med = float(np.median([v['detour'] for v in by_inst.values()]))
        low = [v for v in by_inst.values() if v['detour'] <= med]
        out['detour_flip'] = {
            'n_low': len(low), 'cut': med,
            'rates': {Q: float(np.mean([v['wins'][Q] for v in low
                                        if Q in v['wins']]))
                      for Q in qs_small},
        }
    else:
        out['detour_flip'] = None
    return out


def lambda_stats():
    d = load('rigor_lambda.json')
    rows = d['rows']
    out = {'n_rows': len(rows), 'lams': {}, 'args': d['args']}
    for lam in sorted({r['lam'] for r in rows}):
        sub = [r for r in rows if r['lam'] == lam]
        w = np.array([r['weighted_A*'] for r in sub], float)
        a = np.array([r['anytime_D*_w3'] for r in sub], float)
        b = np.array([r['BORA'] for r in sub], float)
        out['lams'][lam] = {
            'n': len(sub),
            'weighted': float(w.mean()), 'anytime_w3': float(a.mean()),
            'BORA': float(b.mean()),
            'BORA_over_weighted': float(np.mean(b / w)),
            'max_excess': float(max(r['excess'] for r in sub)),
        }
    return out


def predictor_stats():
    d = load('rigor_predictor.json')
    return {'n': d['n'], 'r2': d['r2'], 'mae': d['mae'],
            'train_families': d['train_families']}


def budget_stats():
    """Realised quality of every returned path against the optimal cost on the map
    in force at that query. The point of the audit is that a budget claim is a
    statement about returned paths, not about the initial map."""
    rows = load('rigor_budget.json')['rows']
    w = np.array([r['max_excess_weighted'] for r in rows], float)
    rr = np.array([r['max_excess_reuse'] for r in rows], float)
    out = {'n': len(rows),
           'weighted': {'max': float(w.max()), 'mean': float(w.mean()),
                        'share_2pct': float(np.mean(w <= 0.02)),
                        'share_5pct': float(np.mean(w <= 0.05)),
                        'over_2pct': int(np.sum(w > 0.02))},
           'reuse': {'max': float(rr.max()), 'mean': float(rr.mean())},
           'n_queries': int(sum(r['n_queries'] for r in rows))}
    return out

def factorial_stats():
    """Main effects of each design dimension, and the two interactions.

    An interaction is the difference between removing both components and the sum of
    the two single removals; if it is not near zero, one main effect is being read
    as the other.
    """
    d = load('rigor_factorial.json')
    rows = d['rows']
    ref = best_fixed(rows)
    groups = [instance_key(r) for r in rows]
    full = np.array([r['full'] for r in rows], float)
    out = {'n_rows': len(rows), 'n_instances': len(set(groups)), 'variants': {}}
    for nm in ('full', 'proxy_for_exact', 'no_repair_term', 'no_predictor',
               'no_margin', 'proxy_no_margin', 'noR_no_predictor'):
        tot = np.array([r[nm] for r in rows], float)
        ratio = tot / ref
        lo, hi = bootstrap_ci(ratio, groups, np.random.default_rng(BOOT_SEED))
        delta = float(np.mean(tot / full - 1.0))
        # sign-flip permutation of the paired delta against the full planner
        dd = tot / full - 1.0
        rng = np.random.default_rng(BOOT_SEED)
        obs = abs(dd.mean())
        hits = sum(1 for _ in range(PERM_N)
                   if abs((dd * rng.choice((-1.0, 1.0), size=len(dd))).mean()) >= obs)
        out['variants'][nm] = {
            'ratio': float(ratio.mean()), 'lo': lo, 'hi': hi,
            'worst': float(ratio.max()), 'delta_vs_full': delta,
            'overhead': float(np.mean([r[nm + '_overhead'] for r in rows])),
            'beats': float(np.mean(tot < ref * (1 - 1e-9))),
            'p_perm': (hits + 1) / (PERM_N + 1),
        }
    # interactions: (A and B removed) minus (A removed) minus (B removed) + full
    def rel(nm):
        return float(np.mean(np.array([r[nm] for r in rows], float) / full))

    out['interaction'] = {
        'proxy_x_margin': rel('proxy_no_margin') - rel('proxy_for_exact')
        - rel('no_margin') + rel('full'),
        'noR_x_predictor': rel('noR_no_predictor') - rel('no_repair_term')
        - rel('no_predictor') + rel('full'),
    }
    return out


def timing_stats():
    d = load('rigor_timing.json')
    rows = d['rows']
    out = {'n_rows': len(rows), 'args': d['args'], 'planners': {}}
    base = None
    for nm in ('weighted_A*', 'dlite_exact', 'anytime_D*_w8', 'BORA'):
        sub = [r for r in rows if r['planner'] == nm]
        if not sub:
            continue
        sec = float(np.mean([r['seconds'] for r in sub]))
        out['planners'][nm] = {
            'seconds': sec,
            'peak_kb': float(np.mean([r['peak_kb'] for r in sub])),
            'expansions': float(np.mean([r['expansions'] for r in sub])),
            'us_per_expansion': 1e6 * sec / max(
                float(np.mean([r['expansions'] for r in sub])), 1.0),
            'n': len(sub),
        }
        if nm == 'weighted_A*':
            base = sec
    if base:
        for nm, v in out['planners'].items():
            v['relative_time'] = v['seconds'] / base
    return out


def repro_stats():
    return load('rigor_repro.json')


def proxy_failures(top=5):
    """Rows where the queue-free estimate costs more than the exact one it replaces.

    The proxy decides whether the reusable structure is built, so a row on which the
    proxy plan is more expensive than the exact plan is a row on which that single
    decision was wrong. The geometry of those rows is compared with the geometry of
    the rest, so the mechanism is measured rather than asserted.
    """
    d = load('rigor_planners.json')
    rows = d['rows']
    ref = best_fixed(rows)
    out_rows = []
    for i, r in enumerate(rows):
        exact, proxy = float(r['BORA']), float(r['BORA-proxy'])
        out_rows.append({'fam': r['fam'], 'map': r['map'], 'size': r['size'],
                         'k': r['k'], 'Q': r['Q'], 'seed': r['seed'],
                         'exact': exact, 'proxy': proxy,
                         'ratio': proxy / exact if exact else 1.0,
                         'setup': r['S'] / max(r['B'], 1.0),
                         'detour': r['detour'], 'ref': float(ref[i]),
                         'batch': float(r['weighted_A*'])})
    worse = [t for t in out_rows if t['ratio'] > 1 + 1e-9]
    rest = [t for t in out_rows if t['ratio'] <= 1 + 1e-9]
    worse.sort(key=lambda t: (-t['ratio'], t['fam'], t['map'], t['size']))
    mean = lambda key, rs: float(np.mean([t[key] for t in rs])) if rs else None
    share = lambda pred, rs: float(np.mean([pred(t) for t in rs])) if rs else None

    # the two classes are not independent samples: rows of one instance share a map
    # and a carve. The geometry contrast is therefore taken within an instance, and
    # tested by a sign-flip permutation over the instances that hold both classes.
    bad = {id(t) for t in worse}
    by_inst = {}
    for t in out_rows:
        by_inst.setdefault((t['fam'], t['map'], t['size']), {'w': [], 'r': []})
        by_inst[(t['fam'], t['map'], t['size'])]['w' if id(t) in bad else 'r'].append(t)

    def within(key):
        diffs, seeds_ = [], []
        for v in by_inst.values():
            if v['w'] and v['r']:
                diffs.append(float(np.mean([t[key] for t in v['r']])
                                   - np.mean([t[key] for t in v['w']])))
        diffs = np.array(diffs, float)
        if len(diffs) < 2:
            return {'n': len(diffs), 'diff': None, 'p': None}
        rng = np.random.default_rng(BOOT_SEED)
        obs = abs(diffs.mean())
        hits = sum(1 for _ in range(PERM_N)
                   if abs((diffs * rng.choice((-1.0, 1.0), len(diffs))).mean()) >= obs)
        return {'n': len(diffs), 'diff': float(diffs.mean()),
                'p': (hits + 1) / (PERM_N + 1)}

    # does the failure follow the geometry of the instance, or the row? detour and
    # the setup ratio are properties of a carved region, so the test is a rank
    # correlation over instances, permuted over instances
    inst = {}
    for t in out_rows:
        k = (t['fam'], t['map'], t['size'])
        inst.setdefault(k, {'detour': t['detour'], 'setup': [], 'fail': []})
        inst[k]['setup'].append(t['setup'])
        inst[k]['fail'].append(1.0 if id(t) in bad else 0.0)
    keys_ = sorted(inst)
    dv = np.array([inst[k]['detour'] for k in keys_], float)
    fv = np.array([float(np.mean(inst[k]['fail'])) for k in keys_], float)
    sv = np.array([float(np.mean(inst[k]['setup'])) for k in keys_], float)

    def spearman(x, y):
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        return float(np.corrcoef(rx, ry)[0, 1])

    def perm_rho(x, y):
        obs = abs(spearman(x, y))
        rng = np.random.default_rng(BOOT_SEED)
        hits = sum(1 for _ in range(PERM_N)
                   if abs(spearman(x, rng.permutation(y))) >= obs - 1e-12)
        return {'rho': spearman(x, y), 'p': (hits + 1) / (PERM_N + 1),
                'n': len(x)}

    return {
        'n_rows': len(out_rows), 'n_worse': len(worse),
        'share_worse': len(worse) / len(out_rows),
        'n_instances': len(keys_),
        'n_instances_with_worse': int(np.sum(fv > 0)),
        'inst_detour': perm_rho(dv, fv),
        'inst_setup': perm_rho(sv, fv),
        'worst': worse[:top],
        'setup_worse': mean('setup', worse), 'setup_rest': mean('setup', rest),
        'detour_worse': mean('detour', worse), 'detour_rest': mean('detour', rest),
        'k_worse': mean('k', worse), 'k_rest': mean('k', rest),
        'share_k1_worse': share(lambda t: t['k'] == 1, worse),
        'share_k1_rest': share(lambda t: t['k'] == 1, rest),
        'penalty_worse': mean('ratio', worse),
        'build_lost_share': share(lambda t: t['ref'] < t['proxy'], worse),
        'declined_share': share(lambda t: abs(t['proxy'] - t['batch']) < 1e-9, worse),
        'build_would_pay_share': share(lambda t: t['exact'] < t['ref'], worse),
        'detour_within': within('detour'), 'setup_within': within('setup'),
        'excess_over_exact': float(np.mean([t['ratio'] for t in out_rows]) - 1.0),
        'families_worse': sorted({t['fam'] for t in worse}),
    }


def tail_stats():
    """The rows on which the rule costs most against the best fixed channel.

    A mean advantage is not a deployment claim if the tail is concentrated, so the tail
    is named: which rows, what geometry, and whether hindsight says the build paid.
    """
    rows = load('rigor_planners.json')['rows']
    ref = best_fixed(rows)
    bora = np.array([r['BORA'] for r in rows], float)
    ratio = bora / ref
    setup = np.array([r['S'] / max(r['B'], 1.0) for r in rows], float)
    order = np.argsort(-ratio)
    n, dec = len(rows), max(int(round(0.1 * len(rows))), 1)
    worst = [rows[i] for i in order[:dec]]
    over2 = [i for i in order if ratio[i] > 2.0]
    return {
        'n': n, 'max': float(ratio.max()),
        'p95': float(np.percentile(ratio, 95)), 'median': float(np.median(ratio)),
        'over2': len(over2), 'over15': int(np.sum(ratio > 1.5)),
        'over1': int(np.sum(ratio > 1.0)),
        'dec_n': dec,
        'dec_never_builds': float(np.mean([r['w_star'] == r['Q'] for r in worst])),
        'dec_median_setup': float(np.median([r['S'] / max(r['B'], 1.0)
                                             for r in worst])),
        'median_setup': float(np.median(setup)),
        'over2_same_cell': 'yes' if over2 and all(
            rows[i]['fam'] == rows[over2[0]]['fam'] and rows[i]['k'] == rows[over2[0]]['k']
            and rows[i]['Q'] == rows[over2[0]]['Q'] for i in over2) else 'no',
        'over2_maze': sum(1 for i in over2 if rows[i]['fam'] == 'maze'),
        'over2_setup_min': float(min(setup[i] for i in over2)) if over2 else None,
        'over2_setup_max': float(max(setup[i] for i in over2)) if over2 else None,
        'over2_maze_setup_min': float(min(setup[i] for i in over2
                                         if rows[i]['fam'] == 'maze')) if over2 else None,
        'over2_maze_setup_max': float(max(setup[i] for i in over2
                                         if rows[i]['fam'] == 'maze')) if over2 else None,
        'over2_first_build': float(np.mean([rows[i]['w_star'] == 1
                                            for i in over2])) if over2 else None,
        'first_build_share': float(np.mean([r['w_star'] == 1 for r in rows])),
        'top': [{'fam': rows[i]['fam'], 'size': rows[i]['size'], 'k': rows[i]['k'],
                 'Q': rows[i]['Q'], 'seed': rows[i]['seed'], 'bora': float(bora[i]),
                 'ref': float(ref[i]), 'ratio': float(ratio[i]),
                 'setup': float(setup[i]), 'w_star': int(rows[i]['w_star'])}
                for i in order[:5]],
    }


def predictor_diagnostics():
    """Residual structure of the frozen predictor, and one richer alternative."""
    d = load('rigor_predictor.json')
    mu, sd, w = np.array(d['mu']), np.array(d['sd']), np.array(d['w'])
    X = np.array([r['x'] for r in d['rows']], float)
    y = np.array([r['y'] for r in d['rows']], float)
    fams = [r['fam'] for r in d['rows']]
    Xs = (X - mu) / sd
    A = np.hstack([Xs, np.ones((len(Xs), 1))])
    pred = np.clip(A @ w, 1.02, None)
    res = y - pred

    def r2(yy, pp):
        return float(1 - np.sum((yy - pp) ** 2) / np.sum((yy - yy.mean()) ** 2))

    A2 = np.hstack([Xs, Xs ** 2, np.ones((len(Xs), 1))])
    w2, *_ = np.linalg.lstsq(A2, y, rcond=None)
    loo = {}
    for nm, AA in (('linear', A), ('quadratic', A2)):
        err = 0.0
        for f in sorted(set(fams)):
            tr = np.array([ff != f for ff in fams])
            ww, *_ = np.linalg.lstsq(AA[tr], y[tr], rcond=None)
            err += float(np.sum((y[~tr] - AA[~tr] @ ww) ** 2))
        loo[nm] = float(1 - err / np.sum((y - y.mean()) ** 2))
    return {'n': d['n'], 'r2': float(d['r2']), 'r2_refit': r2(y, pred),
            'mae': float(d['mae']), 'n_terms': int(A2.shape[1]),
            'corr_fitted': float(np.corrcoef(res, pred)[0, 1]),
            'family_offsets': {f: float(np.mean([res[i] for i in range(len(res))
                                                 if fams[i] == f]))
                               for f in sorted(set(fams))},
            'r2_quadratic': r2(y, A2 @ w2), 'loo': loo}


def seeds5_stats():
    """The same comparison with five perturbation draws instead of three."""
    if not os.path.exists(os.path.join(RES, 'seeds5', 'rigor_planners.json')):
        return None
    return planner_stats('seeds5/rigor_planners.json')


def budget_cal_stats():
    """How the threshold moves when the budget is tightened, and what a learned one does.

    The budget and the batch weight are one knob seen from two sides: eps is honoured by
    choosing lam, and lam sets B, so Q* moves with the budget through B alone. The
    learned comparison fits the threshold from features on the four training families and
    scores it on the three held-out families beside the analytic rule.
    """
    if not os.path.exists(os.path.join(RES, 'rigor_budget_cal.json')):
        return None
    d = load('rigor_budget_cal.json')
    learnt = load('rigor_learned.json') if os.path.exists(
        os.path.join(RES, 'rigor_learned.json')) else None
    out = {'lams': d['lams'], 'n_instances': d['n_instances'], 'by_lam': {}}
    for lam in d['lams']:
        rec = d['by_lam'][str(lam)] if str(lam) in d['by_lam'] else d['by_lam'][lam]
        out['by_lam'][lam] = rec
    # the tightest weight that keeps every audited sequence inside two percent
    ok = [lam for lam in d['lams']
          if out['by_lam'][lam]['audit']['over_2pct'] == 0]
    out['weight_for_2pct'] = max(ok) if ok else None
    out['weight_for_5pct'] = max(
        [lam for lam in d['lams']
         if out['by_lam'][lam]['audit'].get('share_5pct', 0) >= 1.0]
        or [None])
    if out['weight_for_2pct'] is not None and out['weight_for_5pct'] is not None:
        a, b = out['by_lam'][out['weight_for_2pct']], out['by_lam'][out['weight_for_5pct']]
        out['qstar_tight'] = {s: a['sides'][str(s)]['Q_star'] for s in a['sides']}
        out['qstar_loose'] = {s: b['sides'][str(s)]['Q_star'] for s in b['sides']}
        out['qstar_ratio'] = {s: a['sides'][str(s)]['Q_star']
                              / b['sides'][str(s)]['Q_star'] for s in a['sides']}
    out['learnt'] = learnt
    return out


def all_stats():
    return {'planners': planner_stats(), 'ablation': ablation_stats(),
            'sweep': sweep_stats(), 'lambda': lambda_stats(),
            'predictor': predictor_stats(), 'budget': budget_stats(),
            'factorial': factorial_stats(), 'timing': timing_stats(),
            'proxy': proxy_failures(),
            'tail': tail_stats(),
            'predictor_diag': predictor_diagnostics(),
            'budget_cal': budget_cal_stats(),
            'seeds5': seeds5_stats(),
            'repro': repro_stats()}


if __name__ == '__main__':

    s = all_stats()
    print(json.dumps({k: (v if k != 'sweep' else
                          {kk: vv for kk, vv in v.items() if kk != 'win_rates'})
                      for k, v in s.items()}, indent=1, default=str))
