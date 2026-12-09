"""Draw three rows on which the queue-free estimate costs most against the exact one.

The figure is a replay, not an illustration: for each case the script rebuilds the
carved instance from the same seed the released run used, regenerates the change
sequence, runs both planners, asserts that their expansions equal the values in
rigor_planners.json, and asserts that each drawn path costs what that planner
returned at the last query.

The bottom row is there because the two routes cost the same at the last query on
these rows: what the wrong estimate buys is not a worse path but more work, and the
per-query cumulative curve is where that is visible.

Outputs
    figs/fig_failure.pdf, figs/fig_failure.png
    figs/failure_cases.json      the numbers the caption quotes

Usage:
    C:\\Users\\Lenovo\\anaconda3\\python.exe make_failure_fig.py
"""
import json
import os
import sys

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib.lines import Line2D       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from bora_planner import NB8, astar_full                       # noqa: E402
from dl_engine import BORAPlanner                              # noqa: E402
import exp_rigor as E                                          # noqa: E402

RES = os.path.join(ROOT, 'theory', 'exp_standard')
OUT = os.path.join(HERE, 'figs')
LAM = 0.2
TOL = 1e-6
BLUE, RED, ORANGE = '#1f4ed8', '#c81e1e', '#e0912a'


def predict_fn_from_release():
    pred = E.load_predictor()
    mu, sd, w = (np.array(pred['mu']), np.array(pred['sd']), np.array(pred['w']))

    def predict_fn(feats):
        x = np.array([feats[f] for f in E.PRED_FEATS], float)
        xs = (x - mu) / sd
        return float(np.clip(np.append(xs, 1.0) @ w, 1.02, None))

    return predict_fn


def path_from_g(g, start, goal):
    """Descend the cost-to-come map from the goal: the path the search returned."""
    if goal not in g:
        return None
    path, cur = [goal], goal
    while cur != start:
        target = None
        for off, wgt in NB8:
            nb = (cur[0] + off[0], cur[1] + off[1])
            if nb not in g:
                continue
            if abs(g[nb] + wgt - g[cur]) < 1e-9:
                target = nb
                break
        if target is None:
            return None
        path.append(target)
        cur = target
    return path[::-1]


def replay(case, predict_fn):
    """Rebuild one released row and assert that both planners reproduce it."""
    obs0, start, goal = case['obs0'], case['start'], case['goal']
    h, hw, Q, k, seed = case['h'], case['hw'], case['Q'], case['k'], case['seed']

    rng = np.random.default_rng(E.seed_of('seq', case['fam'], case['map'],
                                          case['size'], k, Q, seed))
    seq, _ = E.make_seq_safe(obs0, start, goal, k, Q, rng)
    assert seq is not None, 'the released sequence could not be regenerated'

    plans = {}
    for mode, name in (('exact', 'BORA'), ('proxy', 'BORA-proxy')):
        p = BORAPlanner(obs0, start, goal, h, hw, LAM, Q, r_mode=mode,
                        predict_fn=predict_fn)
        assert p.run(seq), f'{name} failed to replay'
        assert abs(p.total - case['row'][name]) < 1e-9, (
            f'{name}: replayed {p.total} against released {case["row"][name]}')
        plans[mode] = {'total': float(p.total), 'overhead': float(p.overhead),
                       'built': p.ch is not None,
                       'costs': [float(c) for c in p.costs],
                       'last_cost': float(p.path_costs[-1])}

    obs = obs0.copy()
    for changed in seq:
        for c in changed:
            obs[c] = True
    obs[start] = obs[goal] = False

    _, c_opt, _, g_opt, _ = astar_full(obs, start, goal, h)
    _, c_inf, _, g_inf, _ = astar_full(obs, start, goal, hw)
    paths = {}
    for mode in plans:
        built = plans[mode]['built']
        paths[mode] = path_from_g(g_opt if built else g_inf, start, goal)
        expected = c_opt if built else c_inf
        assert abs(expected - plans[mode]['last_cost']) < TOL, (
            f'{mode}: the drawn path costs {expected} but the planner returned '
            f'{plans[mode]["last_cost"]}')
        assert paths[mode] is not None, f'{mode}: the path could not be reconstructed'

    return {'obs': obs, 'changed': sorted({c for ch in seq for c in ch}),
            'paths': paths, 'c_opt': float(c_opt), 'c_inf': float(c_inf),
            'planners': plans}


def draw_map(ax, case, play, title):
    obs = play['obs']
    img = np.ones(obs.shape + (3,))
    img[obs] = (0.28, 0.28, 0.30)
    ax.imshow(img, interpolation='nearest')

    if play['changed']:
        ys = [c[0] for c in play['changed']]
        xs = [c[1] for c in play['changed']]
        ax.scatter(xs, ys, marker='s', s=9, facecolor=ORANGE,
                   edgecolor='#8a5a00', linewidth=0.4, zorder=3)

    for mode, colour, dash in (('exact', BLUE, 'solid'), ('proxy', RED, 'dashed')):
        ys, xs = zip(*play['paths'][mode])
        ax.plot(xs, ys, color=colour, lw=1.6,
                ls='-' if dash == 'solid' else (0, (2.5, 1.6)),
                solid_capstyle='round', zorder=4 if dash == 'solid' else 5)

    s, g = case['start'], case['goal']
    ax.plot(s[1], s[0], marker='o', ms=5, mfc='white', mec='black', mew=1.0, zorder=6)
    ax.plot(g[1], g[0], marker='*', ms=9, mfc='#f2c200', mec='black', mew=0.6, zorder=6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=7.0, pad=3)
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
        sp.set_color('#888888')


def draw_curve(ax, play, show_ylabel):
    for mode, colour, dash in (('exact', BLUE, 'solid'), ('proxy', RED, 'dashed')):
        costs = play['planners'][mode]['costs']
        cum = np.cumsum(costs)
        x = np.arange(1, len(cum) + 1)
        ax.plot(x, cum, color=colour, lw=1.3,
                ls='-' if dash == 'solid' else (0, (2.5, 1.6)),
                marker='o', ms=2.4, zorder=4)
        ax.annotate(f'{cum[-1]:.0f}', (x[-1], cum[-1]), color=colour,
                    fontsize=6, ha='right', va='bottom',
                    xytext=(-1.5, 1.5), textcoords='offset points')
    ax.set_xlabel('query', fontsize=6.5, labelpad=1)
    ax.set_xticks(range(1, play['planners']['exact']['costs'].__len__() + 1, 1))
    ax.tick_params(labelsize=5.5, pad=1, length=2)
    if show_ylabel:
        ax.set_ylabel('cumulative expansions', fontsize=6.5, labelpad=1)
    ax.grid(alpha=0.25, lw=0.4)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
        sp.set_color('#888888')


def main():
    released = json.load(open(os.path.join(RES, 'rigor_planners.json'),
                              encoding='utf-8'))['rows']
    predict_fn = predict_fn_from_release()

    rows = sorted(released,
                  key=lambda r: -(r['BORA-proxy'] / max(r['BORA'], 1e-9)))
    picks, seen = [], set()
    for r in rows:
        if r['map'] in seen:
            continue
        picks.append(r)
        seen.add(r['map'])
        if len(picks) == 3:
            break

    cases = []
    for r in picks:
        grids = dict(E.load_maps(r['fam'], 4))
        name = r['map']
        if name not in grids:
            raise SystemExit(f'the carved map {name} is not in the released corpus')
        inst = E.instance(r['fam'], name, grids[name], r['size'], LAM)
        assert inst is not None, f'{name} no longer carves'
        case = {'fam': r['fam'], 'map': name, 'size': r['size'], 'k': r['k'],
                'Q': r['Q'], 'seed': r['seed'], 'row': r,
                'obs0': inst['obs'], 'start': inst['start'], 'goal': inst['goal'],
                'h': inst['h'], 'hw': inst['hw']}
        case['play'] = replay(case, predict_fn)
        cases.append(case)
        pl = case['play']['planners']
        print(f"{r['fam']:7s} {name:18s} side {r['size']} k={r['k']} Q={r['Q']} "
              f"seed={r['seed']} exact {pl['exact']['total']:.0f} "
              f"proxy {pl['proxy']['total']:.0f} built {pl['exact']['built']}/"
              f"{pl['proxy']['built']} path {case['play']['c_opt']:.2f}")

    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.6),
                             gridspec_kw={'height_ratios': [1.35, 0.8]})
    for j, c in enumerate(cases):
        pl = c['play']['planners']
        title = (f"{c['fam']}, side {c['size']}, k={c['k']}\n"
                 f"{pl['exact']['total']:.0f} vs {pl['proxy']['total']:.0f} expansions")
        draw_map(axes[0][j], c, c['play'], title)
        draw_curve(axes[1][j], c['play'], show_ylabel=(j == 0))

    handles = [
        Line2D([], [], color=BLUE, lw=1.4, label='exact repair estimate'),
        Line2D([], [], color=RED, lw=1.4, ls=(0, (2.5, 1.6)),
               label='queue-free estimate'),
        Line2D([], [], marker='s', ls='', mfc=ORANGE, mec='#8a5a00',
               ms=6, label='cells changed during the horizon'),
        Line2D([], [], marker='o', ls='', mfc='white', mec='black', ms=5,
               label='start'),
        Line2D([], [], marker='*', ls='', mfc='#f2c200', mec='black', ms=9,
               label='goal'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False,
               fontsize=6.2, handlelength=1.6, columnspacing=1.0,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'fig_failure.{ext}'), dpi=300,
                    bbox_inches='tight')
    print('wrote figs/fig_failure.pdf and .png')

    record = {'lam': LAM, 'cases': []}
    for c in cases:
        pl = c['play']['planners']
        record['cases'].append({
            'fam': c['fam'], 'map': c['map'], 'size': c['size'], 'k': c['k'],
            'Q': c['Q'], 'seed': c['seed'],
            'exact_expansions': pl['exact']['total'],
            'proxy_expansions': pl['proxy']['total'],
            'ratio': pl['proxy']['total'] / max(pl['exact']['total'], 1e-9),
            'exact_built': pl['exact']['built'], 'proxy_built': pl['proxy']['built'],
            'exact_decision_overhead': pl['exact']['overhead'],
            'path_cost_optimal': c['play']['c_opt'],
            'path_cost_inflated': c['play']['c_inf'],
            'changed_cells': len(c['play']['changed']),
        })
    path = os.path.join(OUT, 'failure_cases.json')
    json.dump(record, open(path, 'w', encoding='utf-8'), indent=1)
    print('wrote', path)


if __name__ == '__main__':
    main()
