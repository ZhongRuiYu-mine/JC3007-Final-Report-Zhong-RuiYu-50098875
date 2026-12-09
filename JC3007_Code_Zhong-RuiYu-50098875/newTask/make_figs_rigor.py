"""Draw the three figures the report uses from the seeded rows.

fig_crossover_rigor  win rate over horizon and region size, with the predicted
                     threshold marked (the identity)
fig_terms_rigor      the two ratios against region side (the mechanism)
fig_horizon_rigor    cumulative cost of both channels against the horizon, per side
                     (the trajectory the decision is made on)
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
SRC = os.path.join(HERE, '..', 'theory', 'exp_standard', 'rigor_sweep.json')
OUT = os.path.join(HERE, 'figs')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7,
    'figure.dpi': 160, 'savefig.bbox': 'tight', 'axes.grid': True,
    'grid.alpha': 0.25, 'grid.linewidth': 0.5,
})

rows = json.load(open(SRC, encoding='utf-8'))['rows']
sizes = sorted({r['size'] for r in rows})
ks = sorted({r['k'] for r in rows})
qs = sorted({r['Q'] for r in rows})
cmap = plt.get_cmap('viridis')


def set_log(ax, ticks):
    ax.set_xscale('log', basex=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])


# ---- 1. the identity: win rate over horizon ---------------------------------
fig, axes = plt.subplots(1, len(ks), figsize=(2.35 * len(ks), 2.2), sharey=True)
if len(ks) == 1:
    axes = [axes]
for ax, k in zip(axes, ks):
    for i, size in enumerate(sizes):
        col = cmap(i / max(len(sizes) - 1, 1))
        xs, ys = [], []
        for Q in qs:
            cell = [r for r in rows if r['k'] == k and r['size'] == size
                    and r['Q'] == Q]
            if not cell:
                continue
            xs.append(Q)
            ys.append(float(np.mean([r['reuse_wins'] for r in cell])))
        if xs:
            ax.plot(xs, ys, 'o-', color=col, ms=3.2, lw=1.1,
                    label=f'${size}\\times{size}$')
        qf = [r['Q_star'] for r in rows
              if r['k'] == k and r['size'] == size and r['Q_star'] is not None]
        if qf:
            ax.axvline(float(np.mean(qf)), color=col, ls=':', lw=0.9, alpha=0.8)
    set_log(ax, qs)
    ax.set_xlabel('horizon $Q$')
    ax.set_title(f'$k={k}$ flipped cells per query')
    ax.set_ylim(-0.06, 1.06)
axes[0].set_ylabel('fraction of rows where reuse wins')
axes[min(1, len(axes) - 1)].legend(loc='center left', framealpha=0.9)
fig.subplots_adjust(bottom=0.28)
fig.text(0.5, -0.02, r'dotted: predicted crossover $Q^{*}=(S-R)/(B-R)$',
         ha='center', fontsize=7)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'fig_crossover_rigor.{ext}'))
plt.close(fig)

# ---- 2. the mechanism: the two ratios against side --------------------------
fig, axes = plt.subplots(1, 2, figsize=(5.1, 2.2))
for i, size in enumerate(sizes):
    sub = [r for r in rows if r['size'] == size and r['k'] == 1]
    if not sub:
        continue
    col = cmap(i / max(len(sizes) - 1, 1))
    sb = [r['S'] / max(r['B'], 1.0) for r in sub]
    rb = [r['R'] / max(r['B'], 1.0) for r in sub]
    axes[0].scatter([size] * len(sb), sb, color=col, s=12, alpha=0.75)
    axes[1].scatter([size] * len(rb), rb, color=col, s=12, alpha=0.75)
for ax, lab in ((axes[0], 'setup ratio $S/B$'), (axes[1], 'repair ratio $R/B$')):
    set_log(ax, sizes)
    ax.set_xlabel('region side')
    ax.set_ylabel(lab)
axes[0].set_title('the setup cost rises with side')
axes[1].set_title('the repair cost falls with side')
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'fig_terms_rigor.{ext}'))
plt.close(fig)

# ---- 3. the trajectory: cumulative cost of both channels --------------------
fig, axes = plt.subplots(1, len(sizes), figsize=(2.2 * len(sizes), 2.1),
                         sharey=False)
if len(sizes) == 1:
    axes = [axes]
for ax, size in zip(axes, sizes):
    for i, k in enumerate(ks):
        col = cmap(i / max(len(ks) - 1, 1))
        xs, cw, cr = [], [], []
        for Q in qs:
            cell = [r for r in rows if r['size'] == size and r['k'] == k
                    and r['Q'] == Q]
            if not cell:
                continue
            xs.append(Q)
            cw.append(float(np.mean([r['cw'] for r in cell])))
            cr.append(float(np.mean([r['cr'] for r in cell])))
        if xs:
            ax.plot(xs, cw, 'o--', color=col, ms=2.6, lw=1.0,
                    label=f'batched, $k={k}$')
            ax.plot(xs, cr, 's-', color=col, ms=2.6, lw=1.0,
                    label=f'reuse, $k={k}$')
    set_log(ax, qs)
    ax.set_xlabel('horizon $Q$')
    ax.set_title(f'side {size}', fontsize=7.5)
axes[0].set_ylabel('cumulative expansions')
axes[-1].legend(loc='upper left', framealpha=0.9, fontsize=6)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'fig_horizon_rigor.{ext}'))
plt.close(fig)

print('wrote fig_crossover_rigor, fig_terms_rigor, fig_horizon_rigor')
