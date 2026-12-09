"""Regenerate the 3D voxel figure without the unreleased 2D comparison.

The copy of fig_3d.pdf that the base paper used carries an annotation for a
two-dimensional mean of 5.40x. That number is not in any released result file
(README, "Four claims that did not survive the check"), so this figure keeps only
what the released rows support: the inflation gain distribution and the masking
gain, which is exactly 1.000 on every instance.

Run with the Anaconda interpreter, which has matplotlib:

    C:\\Users\\Lenovo\\anaconda3\\python.exe make_voxel_fig.py
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
SRC = os.path.join(HERE, '..', 'theory', 'exp_standard', 'results_3d_rigor.json')
OUT = os.path.join(HERE, 'figs')

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7,
    'figure.dpi': 160, 'savefig.bbox': 'tight', 'axes.grid': True,
    'grid.alpha': 0.25, 'grid.linewidth': 0.5,
})

rows = json.load(open(SRC, encoding='utf-8'))['rows']
gain = np.array([r['weight_gain'] for r in rows], float)
mask = np.array([r['mask_gain'] for r in rows if r['mask_gain'] is not None], float)
print(f'{len(gain)} instances, mean gain {gain.mean():.2f}, '
      f'mask gain min {mask.min():.4f} max {mask.max():.4f}')

fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.15))

axes[0].hist(gain, bins=9, color='#4c72b0', edgecolor='white', linewidth=0.6)
axes[0].axvline(gain.mean(), color='#c44e52', ls='--', lw=1.1)
axes[0].annotate(f'mean {gain.mean():.2f}', xy=(gain.mean(), 0),
                 xytext=(gain.mean() + 0.4, axes[0].get_ylim()[1] * 0.72),
                 color='#c44e52', fontsize=7)
axes[0].set_xlabel(r'inflation gain at $\lambda=0.2$')
axes[0].set_ylabel('voxel instances')
axes[0].set_title('inflation carries the 3D signal')

axes[1].plot(np.arange(1, len(mask) + 1), mask, 'o', ms=4.2, color='#4c72b0')
axes[1].axhline(1.0, color='#c44e52', ls='--', lw=1.1)
axes[1].set_ylim(0.94, 1.06)
axes[1].set_xlabel('voxel instance')
axes[1].set_ylabel('masking gain')
axes[1].set_title('masking gain is 1.000 on every instance')

fig.subplots_adjust(wspace=0.36)
out = os.path.join(OUT, 'fig_voxel.pdf')
fig.savefig(out)
fig.savefig(out.replace('.pdf', '.png'))
print('wrote', out)
