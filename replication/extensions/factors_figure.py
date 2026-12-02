"""Plot the seven held-out tests of a validation-selected WTI coordinate.

python factors_figure.py --study-root /path/to/replication --out factors_inventory.pdf
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('factors_inventory.pdf'))
    args = parser.parse_args()
    data = pd.read_csv(args.study_root / 'results/inventory_folds.csv')
    pooled = pd.read_csv(args.study_root / 'results/inventory_summary.csv').iloc[0]
    years = data.fold.astype(str).tolist() + ['Pooled']
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.spines.left': False})
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.7, 2.65),
                             gridspec_kw={'wspace': .3}, layout='constrained')
    for ax, name, label in zip(axes, ['corr', 'rmse_minus_zero'],
            ['Correlation with next week’s stock change',
             'RMSE difference vs. zero (million barrels)']):
        y = np.arange(len(years))
        ax.axvline(0, color='#565656', lw=.8)
        ax.hlines(y[:-1], 0, data[name].to_numpy(), color='#90aeb8', lw=2.1)
        ax.scatter(data[name].to_numpy(), y[:-1], s=25, color='#196575', zorder=3)
        x = pooled[name]
        ax.errorbar(x, y[-1], xerr=[[x - pooled[name+'_lo']], [pooled[name+'_hi'] - x]],
                    fmt='D', color='#a24b28', ms=5, capsize=3, lw=1.4)
        ax.axhline(6.5, lw=.6, color='#b5b5b5')
        ax.set_yticks(y, years)
        ax.set_title(label, loc='left', fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e1e3e3', lw=.6)
        ax.tick_params(axis='y', length=0)
        ax.tick_params(axis='x', length=3, colors='#424242')
    axes[0].invert_yaxis()
    axes[0].set_xticks([-.2, -.1, 0, .1, .2, .3])
    axes[1].set_xticks([-.4, -.2, 0, .2, .4])
    fig.savefig(args.out, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
