"""Typeset the pooled fixed-width sensitivity results."""
from argparse import ArgumentParser
from pathlib import Path
import pandas as pd


def render(results, destination):
    pooled = pd.read_csv(results / 'pooled_metrics.csv').set_index(['asset','horizon'])
    folds = pd.read_csv(results / 'fit_metrics.csv')
    groups = folds[folds.model == 'teacher']
    epochs = groups[groups.horizon == 1].best_epoch
    fold_rows = groups.drop_duplicates(['year','asset'])
    caption = (r'Large recurrent SLFF on the 2021, 2023 and 2025 public-data test folds. '
               r'RMSE is pooled over forecast origins in log-price units; gains are percentage reductions in RMSE. '
               r'Persist. carries the last observed log price forward. The paired neural models use seed 11.')
    lines = [r'\begin{table}[htbp]\centering\small',r'\caption{' + caption + r'}\label{tab:public-width}',
             r'\begin{tabular}{lrrrrrrr}\toprule',
             r'Market & $q$ & Dates & Persist. & Direct & SLFF & vs.\ direct (\%) & vs.\ persist. (\%) \\',
             r'\midrule']
    for asset in ('copper','wti','gold'):
        for h in (1,5,22):
            v = pooled.loc[asset,h]
            label = ('WTI' if asset == 'wti' else asset.capitalize()) if h == 1 else ''
            lines.append(f'{label} & {h} & {int(v.n)} & {v.persistence:.5f} & {v.direct:.5f} & {v.teacher:.5f} & '
                         f'{v.gain_vs_direct_pct:+.4f} & {v.gain_vs_persistence_pct:+.3f} '+ r'\\')
    lines += [r'\bottomrule\end{tabular}\end{table}', '']
    (destination / 'width_table.tex').write_text('\n'.join(lines))
    print('epoch range', epochs.min(), epochs.max())
    print('excluded by split', fold_rows[['asset','year','excluded_train','excluded_validation','excluded_test']].to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--destination', required=True, type=Path)
    args = parser.parse_args()
    render(args.results, args.destination)
