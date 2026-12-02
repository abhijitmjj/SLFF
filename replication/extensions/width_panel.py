"""Run the fixed, one-seed, large recurrent sensitivity with the archived public panel.

From a replication tree: python width_panel.py --root . --out width_results
The primary market evaluation uses its own predeclared three-seed configuration.
"""
import argparse
import concurrent.futures
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ASSETS = ('copper', 'wti', 'gold')
YEARS = (2025, 2021, 2023)
HORIZONS = (1, 5, 22)


def run_cell(args):
    sys.path.insert(0, str(args.root / 'src'))
    import torch
    from model_run import dataset, panel, split_masks, standardize
    from short_recurrent import fit

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    prices = panel(args.root / 'data/prices.csv')
    features = panel(args.root / 'data/aux_asof.csv')
    samples = dataset(prices, features, args.asset, 60, list(HORIZONS), 20)
    masks = split_masks(samples, args.year, 6)
    origin = samples['price'][:, None]
    future = origin + samples['y']
    positive = (origin[:, 0] > 0) & (future > 0).all(axis=1)
    tr, va, te = [mask & positive for mask in masks]
    excluded = [int((mask & ~positive).sum()) for mask in masks]
    x, _ = standardize(samples['x'], tr)
    log_change = np.full_like(future, np.nan)
    log_change[positive] = np.log(future[positive]) - np.log(origin[positive])
    y = torch.tensor(log_change, dtype=torch.float32)
    fit_stats, forecasts = [], []
    for model_name in ('persistence', 'direct', 'teacher'):
        if model_name == 'persistence':
            prediction = np.zeros_like(log_change[te])
            epoch, validation_mse, parameters = None, None, 0
        else:
            model, epoch, validation_mse = fit(model_name, x, y, tr, va, args.asset, args)
            with torch.no_grad():
                prediction = model(x[te]).numpy()
            parameters = sum(parameter.numel() for parameter in model.parameters())
        for j, horizon in enumerate(HORIZONS):
            error = prediction[:, j] - log_change[te, j]
            fit_stats.append(dict(asset=args.asset, year=args.year, model=model_name, horizon=horizon,
                                  n=int(te.sum()), log_rmse=float(np.sqrt(np.mean(error**2))),
                                  best_epoch=epoch, val_mse=validation_mse, parameters=parameters,
                                  train_n=int(tr.sum()), validation_n=int(va.sum()),
                                  excluded_train=excluded[0], excluded_validation=excluded[1],
                                  excluded_test=excluded[2]))
            for i, ix in enumerate(np.flatnonzero(te)):
                forecasts.append(dict(asset=args.asset, year=args.year, model=model_name, horizon=horizon,
                                      date=samples['dates'][ix].date(),
                                      target_date=pd.Timestamp(samples['ends'][ix, j]).date(),
                                      origin_price=origin[ix, 0], actual_log_price=np.log(future[ix, j]),
                                      forecast_log_price=np.log(origin[ix, 0]) + prediction[i, j]))
    pd.DataFrame(fit_stats).to_csv(args.out / f'{args.asset}_{args.year}_fits.csv', index=False)
    pd.DataFrame(forecasts).to_csv(args.out / f'{args.asset}_{args.year}_forecasts.csv', index=False)


def run_year(args, year):
    def launch(asset):
        cmd = [sys.executable, str(Path(__file__).resolve()), '--root', str(args.root),
               '--out', str(args.out), '--asset', asset, '--year', str(year)]
        with (args.out / f'{asset}_{year}.log').open('w') as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(launch, ASSETS))
    print('Completed', year, flush=True)


def summarize(args):
    fits = pd.concat(pd.read_csv(file) for file in sorted(args.out.glob('*_fits.csv')))
    pred = pd.concat(pd.read_csv(file) for file in sorted(args.out.glob('*_forecasts.csv')))
    assert len(fits) == 3 * 3 * 3 * len(YEARS)
    pred['sq_error'] = (pred.forecast_log_price - pred.actual_log_price)**2
    keys = ['asset', 'year', 'model', 'horizon']
    comparison = fits.set_index(keys).log_rmse.sort_index()
    from_prices = pred.groupby(keys).sq_error.mean().pow(.5).sort_index()
    assert np.allclose(comparison, from_prices, rtol=1e-10, atol=1e-13)
    for asset in ('copper', 'wti'):
        original = pd.read_csv(args.root / 'short_recurrent' / f'{asset}_forecasts.csv')
        original = original.rename(columns={'mode':'model'}).sort_values(['model','horizon','date'])
        latest = pred.query('asset == @asset and year == 2023').sort_values(['model','horizon','date'])
        assert len(original) == len(latest)
        for col in ['model','horizon','date','target_date','origin_price','actual_log_price','forecast_log_price']:
            assert np.array_equal(original[col].values, latest[col].values), (asset,col)
    grouped = pred.groupby(['asset','horizon','model']).sq_error.agg(['size','mean'])
    pooled = grouped['mean'].pow(.5).unstack('model')
    pooled['n'] = grouped['size'].unstack('model')['teacher']
    pooled['gain_vs_direct_pct'] = 100 * (1 - pooled.teacher / pooled.direct)
    pooled['gain_vs_persistence_pct'] = 100 * (1 - pooled.teacher / pooled.persistence)
    pooled.to_csv(args.out / 'pooled_metrics.csv')
    fits.to_csv(args.out / 'fit_metrics.csv', index=False)
    sys.path.insert(0, str(args.root / 'src'))
    from evaluate import comparisons, load_calendar
    scores = pred.rename(columns={'year': 'fold', 'sq_error': 'sq'})
    scores['date'] = pd.to_datetime(scores.date)
    contrasts = comparisons(scores, 'teacher', 4999, load_calendar(args.root / 'data/prices.csv'))
    contrasts.to_csv(args.out / 'paired_comparisons.csv', index=False)
    print(pooled, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--asset', choices=ASSETS)
    p.add_argument('--year', type=int, choices=YEARS)
    p.add_argument('--summarize-only', action='store_true')
    args = p.parse_args()
    args.root = args.root.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    args.epochs, args.seed = 4, 11
    if args.asset:
        if args.year is None:
            p.error('worker requires --year')
        run_cell(args)
        return
    if not args.summarize_only:
        for year in YEARS:
            run_year(args, year)
    summarize(args)


if __name__ == '__main__':
    main()
