"""Does auxiliary matching improve an otherwise directly trained sparse forecaster?"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ASSETS = ['copper', 'wti', 'gold']
HORIZONS = [1, 5, 22]
CONDITIONS = [
    ('aux0', 0., False),
    ('aux01', .1, False),
    ('aux1', 1., False),
    ('aux10', 10., False),
    ('permuted', 1., True),
]


def train(m, x, y, training, validation, seed, weight, permute):
    # Same initialization, minibatch ordering, optimizer and stopping rule as the archived direct fit.
    torch.manual_seed(seed)
    model = m.Bottleneck(60, x.shape[2], 5, 16, 3, 16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    generator = torch.Generator().manual_seed(seed + 100)
    tx, ty = x[training], y[training]
    vx, vy = x[validation], y[validation]
    best, selected, state = float('inf'), 0, None
    for epoch in range(1, 13):
        model.train()
        for ids in torch.randperm(len(tx), generator=generator).split(256):
            xb, yb = tx[ids], ty[ids]
            optimizer.zero_grad()
            h, z = model.encode(xb)
            loss = F.mse_loss(h + model.dictionary(z), yb)
            if weight:
                target = model.refine(h, z, yb, .04, .1, 10)
                if permute:
                    e = z.detach()
                    target = e + (target - e).roll(1, dims=0)
                loss = loss + weight * F.mse_loss(z, target)
            loss = loss + .005 * z.abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = F.mse_loss(model(vx), vy).item()
        if score < best - 1.e-7:
            best, selected = score, epoch
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - selected >= 3:
            break
    if state is None:
        raise ValueError('No finite validation loss')
    model.load_state_dict(state)
    return model, selected, best, epoch


def worker(root, out, asset):
    sys.path.insert(0, str(root / 'src'))
    import model_run as m

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    aux = m.panel(root / 'data/aux_asof.csv')
    records, fitting = [], []
    panels = [('history', 'prices.csv', range(2013, 2026, 2)), ('later', 'prices_to_2026_10.csv', [2026])]
    for period, filename, years in panels:
        d = m.dataset(m.panel(root / 'data' / filename), aux, asset, 60, HORIZONS, 20)
        y = torch.tensor(d['ys'])
        for year in years:
            tr, va, te = m.split_masks(d, year, 6)
            if year == 2026:
                te &= d['dates'] >= np.datetime64('2026-02-17')
                te &= d['ends'][:, -1] <= np.datetime64('2026-10-23')
            x, _ = m.standardize(d['x'], tr)
            for mode, weight, permute in CONDITIONS:
                for seed in [11, 29, 47]:
                    model, epoch, mse, stop = train(m, x, y, tr, va, seed, weight, permute)
                    with torch.no_grad():
                        deployed = model(x[te]).numpy() * d['scales'][te]
                    fitting.append(dict(period=period, asset=asset, fold=year, model=mode, seed=seed,
                                        selected_epoch=epoch, last_epoch=stop, val_normalized_mse=mse))
                    for j,h in enumerate(HORIZONS):
                        records.append(pd.DataFrame(dict(period=period, asset=asset, horizon=h, fold=year,
                            date=d['dates'][te], target_date=d['ends'][te,j], model=mode, seed=seed,
                            actual=d['y'][te,j], prediction=deployed[:,j])))
            print(asset, year, 'complete', flush=True)
    pd.concat(records, ignore_index=True).to_csv(out / f'aux_predictions_{asset}.csv.gz', index=False)
    pd.DataFrame(fitting).to_csv(out / f'aux_fits_{asset}.csv', index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--asset', choices=ASSETS)
    p.add_argument('--jobs', type=int, default=2)
    args = p.parse_args()
    root,out=args.root.resolve(),args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if args.asset:
        worker(root, out, args.asset)
    else:
        def run(asset):
            env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       VECLIB_MAXIMUM_THREADS='1')
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--root', str(root),
                            '--out', str(out), '--asset', asset], env=env, check=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run, ASSETS))
        subprocess.run([sys.executable, str(Path(__file__).with_name('aux_score.py')), '--root', str(root),
                        '--out', str(out)], check=True)


if __name__ == '__main__':
    main()
