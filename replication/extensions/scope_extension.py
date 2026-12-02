"""Re-create deployed compact models and trace target-informed refinement on held-out dates."""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd
import torch

STEPS = (0, 1, 5, 10, 25, 100)


def trace(model, xx, yy, actual, scales, dates, fold, seed, asset, config, archived):
    horizon_count = len(config.horizons)
    history, enc = model.encode(xx)
    z = enc.clone()
    w = model.dictionary.weight
    alpha = 1 / (w.square().sum() + config.mu)
    rows = []
    fits = archived[(archived.fold == fold) & (archived.seed == seed)]
    for k in range(max(STEPS) + 1):
        predict = history + model.dictionary(z)
        grad = (predict - yy) @ w + config.mu * (z - enc)
        if k in STEPS:
            energy = (.5 * (predict - yy).square().sum(1) + config.lam * z.abs().sum(1)
                      + .5 * config.mu * (z - enc).square().sum(1))
            # Strong convexity gives E(z)-E* <= ||s||^2/(2 mu). Use the shortest
            # subgradient, including the signed interval at exactly zero.
            subgrad = torch.where(z != 0, grad + config.lam * z.sign(),
                                  grad.sign() * (grad.abs() - config.lam).clamp_min(0))
            certificate = subgrad.square().sum(1) / (2 * config.mu)
            out = pd.DataFrame({"asset": asset, "fold": fold, "seed": seed, "date": dates,
                                "step": k, "energy": energy.numpy(), "gap_upper": certificate.numpy()})
            for j, q in enumerate(config.horizons):
                native = scales[:, j] * predict[:, j].numpy()
                if k == 0:
                    comparison = fits[fits.horizon == q].set_index('date')
                    assert len(comparison) == len(dates)
                    saved = comparison.loc[dates, 'prediction'].to_numpy()
                    np.testing.assert_allclose(native, saved, rtol=2e-6, atol=1e-7)
                out[f"sq_error_{q}"] = (native - actual[:, j])**2
            rows.append(out)
        if k == config.steps:
            expected = model.refine(history, enc, yy, config.lam, config.mu, config.steps)
            torch.testing.assert_close(z, expected, rtol=2e-5, atol=2e-6)
        if k < max(STEPS):
            update = z - alpha * grad
            z = update.sign() * (update.abs() - alpha * config.lam).clamp_min(0)
    return pd.concat(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replication-root", required=True, type=Path)
    parser.add_argument("--out", default=Path(__file__).resolve().parent, type=Path)
    args = parser.parse_args()
    root = args.replication_root.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "src"))
    core = importlib.import_module("model_run")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = json.loads((root / "output/model_config.json").read_text())["assets"]
    archived = pd.read_csv(root / "output/predictions.csv")
    archived = archived[archived.model == "slff"]
    results = []
    for asset, options in cfg.items():
        c = SimpleNamespace(**options)
        prices = core.panel(root / 'data/prices.csv')
        aux = core.panel(root / 'data/aux_asof.csv')
        ds = core.dataset(prices, aux, asset, c.window, c.horizons, c.vol_window)
        ys = torch.tensor(ds["ys"])
        for year in c.years:
            tr, va, te = core.split_masks(ds, year, c.train_years)
            x, _ = core.standardize(ds['x'], tr)
            for seed in c.seeds:
                model, _ = core.train_network('slff', x, ys, tr, va, c, seed)
                model.eval()
                with torch.no_grad():
                    results.append(trace(model, x[te], ys[te], ds['y'][te], ds['scales'][te],
                                         ds['dates'][te].strftime('%Y-%m-%d'), year, seed, asset, c,
                                         archived[archived.asset == asset]))
        print(asset, 'complete', flush=True)
    observations = pd.concat(results, ignore_index=True)
    keys = ['asset', 'fold', 'seed', 'date']
    ratios = observations.pivot(index=keys, columns='step', values='energy')
    # Allow roundoff in the float32 inner iteration.
    assert (ratios.diff(axis=1).iloc[:, 1:].to_numpy() <= 1e-5 *
            (1 + ratios[0].to_numpy()[:, None])).all()
    observations.to_csv(args.out / 'scope_extension_observations.csv.gz', index=False)
    metrics = []
    for asset, rows in observations.groupby('asset'):
        arr = rows.groupby('step').mean(numeric_only=True)
        for k, r in arr.iterrows():
            output = dict(asset=asset, step=k, dates=rows.date.nunique(),
                          energy=r.energy, energy_ratio=r.energy / arr.loc[0, 'energy'],
                          mean_gap_upper=r.gap_upper)
            for q in (1, 5, 22):
                output[f'rmse_{q}'] = np.sqrt(r[f'sq_error_{q}'])
            metrics.append(output)
    pd.DataFrame(metrics).to_csv(args.out / 'scope_extension_summary.csv', index=False)


if __name__ == "__main__":
    main()
