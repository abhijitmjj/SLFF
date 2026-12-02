"""Compact recurrent robustness check: outcome-informed vs matched direct training.

This works with the public panel and preprocessing in model_run.py. It uses separate
2-layer LSTMs for context and latent encoding and a nonlinear 2-hidden-layer decoder.
The inner energy deliberately uses a bounded backtracking step rather than assuming
the entire ReLU decoder has a globally Lipschitz gradient. All fitting decisions
use training or validation data. Outputs include origin-level physical-unit errors.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from model_run import dataset, panel, split_masks, standardize


class RecurrentBottleneck(nn.Module):
    def __init__(self, channels, outputs, width=16, latent=16):
        super().__init__()
        self.history = nn.LSTM(channels, width, num_layers=2, batch_first=True)
        self.encoder = nn.LSTM(channels, width, num_layers=2, batch_first=True)
        self.to_code = nn.Linear(width, latent)
        self.decoder = nn.Sequential(nn.Linear(width + latent, 32), nn.ReLU(),
                                     nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, outputs))

    def encode(self, x):
        h = self.history(x)[1][0][-1]
        code = self.to_code(self.encoder(x)[1][0][-1])
        return h, F.softshrink(code, lambd=0.06)

    def predict(self, h, z):
        return self.decoder(torch.cat([h, z], dim=1))

    def forward(self, x):
        return self.predict(*self.encode(x))


class HistoryOnly(nn.Module):
    def __init__(self, channels, outputs, width):
        super().__init__()
        self.history = nn.LSTM(channels, width, num_layers=2, batch_first=True)
        self.decoder = nn.Sequential(nn.Linear(width, 32), nn.ReLU(),
                                     nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, outputs))

    def forward(self, x):
        return self.decoder(self.history(x)[1][0][-1])


def refined(model, context, encoded, targets, steps, lam, mu):
    """Batch-mean objective with per-origin proximal updates and monotonic line search."""
    h, anchor, y = context.detach(), encoded.detach(), targets.detach()

    def objective(z):
        squared = (model.predict(h, z) - y).square().sum(dim=1).mean() / 2
        anchored = (z - anchor).square().sum(dim=1).mean() * (mu / 2)
        return squared + anchored + lam * z.abs().sum(dim=1).mean()

    z = anchor.clone()
    for _ in range(steps):
        with torch.enable_grad():
            variable = z.detach().requires_grad_(True)
            smooth = ((model.predict(h, variable) - y).square().sum() +
                      mu * (variable - anchor).square().sum()) / 2
            gradient = torch.autograd.grad(smooth, variable)[0].detach()
        with torch.no_grad():
            old_value = objective(z)
            step = 1.0
            for _attempt in range(15):
                candidate = F.softshrink(z - step * gradient, lambd=step * lam)
                if objective(candidate) <= old_value + 1e-7:
                    z = candidate
                    break
                step *= 0.5
    return z.detach()


def train(mode, x, y, train_mask, val_mask, a):
    torch.manual_seed(a.seed)
    random = torch.Generator().manual_seed(a.seed + 100)
    if mode == 'history':
        model = HistoryOnly(x.shape[-1], y.shape[-1], a.width)
    else:
        model = RecurrentBottleneck(x.shape[-1], y.shape[-1], a.width)
    context_parameters = list(model.history.parameters()) + list(model.decoder.parameters())
    encoder_parameters = (list(model.encoder.parameters()) + list(model.to_code.parameters())
                          if mode != 'history' else [])
    opt_h = torch.optim.AdamW(context_parameters, lr=a.lr, weight_decay=0.001)
    opt_z = torch.optim.AdamW(encoder_parameters, lr=a.lr, weight_decay=0.001) if encoder_parameters else None
    xt, yt = x[train_mask], y[train_mask]
    xv, yv = x[val_mask], y[val_mask]
    state, best, best_epoch = None, float('inf'), 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        for ix in torch.randperm(len(xt), generator=random).split(a.batch):
            if mode == 'history':
                opt_h.zero_grad()
                F.mse_loss(model(xt[ix]), yt[ix]).backward()
                nn.utils.clip_grad_norm_(context_parameters, 2.0)
                opt_h.step()
                continue
            h, z = model.encode(xt[ix])
            if mode == 'direct':
                loss = F.mse_loss(model.predict(h, z), yt[ix]) + a.encoder_l1 * z.abs().mean()
                opt_h.zero_grad()
                opt_z.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(context_parameters, 2.0)
                nn.utils.clip_grad_norm_(encoder_parameters, 2.0)
                opt_h.step()
                opt_z.step()
            else:
                steps = 10 if mode == 'teacher10' else 1
                target = refined(model, h, z, yt[ix], steps, a.lam, a.mu)
                opt_h.zero_grad()
                F.mse_loss(model.predict(h, target), yt[ix]).backward()
                nn.utils.clip_grad_norm_(context_parameters, 2.0)
                opt_h.step()
                # History/decoder and encoder do not share any parameters.
                opt_z.zero_grad()
                loss = F.mse_loss(z, target) + a.encoder_l1 * z.abs().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(encoder_parameters, 2.0)
                opt_z.step()
        with torch.no_grad():
            model.eval()
            val = F.mse_loss(model(xv), yv).item()
        if val < best - 1e-7:
            state, best, best_epoch = copy.deepcopy(model.state_dict()), val, epoch
        if epoch - best_epoch >= a.patience:
            break
    if state is None:
        raise ValueError("No finite validation score")
    model.load_state_dict(state)
    return model, best_epoch, best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prices", type=Path, required=True)
    p.add_argument("--features", type=Path)
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--year", type=int, default=2025)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--lam", type=float, default=0.04)
    p.add_argument("--mu", type=float, default=0.1)
    p.add_argument("--encoder-l1", type=float, default=0.005)
    p.add_argument("--assets", nargs="+")
    p.add_argument("--modes", nargs="+", default=['history', 'direct', 'teacher1', 'teacher10'],
                   choices=['history', 'direct', 'teacher1', 'teacher10'])
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    prices = panel(a.prices)
    aux = panel(a.features) if a.features else None
    horizons = [1, 5, 22]
    predictions, fits = [], []
    assets = a.assets or list(prices)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    config.update(torch=str(torch.__version__), horizons=horizons, features_used={},
                  input_sha256={s.name: hashlib.sha256(s.read_bytes()).hexdigest()
                                for s in [a.prices, a.features] if s})
    for asset in assets:
        d = dataset(prices, aux, asset, 60, horizons, 20)
        tr, va, te = split_masks(d, a.year, 6)
        counts = [int(mask.sum()) for mask in (tr, va, te)]
        if min(counts) < 32:
            raise ValueError(f"Insufficient {asset} observations: {counts}")
        x, usable = standardize(d['x'], tr)
        y = torch.tensor(d['ys'])
        config['features_used'][asset] = [v for v, u in zip(d['features'], usable) if u]
        for mode in a.modes:
            start = time.perf_counter()
            model, epoch, best = train(mode, x, y, tr, va, a)
            model.eval()
            with torch.no_grad():
                if mode == 'history':
                    deployed = model(x[te]).numpy() * d['scales'][te]
                    active_count = np.nan
                else:
                    h, z = model.encode(x[te])
                    deployed = model.predict(h, z).numpy() * d['scales'][te]
                    active_count = float((z.abs() > 1e-3).sum(1).float().mean())
                if mode.startswith('teacher'):
                    oracle_z = refined(model, h, z, y[te], 10 if mode == 'teacher10' else 1, a.lam, a.mu)
                    hindsight = model.predict(h, oracle_z).numpy() * d['scales'][te]
                else:
                    hindsight = np.full_like(deployed, np.nan)
            for i, j in enumerate(np.flatnonzero(te)):
                for hh, horizon in enumerate(horizons):
                    predictions.append(dict(asset=asset, model=mode, date=d['dates'][j].date(),
                        target_date=pd.Timestamp(d['ends'][j, hh]).date(), horizon=horizon,
                        y=d['y'][j, hh], deployed=deployed[i, hh], hindsight=hindsight[i, hh]))
            fits.append(dict(asset=asset, model=mode, train_n=counts[0], validation_n=counts[1],
                        test_n=counts[2], chosen_epoch=epoch, validation_mse=best,
                        parameters=sum(v.numel() for v in model.parameters()),
                        mean_code_active=active_count,
                        elapsed_seconds=round(time.perf_counter()-start, 3)))
            print(f"{asset}: {mode}, epoch={epoch}, n={counts}, seconds={fits[-1]['elapsed_seconds']}",flush=True)
            pd.DataFrame(fits).to_csv(a.output/'lstm_fits.csv', index=False)
            pd.DataFrame(predictions).to_csv(a.output/'lstm_predictions.csv', index=False)
    pred = pd.DataFrame(predictions)
    metrics = []
    for (asset, mode, hh), g in pred.groupby(['asset','model','horizon']):
        actual = g.y.to_numpy()
        p_rmse = np.sqrt(np.mean(actual**2))
        score = np.sqrt(np.mean((actual-g.deployed.to_numpy())**2))
        metrics.append(dict(asset=asset, model=mode, horizon=hh, n=len(g),
                   rmse=score, persistence_rmse=p_rmse, rmse_reduction_vs_persist_pct=100*(1-score/p_rmse),
                   mae=np.mean(np.abs(actual-g.deployed.to_numpy())),
                   hindsight_rmse=(np.sqrt(np.mean((actual-g.hindsight.to_numpy())**2))
                                   if g.hindsight.notna().all() else np.nan)))
    pd.DataFrame(metrics).to_csv(a.output/'lstm_metrics.csv', index=False)
    (a.output/'lstm_config.json').write_text(json.dumps(config, indent=2)+"\n")


if __name__ == "__main__":
    main()
