"""Channel-independent patch transformer for the shared public forecasting panel.

Uses independent, identical patch encoders across commodity channels. Ragged
per-exchange calendars are handled by pooling independent univariate training
examples; no observations are interpolated across a market closure. The model
gets the primary experiment's own_shock channel, normalized separately per
asset over training inputs. Targets and price-unit rescaling are identical.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import model_run as core


class ChannelIndependentPatch(nn.Module):
    """Map [batch, asset channels, time] to [batch, asset channels, horizons]."""
    def __init__(self, window=60, patch=5, width=16, horizons=3):
        super().__init__()
        if window % patch:
            raise ValueError("Window must be divisible by patch length")
        self.patch = patch
        num_patches = window // patch
        self.embed = nn.Linear(patch, width)
        self.position = nn.Parameter(torch.randn(1, num_patches, width) * .02)
        self.transformer = nn.TransformerEncoderLayer(
            width, nhead=2, dim_feedforward=width * 2, dropout=0,
            activation="gelu", batch_first=True,
        )
        self.head = nn.Linear(num_patches * width, horizons)

    def forward(self, values):
        batches, channels, window = values.shape
        patches = values.reshape(batches * channels, window // self.patch, self.patch)
        hidden = self.transformer(self.embed(patches) + self.position)
        return self.head(hidden.flatten(start_dim=1)).reshape(batches, channels, -1)


def stack(records, split):
    x = torch.cat([r["x"][r[split]] for r in records.values()])
    y = torch.cat([r["y"][r[split]] for r in records.values()])
    return x, y


def fit(records, args):
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 100)
    model = ChannelIndependentPatch(args.window, args.patch, args.width, len(args.horizons))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.001)
    tx, ty = stack(records, "train")
    vx, vy = stack(records, "validation")
    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in torch.randperm(len(tx), generator=rng).split(args.batch):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(tx[batch])[:, 0], ty[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = nn.functional.mse_loss(model(vx)[:, 0], vy).item()
        if val_loss < best_loss - 1e-7:
            best_loss, best_epoch = val_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break
    if best_state is None:
        raise ValueError("No finite CI-Patch validation loss")
    model.load_state_dict(best_state)
    model.eval()
    # Permuting or appending an unrelated channel must not alter a prediction.
    with torch.no_grad():
        paired = tx[:8].expand(-1, 2, -1).clone()
        paired[:, 1, :] = tx[9:17, 0, :]
        independent = model(paired[:, :1])[:, 0]
        assert torch.allclose(model(paired)[:, 0], independent, rtol=2e-5, atol=2e-6)
    return model, best_epoch, epoch, best_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", default=[2013,2015,2017,2019,2021,2023,2025])
    parser.add_argument("--assets", nargs="+")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1,5,22])
    for name, default in [("window",60), ("patch",5), ("width",16), ("seed",11), ("batch",256),
                          ("epochs",12), ("patience",3), ("threads",1), ("vol-window",20),
                          ("train-years",6), ("min-train",250), ("min-val",32), ("min-test",32)]:
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--lr", type=float, default=.002)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    prices = core.panel(args.prices)
    assets = args.assets or list(prices)
    datasets = {a: core.dataset(prices, None, a, args.window, args.horizons, args.vol_window)
                for a in assets}
    args.out.mkdir(parents=True, exist_ok=True)
    fits = []
    with (args.out / "ci_patch_predictions.csv").open("w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow("date target_date asset horizon fold split model seed actual prediction origin_price actual_price predicted_price".split())
        for year in args.years:
            records = {}
            for asset, data in datasets.items():
                tr, va, te = core.split_masks(data, year, args.train_years)
                if any(m.sum() < n for m, n in zip((tr, va, te), (args.min_train, args.min_val, args.min_test))):
                    continue
                own = data["features"].index("own_shock")
                x, _ = core.standardize(data["x"][:, :, own:own+1], tr)
                records[asset] = {
                    "train": tr, "validation": va, "test": te,
                    "x": x.transpose(1,2), "y": torch.tensor(data["ys"]),
                }
            if not records:
                continue
            model, selected, trained, loss = fit(records, args)
            for asset, rec in records.items():
                data = datasets[asset]
                te = rec["test"]
                with torch.no_grad():
                    pred = model(rec["x"][te])[:, 0].numpy() * data["scales"][te]
                for i, row in enumerate(np.flatnonzero(te)):
                    origin = data["price"][row]
                    for k, horizon in enumerate(args.horizons):
                        target, forecast = data["y"][row,k], pred[i,k]
                        out.writerow([data["dates"][row].date(), pd.Timestamp(data["ends"][row,k]).date(),
                                      asset, horizon, year, "test", "ci_patch", args.seed,
                                      target, forecast, origin, target+origin, forecast+origin])
                fits.append({
                    "year":year, "asset":asset, "shared_training_channels":len(records),
                    "asset_train_n":int(rec["train"].sum()), "asset_validation_n":int(rec["validation"].sum()),
                    "asset_test_n":int(te.sum()), "epochs_run":trained, "selected_epoch":selected,
                    "shared_validation_mse":loss, "parameters":sum(p.numel() for p in model.parameters()),
                })
            handle.flush()
            print(f"CI-Patch {year} {list(records)} best_epoch={selected}, val={loss:.7g}", flush=True)
    if not fits:
        raise ValueError("No eligible folds")
    pd.DataFrame(fits).to_csv(args.out / "ci_patch_fits.csv", index=False)
    estimates = pd.read_csv(args.out / "ci_patch_predictions.csv")
    estimates["squared_error"] = (estimates.actual - estimates.prediction)**2
    estimates["persistence_squared_error"] = estimates.actual**2
    metrics = estimates.groupby(["asset","horizon"], as_index=False).agg(
        forecasts=("actual","size"), mse=("squared_error","mean"),
        persistence_mse=("persistence_squared_error","mean"))
    metrics["rmse"] = np.sqrt(metrics.mse)
    metrics["persistence_rmse"] = np.sqrt(metrics.persistence_mse)
    metrics["gain_vs_persistence_pct"] = 100 * (1 - metrics.rmse / metrics.persistence_rmse)
    metrics.to_csv(args.out / "ci_patch_metrics.csv", index=False)
    cfg = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    cfg.update({"features":"own_shock only, independently within each commodity",
                "training":"channel-shared weights, single direct head across assets, pooled normalized training and validation losses; ragged calendars",
                "style":"PatchTST-style, shared patch projection, learned positions, one encoder layer GELU, 2 attention heads, width 16, zero dropout, feedforward width 32. No RevIN or author code.",
                "torch":str(torch.__version__), "sha256":hashlib.sha256(args.prices.read_bytes()).hexdigest()})
    (args.out / "ci_patch_config.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    main()
