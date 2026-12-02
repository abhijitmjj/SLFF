"""Run the frozen Amazon checkpoint on the matched closing-price panel."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline

SHA256 = {
    "config.json": "278f0086733031635fb1c861cb01c1bad6477420c7fcb19381a2993e335785e0",
    "model.safetensors": "75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32",
}
HORIZONS = (1, 5, 22)
CONTEXT = 512


def forecast(prices_file, benchmark_dir, weights, destination, batch_size):
    for name, digest in SHA256.items():
        with (weights / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected checksum for {name}")
    prices = pd.read_csv(prices_file, index_col="date").sort_index()
    bench = pd.concat([pd.read_csv(p) for p in sorted(benchmark_dir.glob("forecasts_*.csv.gz"))])
    bench = bench.sort_values(["asset", "date", "horizon"]).reset_index(drop=True)
    assets = sorted(bench.asset.unique())
    days = sorted(bench.date.unique())
    expected = pd.MultiIndex.from_product([assets, days, HORIZONS], names=["asset", "date", "horizon"])
    if (len(assets), len(days)) != (12, 152) or not expected.equals(pd.MultiIndex.from_frame(bench[expected.names])):
        raise ValueError("The scoring panel must contain 12 assets and 152 shared origins at all three horizons.")
    contexts = []
    for asset in assets:
        close = prices[asset].dropna()
        rows = bench.loc[bench.asset == asset]
        origins = close.index.get_indexer(days)
        if (origins < CONTEXT - 1).any():
            raise ValueError(f"Missing closing-price history for {asset}")
        targets = close.index.get_indexer(rows.target_date)
        np.testing.assert_array_equal(targets, np.repeat(origins, len(HORIZONS)) + rows.horizon)
        np.testing.assert_allclose(close.iloc[targets].to_numpy(), rows.actual_price, atol=1e-9, rtol=1e-12)
        np.testing.assert_allclose(np.repeat(close.iloc[origins], len(HORIZONS)), rows.origin_price, atol=1e-9, rtol=1e-12)
        contexts.extend(close.iloc[i - CONTEXT + 1:i + 1].to_numpy() for i in origins)
    inputs = torch.tensor(np.stack(contexts), dtype=torch.float32)
    model = BaseChronosPipeline.from_pretrained(str(weights), device_map="cpu", torch_dtype=torch.float32, local_files_only=True)
    model.model.eval()
    torch.set_num_threads(2)
    forecasts = []
    with torch.inference_mode():
        for batch in inputs.split(batch_size):
            quantiles, _ = model.predict_quantiles(
                batch, prediction_length=max(HORIZONS), quantile_levels=[0.5], limit_prediction_length=True)
            forecasts.append(quantiles[:, [h - 1 for h in HORIZONS], 0].numpy())
    out = bench[["asset", "fold", "date", "target_date", "horizon", "origin_price", "actual_price", "actual"]].copy()
    out["predicted_price"] = np.concatenate(forecasts).reshape(-1).astype(np.float64)
    out["bolt"] = out.predicted_price - out.origin_price
    if not np.isfinite(out.bolt).all():
        raise ValueError("A nonfinite value was forecast.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(destination, index=False)
    print(f"Wrote {len(out)} dated forecasts using {sum(p.numel() for p in model.model.parameters()):,} parameters.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", required=True, type=Path)
    parser.add_argument("--benchmarks", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    forecast(args.prices, args.benchmarks, args.weights, args.out, args.batch_size)
