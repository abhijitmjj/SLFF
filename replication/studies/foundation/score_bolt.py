"""Score frozen, matched-coordinate point forecasts and preserve seed-averaged squared losses."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["asset", "fold", "date", "target_date", "horizon"]
HORIZONS = [1, 5, 22]
REFERENCES = ["persistence", "slff", "direct", "pooled"]
MODELS = ["bolt", *REFERENCES]
DRAWS = 9999
BLOCK = 22


def read_forecasts(directory):
    return pd.concat([pd.read_csv(p) for p in sorted(directory.glob("forecasts_*.csv.gz"))], ignore_index=True)


def score(forecasts, incumbent, pooled, out_dir):
    bolt = pd.read_csv(forecasts).set_index(KEY).sort_index()
    loss = pd.DataFrame(index=bolt.index)
    loss["bolt"] = (bolt.actual - bolt.bolt) ** 2
    loss["persistence"] = bolt.actual ** 2
    inc = read_forecasts(incumbent).sort_values(KEY + ["seed"]).set_index(KEY)
    if not (inc.groupby(level=KEY).size() == 3).all() or list(sorted(inc.seed.unique())) != [11, 29, 47]:
        raise ValueError("Unexpected supervised training seeds")
    if inc.reset_index().duplicated(KEY + ["seed"]).any():
        raise ValueError("A supervised forecast is duplicated")
    boltm = bolt.reindex(inc.index)
    for col in ["actual", "actual_price", "origin_price"]:
        np.testing.assert_allclose(inc[col], boltm[col], rtol=1e-12, atol=1e-9)
    inc_losses = inc[["slff", "direct"]].subtract(inc.actual, axis=0).pow(2).groupby(level=KEY).mean()
    if not inc_losses.index.equals(bolt.index):
        raise ValueError("Incumbent and foundation model supports differ")
    loss[["slff", "direct"]] = inc_losses
    p = read_forecasts(pooled).set_index(KEY).sort_index()
    if not p.index.equals(bolt.index):
        raise ValueError("Pooled and foundation model supports differ")
    for col in ["actual", "actual_price", "origin_price"]:
        np.testing.assert_allclose(p[col], bolt[col], rtol=1e-12, atol=1e-9)
    loss["pooled"] = (p.pooled - p.actual) ** 2
    flat = loss.reset_index()
    days, markets = sorted(flat.date.unique()), sorted(flat.asset.unique())
    grid = pd.MultiIndex.from_product([days, markets, HORIZONS], names=["date", "asset", "horizon"])
    cube = flat.set_index(grid.names).reindex(grid)[MODELS].to_numpy().reshape(len(days),len(markets),len(HORIZONS),len(MODELS))
    if cube.shape != (152, 12, 3, len(MODELS)) or not np.isfinite(cube).all():
        raise ValueError("The paired test panel is incomplete")
    point = 0.5 * np.log(cube.mean(axis=0))
    rng = np.random.default_rng(9202601 + BLOCK)
    sim = np.empty((DRAWS,) + point.shape)
    for start in range(0, DRAWS, 32):
        count = min(32, DRAWS - start)
        locations = rng.integers(len(days), size=(count, (len(days) + BLOCK - 1) // BLOCK))
        sampled = ((locations[:, :, None] + np.arange(BLOCK)) % len(days)).reshape(count, -1)[:, :len(days)]
        sim[start:start + count] = 0.5 * np.log(cube[sampled].mean(axis=1))
    summary, cells = [], []
    for j, ref in enumerate(REFERENCES, start=1):
        ratio = point[..., 0] - point[..., j]
        resampled = sim[..., 0] - sim[..., j]
        for label, est, sims in [("all", ratio.mean(), resampled.mean(axis=(1, 2)))] + [
            (str(h), ratio[:, i].mean(), resampled[:, :, i].mean(axis=1)) for i,h in enumerate(HORIZONS)]:
            q_low, q_high = np.quantile(sims, [0.025, 0.975])
            low, high = -100 * np.expm1([q_high, q_low])
            summary.append({"focal":"bolt", "reference":ref, "horizon":label, "gain_pct":-100*np.expm1(est),
                            "lower_95":low, "upper_95":high})
        for a, asset in enumerate(markets):
            for h, horizon in enumerate(HORIZONS):
                cells.append({"asset":asset, "horizon":horizon, "focal":"bolt", "reference":ref,
                              "rmse_bolt":np.exp(point[a,h,0]), "rmse_reference":np.exp(point[a,h,j]),
                              "gain_pct":-100*np.expm1(ratio[a,h])})
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir/"summary.csv", index=False)
    pd.DataFrame(cells).to_csv(out_dir/"cells.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ["forecasts", "incumbent", "pooled", "out"]:
        parser.add_argument("--"+label, required=True, type=Path)
    args = parser.parse_args()
    score(args.forecasts, args.incumbent, args.pooled, args.out)
