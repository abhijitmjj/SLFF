"""Produce matched simple public-commodity forecasts with validation-only selection."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


LAG_ORDERS = (1, 5, 22)
PENALTIES = (0.01, 0.1, 1.0)
CANDIDATES = ("persistence", "drift_train", "drift_252", "ar_ridge")
KEYS = ["asset", "fold", "horizon", "date", "target_date"]


def ridge_forecasts(x_train, y_train, x_val, y_val, x_test, record):
    """Fit direct ridge in native units, retain its validation-best training fit."""
    grid = []
    best_loss = np.inf
    best = None
    train_mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale == 0] = 1.0
    x_train = (x_train - train_mean) / scale
    x_val = (x_val - train_mean) / scale
    x_test = (x_test - train_mean) / scale
    y_mean = y_train.mean()
    for order in LAG_ORDERS:
        design = x_train[:, :order]
        gram = design.T @ design / len(design)
        response = design.T @ (y_train - y_mean) / len(design)
        for alpha in PENALTIES:
            slope = np.linalg.solve(gram + alpha * np.eye(order), response)
            val_forecast = y_mean + x_val[:, :order] @ slope
            loss = np.mean(np.square(y_val - val_forecast))
            grid.append({**record, "ar_order": order, "ar_alpha": alpha, "val_mse": loss})
            if loss < best_loss:
                best_loss = loss
                test_forecast = y_mean + x_test[:, :order] @ slope
                best = order, alpha, val_forecast, test_forecast
    if best is None:
        raise ValueError(f"No finite validation loss for {record}")
    return best, grid


def date_checks(closes, eligible, fold):
    if eligible.duplicated(KEYS).any():
        raise ValueError("Duplicate forecast origins")
    for part, subset in eligible.groupby("split"):
        start, end = {
            "train": (fold - 7, fold - 2), "val": (fold - 1, fold - 1),
            "test": (fold, fold),
        }[part]
        if subset["date"].min().year < start or subset.target_date.max().year > end:
            raise ValueError(f"Boundary violation in {part} for {fold}")
        for horizon, block in subset.groupby("horizon"):
            positions = closes.index.get_indexer(block.date)
            if min(positions) < 0:
                raise ValueError("Unrecognized origin date")
            np.testing.assert_array_equal(closes.index[positions+horizon].values, block.target_date.values)
            np.testing.assert_allclose(closes.iloc[positions].to_numpy(), block.origin_price, rtol=2e-12, atol=2e-9)
            expected = closes.iloc[positions+horizon].to_numpy() - closes.iloc[positions].to_numpy()
            np.testing.assert_allclose(expected, block.actual, rtol=2e-12, atol=2e-9)


def benchmark_asset(closes, eligible, out, asset):
    increments = closes.diff()
    design = pd.concat([increments.shift(lag) for lag in range(max(LAG_ORDERS))], axis=1)
    eligible = eligible.copy()
    eligible["split"] = eligible["split"].replace({"validation": "val", "valid": "val", "training": "train"})
    if set(eligible.split) != {"train", "val", "test"} or set(eligible.asset) != {asset}:
        raise ValueError(f"Invalid split or market in {asset}")
    details, predictions, validation_predictions, grids = [], [], [], []
    for year, fold in eligible.groupby("fold", sort=True):
        date_checks(closes, fold, year)
        training = closes.loc[f"{year-7}-01-01":f"{year-2}-12-31"].dropna()
        drift_inc = training.diff().dropna()
        if len(drift_inc) < 252:
            raise ValueError(f"Fewer than 252 training differences for {asset} {year}")
        mu_full, mu_252 = drift_inc.mean(), drift_inc.iloc[-252:].mean()
        for q, horizon in fold.groupby("horizon", sort=True):
            record = {"asset": asset, "fold": year, "horizon": q}
            t, v, h = [horizon.loc[horizon.split == cut].sort_values("date") for cut in ("train", "val", "test")]
            inputs = [design.loc[part.date].to_numpy() for part in (t, v, h)]
            if not all(np.isfinite(data).all() for data in inputs):
                raise ValueError(f"Incomplete lagged price changes in {record}")
            (order, alpha, v_ar, h_ar), grid = ridge_forecasts(inputs[0], t.actual.to_numpy(),
                inputs[1], v.actual.to_numpy(), inputs[2], record)
            grids.extend(grid)
            v_actual = v.actual.to_numpy()
            v_forecasts = (0.0, q * mu_full, q * mu_252, v_ar)
            losses = {name: np.mean(np.square(v_actual - prediction))
                      for name, prediction in zip(CANDIDATES, v_forecasts)}
            selected = min(CANDIDATES, key=losses.get)
            test = h[KEYS + ["origin_price", "actual", "actual_price"]].copy()
            for name, values in zip(CANDIDATES, (0.0, q * mu_full, q * mu_252, h_ar)):
                test[name] = values
            test["simple_selected"] = test[selected]
            test["selected_name"] = selected
            predictions.append(test)
            validation = v[KEYS + ["origin_price", "actual", "actual_price"]].copy()
            for name, values in zip(CANDIDATES, v_forecasts):
                validation[name] = values
            validation["simple_selected"] = validation[selected]
            validation["selected_name"] = selected
            validation_predictions.append(validation)
            details.append({**record, "n_train": len(t), "n_validation": len(v), "n_test": len(h),
                            "train_drift_start": training.index.min(), "train_drift_end": training.index.max(),
                            "drift_n": len(drift_inc), "mean_increment": mu_full, "mean_increment_252": mu_252,
                            "ar_order": order, "ar_alpha": alpha, "selected_name": selected,
                            **{f"val_mse_{name}": value for name, value in losses.items()}})
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions).to_csv(out / f"forecasts_{asset}.csv.gz", index=False,
                                  compression={"method": "gzip", "mtime": 0})
    pd.concat(validation_predictions).to_csv(out / f"validation_{asset}.csv.gz", index=False,
                                              compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(details).to_csv(out / f"selection_{asset}.csv", index=False)
    pd.DataFrame(grids).to_csv(out / f"ar_grid_{asset}.csv", index=False)
    print(f"{asset}: {len(details)} evaluated fold/horizon cells", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", required=True, type=Path)
    parser.add_argument("--model-results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--assets", nargs="+")
    args = parser.parse_args()
    prices = pd.read_csv(args.prices, parse_dates=["date"]).set_index("date").sort_index()
    if not prices.index.is_unique:
        raise ValueError("Merged prices must have unique dates")
    for asset in args.assets or prices.columns:
        series = prices[asset].dropna().astype(float)
        data = pd.read_csv(args.model_results / f"eligible_{asset}.csv.gz",
                           parse_dates=["date", "target_date"])
        benchmark_asset(series, data, args.out, asset)


if __name__ == "__main__":
    main()
