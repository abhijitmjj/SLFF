"""Freeze one convex weight per neural training rule on the prior validation year."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


WEIGHTS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
METHODS = ("slff", "direct", "aux1")
KEY = ["asset", "fold", "horizon", "date", "target_date"]
CELL = ["asset", "fold", "horizon"]
SEEDS = {11, 29, 47}


def read_matched(path, neural_dir, benchmark_dir, asset, validation):
    filename = f"{path}_{asset}.csv.gz"
    neural = pd.read_csv(neural_dir / filename, parse_dates=["date", "target_date"])
    bench = pd.read_csv(benchmark_dir / filename, parse_dates=["date", "target_date"])
    if neural.duplicated(KEY+["seed"]).any() or bench.duplicated(KEY).any():
        raise ValueError(f"Duplicated observations in {filename}")
    if set(neural.seed) != SEEDS or not (neural.groupby(KEY).size() == len(SEEDS)).all():
        raise ValueError(f"Unexpected seed panel in {filename}")
    if not neural.date.dt.year.eq(neural.fold - int(validation)).all():
        raise ValueError(f"Unexpected calendar year in {filename}")
    if not (neural.target_date.dt.year == neural.date.dt.year).all():
        raise ValueError(f"Target crosses split boundary in {filename}")
    matched = neural.merge(bench[KEY+["actual","simple_selected","selected_name"]],
                           on=KEY, how="outer", validate="many_to_one", indicator=True,
                           suffixes=("", "_benchmark"))
    if not matched["_merge"].eq("both").all():
        raise ValueError(f"Unequal forecast support in {filename}")
    np.testing.assert_allclose(matched.actual, matched.actual_benchmark, atol=1e-10, rtol=1e-12)
    if not np.isfinite(matched[["actual","simple_selected",*METHODS]]).all().all():
        raise ValueError(f"Missing forecasts in {filename}")
    return matched.drop(columns=["_merge", "actual_benchmark"])


def select_weights(validation):
    selections, grid = [], []
    for values, group in validation.groupby(CELL, sort=True):
        key = dict(zip(CELL, values))
        if group.selected_name.nunique() != 1:
            raise ValueError("Simple comparator varies within fold/horizon")
        basic = group.simple_selected.to_numpy()
        actual = group.actual.to_numpy()
        for method in METHODS:
            delta = group[method].to_numpy() - basic
            best_weight, best_mse = None, np.inf
            for w in WEIGHTS:
                error = (basic + w * delta) - actual
                mse = np.mean(np.square(error))
                grid.append({**key, "model": method, "weight": w, "val_mse": mse})
                if mse < best_mse:
                    best_weight, best_mse = w, mse
            selections.append({**key, "model": method, "weight": best_weight,
                               "validation_mse": best_mse, "selected_name": group.selected_name.iloc[0],
                               "validation_dates": group.date.nunique()})
    return pd.DataFrame(selections), pd.DataFrame(grid)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    names = args.assets or sorted(p.name.removeprefix("validation_").removesuffix(".csv.gz")
                                   for p in args.neural.glob("validation_*.csv.gz"))
    if not names:
        raise ValueError("No validation forecast files")
    weights_all = []
    for asset in names:
        validation = read_matched("validation", args.neural, args.benchmarks, asset, True)
        weights, grid = select_weights(validation)
        test = read_matched("forecasts", args.neural, args.benchmarks, asset, False)
        if not set(weights["asset"]) == {asset} or not set(test.asset) == {asset}:
            raise ValueError("Filename and commodity disagree")
        # Merge per-method weights with exact asset/fold/horizon keys before scoring test outcomes.
        wide = weights.pivot(index=CELL, columns="model", values="weight").add_prefix("weight_")
        test = test.join(wide, on=CELL, validate="many_to_one")
        for method in METHODS:
            w = test["weight_" + method]
            if not w.isin(WEIGHTS).all():
                raise ValueError("Absent validation winner")
            test["blend_"+method] = test.simple_selected + w * (test[method] - test.simple_selected)
        keep = KEY + ["origin_price", "actual", "actual_price", "seed", "persistence"]
        keep += ["blend_"+name for name in METHODS]
        test[keep].to_csv(args.out / f"forecasts_{asset}.csv.gz", index=False,
                          compression={"method":"gzip", "mtime":0})
        weights.to_csv(args.out / f"weights_{asset}.csv", index=False)
        grid.to_csv(args.out / f"grid_{asset}.csv", index=False)
        weights_all.append(weights)
    all_weights = pd.concat(weights_all, ignore_index=True)
    summary = all_weights.groupby(["model", "weight"]).size().rename("cells").reset_index()
    summary.to_csv(args.out / "weight_counts.csv", index=False)
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neural", required=True, type=Path)
    parser.add_argument("--benchmarks", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--assets", nargs="+")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
