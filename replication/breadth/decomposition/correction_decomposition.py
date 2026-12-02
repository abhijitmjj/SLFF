"""Decompose matched forecast MSE against persistence and a validation-selected benchmark."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["asset", "fold", "date", "target_date", "horizon"]
CELL = ["asset", "fold", "horizon", "comparator"]
BASELINES = ["persistence", "simple_selected"]
SEEDS = frozenset([11, 29, 47])


def read_predictions(directory, columns):
    paths = sorted(directory.glob("forecasts_*.csv.gz"))
    if not paths:
        raise ValueError(f"No dated forecast files in {directory}")
    return pd.concat([pd.read_csv(path, usecols=columns) for path in paths], ignore_index=True)


def summarize(cells, by):
    data = cells.copy()
    data["positive_cross_term"] = data.cross_pct > 0
    data["cost_above_cross_term"] = data.correction_cost_pct > data.cross_pct
    ans = data.groupby(by, as_index=False).agg(
        cells=("fold", "size"),
        mean_mse_ratio=("mse_ratio", "mean"),
        cross_pct=("cross_pct", "mean"),
        correction_cost_pct=("correction_cost_pct", "mean"),
        excess_mse_pct=("excess_mse_pct", "mean"),
        positive_cross_term_cells=("positive_cross_term", "sum"),
        cost_above_cross_term_cells=("cost_above_cross_term", "sum"),
    )
    ans["positive_cross_term_share"] = ans.positive_cross_term_cells / ans.cells
    ans["cost_above_cross_term_share"] = ans.cost_above_cross_term_cells / ans.cells
    if not np.allclose(100 * (ans.mean_mse_ratio - 1), ans.correction_cost_pct - ans.cross_pct,
                       rtol=1e-12, atol=1e-12):
        raise ValueError("Equal-cell excess MSE identity failed")
    return ans


def decompose(model_dir, benchmark_dir, out, focal, years):
    model = read_predictions(model_dir, KEY + ["seed", "actual", focal])
    model = model[model.fold.isin(years)].copy()
    bench = read_predictions(benchmark_dir, KEY + ["actual"] + BASELINES)
    bench = bench[bench.fold.isin(years)].copy()
    if model.duplicated(KEY + ["seed"]).any() or bench.duplicated(KEY).any():
        raise ValueError("Duplicate forecast keys")
    if (model.groupby(KEY).seed.nunique() != len(SEEDS)).any() or set(model.seed.unique()) != SEEDS:
        raise ValueError("Forecast seeds are incomplete")
    support = model[KEY].drop_duplicates().merge(bench[KEY], on=KEY, how="outer", indicator=True)
    if (support["_merge"] != "both").any():
        raise ValueError("Forecast support differs by model")
    merged = model.merge(bench, on=KEY, how="inner", validate="many_to_one", suffixes=("", "_bench"))
    if not np.allclose(merged.actual, merged.actual_bench, rtol=5e-12, atol=5e-10):
        raise ValueError("Realized targets differ between inputs")
    if not np.isfinite(merged[[focal, "actual"] + BASELINES]).all().all():
        raise ValueError("Missing or invalid matched values")
    records = []
    for comparator in BASELINES:
        residual = merged.actual - merged[comparator]
        correction = merged[focal] - merged[comparator]
        moments = merged[KEY + ["seed"]].copy()
        moments["ref_mse"] = residual ** 2
        moments["model_mse"] = (merged.actual - merged[focal]) ** 2
        moments["squared_correction"] = correction ** 2
        moments["cross_term"] = 2 * residual * correction
        # Average squared errors and cross-products over seeds separately at every
        # origin. An ensemble would instead square the seed-average correction.
        dates = moments.groupby(KEY, as_index=False)[["ref_mse", "model_mse", "squared_correction", "cross_term"]].mean()
        cell = dates.groupby(["asset", "fold", "horizon"], as_index=False).agg(
            days=("date", "size"), ref_mse=("ref_mse", "mean"), model_mse=("model_mse", "mean"),
            squared_correction=("squared_correction", "mean"), cross_term=("cross_term", "mean"))
        if (cell.ref_mse <= 0).any():
            raise ValueError("A reference MSE is zero")
        cell["comparator"] = comparator
        cell["mse_ratio"] = cell.model_mse / cell.ref_mse
        cell["excess_mse_pct"] = 100 * (cell.mse_ratio - 1)
        cell["correction_cost_pct"] = 100 * cell.squared_correction / cell.ref_mse
        cell["cross_pct"] = 100 * cell.cross_term / cell.ref_mse
        if not np.allclose(cell.excess_mse_pct, cell.correction_cost_pct - cell.cross_pct, rtol=1e-12, atol=1e-12):
            raise ValueError("Cell-level excess MSE identity failed")
        records.append(cell)
    cells = pd.concat(records, ignore_index=True).sort_values(CELL)
    expected = len(years) * 3 * 12
    if not (cells.groupby("comparator").size() == expected).all() or (
        cells.groupby(["asset", "comparator", "horizon"]).fold.nunique() != len(years)).any():
        raise ValueError("Expected twelve markets, three horizons, and each supplied year")
    out.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out / "cell_decomposition.csv", index=False)
    for suffix, by in [("basket", []), ("market_horizon", ["asset", "horizon"]),
                       ("horizon", ["horizon"]), ("market", ["asset"])]:
        result = summarize(cells, ["comparator"] + by)
        result.to_csv(out / f"{suffix}_decomposition.csv", index=False)
        if suffix == "basket":
            print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--benchmark-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--focal", default="slff")
    parser.add_argument("--years", nargs="+", type=int, default=list(range(2013, 2026, 2)))
    args = parser.parse_args()
    decompose(args.model_dir, args.benchmark_dir, args.out, args.focal, args.years)
