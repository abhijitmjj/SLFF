"""Independently verify the recurrent calibration from its validation and test forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


CELL = ["asset", "fold", "horizon"]
METHODS = ["persistence", "direct", "teacher", "scaled_direct", "scaled_teacher", "amplitude_direct"]
DRAWS = 9999


def squared_errors(frame):
    assert set(frame.fold) == {2021, 2023, 2025}
    assert set(frame.horizon) == {1, 5, 22}
    assert set(frame.split) == {"validation", "test"}
    calendar_year = frame.fold - frame.split.eq("validation")
    for date_col in ("date", "target_date"):
        assert frame[date_col].str[:4].astype(int).eq(calendar_year).all()
    assert (frame.target_date > frame.date).all()
    valid = frame.loc[frame.split == "validation"].copy()
    test = frame.loc[frame.split == "test"].copy()
    for key, dates in frame.groupby(["asset", "fold"]):
        assert dates.loc[dates.split == "validation", "target_date"].max() < dates.loc[dates.split == "test", "date"].min(), key
    assert frame.groupby(CELL + ["date", "split"]).seed.apply(lambda s: sorted(s) == [11, 29, 47]).all()
    assert not frame.duplicated(CELL + ["date", "seed", "split"]).any()
    assert frame.groupby(CELL + ["date", "split"]).actual.nunique().eq(1).all()
    for method in ("teacher", "direct"):
        valid[method + "_square"] = valid[method] ** 2
        valid[method + "_cross"] = valid.actual * valid[method]
    sums = valid.groupby(CELL).sum(numeric_only=True)
    weights = pd.DataFrame(index=sums.index)
    for method in ("teacher", "direct"):
        weights[method + "_weight"] = (sums[method + "_cross"] / sums[method + "_square"]).fillna(0).clip(0, 1)
    weights["amplitude_weight"] = np.sqrt(sums.teacher_square / sums.direct_square).fillna(0).clip(0, 1)
    test = test.merge(weights, on=CELL, validate="many_to_one")
    test["scaled_direct"] = test.direct * test.direct_weight
    test["scaled_teacher"] = test.teacher * test.teacher_weight
    test["amplitude_direct"] = test.direct * test.amplitude_weight
    test["persistence"] = 0.
    test[METHODS] = (test[METHODS].sub(test.actual, axis=0)) ** 2
    return weights, test.groupby(CELL + ["date"])[METHODS].mean().reset_index()


def sample_counts(n, rng):
    """Count selected dates directly by expanding sampled circular blocks."""
    nblocks = (n + 21) // 22
    counts = np.empty((DRAWS, n), dtype=float)
    for offset in range(0, DRAWS, 128):
        size = min(128, DRAWS - offset)
        starts = rng.integers(n, size=(size, nblocks))
        days = ((starts[..., None] + np.arange(22)) % n).reshape(size, -1)[:, :n]
        counts[offset:offset+size] = np.bincount(
            (days + n * np.arange(size)[:, None]).ravel(), minlength=n*size
        ).reshape(size, n)
    return counts


def get_errors(daily, asset):
    transfer = asset == "all"
    subset = daily if transfer else daily.loc[daily.asset == asset]
    rng = np.random.default_rng(612721)
    firms = sorted(subset.asset.unique())
    horizons = [1, 5, 22]
    mse_by_year, count_by_year = [], []
    for year, group in subset.groupby("fold"):
        days = sorted(group.date.unique())
        index = pd.MultiIndex.from_product([days, firms, horizons], names=["date", "asset", "horizon"])
        native = group.set_index(["date", "asset", "horizon"])[METHODS].reindex(index)
        losses = native.fillna(0).to_numpy().reshape(len(days), -1)
        mask = native.direct.notna().to_numpy().reshape(len(days), -1)
        sample = np.vstack([np.ones(len(days)), sample_counts(len(days), rng)])
        counts = (sample @ mask).reshape(len(sample), len(firms), len(horizons), 1)
        aggregated = (sample @ losses).reshape(len(sample), len(firms), len(horizons), len(METHODS))
        assert np.all(counts > 0), year
        mse_by_year.append(aggregated / counts)
        count_by_year.append(mask.sum(axis=0).reshape(len(firms), len(horizons), 1))
    if transfer:
        return np.exp(np.log(np.stack(mse_by_year)).mean(axis=(0, 2, 3)) * .5)[:, None, :]
    counts = np.stack(count_by_year)
    weights = counts / counts.sum(axis=0)
    return np.sqrt((np.stack(mse_by_year) * weights[:, None]).sum(axis=0))[:, 0, :, :]


def run(directory):
    weights = pd.read_csv(directory / "validation_weights.csv").set_index(["panel"] + CELL).sort_index()
    paired = pd.read_csv(directory / "paired_gains.csv", dtype={"horizon": str})
    verified = []
    for panel, expected_cells in (("development", 27), ("transfer", 108)):
        frame = pd.read_csv(directory / (panel + "_predictions.csv.gz"))
        fitted, daily = squared_errors(frame)
        assert len(fitted) == expected_cells
        saved = weights.loc[panel, fitted.columns].sort_index()
        slope_difference = np.abs(saved - fitted).max().max()
        assert slope_difference < 1e-12
        errors = []
        for asset, requested in paired.loc[paired.panel == panel].groupby("asset"):
            rmse = get_errors(daily, asset)
            for row in requested.itertuples():
                key = 0 if asset == "all" else [1, 5, 22].index(int(row.horizon))
                ratio = rmse[:, key, METHODS.index(row.focal)] / rmse[:, key, METHODS.index(row.reference)]
                gain = 100 * (1 - ratio)
                reproduced = np.r_[gain[0], np.quantile(gain[1:], [.025, .975])]
                errors.append(np.abs(reproduced - [row.gain_pct, row.ci_low_pct, row.ci_high_pct]).max())
        assert max(errors) < 1e-8
        verified.append(dict(panel=panel, validation_coefficients=int(len(fitted)*3),
                             gains_and_intervals=len(errors), largest_gain_or_interval_difference_pct=float(max(errors)),
                             largest_weight_difference=float(slope_difference), test_rows=int((frame.split == "test").sum()),
                             validation_rows=int((frame.split == "validation").sum()), paired_block_draws=DRAWS))
    return verified


if __name__ == "__main__":
    cl = argparse.ArgumentParser(description=__doc__)
    cl.add_argument("--study", required=True, type=Path)
    cl.add_argument("--out", required=True, type=Path)
    args = cl.parse_args()
    result = run(args.study)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
