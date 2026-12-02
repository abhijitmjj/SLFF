"""Measure a fixed-decoder response in each published compact SLFF fit.

Usage: python factors_perturb.py --study-root /path/to/unpacked/replication --out .
The maximum tolerated discrepancy in reconstructed baseline price-change forecasts
is controlled by the assertions below. Only the validation window selects an axis.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.study_root.resolve()
    sys.path.insert(0, str(root / "src"))
    from model_run import dataset, panel, split_masks, standardize, train_network
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    config = json.loads((root / "output/model_config.json").read_text())["assets"]
    prices = panel(root / "data/prices.csv")
    features = panel(root / "data/aux_asof.csv")
    references = pd.read_csv(root / "output/predictions.csv", parse_dates=["date"])
    references = references[references.model == "slff"]
    selections = pd.read_csv(root / "results/latent_drivers_by_fold_seed.csv")
    selections = selections[selections.proxy == "rv20"].set_index(["asset", "fold", "seed"])
    records = []
    for asset, config_row in config.items():
        settings = SimpleNamespace(**config_row)
        horizons = settings.horizons
        data = dataset(prices, features, asset, settings.window, horizons, settings.vol_window)
        outcomes = torch.tensor(data["ys"])
        for year in settings.years:
            train, valid, test = split_masks(data, year, settings.train_years)
            inputs, _ = standardize(data["x"], train)
            test_dates = data["dates"][test]
            for seed in settings.seeds:
                model, _ = train_network("slff", inputs, outcomes, train, valid, settings, seed)
                model.eval()
                with torch.no_grad():
                    _, val_code = model.encode(inputs[valid])
                    val_code = pd.DataFrame(val_code.numpy(), dtype=float)
                    volatility = pd.Series(data["rv"][valid])
                    correlations = val_code.corrwith(volatility)
                    coordinate = int(correlations.abs().idxmax())
                    validation_r = float(correlations.loc[coordinate])
                    selection = selections.loc[(asset, year, seed)]
                    assert coordinate == int(selection.coordinate)
                    np.testing.assert_allclose(abs(validation_r), selection.validation_r_abs, atol=1e-6)
                    increment = np.sign(validation_r) * val_code[coordinate].std(ddof=1)
                    h, test_code = model.encode(inputs[test])
                    prediction = (h + model.dictionary(test_code)).numpy()
                    altered = test_code.clone()
                    altered[:, coordinate] += increment
                    shifted = (h + model.dictionary(altered)).numpy()
                    delta = model.dictionary.weight[:, coordinate].numpy() * increment
                native_forecasts = prediction * data["scales"][test]
                ref = references[(references.asset == asset) & (references.fold == year) &
                                 (references.seed == seed)]
                expected = ref.pivot(index="date", columns="horizon", values="prediction")
                expected = expected.loc[test_dates, horizons].to_numpy()
                max_error = np.max(np.abs(expected - native_forecasts), axis=0)
                np.testing.assert_allclose(native_forecasts, expected, rtol=2e-6, atol=1e-7)
                np.testing.assert_allclose(shifted - prediction, np.broadcast_to(delta, shifted.shape),
                                           atol=3e-7, rtol=2e-5)
                for k, horizon in enumerate(horizons):
                    native_shift = delta[k] * data["scales"][test, k]
                    records.append(dict(asset=asset, fold=year, seed=seed, horizon=horizon,
                                        coordinate=coordinate, validation_r=validation_r,
                                        signed_increment=increment, normalized_shift=delta[k],
                                        native_mean_shift=native_shift.mean(),
                                        native_mean_abs_shift=np.abs(native_shift).mean(),
                                        n_test=int(test.sum()), max_forecast_abs_difference=max_error[k]))
    args.out.mkdir(parents=True, exist_ok=True)
    fits = pd.DataFrame(records)
    fits.to_csv(args.out / "factors_perturb_fits.csv", index=False)
    summary = fits.groupby(["asset", "horizon"], as_index=False).agg(
        n_fits=("normalized_shift", "size"),
        positive_fits=("normalized_shift", lambda values: (values > 0).sum()),
        median_normalized_shift=("normalized_shift", "median"),
        median_abs_normalized_shift=("normalized_shift", lambda values: np.abs(values).median()),
        mean_native_shift=("native_mean_shift", "mean"),
        mean_abs_native_shift=("native_mean_abs_shift", "mean"),
        max_forecast_abs_difference=("max_forecast_abs_difference", "max")
    )
    summary.to_csv(args.out / "factors_perturb_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
