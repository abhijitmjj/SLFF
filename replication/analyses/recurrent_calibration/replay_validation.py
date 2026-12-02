"""Recover validation predictions at previously selected recurrent checkpoints."""

import argparse
import concurrent.futures
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

YEARS = (2021, 2023, 2025)
SEEDS = (11, 29, 47)
HORIZONS = (1, 5, 22)
GZIP = {"method": "gzip", "compresslevel": 3, "mtime": 0}
DEV_ASSETS = ("wti", "gold", "copper")


def source_path(root, panel, kind):
    if panel == "development":
        files = {"forecasts": "all_forecasts.csv.gz", "fits": "all_fit_diagnostics.csv"}
        return root / "studies" / "wide" / files[kind]
    files = {"forecasts": "forecasts.csv.gz", "fits": "fits.csv"}
    return root / "breadth" / "wide" / "results" / files[kind]


def fit_asset(root, dest, asset, panel, year, seed):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sys.path[:0] = [
        str(root / "src"),
        str(root / "analyses/wide"),
        str(root / "breadth/model"),
    ]
    import model_run
    import wide_experiment
    import short_recurrent

    if panel == "development":
        sample = model_run.dataset(
            model_run.panel(root / "data/prices.csv"),
            model_run.panel(root / "data/aux_asof.csv"),
            asset,
            60,
            list(HORIZONS),
            20,
        )
    else:
        import breadth_fit

        sample, _ = breadth_fit.prepare(
            root, root / "breadth/data_external/prices.csv", asset
        )
    fit = pd.read_csv(source_path(root, panel, "fits")).rename(columns={"year": "fold"})
    fit = fit.loc[
        (fit.asset == asset) & (fit.fold == year) & (fit.seed == seed)
    ].set_index("model")
    origin = sample["price"][:, None]
    future = sample["y"] + origin
    positive = (origin[:, 0] > 0) & (future > 0).all(axis=1)
    train, valid, test = [m & positive for m in model_run.split_masks(sample, year, 6)]
    evaluate = valid | test
    log_change = np.full_like(future, np.nan)
    log_change[positive] = np.log(future[positive]) - np.log(origin[positive])
    scale = np.sqrt(np.mean(log_change[train] ** 2, axis=0))
    x, _ = model_run.standardize(sample["x"], train)
    y = torch.tensor(log_change / scale, dtype=torch.float32)
    dates = sample["dates"][evaluate]
    n = evaluate.sum()
    dated = pd.DataFrame(
        dict(
            asset=asset,
            fold=year,
            seed=seed,
            date=np.repeat(dates, 3),
            target_date=sample["ends"][evaluate].reshape(-1),
            horizon=np.tile(HORIZONS, n),
            split=np.repeat(np.where(valid[evaluate], "validation", "test"), 3),
            origin_price=np.repeat(origin[evaluate, 0], 3),
            actual_log=log_change[evaluate].reshape(-1),
            actual_native=sample["y"][evaluate].reshape(-1),
        )
    )
    for mode in ("direct", "teacher"):
        label = mode if panel == "development" or mode == "direct" else "slff"
        checkpoint = fit.loc[label]
        # Replaying through the archived validation minimum reproduces the exact
        # selected weights. Evaluating both partitions adds no training gradient.
        wide_experiment.MAX_EPOCHS = int(checkpoint.best_epoch)
        # Keep each original inference batch intact. Different batch sizes may
        # change the last bits of a CPU float32 LSTM prediction.
        architecture = short_recurrent.SourceArchitecture
        selected = []

        def capture_model(*args, **kwargs):
            model = architecture(*args, **kwargs)
            selected.append(model)
            return model

        with patch.object(short_recurrent, "SourceArchitecture", capture_model):
            test_pred, _, info, _ = wide_experiment.fit_mode(
                mode, x, y, (train, valid, test), seed, dest
            )
        with torch.no_grad():
            valid_pred = selected[0](x[valid]).numpy()
        pred = np.empty((n, len(HORIZONS)), dtype=test_pred.dtype)
        pred[valid[evaluate]] = valid_pred
        pred[test[evaluate]] = test_pred
        np.testing.assert_allclose(
            info["selected_validation_mse"],
            checkpoint.selected_validation_mse,
            rtol=1e-10,
            atol=1e-9,
        )
        if info["best_epoch"] != checkpoint.best_epoch:
            raise ValueError("Checkpoint mismatch")
        logs = pred * scale
        dated[mode + "_log"] = logs.reshape(-1)
        dated[mode + "_native"] = (origin[evaluate] * np.expm1(logs)).reshape(-1)
    final = dest / f"{panel}_{asset}_{year}_{seed}.csv.gz"
    temporary = final.with_suffix(".pending")
    dated.to_csv(temporary, index=False, compression=GZIP)
    temporary.replace(final)
    print(asset, year, seed, "epochs", fit.best_epoch.to_dict(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--parts", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--worker", nargs=4, metavar=("PANEL", "ASSET", "YEAR", "SEED"))
    args = p.parse_args()
    root = args.root.resolve()
    dest = args.parts.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if args.worker:
        pan, asset, year, seed = args.worker
        fit_asset(root, dest, asset, pan, int(year), int(seed))
        return
    ext = pd.read_csv(source_path(root, "transfer", "fits")).asset.unique()
    tasks = [
        (pan, asset, str(year), str(seed))
        for pan, assets in (("development", DEV_ASSETS), ("transfer", ext))
        for asset in assets
        for year in YEARS
        for seed in SEEDS
    ]
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )

    def launch(t):
        if (dest / ("_".join(t) + ".csv.gz")).is_file():
            return
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--root",
                str(root),
                "--parts",
                str(dest),
                "--worker",
                *t,
            ],
            env=env,
            check=True,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(launch, tasks))


if __name__ == "__main__":
    main()
