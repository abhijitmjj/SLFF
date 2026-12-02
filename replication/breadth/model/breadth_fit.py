"""Run the fixed compact forecasting rules on external daily commodity histories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ASSETS = (
    "silver", "gasoline", "live_cattle", "brent", "cocoa", "coffee",
    "natural_gas", "heating_oil", "wheat", "corn", "soybeans", "sugar",
)
YEARS = tuple(range(2013, 2026, 2))
SEEDS = (11, 29, 47)
HORIZONS = (1, 5, 22)
MINIMUM_ROWS = (250, 32, 32)
CONFIG = SimpleNamespace(
    patch=5, width=16, latent=16, lr=.002, epochs=12, batch=256,
    lam=.04, mu=.1, steps=10, beta=1., encoder_l1=.005, patience=3,
)
GZIP = {"method": "gzip", "compresslevel": 3, "mtime": 0}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root, prices_path, asset):
    """All models see the original WTI channel order, with the new own-price history."""
    import model_run as m

    core = m.panel(root / "data/prices.csv")
    new = core if asset == "wti" else m.panel(prices_path)
    # Exact common study window; the source snapshot extends beyond the historical test.
    own = new.loc["2007-01-01":"2025-12-31", asset].dropna().rename(asset)
    anchors = core.loc["2007-01-01":"2025-12-31", ["copper", "gold"]]
    panel = pd.concat([own, anchors], axis=1).sort_index()
    auxiliary = m.panel(root / "data/aux_asof.csv")
    data = m.dataset(panel, auxiliary, asset, 60, list(HORIZONS), 20)
    if len(data["features"]) != 10 or data["features"][4:6] != ["lagged_copper", "lagged_gold"]:
        raise ValueError(f"Unexpected feature layout for {asset}: {data['features']}")
    return data, {
        "asset": asset,
        "source_observations_in_2007_2025": len(own),
        "source_first": str(own.index.min().date()), "source_last": str(own.index.max().date()),
        "features": data["features"], "folds": [],
    }


def sample_frame(asset, year, data, mask):
    """Keep one row for each complete horizon at each admissible forecast origin."""
    n = int(mask.sum())
    dates = data["dates"][mask]
    prices = np.repeat(data["price"][mask], len(HORIZONS))
    actual = data["y"][mask].reshape(-1)
    return pd.DataFrame({
        "asset": asset, "fold": year, "date": np.repeat(dates, len(HORIZONS)),
        "target_date": data["ends"][mask].reshape(-1), "horizon": np.tile(HORIZONS, n),
        "origin_price": prices, "actual": actual, "actual_price": prices + actual,
    })


def fit_networks(x, y, masks, data, seed, records):
    import aux_fit
    import model_run as m

    tr, va, te = masks
    forecasts = {}
    validation = {}
    fits = []
    for method in ("slff", "direct", "aux1"):
        if method == "aux1":
            model, epoch, loss, _ = aux_fit.train(m, x, y, tr, va, seed, 1., False)
            info = {"epoch": epoch, "val_normalized_mse": loss,
                    "parameters": sum(param.numel() for param in model.parameters())}
        else:
            original = "direct_sparse" if method == "direct" else method
            model, info = m.train_network(original, x, y, tr, va, CONFIG, seed)
        model.eval()
        with torch.no_grad():
            pred = model(x[te]).numpy() * data["scales"][te]
            vpred = model(x[va]).numpy() * data["scales"][va]
        if not np.isfinite(pred).all() or not np.isfinite(vpred).all():
            raise ValueError(f"Non-finite estimates for {method}, seed {seed}")
        forecasts[method] = pred.reshape(-1)
        validation[method] = vpred.reshape(-1)
        fits.append({**records, "seed": seed, "method": method, **info})
    return forecasts, validation, fits


def output_table(frames, out):
    frame = pd.concat(frames, ignore_index=True)
    # Move a complete compressed file into place to permit readers to poll safely.
    tmp = out.with_name(out.name + ".inprogress")
    frame.to_csv(tmp, index=False, compression=GZIP)
    tmp.replace(out)


def worker(root, prices_path, out, asset, years, seeds, stage):
    sys.path[:0] = [str(root / "src"), str(root / "analyses/aux")]
    import model_run as m

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data, audit = prepare(root, prices_path, asset)
    y = torch.tensor(data["ys"])
    eligible_frames, pred_frames, valid_frames, fit_rows = [], [], [], []
    for year in years:
        masks = m.split_masks(data, year, 6)
        counts = tuple(int(mask.sum()) for mask in masks)
        eligible = all(n >= threshold for n, threshold in zip(counts, MINIMUM_ROWS))
        fold = {"year": year, "eligible": eligible}
        for split, mask, n in zip(("train", "validation", "test"), masks, counts):
            frame = sample_frame(asset, year, data, mask)
            fold[split] = {"n_origins": n}
            if n:
                fold[split].update({"first_origin": str(frame.date.min().date()),
                                    "last_origin": str(frame.date.max().date()),
                                    "last_outcome": str(frame.target_date.max().date())})
            if eligible and stage == "calendar":
                eligible_frames.append(frame.assign(split=split))
        audit["folds"].append(fold)
        if not eligible or stage == "calendar":
            continue
        tr, va, te = masks
        x, usable = m.standardize(data["x"], tr)
        fold["usable_features"] = [name for name, ok in zip(data["features"], usable) if ok]
        meta = dict(asset=asset, fold=year, train_n=counts[0], val_n=counts[1], test_n=counts[2])
        test = sample_frame(asset, year, data, te)
        val = sample_frame(asset, year, data, va)
        for seed in seeds:
            pred, vpred, rows = fit_networks(x, y, masks, data, seed, meta)
            pred_frames.append(test.assign(seed=seed, persistence=0., **pred))
            valid_frames.append(val.assign(seed=seed, persistence=0., **vpred))
            fit_rows.extend(rows)
        print(asset, year, "trained", counts, flush=True)
    if stage == "calendar" and eligible_frames:
        output_table(eligible_frames, out / f"eligible_{asset}.csv.gz")
    if stage == "fit" and pred_frames:
        output_table(pred_frames, out / f"forecasts_{asset}.csv.gz")
        output_table(valid_frames, out / f"validation_{asset}.csv.gz")
        pd.DataFrame(fit_rows).to_csv(out / f"fit_{asset}.csv", index=False)
    (out / f"{stage}_audit_{asset}.json").write_text(json.dumps(audit, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Root of the public replication package")
    parser.add_argument("--prices", required=True, type=Path, help="Wide date-identified external price file")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage", choices=["calendar", "fit"], required=True)
    parser.add_argument("--assets", nargs="+", choices=(*ASSETS, "wti"), default=ASSETS)
    parser.add_argument("--years", nargs="+", type=int, choices=YEARS, default=YEARS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root, prices, out = args.root.resolve(), args.prices.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.worker:
        if len(args.assets) != 1:
            raise ValueError("A worker handles one market")
        worker(root, prices, out, args.assets[0], args.years, args.seeds, args.stage)
        return
    if args.jobs < 1 or len(set(args.assets)) != len(args.assets):
        raise ValueError("Require a positive job count and unique markets")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    def run(asset):
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--root", str(root),
               "--prices", str(prices), "--out", str(out), "--stage", args.stage,
               "--assets", asset, "--years", *map(str, args.years), "--seeds", *map(str, args.seeds)]
        subprocess.run(cmd, check=True, env=env)
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        list(executor.map(run, args.assets))
    inputs = {"core_prices": root / "data/prices.csv", "features": root / "data/aux_asof.csv",
              "external_prices": prices, "core_model": root / "src/model_run.py",
              "auxiliary_rule": root / "analyses/aux/aux_fit.py", "runner": Path(__file__)}
    manifest = {
        "stage": args.stage, "assets": list(args.assets), "years": list(args.years), "seeds": list(args.seeds),
        "horizons": HORIZONS, "min_origins_train_validation_test": MINIMUM_ROWS,
        "torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__,
        "sha256": {key: sha256(path) for key, path in inputs.items()}, "training": vars(CONFIG),
    }
    (out / f"{args.stage}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
