"""Fit the fixed recurrent substitution and direct models on additional commodity histories."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

GZIP = {"method": "gzip", "compresslevel": 3, "mtime": 0}
YEARS = (2021, 2023, 2025)
SEEDS = (11, 29, 47)
HORIZONS = (1, 5, 22)
FILES = ("forecasts.csv.gz", "curves.csv", "fits.csv")


def writer(frame, path):
    compression = GZIP if path.suffix == ".gz" else None
    temporary = path.with_name(path.name + ".pending")
    frame.to_csv(temporary, index=False, compression=compression)
    temporary.replace(path)


def fit_pair(root, prices, directory, asset, year, seed):
    import torch
    from breadth_fit import prepare, sample_frame
    from model_run import split_masks, standardize
    from wide_experiment import fit_mode

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sample, _ = prepare(root, prices, asset)
    masks = split_masks(sample, year, 6)
    origin = sample["price"][:, None]
    future = origin + sample["y"]
    positive = (origin[:, 0] > 0) & (future > 0).all(axis=1)
    train, valid, test = [mask & positive for mask in masks]
    if any(mask.sum() < minimum for mask, minimum in zip((train, valid, test), (250, 32, 32))):
        raise ValueError(f"Insufficient eligible observations for {asset} {year}")
    log_change = np.full_like(future, np.nan)
    log_change[positive] = np.log(future[positive]) - np.log(origin[positive])
    scale = np.sqrt(np.mean(log_change[train] ** 2, axis=0))
    if not (np.isfinite(scale) & (scale > 0)).all():
        raise ValueError("Invalid training-only target RMS")
    x, usable = standardize(sample["x"], train)
    if not usable.all():
        raise ValueError(f"Unavailable feature for {asset} {year}")
    y = torch.tensor(log_change / scale, dtype=torch.float32)
    dated = sample_frame(asset, year, sample, test).assign(seed=seed, persistence=0.0)
    dated["actual_log"] = log_change[test].reshape(-1)
    dated["training_target_rms"] = np.tile(scale, int(test.sum()))
    curves, diagnostics = [], []
    initial = None
    for mode, label in (("direct", "direct"), ("teacher", "slff")):
        pred, init, info, history = fit_mode(mode, x, y, (train, valid, test), seed, directory)
        init = init * scale
        if initial is None:
            initial = init
        elif not np.array_equal(initial, init):
            raise ValueError("Initial forecasts differ across matched fits")
        log_predictions = pred * scale
        native = np.expm1(log_predictions) * origin[test]
        if not np.isfinite(native).all():
            raise ValueError(f"Non-finite forecast for {asset} {year} {seed}")
        dated[label] = native.reshape(-1)
        dated[label + "_log"] = log_predictions.reshape(-1)
        keys = dict(asset=asset, fold=year, seed=seed, model=label)
        info.update(keys, training_n=int(train.sum()), val_n=int(valid.sum()), test_n=int(test.sum()),
                    excluded_train=int((masks[0] & ~positive).sum()),
                    excluded_val=int((masks[1] & ~positive).sum()),
                    excluded_test=int((masks[2] & ~positive).sum()))
        diagnostics.append(info)
        curves.extend(dict(keys, epoch=e, training_mse=t, validation_mse=v) for e,t,v in history)
        print(asset, year, seed, mode, info["epochs_run"], info["best_epoch"], flush=True)
    dated["initial_log"] = initial.reshape(-1)
    for name, frame in zip(FILES, (dated, pd.DataFrame(curves), pd.DataFrame(diagnostics))):
        writer(frame, directory / f"{asset}_{year}_{seed}_{name}")


def combine(directory, tasks, inputs):
    combined = []
    for name in FILES:
        parts = [directory / f"{a}_{y}_{s}_{name}" for a, y, s in tasks]
        table = pd.concat((pd.read_csv(p) for p in parts), ignore_index=True)
        if name.startswith("forecast"):
            assert not table.duplicated(["asset","fold","seed","date","horizon"]).any()
        writer(table, directory.parent / name)
        combined.append([name, len(table)])
    stamps = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key,path in inputs.items()}
    (directory.parent/"wide_transfer_manifest.json").write_text(json.dumps(dict(files=combined, pairs=len(tasks), input_sha256=stamps), indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--prices", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compact-dir", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--assets", nargs="+")
    p.add_argument("--years", nargs="+", type=int, default=YEARS, choices=YEARS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--combine-only", action="store_true")
    args = p.parse_args()
    root, prices, out, compact = [path.resolve() for path in (args.root,args.prices,args.out,args.compact_dir)]
    pairs = out / "pairs"
    pairs.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(compact), str(root/"src"), str(root/"analyses/wide")]
    from breadth_fit import ASSETS
    assets = args.assets or ASSETS
    if set(assets) - set((*ASSETS, "wti")):
        raise ValueError("Unknown market")
    tasks = [(a,y,s) for s in args.seeds for y in args.years for a in assets]
    if args.worker:
        if len(tasks) != 1: raise ValueError("A worker fits one pair")
        fit_pair(root, prices, pairs, *tasks[0])
        return
    environ = dict(os.environ, OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",
                   VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    def launch(t):
        a,y,s=t
        if all((pairs/f"{a}_{y}_{s}_{suffix}").is_file() for suffix in FILES):
            return
        cmd = [sys.executable, str(Path(__file__).resolve()),"--root",str(root),"--prices",str(prices),
               "--out",str(out),"--compact-dir",str(compact),"--assets",a,"--years",str(y),"--seeds",str(s),"--worker"]
        subprocess.run(cmd,env=environ,check=True)
    if not args.combine_only:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(launch, tasks))
    combine(pairs, tasks, {"wide_runner":Path(__file__),"wide_optimization":root/"analyses/wide/wide_experiment.py",
                           "wide_architecture":root/"src/short_recurrent.py", "compact_panel":compact/"breadth_fit.py",
                           "external_prices":prices, "base_inputs":root/"src/model_run.py",
                           "anchor_prices":root/"data/prices.csv","macro":root/"data/aux_asof.csv"})


if __name__ == "__main__":
    main()
