"""Issue the frozen compact rules on the additional-market 2026 panel without scoring."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch


def run(prices, root, output, asset, compact_dir):
    sys.path[:0] = [str(compact_dir), str(root / "src"), str(root / "analyses/aux")]
    from breadth_fit import HORIZONS, SEEDS, fit_networks, output_table, sample_frame
    import model_run as model

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    own = model.panel(prices).loc["2007-01-01":"2026-10-23", asset].dropna().rename(asset)
    cross = model.panel(root/"data/prices_to_2026_10.csv").loc["2007-01-01":"2026-10-23", ["copper","gold"]]
    macro = model.panel(root/"data/aux_asof.csv")
    data = model.dataset(pd.concat([own, cross], axis=1).sort_index(), macro, asset, 60, list(HORIZONS), 20)
    train, valid, test = model.split_masks(data, 2026, 6)
    test &= data["dates"] >= np.datetime64("2026-02-17")
    test &= data["ends"][:, -1] <= np.datetime64("2026-10-23")
    masks = (train, valid, test)
    counts = [int(mask.sum()) for mask in masks]
    if any(n < minimum for n, minimum in zip(counts, (250, 32, 32))):
        raise ValueError(f"Insufficient eligible support for {asset}: {counts}")
    base = [sample_frame(asset, 2026, data, mask) for mask in masks]
    output_table([t.assign(split=name) for name, t in zip(("train", "validation", "test"), base)],
                 output / f"eligible_{asset}.csv.gz")
    x, included = model.standardize(data["x"], train)
    ys = torch.tensor(data["ys"])
    meta = dict(asset=asset,fold=2026,train_n=counts[0],val_n=counts[1],test_n=counts[2])
    forecasts, validation, fitting = [], [], []
    for seed in SEEDS:
        issued, val, rows = fit_networks(x, ys, masks, data, seed, meta)
        forecasts.append(base[2].assign(seed=seed,persistence=0.,**issued))
        validation.append(base[1].assign(seed=seed,persistence=0.,**val))
        fitting.extend(rows)
    output_table(forecasts, output / f"forecasts_{asset}.csv.gz")
    output_table(validation, output / f"validation_{asset}.csv.gz")
    pd.DataFrame(fitting).to_csv(output / f"fit_{asset}.csv", index=False)
    audit = {"asset":asset,"origin_counts_train_valid_test":counts,
             "window_ends":[str(t.target_date.max().date()) for t in base],
             "first_origins":[str(t.date.min().date()) for t in base],
             "features":list(np.array(data["features"])[included])}
    (output / f"support_{asset}.json").write_text(json.dumps(audit,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","compact-dir","prices","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--asset",help="Run a single market")
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    root, compact, prices, out = [p.resolve() for p in (args.root,args.compact_dir,args.prices,args.out)]
    out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(compact))
    from breadth_fit import ASSETS, CONFIG, SEEDS
    if args.asset:
        if args.asset not in ASSETS:
            raise ValueError("Unsupported additional market")
        run(prices,root,out,args.asset,compact)
        return
    env = dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
    def submit(asset):
        subprocess.run([sys.executable,str(Path(__file__).resolve()),"--asset",asset,"--root",str(root),
                        "--compact-dir",str(compact),"--prices",str(prices),"--out",str(out)],
                       env=env,check=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(submit,ASSETS))
    inputs = {"incumbent":Path(__file__), "historical_runner":compact/"breadth_fit.py",
              "neural":root/"src/model_run.py","auxiliary":root/"analyses/aux/aux_fit.py",
              "external_prices":prices,"macro":root/"data/aux_asof.csv",
              "cross_prices":root/"data/prices_to_2026_10.csv"}
    manifest={"assets":list(ASSETS),"seeds":list(SEEDS),"horizons":[1,5,22],"year":2026,
              "training_years":[2019,2024],"validation_year":2025,
              "first_permitted_test_origin":"2026-02-17","last_permitted_outcome":"2026-10-23",
              "configuration":vars(CONFIG),"sha256":{k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in inputs.items()}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    main()
