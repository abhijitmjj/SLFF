"""Create independently date-purged 2026 freeze and simple baseline forecasts."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = ("silver", "gasoline", "live_cattle", "brent", "cocoa", "coffee",
          "natural_gas", "heating_oil", "wheat", "corn", "soybeans", "sugar")
Q = np.array([1, 5, 22])
START = pd.Timestamp("2026-02-17")
END = pd.Timestamp("2026-10-23")


def calendar(close, asset):
    dx = close.diff()
    v20 = np.sqrt((dx*dx).rolling(20).mean()).replace(0,np.nan)
    v60 = np.sqrt((dx*dx).rolling(60).mean()).replace(0,np.nan)
    fields = pd.concat([dx / v20.shift(), close.diff(5)/v20, close.diff(20)/v20, v20/v60],axis=1)
    valid = pd.Series(np.isfinite(fields).all(axis=1),index=close.index).rolling(60).sum().eq(60)
    valid &= np.isfinite(v20)
    locs = np.flatnonzero(valid.to_numpy())
    locs = locs[locs+22 < len(close)]
    origins = close.index[locs]
    last = close.index[locs+22]
    masks = [
        ("train", (origins >= "2019-01-01") & (last <= "2024-12-31")),
        ("validation", (origins >= "2025-01-01") & (last <= "2025-12-31")),
        ("test", (origins >= START) & (last <= END)),
    ]
    pieces = []
    for split, mask in masks:
        loc = locs[mask]
        assert len(loc) >= (250 if split=="train" else 32)
        p = close.to_numpy()
        for h in Q:
            pieces.append(pd.DataFrame(dict(asset=asset, fold=2026, date=close.index[loc],
                                target_date=close.index[loc+h], horizon=h, origin_price=p[loc],
                                actual=p[loc+h]-p[loc], actual_price=p[loc+h], split=split)))
    return pd.concat(pieces,ignore_index=True).sort_values(["split","date","horizon"])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ["prices","bench_code","calendars","out"]:
        ap.add_argument("--"+k.replace("_","-"),required=True,type=Path)
    args=ap.parse_args()
    sys.path.insert(0,str(args.bench_code.resolve()))
    from benchmark_forecasts import benchmark_asset
    args.calendars.mkdir(exist_ok=True,parents=True)
    args.out.mkdir(exist_ok=True,parents=True)
    panel=pd.read_csv(args.prices,parse_dates=["date"],index_col="date").sort_index().loc["2007-01-01":END]
    assert set(panel)==set(ASSETS) and panel.index.is_unique
    data=[]
    for asset in ASSETS:
        close=panel[asset].dropna()
        rows=calendar(close,asset)
        rows.to_csv(args.calendars/f"eligible_{asset}.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
        benchmark_asset(close,rows,args.out,asset)
        for key,group in rows[rows.horizon==22].groupby("split"):
            data.append(dict(asset=asset,split=key,origins=len(group),first_origin=str(group.date.min().date()),
                             last_origin=str(group.date.max().date()),last_target=str(group.target_date.max().date())))
    pd.DataFrame(data).to_csv(args.calendars/"support.csv",index=False)
    record=dict(assets=list(ASSETS),prices_sha256=hashlib.sha256(args.prices.read_bytes()).hexdigest(),
                validation_end="2025-12-31",protected_first_origin=START.date().isoformat(),protected_last_target=END.date().isoformat())
    (args.calendars/"calendar_manifest.json").write_text(json.dumps(record,indent=2)+"\n")

if __name__=="__main__":
    main()
