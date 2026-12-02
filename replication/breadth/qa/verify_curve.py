"""Trace every scored curve-study target to a dated source quote and contract identifier."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--curve",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args()
    forecasts=pd.read_csv(args.curve/"results/dated.csv.gz",parse_dates=["date","target_date"])
    reports=[]
    for asset,g in forecasts.groupby("asset"):
        raw=pd.read_csv(args.curve/f"data/raw/{asset}.csv.gz",parse_dates=["DATETIME"])
        rr=raw[(raw.DATETIME.dt.weekday<5)&raw.PRICE.notna()&raw.PRICE_CONTRACT.notna()].copy()
        rr["day"]=rr.DATETIME.dt.normalize()
        daily=rr.sort_values("DATETIME",kind="stable").drop_duplicates("day",keep="last").set_index("day")
        active_contract=daily.PRICE_CONTRACT.to_numpy();active_price=daily.PRICE.to_numpy()
        pos=daily.index.get_indexer(g.date)
        h=g.horizon.to_numpy()
        due=pos+h
        np.testing.assert_array_equal(daily.index[due].to_numpy(),g.target_date.to_numpy())
        np.testing.assert_array_equal(active_contract[pos],g.start_contract.to_numpy())
        np.testing.assert_array_equal(active_contract[due],g.end_active_contract.to_numpy())
        origin=active_price[pos]
        true_mark=active_price[due].copy()
        expected_start=active_contract[pos]
        held=g.target.eq("fixed_contract").to_numpy()
        taken=np.zeros(len(g),dtype=bool)
        for name in ("PRICE","CARRY","FORWARD"):
            matches=daily[name+"_CONTRACT"].to_numpy()[due]==expected_start
            quote=daily[name].to_numpy()[due]
            select=held&(~taken)&matches&np.isfinite(quote)
            true_mark[select]=quote[select];taken|=select
        assert taken[held].all()
        np.testing.assert_allclose(true_mark-origin,g.actual.to_numpy(),rtol=1e-11,atol=2e-8)
        ccount=np.cumsum(np.r_[0,active_contract[1:]!=active_contract[:-1]])
        np.testing.assert_array_equal(ccount[due]!=ccount[pos],g.switched.to_numpy())
        assert (g.date.dt.year==g.year).all() and (g.target_date.dt.year==g.year).all()
        reports.append(dict(asset=asset,rows=len(g),fixed_contract_rows=int(held.sum())))
    table=pd.read_csv(args.curve/"results/aggregate.csv")
    diffs=[]
    for target,sub in forecasts.groupby("target"):
        error=sub[["year","asset","horizon"]].copy()
        for m in ["curve","persistence","simple_selected","drift","ar","physical_carry"]:
            error[m]=(sub[m]-sub.actual)**2
        s=error.groupby(["year","asset","horizon"]).mean()
        primary=table[(table.target==target)&(table.block==22)]
        for row in primary.itertuples():
            pct=-100*np.expm1(.5*np.log(s[row.model]/s[row.comparator]).mean())
            diffs.append(abs(row.gain_pct-pct))
    assert max(diffs)<1e-8
    roll=pd.read_csv(args.curve/"results/dated_roll_controls.csv.gz",parse_dates=["date","target_date"])
    f=forecasts[forecasts.target=="active_quote"]
    paired=roll.merge(f,on=["asset","date","target_date","horizon","year"],suffixes=("_r","_f"),validate="one_to_one")
    assert len(paired)==len(roll)==len(f)
    for m in ("actual","curve","simple_selected","switched"):
        np.testing.assert_allclose(paired[m+"_r"],paired[m+"_f"])
    np.testing.assert_allclose(paired.jump_unit,paired.jump)
    table=pd.read_csv(args.curve/"results/roll_control_scores.csv")
    simple=roll[["year","asset","horizon"]].copy()
    for m in ["curve","simple_selected","persistence","jump_only","simple_plus_jump","jump_unit","slope_only","roll_selected"]:
        simple[m]=(roll[m]-roll.actual)**2
    err=simple.groupby(["year","asset","horizon"]).mean()
    for row in table[table.block==22].itertuples():
        gain=-100*np.expm1(.5*np.log(err[row.model]/err[row.comparator]).mean())
        diffs.append(abs(gain-row.gain_pct))
    assert max(diffs)<1e-8
    rec=dict(quote_markets=len(reports),active_target_rows=len(f),fixed_target_rows=int(forecasts.target.eq("fixed_contract").sum()),
             aggregate_scores_checked=len(diffs),largest_absolute_difference_percentage_points=max(diffs),
             all_targets_traced_to_role_ordered_contract_quote=True,all_path_switch_flags_reproduced=True)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"curve_source_target_check.json").write_text(json.dumps(rec,indent=2)+"\n")
    print(json.dumps(rec,indent=2))
if __name__=="__main__":
    main()
