"""Check the complete recurrent panel's log transforms, cutoffs, validation choices, and errors."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from independent_audit import ASSETS,Q,SEEDS,KEY,SIMPLE,check_close,read_forecasts,eligible_positions,history_masks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ["prices","wide","bench","stats","out"]:
        parser.add_argument("--"+key,required=True,type=Path)
    args=parser.parse_args()
    prices=pd.read_csv(args.prices,parse_dates=["date"],index_col="date").loc["2007":"2025"]
    neural=read_forecasts(args.wide/"forecasts.csv.gz")
    fits=pd.read_csv(args.wide/"fits.csv")
    curves=pd.read_csv(args.wide/"curves.csv")
    official=pd.read_csv(args.stats/"aggregate_results.csv")
    assert not neural.duplicated(KEY+["seed"]).any()
    assert len(fits)==216 and not fits.duplicated(["asset","fold","seed","model"]).any()
    measures=[]
    logs=0
    min_epoch,max_epoch=1000,0
    for asset in ASSETS:
        s=prices[asset].dropna()
        p=s.to_numpy()
        loc=eligible_positions(s)
        prediction=neural[neural.asset==asset]
        bench=read_forecasts(args.bench/f"forecasts_{asset}.csv.gz")
        for yr in (2021,2023,2025):
            masks=history_masks(s,loc,yr)
            idx={}
            for name,positions in masks.items():
                positive=(p[positions]>0)&(p[positions[:,None]+np.array(Q)]>0).all(axis=1)
                idx[name]=positions[positive]
            # Express the exact training-only scale separately from the published code.
            cumulative=np.log(p[idx["train"][:,None]+np.array(Q)])-np.log(p[idx["train"],None])
            scale=np.sqrt(np.mean(cumulative**2,axis=0))
            for j,h in enumerate(Q):
                block=prediction[(prediction.fold==yr)&(prediction.horizon==h)].sort_values(["seed","date"])
                assert set(block.seed)==SEEDS
                te=idx["test"]
                for seed,group in block.groupby("seed"):
                    assert group.date.to_list()==list(s.index[te])
                    assert group.target_date.to_list()==list(s.index[te+h])
                check_close(block.training_target_rms,scale[j],"training-only log scale")
                check_close(block.actual_price,p[np.tile(te+h,3)],"recurrent target")
                check_close(block.actual,p[np.tile(te+h,3)]-p[np.tile(te,3)],"recurrent native target")
                check_close(block.actual_log,np.log1p(block.actual/block.origin_price),"recurrent log target")
                for m in ["slff","direct"]:
                    check_close(np.expm1(block[m+"_log"])*block.origin_price,block[m],
                                "log-change to native price change")
                logs+=len(block)
            for row in fits.query("asset==@asset and fold==@yr").itertuples():
                assert (row.training_n,row.val_n,row.test_n)==tuple(len(idx[k]) for k in ["train","validation","test"])
                assert row.parameters==421075
                sample=curves.query("asset==@asset and fold==@yr and seed==@row.seed and model==@row.model").sort_values("epoch")
                assert list(sample.epoch)==list(range(0,row.epochs_run+1))
                assert 12<=row.epochs_run<=36
                min_epoch=min(min_epoch,row.epochs_run);max_epoch=max(max_epoch,row.epochs_run)
                best=sample[sample.epoch>0].sort_values(["validation_mse","epoch"]).iloc[0]
                assert best.epoch==row.best_epoch and np.isclose(best.validation_mse,row.selected_validation_mse)
        x=prediction.merge(bench[KEY+[*SIMPLE[1:],"simple_selected"]],on=KEY,validate="many_to_one")
        assert len(x)==len(prediction)
        methods=["slff","direct",*SIMPLE,"simple_selected"]
        x[methods]=(x[methods].to_numpy()-x.actual.to_numpy()[:,None])**2
        c=x.groupby(["asset","fold","horizon"])[methods].mean().reset_index()
        measures.append(c)
    cells=pd.concat(measures,ignore_index=True)
    assert len(cells)==108
    primary=official[official.scope.eq("all")&official.L.eq(22)]
    deviations=[]
    for row in primary.itertuples():
        error_ratio=np.exp(.5*np.mean(np.log(cells[row.focal]/cells[row.comparator])))
        diff=abs((1-error_ratio)*100-row.gain_pct)
        assert diff<1e-8
        deviations.append(float(diff))
    result=dict(matched_seeds=sorted(SEEDS),curves_and_fits=len(fits),cells=len(cells),
                dated_seed_forecasts=logs,min_epochs=min_epoch,max_epochs=max_epoch,
                all_issued_log_native_conversions_match=True,
                training_only_target_scales_match=True,
                extrema_recurrent_aggregate_difference_percentage_points=max(deviations))
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"wide_all_checks.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
