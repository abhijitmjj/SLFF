"""Replay the paired primary bootstrap and all blend selections independently."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from independent_audit import ASSETS, KEY, FOCAL, Q, YEARS, check_close, read_forecasts

WEIGHTS=[0.,.1,.25,.5,.75,1.]
PRIMARY=["simple_selected","persistence","drift_train"]
METHODS=["slff",*PRIMARY,"direct"]


def join(model,bench,asset,name):
    neural=read_forecasts(model/f"{name}_{asset}.csv.gz")
    simple=read_forecasts(bench/f"{name}_{asset}.csv.gz")
    full=neural.merge(simple[KEY+["simple_selected","drift_train"]],on=KEY,
                      how="inner",validate="many_to_one")
    assert len(full)==len(neural)
    return full


def check_blends(args,asset):
    validation=join(args.model,args.bench,asset,"validation")
    test=join(args.model,args.bench,asset,"forecasts")
    output=read_forecasts(args.blend/f"forecasts_{asset}.csv.gz")
    wt=pd.read_csv(args.blend/f"weights_{asset}.csv").set_index(["fold","horizon","model"])
    assert len(wt)==len(YEARS)*len(Q)*len(FOCAL)
    test=test.merge(output[KEY+["seed",*["blend_"+m for m in FOCAL]]],on=KEY+["seed"],
                    how="left",validate="one_to_one")
    for (fold,horizon),group in validation.groupby(["fold","horizon"]):
        actual=group.actual.to_numpy()
        simple=group.simple_selected.to_numpy()
        target=test[(test.fold==fold)&(test.horizon==horizon)]
        for m in FOCAL:
            err=[]
            for w in WEIGHTS:
                f=(1.-w)*simple + w*group[m].to_numpy()
                err.append(np.mean((f-actual)**2))
            best=int(np.argmin(err))
            record=wt.loc[(fold,horizon,m)]
            assert record.weight==WEIGHTS[best]
            check_close(record.validation_mse,err[best],"validation blend error")
            check_close(target["blend_"+m],(1.-record.weight)*target.simple_selected + record.weight*target[m],
                        "issued validation-calibrated blend")
    daily=test[KEY].copy()
    daily[METHODS]=(test[METHODS].to_numpy()-test.actual.to_numpy()[:,None])**2
    return daily.groupby(KEY,as_index=False)[METHODS].mean()


def all_starts(values, length):
    # Each table indexed at i contains the sum for a circular block beginning at i.
    # This uses explicit cyclic shifts, independently of the production code's prefix sums.
    summed=np.zeros_like(values)
    for offset in range(length):
        summed+=np.roll(values,-offset,axis=0)
    return summed


def resample(daily, results, draws=9999, lengths=(22,44,66)):
    remaining=[]
    # Coordinate order may differ from the production score; a full balanced average is invariant.
    for length in lengths:
        rng=np.random.default_rng(9202601+length)
        simulated=np.zeros((draws,len(METHODS)-1))
        for year in YEARS:
            group=daily.loc[daily.fold==year]
            matrices=[group.pivot(index="date",columns=["asset","horizon"],values=m).sort_index() for m in METHODS]
            vals=np.stack([b.to_numpy() for b in matrices],axis=2)
            # Same dates and flags apply to all forecasts and refs. In the ratio of
            # the two mean losses, the common sampled cell/date count cancels.
            vals=np.nan_to_num(vals)
            n=len(vals)
            blocks,remainder=divmod(n,length)
            sums=all_starts(vals,length)
            partial=all_starts(vals,remainder) if remainder else None
            for start in range(0,draws,83):
                end=min(draws,start+83)
                z=rng.integers(0,n,size=(end-start,blocks+int(remainder>0)))
                total=sums[z[:,:blocks]].sum(axis=1)
                if remainder:
                    total+=partial[z[:,-1]]
                simulated[start:end] += (.5*np.log(total[:,:,0,None]/total[:,:,1:])).mean(axis=1)/len(YEARS)
        for j,ref in enumerate(METHODS[1:]):
            r=results[(results.scope=="all")&(results.focal=="slff")&(results.comparator==ref)&(results.L==length)]
            assert len(r)==1
            sample_gain=-100*np.expm1(simulated[:,j])
            interval = np.percentile(sample_gain,[2.5,97.5])
            # Production computes percentiles on the log-ratio scale before monotone
            # transformation. Linear interpolation and transformation need not commute.
            transformed=-100*np.expm1(np.quantile(simulated[:,j],[.975,.025]))
            record=r.iloc[0]
            check_close([record.ci_low_pct,record.ci_high_pct],transformed,"independent synchronized CI",atol=2e-8,rtol=2e-10)
            p=1+np.sum(abs(simulated[:,j]-record.log_ratio)>=abs(record.log_ratio))
            assert np.isclose(record.p2_centered,p/(draws+1),atol=1e-10)
            remaining.append(float(max(abs(transformed[0]-record.ci_low_pct),abs(transformed[1]-record.ci_high_pct))))
    return remaining


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ["model","bench","blend","stats","out"]:
        parser.add_argument("--"+key,required=True,type=Path)
    args=parser.parse_args()
    daily=pd.concat([check_blends(args,a) for a in ASSETS],ignore_index=True)
    residuals=resample(daily,pd.read_csv(args.stats/"aggregate_results.csv"))
    result=dict(independent_weight_selections=12*7*3*3,checked_origins_and_horizons=len(daily),
                intervals_and_centered_p_values=len(residuals),resamples_per_block_length=9999,
                block_lengths=[22,44,66],max_interval_endpoint_difference_percentage_points=max(residuals))
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"independent_bootstrap_blends.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
