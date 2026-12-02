"""Reconstruct every protected reference and independently check the champion's conditional inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from independent_audit import ASSETS,KEY,Q,SEEDS,eligible_positions,history_masks,read_forecasts,check_bench,check_close,audit_calendar
from verify_inference import all_starts

LABELS=["pool","persistence","drift_train","simple_selected","slff","direct","online"]
KEYS=["asset","fold","horizon","date","target_date"]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args();base=args.root
    protected=base/"redesign_score/protected_results";dec=json.loads((protected/"protected_decision.json").read_text())
    ledger=(base/"redesign_selection/results/champion.json")
    assert hashlib.sha256(ledger.read_bytes()).hexdigest()==dec["champion_manifest_sha256"]
    locked=json.loads(ledger.read_text())
    for filename,dig in locked["input_file_sha256"].items():
        assert hashlib.sha256((base/filename).read_bytes()).hexdigest()==dig
    # Compute historical challenger rankings directly from archived dated files, ignoring selector outputs.
    ph=pd.concat([read_forecasts(base/f"redesign_pool/results/forecasts_{m}.csv.gz") for m in ASSETS])
    oh=read_forecasts(base/"redesign_online/history/forecasts.csv.gz")
    h=ph.merge(oh[KEY+["online_gated"]],on=KEY,validate="one_to_one")
    l=h[["asset","horizon","fold"]].copy()
    for method in ["pooled","online_gated","persistence"]:
        l[method]=(h[method]-h.actual)**2
    cells=l.groupby(["asset","horizon","fold"]).mean()
    assert (cells.shape[0],len(h))==(252,57825)
    ratios={k:float(np.exp(.5*(np.log(cells[m]/cells.persistence)).mean())) for k,m in [("pool","pooled"),("online","online_gated")]}
    for k in ratios:
        check_close(ratios[k],locked["ratio_vs_persistence"][k],"historical RMSE ratio")
    assert min(ratios,key=ratios.get)==locked["selected"]==dec["champion"]

    panel=pd.read_csv(base/"data_external/prices.csv",parse_dates=["date"],index_col="date").loc["2007":"2026-10-23"]
    on=read_forecasts(base/"redesign_online/protected/forecasts.csv.gz")
    accum=[];pcount=0;scount=0;acount=0
    for asset in ASSETS:
        price=panel[asset].dropna()
        history=history_masks(price,eligible_positions(price),2026)
        history["test"]=history["test"][price.index[history["test"]]>=pd.Timestamp("2026-02-17")]
        rows=read_forecasts(base/f"redesign_score/results/eligible_{asset}.csv.gz")
        audit_calendar(rows,price,history,2026)
        selection=pd.read_csv(base/f"redesign_score/benchmarks/selection_{asset}.csv")
        b=read_forecasts(base/f"redesign_score/benchmarks/forecasts_{asset}.csv.gz")
        pool=read_forecasts(base/f"redesign_pool/protected/forecasts_{asset}.csv.gz")
        nc=read_forecasts(base/f"redesign_incumbent/results/forecasts_{asset}.csv.gz")
        o=on[on.asset.eq(asset)]
        assert len(o)==len(pool)==len(b)
        for q in Q:
            check_bench(price,history,2026,q,b[b.horizon==q].sort_values("date"),selection[selection.horizon==q].iloc[0])
            scount+=1
        im=nc[KEY].copy()
        for model in ["slff","direct"]:
            im[model]=(nc[model]-nc.actual)**2
        assert nc.groupby(KEY).seed.agg(lambda x:set(x)==SEEDS).all()
        im=im.groupby(KEY,as_index=False).mean()
        j=b.merge(pool[KEY+["pooled","actual","origin_price"]],on=KEY,validate="one_to_one",suffixes=("","_pool"))
        j=j.merge(o[KEY+["online_gated","actual","origin_price"]],on=KEY,validate="one_to_one",suffixes=("","_online"))
        for col in ["origin_price","actual"]:
            check_close(j[col],j[col+"_pool"],"pool date & outcome")
            check_close(j[col],j[col+"_online"],"online date & outcome")
        assert len(j)==len(history["test"])*3
        loss=j[KEY].copy();j=j.rename(columns={"pooled":"pool","online_gated":"online"})
        for m in ["pool","online","drift_train","simple_selected","persistence"]:
            loss[m]=(j[m]-j.actual)**2
        loss=loss.merge(im,on=KEY,validate="one_to_one")
        assert len(loss)==len(j)
        pcount+=len(loss);acount+=len(j[j.pool==0])
        accum.append(loss)
    score=pd.read_csv(protected/"protected_comparisons.csv")
    observations=pd.concat(accum,ignore_index=True)
    panels=[observations.pivot(index="date",columns=["asset","horizon"],values=k).sort_index() for k in LABELS]
    arrays=np.stack([f.to_numpy() for f in panels],axis=2)
    assert np.isfinite(arrays).all()
    n=len(arrays);maxdiff=0.
    for length in [10,22,44]:
        rng=np.random.default_rng(9202601+length)
        whole,remainder=divmod(n,length)
        unit=all_starts(arrays,length)
        last=all_starts(arrays,remainder)
        boot=np.empty((9999,len(LABELS)-1))
        for si in range(0,len(boot),64):
            ei=min(si+64,len(boot))
            starts=rng.integers(n,size=(ei-si,whole+int(bool(remainder))))
            sums=unit[starts[:,:whole]].sum(axis=1)
            if remainder:
                sums+=last[starts[:,-1]]
            boot[si:ei]=np.mean(.5*np.log(sums[:,:,0,None]/sums[:,:,1:]),axis=1)
        for j,ref in enumerate(LABELS[1:]):
            r=score[(score.scope=="all")&(score.L==length)&(score.focal=="pool")&(score.comparator==ref)].iloc[0]
            x=.5*np.log(arrays[:,:,0].mean(axis=0)/arrays[:,:,j+1].mean(axis=0)).mean()
            interval=-100*np.expm1(np.quantile(boot[:,j],[.975,.025]))
            dif=np.max(abs(np.r_[interval[0]-r.ci_low_pct,interval[1]-r.ci_high_pct,-100*np.expm1(x)-r.gain_pct]))
            assert dif<2e-10
            maxdiff=max(dif,maxdiff)
    record=dict(frozen_historical_winner=locked["selected"],protected_calendars_recreated=len(ASSETS),
                protected_simple_rules_checked=scount,common_observed_dates=n,protected_horizon_origins=pcount,
                incumbent_seed_rows=3*pcount,champion_exact_no_change_outputs=acount,bootstrap_intervals_checked=18,
                percentile_ci_max_difference_percentage_points=float(maxdiff))
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"protected_independent_checks.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2))
if __name__=="__main__":
    main()
