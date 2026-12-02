"""Select a historical winner and subsequently test its frozen rule on the protected panel."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from calendar_bench import ASSETS, Q

KEY=["asset","fold","horizon","date","target_date"]
REFERENCES=["persistence","drift_train","drift_252","ar_ridge","simple_selected"]
CANDIDATES=["pool","online"]
INCUMBENTS=["slff","direct","aux1"]
POLICY="redesign_selection/POLICY.md"
POLICY_SHA="4332644f1abfb6ea02b8a049c85eaf9c33950978d08f69587c102db6681f54ff"
HIST_YEARS=list(range(2013,2026,2))


def digest(file):
    with file.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()


def checked_path(root,file):
    file=file.resolve()
    if not file.is_relative_to(root):
        raise ValueError(f"Expected a study-relative file: {file}")
    return file.relative_to(root).as_posix()


def listfiles(root,pattern):
    paths=sorted(root.glob(pattern))
    if not paths:
        raise FileNotFoundError(pattern)
    return paths


def load(paths,columns):
    data=pd.concat([pd.read_csv(p,usecols=columns,parse_dates=["date","target_date"]) for p in paths],
                   ignore_index=True)
    if not np.isfinite(data.select_dtypes("number")).all().all():
        raise ValueError("Nonfinite observation or forecast")
    return data


def candidate(root,pattern,column,display,extras=()):
    paths=listfiles(root,pattern)
    data=load(paths,[*KEY,"origin_price","actual","actual_price",column,*extras])
    data=data.rename(columns={column:display})
    if data.duplicated(KEY).any():
        raise ValueError(f"Multiple distinct forecasts for {display} on the same key")
    return data,paths


def join_deterministic(root,pool_pat,online_pat,bench_pat,holdout):
    pool,pfiles=candidate(root,pool_pat,"pooled","pool",["pooled_raw"] if holdout else [])
    online,ofiles=candidate(root,online_pat,"online_gated","online",["online_raw"] if holdout else [])
    files=listfiles(root,bench_pat)
    simple=load(files,[*KEY,"origin_price","actual","actual_price",*REFERENCES])
    years=[2026] if holdout else HIST_YEARS
    for name,data in [("bench",simple),("pool",pool),("online",online)]:
        if set(data.asset)!=set(ASSETS) or sorted(data.fold.unique().tolist())!=years:
            raise ValueError(f"Unexpected assets/years for {name}")
        if set(data.horizon)!=set(Q) or (data.target_date<=data.date).any() or (data.target_date.dt.year!=data.fold).any():
            raise ValueError(f"Date or horizon cutoff failure for {name}")
        if holdout and (data.date.min()<pd.Timestamp("2026-02-17") or data.target_date.max()>pd.Timestamp("2026-10-23")):
            raise ValueError(f"Protected dates out of bounds: {name}")
        if data.duplicated(KEY).any():
            raise ValueError(f"Duplicate rows: {name}")
    coverage=simple[KEY].merge(pool[KEY].assign(pool=1),on=KEY,how="outer")
    coverage=coverage.merge(online[KEY].assign(online=1),on=KEY,how="outer")
    known=simple[KEY].assign(expected=1)
    coverage=coverage.merge(known,on=KEY,how="left")
    if coverage.expected.isna().any():
        raise ValueError("Forecast supplied outside benchmark calendar")
    coverage["common"]=coverage[["expected","pool","online"]].notna().all(axis=1).astype(int)
    coverage=coverage.fillna(0).groupby(["asset","fold","horizon"])[["expected","pool","online","common"]].sum().reset_index()
    if len(coverage)!=len(ASSETS)*len(years)*len(Q) or coverage.common.eq(0).any():
        raise ValueError("Missing predeclared market-year-horizon")
    joined=simple
    for neural in (pool,online):
        joined=joined.merge(neural,on=KEY,how="inner",suffixes=("","_compare"),validate="one_to_one")
        for name in ["origin_price","actual","actual_price"]:
            np.testing.assert_allclose(joined[name],joined[name+"_compare"],rtol=3e-13,atol=8e-10)
            joined=joined.drop(columns=name+"_compare")
    return joined,coverage,[*pfiles,*ofiles,*files]


def history(args,root):
    if digest(root/POLICY)!=POLICY_SHA:
        raise RuntimeError("The original frozen architecture policy hash does not match")
    joined,coverage,files=join_deterministic(root,args.pool,args.online,args.benchmarks,False)
    loss=joined[["asset","fold","horizon"]].copy()
    for model in [*CANDIDATES,"persistence"]:
        loss[model]=(joined[model]-joined.actual)**2
    cell=loss.groupby(["asset","fold","horizon"])[[*CANDIDATES,"persistence"]].mean()
    if (cell<=0).any().any():
        raise ValueError("Undefined RMSE ratio")
    ratios={m:float(np.exp(.5*np.log(cell[m]/cell.persistence).mean())) for m in CANDIDATES}
    winner=min(CANDIDATES,key=lambda m:ratios[m])
    out=(root/args.out).resolve();out.mkdir(exist_ok=True,parents=True)
    coverage.to_csv(out/"historical_overlap.csv",index=False)
    result=cell.copy()
    for candidate_name in CANDIDATES:
        result[candidate_name+"_gain_pct"]=100*(1-np.sqrt(cell[candidate_name]/cell.persistence))
    result.to_csv(out/"historical_cell_scores.csv")
    freeze_inputs=[root/POLICY,root/"redesign_score/protected_protocol.md",
                   root/"redesign_score/compare_architectures.py",
                   out/"historical_cell_scores.csv",out/"historical_overlap.csv",*files]
    for pattern in args.freeze_input:
        freeze_inputs.extend(listfiles(root,pattern))
    checksum={checked_path(root,p):digest(p) for p in sorted(set(freeze_inputs)) if p.is_file()}
    record=dict(selected=winner,lower_ratio_is_better=True,ratio_vs_persistence=ratios,
                comparable_historical_horizon_origins=len(joined),cells=len(cell),folds=HIST_YEARS,
                archival_utc=datetime.now(timezone.utc).isoformat(),input_file_sha256=checksum)
    lock=out/"champion.json"
    if lock.exists():
        old=json.loads(lock.read_text())
        for key in ["selected","ratio_vs_persistence","input_file_sha256"]:
            if old[key]!=record[key]:
                raise ValueError("An existing champion ledger differs. Use a fresh reproduction directory.")
    else:
        lock.write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"selected":winner,"ratio_vs_persistence":ratios,"ledger_sha256":digest(lock)},indent=2))


def recorded_inputs(root,args):
    lock=root/args.ledger
    actual=digest(lock)
    if actual!=args.lock_hash:
        raise ValueError("Champion ledger hash differs from the released historical decision")
    desc=json.loads(lock.read_text())
    for name,expected in desc["input_file_sha256"].items():
        if digest(root/name)!=expected:
            raise ValueError(f"Frozen historical or configuration artifact changed: {name}")
    return desc,actual


def holdout(args,root):
    record,locked=recorded_inputs(root,args)
    chosen=record["selected"]
    joined,coverage,files=join_deterministic(root,args.pool,args.online,args.benchmarks,True)
    out=root/args.out
    out.mkdir(exist_ok=True,parents=True)
    coverage.to_csv(out/"protected_overlap.csv",index=False)
    methods=[*CANDIDATES,"pooled_raw","online_raw"]
    det_methods=[*methods,*REFERENCES]
    daily=joined[KEY].copy()
    for m in det_methods:
        daily[m]=(joined[m]-joined.actual)**2
    files_inc=listfiles(root,args.incumbent)
    incumbent=load(files_inc,[*KEY,"origin_price","actual","actual_price","seed",*INCUMBENTS])
    assert not incumbent.duplicated(KEY+["seed"]).any()
    inc=incumbent.merge(joined[KEY+["actual","origin_price"]],how="inner",on=KEY,suffixes=("","_ref"),validate="many_to_one")
    np.testing.assert_allclose(inc.actual,inc.actual_ref,rtol=3e-13,atol=8e-10)
    np.testing.assert_allclose(inc.origin_price,inc.origin_price_ref,rtol=3e-13,atol=8e-10)
    if not inc.groupby(KEY).seed.agg(lambda x: set(x)=={11,29,47}).all() or len(inc)!=3*len(joined):
        raise ValueError("Incomplete incumbent support on the frozen common test calendar")
    for name in INCUMBENTS:
        inc[name]=(inc[name]-inc.actual)**2
    daily=daily.merge(inc.groupby(KEY)[INCUMBENTS].mean().reset_index(),on=KEY,validate="one_to_one")
    sys.path.insert(0,str(root/"stats"))
    from score_expansion import fold_matrix,resampled_log_errors,row
    assets=sorted(ASSETS)
    models=[*det_methods,*INCUMBENTS]
    matrix,mask=fold_matrix(daily,2026,assets,models)
    counts=mask.sum(axis=0)
    mse=matrix.sum(axis=0)/counts[...,None]
    if (mse<=0).any():
        raise ValueError("Undefined within-cell RMSE ratio")
    ell=.5*np.log(mse)
    pairs=[]
    for name in [*methods,*INCUMBENTS]:
        baselines=[*REFERENCES,"slff","direct"]
        if name in CANDIDATES:
            baselines.append(CANDIDATES[1-CANDIDATES.index(name)])
        for ref in baselines:
            if name!=ref and (name,ref) not in pairs:
                pairs.append((name,ref))
    scores=[]; cells=[]; omissions=[]
    for name,ref in pairs:
        idx,jdx=models.index(name),models.index(ref)
        obs=ell[...,idx]-ell[...,jdx]
        for i,asset in enumerate(assets):
            omissions.append(dict(focal=name,comparator=ref,omitted=asset,
                                  gain_pct=float(-100*np.expm1(np.delete(obs,i,axis=0).mean()))))
            for j,q in enumerate(Q):
                cells.append(dict(focal=name,comparator=ref,asset=asset,horizon=q,dates=int(counts[i,j]),
                             focal_rmse=float(np.sqrt(mse[i,j,idx])),reference_rmse=float(np.sqrt(mse[i,j,jdx])),
                             gain_pct=float(-100*np.expm1(obs[i,j]))))
    for length in [10,22,44]:
        rng=np.random.default_rng(9202601+length)
        sampled=resampled_log_errors(matrix,mask,length,9999,rng)
        for name,ref in pairs:
            i,j=models.index(name),models.index(ref)
            obs=ell[...,i]-ell[...,j]
            sims=sampled[...,i]-sampled[...,j]
            parts=[("all","all",obs.mean(),sims.mean(axis=(1,2)))]
            for k,asset in enumerate(assets):
                parts.append(("asset",asset,obs[k].mean(),sims[:,k,:].mean(axis=1)))
            for k,h in enumerate(Q):
                parts.append(("horizon",h,obs[:,k].mean(),sims[:,:,k].mean(axis=1)))
            for scope,level,e,distribution in parts:
                scores.append(row(scope,level,name,ref,e,distribution,length,9999))
    tab=pd.DataFrame(scores);tab.to_csv(out/"protected_comparisons.csv",index=False)
    pd.DataFrame(cells).to_csv(out/"protected_cell_errors.csv",index=False)
    pd.DataFrame(omissions).to_csv(out/"protected_leave_one_market.csv",index=False)
    # A dimensionless forecast-size diagnostic is averaged across the same 36 cells.
    corr=[]
    for name in methods:
        for (asset,q),grp in joined.groupby(["asset","horizon"]):
            pred=grp[name].to_numpy()
            corr.append(dict(model=name,asset=asset,horizon=q,origins=len(grp),exact_zero_rate=float(np.mean(pred==0)),
                             rms_pct_realized=100*np.sqrt(np.mean(pred**2)/np.mean(grp.actual**2)),
                             mean_abs_pct_realized=100*np.mean(abs(pred))/np.mean(abs(grp.actual))))
    diagnostic=pd.DataFrame(corr);diagnostic.to_csv(out/"protected_correction_size.csv",index=False)
    decision=tab[(tab.scope=="all")&(tab.focal==chosen)&(tab.L==22)&tab.comparator.isin(["simple_selected","persistence","drift_train"])]
    assert len(decision)==3
    output=dict(champion=chosen,champion_manifest_sha256=locked,
                joint_gate_pass=bool((decision.ci_low_pct>0).all()),
                favorable_primary_references=int((decision.ci_low_pct>0).sum()),
                n_cells=len(assets)*len(Q),marked_market_horizon_origins=len(joined),
                unique_union_origin_dates=int(daily.date.nunique()),min_origins=int(counts.min()),max_origins=int(counts.max()),
                source_hashes={checked_path(root,p):digest(p) for p in sorted(set(files+files_inc))})
    (out/"protected_decision.json").write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
    print(decision[["focal","comparator","gain_pct","ci_low_pct","ci_high_pct"]].to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True,help="Root of additional-market analyses; all patterns are relative")
    sub=p.add_subparsers(dest="mode",required=True)
    choose=sub.add_parser("select")
    choose.add_argument("--pool",default="redesign_pool/results/forecasts_*.csv.gz")
    choose.add_argument("--online",default="redesign_online/history/forecasts.csv.gz")
    choose.add_argument("--benchmarks",default="bench/results/forecasts_*.csv.gz")
    choose.add_argument("--out",default="redesign_selection/results")
    choose.add_argument("--freeze-input",action="append",default=[],help="Historical tuning/configuration filename or glob")
    test=sub.add_parser("protected")
    test.add_argument("--pool",default="redesign_pool/protected/forecasts_*.csv.gz")
    test.add_argument("--online",default="redesign_online/protected/forecasts.csv.gz")
    test.add_argument("--benchmarks",default="redesign_score/benchmarks/forecasts_*.csv.gz")
    test.add_argument("--incumbent",default="redesign_incumbent/results/forecasts_*.csv.gz")
    test.add_argument("--out",default="redesign_score/protected_results")
    test.add_argument("--ledger",default="redesign_selection/results/champion.json")
    test.add_argument("--lock-hash",required=True,help="SHA256 of the frozen champion ledger")
    args=p.parse_args();root=args.root.resolve()
    if args.mode=="select":
        history(args,root)
    else:
        holdout(args,root)

if __name__=="__main__":
    main()
