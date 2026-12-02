"""Recompute daily-seed-averaged metrics, block inference, latent checks, and figures."""
from pathlib import Path
import argparse
import os
import zlib

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "slff_mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KEY = ["asset", "horizon", "fold", "date"]
PRED_REQUIRED = KEY + ["model", "seed", "actual", "prediction"]


def stable_rng(label):
    return np.random.default_rng(zlib.crc32(str(label).encode()) + 91072026)


def read_scores(path):
    p = pd.read_csv(path, parse_dates=["date"]) if isinstance(path, (str, Path)) else path.copy()
    if set(PRED_REQUIRED).difference(p):
        raise ValueError(f"Missing fields: {set(PRED_REQUIRED).difference(p)}")
    if "split" in p:
        p = p[p.split.str.lower().eq("test")].copy()
    if p.duplicated(KEY + ["model", "seed"]).any():
        raise ValueError("duplicate seed-model forecasts at one origin")
    if not np.isfinite(p[["actual", "prediction"]].to_numpy()).all():
        raise ValueError("non-finite outcome or forecast")
    if (p.groupby(KEY).actual.max() - p.groupby(KEY).actual.min()).abs().max() > 1e-10:
        raise ValueError("models disagree on realized outcome")
    e = p.prediction - p.actual
    p["sq"] = e**2
    p["absolute"] = np.abs(e)
    called = p.prediction.ne(0)
    moved = p.actual.ne(0)
    p["up_hit"] = np.where(p.actual.gt(0),p.prediction.gt(0),np.nan)
    p["down_hit"] = np.where(p.actual.lt(0),p.prediction.lt(0),np.nan)
    p["hit_all"] = np.where(moved & called, np.sign(p.actual).eq(np.sign(p.prediction)), 0.)
    p["coverage"] = called.astype(float)
    p["actual_move"] = moved.astype(float)
    out = p.groupby(KEY + ["model"], as_index=False, sort=False).agg(
        sq=("sq", "mean"), absolute=("absolute", "mean"), prediction=("prediction","mean"),
        actual=("actual","first"), hit_all=("hit_all","mean"),
        coverage=("coverage","mean"), up_hit=("up_hit","mean"),
        down_hit=("down_hit","mean"), actual_move=("actual_move","first"), n_seed=("seed","nunique"))
    # For each asset/horizon use only observed origins present for all compared models
    # and all the seeds of the corresponding model, not artificial replicate dates.
    model_seeds = out.groupby(["asset","horizon","fold","model"]).n_seed.transform("max")
    out = out[out.n_seed.eq(model_seeds)].copy()
    expected_models = out.groupby(["asset","horizon"]).model.nunique().to_dict()
    counts = out.groupby(KEY).model.transform("nunique")
    total = [expected_models[(a,h)] for a,h in zip(out.asset,out.horizon,strict=True)]
    out = out[counts.eq(total)].copy()
    if out.empty:
        raise ValueError("No common forecast dates")
    if out.duplicated(["asset","horizon","date","model"]).any():
        raise ValueError("overlapping test folds")
    return out


def summarize(g):
    moved=g.actual_move.eq(1)
    return {"days":len(g), "first_date":g.date.min().date(),"last_date":g.date.max().date(),
            "rmse":np.sqrt(g.sq.mean()),"mae":g.absolute.mean(),
            "directional_accuracy":g.loc[moved,"hit_all"].mean(),
            "prediction_coverage":g.loc[moved,"coverage"].mean(),
            "up_hit":g.up_hit.mean(), "down_hit":g.down_hit.mean(),
            "realized_nonzero_days":int(moved.sum()), "seed_count_max":int(g.n_seed.max())}


def split_blocks(dates, folds, positions=None):
    date=pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    cut=date.diff().dt.days.fillna(0).gt(7).to_numpy(copy=True)
    fold=np.asarray(folds)
    cut[1:] |= fold[1:] != fold[:-1]
    if positions is not None:
        jumped=np.diff(np.asarray(positions))
        cut[1:] |= jumped != 1
    return np.split(np.arange(len(date)), np.flatnonzero(cut))


def block_samples(values, groups, block_len, repeats, rng):
    """Calendar-stratified circular moving blocks. Preserve each segment's length."""
    values=np.asarray(values,dtype=float)
    if values.ndim==1:
        values=values[:,None]
    total=np.zeros((repeats,values.shape[1]))
    for ix in groups:
        part=values[ix]
        n=len(part)
        if not n:
            continue
        length=min(block_len,n)
        full,rest=divmod(n,length)
        doubled=np.concatenate([part,part])
        prefix=np.vstack([np.zeros(part.shape[1]),np.cumsum(doubled,axis=0)])
        ix_s=np.arange(n)
        sums=prefix[ix_s+length] - prefix[ix_s]
        starts=rng.integers(0,n,size=(repeats,full))
        total+=sums[starts].sum(axis=1)
        if rest:
            starts=rng.integers(0,n,size=repeats)
            total+=prefix[starts+rest]-prefix[starts]
    return total


def holm(values):
    values=np.asarray(values,dtype=float)
    valid=np.flatnonzero(np.isfinite(values))
    if not len(valid):
        return np.full(len(values),np.nan)
    order=valid[np.argsort(values[valid],kind="stable")]
    result=np.full(len(values),np.nan)
    result[order]=np.minimum(1,np.maximum.accumulate(values[order]*np.arange(len(order),0,-1)))
    return result


def comparisons(scores, focal, repeats, calendar, window=20):
    rows=[]
    for (asset,h),g in scores.groupby(["asset","horizon"],sort=True):
        sq=g.pivot(index=["fold","date"],columns="model",values="sq").sort_index(level="date")
        if focal not in sq:
            raise ValueError(f"Missing focal model {focal}")
        if sq.isna().any().any():
            raise ValueError("scores not paired")
        k=len(sq)
        index=sq.index.to_frame(index=False)
        cal=calendar.get(asset)
        pos=cal.get_indexer(index.date) if cal is not None else None
        if pos is not None and np.any(pos<0):
            raise ValueError("forecast missing from supplied trading calendar")
        segments=split_blocks(index.date,index.fold,pos)
        for base in sorted(set(sq.columns)-{focal}):
            x=sq[[focal,base]].to_numpy()
            length=max(window,int(h))
            sums=block_samples(x,segments,length,repeats,stable_rng((asset,h)))
            f,b=x.mean(axis=0)
            by_fold=sq[[focal,base]].groupby(level="fold").mean()
            fold_gain=100*(1-np.sqrt(by_fold[focal]/by_fold[base]))
            boot=sums/k
            obs=b-f
            sampled=boot[:,1]-boot[:,0]
            null=sampled-obs
            p=(1+np.count_nonzero(np.abs(null)>=abs(obs)))/(1+repeats)
            rel=100*(1-np.sqrt(boot[:,0]/boot[:,1]))
            rows.append({"asset":asset,"horizon":int(h),"focal":focal,"comparator":base,
                         "days":k,"folds":index.fold.nunique(),"segments":len(segments),
                         "block_sessions":length,"fold_wins":int((fold_gain>0).sum()),
                         "fold_equal_mean_gain_pct":fold_gain.mean(),
                         "min_fold_gain_pct":fold_gain.min(),"max_fold_gain_pct":fold_gain.max(),
                         "delta_mse_baseline_minus_focal":obs,
                         "rmse_gain_pct":100*(1-np.sqrt(f/b)),
                         "gain_ci_lower":np.quantile(rel,.025),"gain_ci_upper":np.quantile(rel,.975),
                         "p_two_sided":p})
    comp=pd.DataFrame(rows)
    comp["p_holm"]=comp.groupby("comparator").p_two_sided.transform(holm)
    return comp


def corr(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    ok=np.isfinite(x)&np.isfinite(y)
    if ok.sum()<4 or np.std(x[ok])<1e-12 or np.std(y[ok])<1e-12:
        return np.nan
    return np.corrcoef(x[ok],y[ok])[0,1]


def events_on_next_session(events, calendar):
    schedule=pd.DatetimeIndex(pd.to_datetime(events)).normalize()
    idx=calendar.searchsorted(schedule,side="right")
    ok=idx<len(calendar)
    next_dates=calendar[idx[ok]]
    # Catch incomplete calendars silently pushing an event many months into the future.
    within=(next_dates-schedule[ok])<=pd.Timedelta(days=7)
    return next_dates[within].unique()


def load_calendar(path):
    if path is None:
        return {}
    df=pd.read_csv(path)
    df.columns=[str(c).strip().lower() for c in df]
    df["date"]=pd.to_datetime(df["date"])
    if "asset" in df:
        df["asset"]=df["asset"].astype(str).str.strip().str.lower()
        return {k:pd.DatetimeIndex(v.date.unique()).sort_values() for k,v in df.groupby("asset")}
    return {c:pd.DatetimeIndex(df.loc[df[c].notna(),"date"].unique()).sort_values() for c in df if c!="date"}


def coordinate_stability(z):
    rows=[]
    for (asset,fold),g in z.groupby(["asset","fold"]):
        seeds=sorted(g.seed.unique())
        for i,seed in enumerate(seeds):
            a=g[g.seed.eq(seed)]
            for other in seeds[i+1:]:
                b=g[g.seed.eq(other)]
                def mats(split):
                    l=a[a.split.eq(split)].pivot(index="date",columns="coordinate",values="encoded")
                    r=b[b.split.eq(split)].pivot(index="date",columns="coordinate",values="encoded")
                    l,r=l.align(r,join="inner",axis=0)
                    return l.to_numpy(),r.to_numpy()
                vx,vy=mats("validation");tx,ty=mats("test")
                if len(vx)<5 or len(tx)<5:
                    continue
                c=np.array([[corr(x,y) for y in vy.T] for x in vx.T])
                rr,cc=linear_sum_assignment(-np.nan_to_num(np.abs(c),nan=0))
                for j,k in zip(rr,cc,strict=True):
                    if not np.isfinite(c[j,k]):
                        continue
                    rows.append({"asset":asset,"fold":fold,"seed_reference":seed,"seed_other":other,
                                 "reference_coordinate":j,"matched_coordinate":k,"validation_r_abs":abs(c[j,k]),
                                 "test_r_with_validation_sign":corr(tx[:,j],ty[:,k])*np.sign(c[j,k])})
    return pd.DataFrame(rows)


def latent_checks(path,events,calendar,outdir,repeats,eligible_dates=None,external_vol=None):
    z=pd.read_csv(path,parse_dates=["date"])
    z["split"]=z.split.str.lower().replace({"val":"validation","valid":"validation","calibration":"validation"})
    if eligible_dates is not None:
        kept=pd.MultiIndex.from_frame(eligible_dates[["asset","fold","date"]].drop_duplicates())
        inside=pd.MultiIndex.from_frame(z[["asset","fold","date"]]).isin(kept)
        z=z.loc[z.split.ne("test") | inside].copy()
    if z.duplicated(["asset","fold","seed","split","date","coordinate"]).any():
        raise ValueError("duplicated latent coordinates")
    if not np.isfinite(z[["encoded","refined"]].to_numpy()).all():
        raise ValueError("non-finite latent code")
    if external_vol:
        iv=pd.read_csv(external_vol,parse_dates=["date"]).set_index("date").sort_index()
        z["lagged_implied_vol_change"]=np.nan
        for asset,column in [("wti","oil_volatility"),("gold","gold_volatility")]:
            price=iv[column].dropna()
            change=price.diff()
            inside=z.asset.eq(asset)
            origins=z.loc[inside,"date"]
            prior=price.index.searchsorted(origins,side="left")-1
            valid=(prior>=0)&(origins.to_numpy()-price.index.to_numpy()[np.clip(prior,0,len(price)-1)]<=np.timedelta64(7,"D"))
            z.loc[inside,"lagged_implied_vol_change"]=np.where(valid,change.to_numpy()[np.clip(prior,0,len(price)-1)],np.nan)
    roots=["asset","fold","seed"]
    agree=[];driv=[];transformed=[]
    event_lookup={}
    if events is not None:
        event_data=pd.read_csv(events)
        for asset,cal in calendar.items():
            event_lookup[asset]=events_on_next_session(event_data.date,cal)
    for (asset,fold,seed),g in z.groupby(roots,sort=True):
        piv={split:sg.pivot(index="date",columns="coordinate",values="encoded") for split,sg in g.groupby("split")}
        if "test" not in piv:
            continue
        enc=piv["test"]
        te=g[g.split.eq("test")].pivot(index="date",columns="coordinate",values="refined").reindex_like(enc)
        sse=((enc-te)**2).to_numpy().sum()
        sst=((te-te.mean())**2).to_numpy().sum()
        agree.append({"asset":asset,"fold":fold,"seed":seed,"test_days":len(enc),
                      "r2_test_aggregate":1-sse/sst if sst>0 else np.nan,
                      "mean_coordinate_pearson":np.nanmean([corr(enc[c],te[c]) for c in enc]),
                      "active_encoded_eps_1e3":(enc.abs()>1e-3).sum(axis=1).mean(),
                      "active_refined_eps_1e3":(te.abs()>1e-3).sum(axis=1).mean()})
        if "validation" not in piv:
            continue
        val=piv["validation"]
        for proxy in ["rv20","post_fomc","lagged_implied_vol_change"]:
            if proxy=="post_fomc":
                if asset not in event_lookup:
                    continue
                yv=pd.Series(val.index.isin(event_lookup[asset]).astype(float),index=val.index)
                yt=pd.Series(enc.index.isin(event_lookup[asset]).astype(float),index=enc.index)
                # Sparse event calibration cannot identify a coordinate without realized events.
                if yv.sum()<3 or yt.sum()<3:
                    continue
            else:
                if proxy not in g:
                    continue
                rv=g[["date",proxy]].drop_duplicates("date").set_index("date")[proxy]
                yv=rv.reindex(val.index);yt=rv.reindex(enc.index)
            selection_driver=yv
            if proxy=="post_fomc":
                # Partial out month and weekday because post-announcement sessions cluster on Thursdays.
                blocks=[yv.index.to_period("M"),yv.index.weekday]
                selection_driver=yv-yv.groupby(blocks).transform("mean")
            rs=pd.Series({c:corr(val[c],selection_driver) for c in val})
            if rs.isna().all():
                continue
            j=rs.abs().idxmax();sgn=np.sign(rs[j])
            mu=val[j].mean();scale=val[j].std(ddof=1)
            ej=sgn*(enc[j]-mu)/scale;tj=sgn*(te[j]-mu)/scale
            driv.append({"asset":asset,"fold":fold,"seed":seed,"proxy":proxy,"coordinate":j,
                         "validation_r_abs":abs(rs[j]),"calibration_days":len(val),"test_days":len(enc),
                         "test_r_encoded":corr(ej,yt),"test_r_hindsight":corr(tj,yt)})
            transformed.append(pd.DataFrame({"asset":asset,"fold":fold,"seed":seed,"proxy":proxy,
                                             "date":enc.index,"encoded_sd":ej.values,
                                             "teacher_sd":tj.values,"driver":yt.values}))
    pd.DataFrame(agree).to_csv(outdir/"latent_alignment.csv",index=False)
    pd.DataFrame(driv).to_csv(outdir/"latent_drivers_by_fold_seed.csv",index=False)
    stable=coordinate_stability(z)
    stable.to_csv(outdir/"latent_stability.csv",index=False)
    if not transformed:
        return
    daily=pd.concat(transformed).groupby(["asset","fold","proxy","date"],as_index=False).agg(
        encoded_sd=("encoded_sd","mean"),teacher_sd=("teacher_sd","mean"),driver=("driver","mean"))
    daily.to_csv(outdir/"latent_driver_daily.csv.gz",index=False,compression="gzip")
    pooled=[]
    for (asset,proxy),g in daily.groupby(["asset","proxy"]):
        g=g.sort_values("date").dropna()
        row={"asset":asset,"proxy":proxy,"days":len(g),"test_r_encoded":corr(g.encoded_sd,g.driver),
             "test_r_hindsight":corr(g.teacher_sd,g.driver)}
        if proxy=="post_fomc":
            t=g.driver.eq(1).to_numpy();v=g.encoded_sd.to_numpy()
            controls=g.loc[~t].groupby([g.loc[~t,"date"].dt.to_period("M"),g.loc[~t,"date"].dt.weekday]).encoded_sd.mean()
            event_rows=g.loc[t,["date","encoded_sd"]].copy()
            event_index=pd.MultiIndex.from_arrays([event_rows.date.dt.to_period("M"),event_rows.date.dt.weekday])
            event_rows["match"]=controls.reindex(event_index).to_numpy()
            contrast=event_rows.encoded_sd-event_rows.match
            row["event_days"]=int(t.sum())
            row["month_weekday_matched_event_days"]=int(contrast.count())
            row["month_weekday_matched_difference_sd"]=contrast.mean()
            row["test_difference_sd"]=v[t].mean()-v[~t].mean()
            pos=calendar[asset].get_indexer(g.date)
            samp=block_samples(np.stack([v*t,t,v*(~t),~t],axis=1),split_blocks(g.date,g.fold,pos),
                               20,repeats,stable_rng((asset,proxy)))
            eff=samp[:,0]/samp[:,1]-samp[:,2]/samp[:,3]
            row["ci_lower"]=np.nanquantile(eff,.025);row["ci_upper"]=np.nanquantile(eff,.975)
        pooled.append(row)
    pd.DataFrame(pooled).to_csv(outdir/"latent_driver_summary.csv",index=False)


def figures(c, figdir, direct):
    data=c[c.comparator.eq(direct)].copy()
    if data.empty:
        return
    data=data.sort_values(["asset","horizon"],ascending=[True,True]).reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(6.7,max(3.2,len(data)*.35+1.1)),layout="constrained")
    for k,r in data.iterrows():
        color="#175c66" if r.rmse_gain_pct>=0 else "#984220"
        ax.plot([r.gain_ci_lower,r.gain_ci_upper],[k,k],c=color,lw=1.6)
        ax.scatter(r.rmse_gain_pct,k,color=color,s=24,zorder=3)
    ax.axvline(0,color="#585858",lw=1,ls="--")
    ax.set_yticks(np.arange(len(data)),[f"{a}  ·  {h} sessions" for a,h in zip(data.asset,data.horizon,strict=True)])
    ax.invert_yaxis();ax.set_xlabel("SLFF reduction in RMSE relative to matched direct model (%)")
    ax.grid(axis="x",alpha=.15);ax.spines[["top","right","left"]].set_visible(False)
    for fmt in ["png","pdf"]:
        fig.savefig(figdir/f"matched_comparison.{fmt}",dpi=200)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions",required=True,type=Path)
    parser.add_argument("--assets",nargs="+",help="Optional list of forecast targets (inputs remain unchanged)")
    parser.add_argument("--folds",type=int,nargs="+",help="Optional years retained for scoring")
    parser.add_argument("--additional-block-windows",type=int,nargs="*",default=[])
    parser.add_argument("--origin-from",help="Optional earliest permissible forecast origin")
    parser.add_argument("--target-through",help="Optional latest permissible target realization")
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--figures",type=Path)
    parser.add_argument("--latents",type=Path)
    parser.add_argument("--additional-predictions",nargs="*",type=Path,default=[],
                        help="Secondary comparison files; partial folds never restrict the primary evaluation.")
    parser.add_argument("--events",type=Path)
    parser.add_argument("--external-vol",type=Path,help="Optional held-out OVX/GVZ series for previous-session innovations")
    parser.add_argument("--calendar",type=Path)
    parser.add_argument("--focal",required=True)
    parser.add_argument("--direct",required=True)
    parser.add_argument("--bootstrap",type=int,default=4999)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    def limit_dates(frame):
        if args.assets:
            frame=frame.loc[frame.asset.isin(args.assets)]
        if args.folds:
            frame=frame.loc[frame.fold.isin(args.folds)]
        if args.origin_from:
            frame=frame.loc[frame.date.ge(pd.Timestamp(args.origin_from))]
        if args.target_through:
            frame=frame.loc[pd.to_datetime(frame.target_date).le(pd.Timestamp(args.target_through))]
        return frame
    main_raw=limit_dates(pd.read_csv(args.predictions,parse_dates=["date"]))
    scores=read_scores(main_raw)
    cal=load_calendar(args.calendar)
    for cols,name in [(["asset","horizon","model"],"metrics"),(["asset","horizon","fold","model"],"fold_metrics")]:
        rows=[]
        for key,g in scores.groupby(cols,sort=True):
            rows.append(dict(zip(cols,key,strict=True))|summarize(g))
        pd.DataFrame(rows).to_csv(args.out/(name+".csv"),index=False)
    scores.sort_values(KEY+["model"]).to_csv(args.out/"daily_losses.csv.gz",index=False,compression="gzip")
    comp=comparisons(scores,args.focal,args.bootstrap,cal)
    comp.to_csv(args.out/"paired_comparisons.csv",index=False)
    if args.additional_block_windows:
        selected=scores[scores.model.isin([args.focal,args.direct])]
        sensitivity=[]
        for window in args.additional_block_windows:
            result=comparisons(selected,args.focal,args.bootstrap,cal,window=window)
            result["requested_block_window"]=window
            sensitivity.append(result)
        pd.concat(sensitivity,ignore_index=True).to_csv(args.out/"primary_block_sensitivity.csv",index=False)
    if args.additional_predictions:
        raw=main_raw
        reference=raw.loc[raw.model.eq(args.focal)]
        add_rows=[];add_metrics=[];add_raw=[]
        for path in args.additional_predictions:
            supplement=limit_dates(pd.read_csv(path,parse_dates=["date"]))
            if "split" in supplement:
                supplement=supplement[supplement.split.str.lower().eq("test")]
            if set(supplement.model).intersection(raw.model):
                raise ValueError(f"Model also present in main file {path}")
            add_raw.append(supplement)
            for name,sg in supplement.groupby("model"):
                # Exclude dates available in only one method. Preserve the two-seed
                # focal estimand when a compute-limited benchmark has one seed.
                sampled=reference.merge(sg[KEY].drop_duplicates(),on=KEY,how="inner")
                extra=read_scores(pd.concat([sampled,sg],ignore_index=True))
                add_rows.append(comparisons(extra,args.focal,args.bootstrap,cal))
                for key,g in extra.groupby(["asset","horizon","fold","model"],sort=True):
                    add_metrics.append(dict(zip(["asset","horizon","fold","model"],key,strict=True))
                                       | {"comparison":name} | summarize(g))
        if add_rows:
            pd.concat(add_rows,ignore_index=True).to_csv(args.out/"supplementary_comparisons.csv",index=False)
            pd.DataFrame(add_metrics).to_csv(args.out/"supplementary_fold_metrics.csv",index=False)
            pd.concat([raw,*add_raw],ignore_index=True).to_csv(args.out/"predictions_all.csv.gz",index=False,
                                                             compression="gzip")
    figdir=args.figures or args.out
    figdir.mkdir(parents=True,exist_ok=True)
    figures(comp,figdir,args.direct)
    if args.latents:
        eligible = scores[scores.horizon.eq(scores.horizon.max())]
        latent_checks(args.latents,args.events,cal,args.out,args.bootstrap,eligible,args.external_vol)


if __name__=="__main__":
    main()
