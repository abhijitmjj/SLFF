"""Evaluate drift controls on identical historical, later and recurrent forecast dates."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

DATE_KEY = ["asset", "horizon", "fold", "date", "target_date"]
BASES = ["persistence", "drift_train", "drift_train252", "drift_rolling252"]
NETS = ["teacher", "direct"]
NAMES = {"persistence":"persistence", "direct_sparse":"direct", "slff":"teacher"}
DRAWS = 99999


def increments(series, scale):
    """Transform after enumerating asset sessions. Never bridge a nonpositive price."""
    series = series.dropna().sort_index()
    if scale == "log":
        series = np.log(series.where(series > 0))
    return series.diff()


def raw_records(root, short_dir):
    groups = {}
    for panel, dirname in [("historical", "output"), ("later", "output_2026")]:
        raw = pd.read_csv(root / dirname / "predictions.csv", parse_dates=["date","target_date"])
        raw = raw.loc[raw.model.isin(NAMES)].copy()
        raw["model"] = raw.model.map(NAMES)
        groups[panel] = ("native", raw)
    parts = []
    for file in sorted(short_dir.glob("*_forecasts.csv")):
        raw = pd.read_csv(file, parse_dates=["date","target_date"]).rename(columns={"year":"fold"})
        raw["seed"] = 11
        raw["actual"] = raw.actual_log_price - np.log(raw.origin_price)
        raw["prediction"] = raw.forecast_log_price - np.log(raw.origin_price)
        parts.append(raw)
    if len(parts) != 9:
        raise ValueError("Expected nine archived short-budget recurrent forecast files")
    groups["recurrent"] = ("log", pd.concat(parts, ignore_index=True))
    return groups


def extend(raw, prices, scale):
    # Every neural seed gets equal loss weight per origin. Future returns are only used in scoring.
    cols = DATE_KEY + ["origin_price","actual","prediction","model","seed"]
    raw = raw[cols].copy()
    focal = raw.loc[raw.model.eq("persistence")].copy()
    assert not focal.duplicated(DATE_KEY).any()
    assert raw.groupby(DATE_KEY).model.nunique().eq(3).all()
    params = []
    added = []
    for (asset, year), days in focal.groupby(["asset","fold"]):
        series = prices[asset].dropna()
        change = increments(series, scale)
        train_price = series.loc[str(year-7):str(year-2)]
        training_change = increments(train_price, scale).dropna()
        assert train_price.index.max() < pd.Timestamp(f"{year-1}-01-01")
        assert len(training_change) >= 252 and change.index.is_unique
        estimates = {"drift_train": training_change.mean(),
                     "drift_train252": training_change.tail(252).mean()}
        roll = change.dropna().rolling(252, min_periods=252).mean()
        origins = pd.DatetimeIndex(days.date)
        for model in BASES[1:]:
            v = days.copy()
            v["model"] = model
            v["seed"] = -1
            mu = estimates[model] if model in estimates else roll.reindex(origins, method="ffill").to_numpy()
            assert np.isfinite(mu).all()
            v["prediction"] = v.horizon * mu
            added.append(v[cols])
        params.append(dict(asset=asset,fold=year,scale=scale,train_start=train_price.index.min(),
                           train_end=train_price.index.max(),n_increments=len(training_change),
                           excluded_increments=len(train_price)-1-len(training_change),
                           drift_train=estimates["drift_train"],drift_train252=estimates["drift_train252"]))
    combined=pd.concat([raw,*added],ignore_index=True)
    combined["sq"]=(combined.actual-combined.prediction)**2
    losses=combined.groupby(DATE_KEY+["model"],as_index=False).agg(sq=("sq","mean"),actual=("actual","first"),
                                              prediction=("prediction","mean"),seeds=("seed","nunique"))
    return combined,losses,pd.DataFrame(params)


def assess(losses, calendar, tools, repeats):
    scores, byfold, contrasts = [], [], []
    for (asset, h), group in losses.groupby(["asset","horizon"]):
        sq=group.pivot(index=["fold","date"],columns="model",values="sq").sort_index()
        assert not sq.isna().any().any()
        index=sq.index.to_frame(index=False)
        positions=calendar[asset].get_indexer(index.date)
        assert (positions>=0).all()
        blocks=tools.split_blocks(index.date,index.fold,positions)
        means=sq.mean(axis=0)
        boot=tools.block_samples(sq.to_numpy(),blocks,max(h,20),repeats,tools.stable_rng((asset,h)))/len(sq)
        for name,mse in means.items():
            scores.append(dict(asset=asset,horizon=h,model=name,n=len(sq),rmse=np.sqrt(mse)))
        for fold, arr in sq.groupby(level="fold"):
            for name,mse in arr.mean().items():
                byfold.append(dict(asset=asset,horizon=h,fold=fold,model=name,n=len(arr),rmse=np.sqrt(mse)))
        for model in NETS+BASES[1:]:
            bases=BASES if model in NETS else ["persistence"]
            for base in bases:
                f,b=sq.columns.get_indexer([model,base])
                obs=means[base]-means[model]
                draws=boot[:,b]-boot[:,f]
                gain=100*(1-np.sqrt(means[model]/means[base]))
                ci=np.quantile(100*(1-np.sqrt(boot[:,f]/boot[:,b])),[.025,.975])
                p=(1+np.count_nonzero(np.abs(draws-obs)>=abs(obs)))/(repeats+1)
                contrasts.append(dict(asset=asset,horizon=h,model=model,comparator=base,n=len(sq),
                                  gain_pct=gain,ci_low=ci[0],ci_high=ci[1],p_raw=p,draws=repeats))
    contrasts=pd.DataFrame(contrasts)
    contrasts["p_holm"]=contrasts.groupby(["model","comparator"]).p_raw.transform(tools.holm)
    return pd.DataFrame(scores),pd.DataFrame(byfold),contrasts


def separate_constant_and_timing(raw):
    output = []
    for (asset,fold,h), cell in raw.groupby(["asset","fold","horizon"]):
        drift=cell.loc[cell.model.eq("drift_train"),"prediction"].unique()
        assert len(drift)==1
        for (model,seed), part in cell.loc[cell.model.isin(NETS)].groupby(["model","seed"]):
            y,f=part.actual.to_numpy(),part.prediction.to_numpy()
            mean_part=(y.mean()-drift[0])**2-(y.mean()-f.mean())**2
            timing=2*np.mean((y-y.mean())*(f-f.mean()))-np.var(f)
            base=np.mean((y-drift[0])**2)
            model_mse=np.mean((y-f)**2)
            np.testing.assert_allclose(mean_part+timing, base-model_mse,rtol=1e-9,atol=1e-12)
            output.append(dict(asset=asset,fold=fold,horizon=h,model=model,seed=seed,n=len(part),
                               realized_mean=y.mean(),pred_mean=f.mean(),drift=drift[0],
                               constant_mse_component=mean_part,timing_mse_component=timing,
                               mse_advantage=base-model_mse,base_mse=base,model_mse=model_mse))
    return pd.DataFrame(output)


def gold_figure(byfold, decomp, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    v=byfold.query("asset=='gold' and horizon==22").pivot(index="fold",columns="model",values="rmse")
    d=decomp.query("asset=='gold' and horizon==22 and model=='teacher'").groupby("fold").mean(numeric_only=True)
    fig,axs=plt.subplots(1,2,figsize=(8.3,3.25),constrained_layout=True)
    colors=("#283A4D","#007A78","#C1782E")
    ypos=np.arange(len(v))[::-1]
    for j,(series,label) in enumerate([("drift_train","Training drift"),("drift_rolling252","Rolling drift"),("teacher","Recurrent teacher")]):
        gain=100*(1-v[series]/v.persistence)
        axs[0].scatter(gain,ypos+(1-j)*.12,marker=["s","^","o"][j],s=39,color=colors[j],label=label,zorder=4)
    axs[0].set_title("A  Forecast gain over no change",loc="left",fontsize=10,weight="bold")
    axs[0].set_xlabel("Reduction in log-price RMSE (%)",fontsize=9)
    for j,(name,label) in enumerate([("constant_mse_component","Mean forecast"),("timing_mse_component","Within-year variation")]):
        comp=100*d[name]/d.base_mse
        axs[1].barh(ypos+(.105 if j==0 else -.105),comp,height=.19,color=[colors[0],colors[1]][j],label=label)
    axs[1].set_title("B  Teacher gain over training drift",loc="left",fontsize=10,weight="bold")
    axs[1].set_xlabel("Contribution to squared-error gain (%)",fontsize=9)
    for ax in axs:
        ax.axvline(0,color="#60686B",lw=.8,zorder=1)
        ax.set_yticks(ypos,labels=[str(y) for y in v.index])
        ax.set_ylim(-.5,len(v)-.45)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="both",labelsize=8.5,length=2)
        ax.grid(axis="x",color="#e3e7e7",linewidth=.6)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.22),ncol=2,fontsize=7.5,
                  handlelength=1.05,columnspacing=.85,frameon=False)
    fig.savefig(dest,bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--short-dir",type=Path)
    parser.add_argument("--draws",type=int,default=DRAWS)
    args=parser.parse_args()
    root=args.root.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.short_dir is None:
        opts=[p.parent for p in root.rglob("gold_2025_forecasts.csv") if (p.parent/"pooled_metrics.csv").exists() and p.parent.name=="width"]
        if len(opts)!=1: parser.error("Pass --short-dir for the frozen four-epoch forecasts")
        args.short_dir=opts[0]
    sys.path.insert(0,str(root/"src"))
    import evaluate
    groups=raw_records(root,args.short_dir)
    collector={k:[] for k in ["predictions","parameters","metrics","fold_metrics","tests","decomposition"]}
    for panel,(scale,records) in groups.items():
        pricefile=root/"data"/("prices_to_2026_10.csv" if panel=="later" else "prices.csv")
        prices=pd.read_csv(pricefile,index_col="date",parse_dates=["date"])
        combined,losses,params=extend(records,prices,scale)
        scores,byfold,tests=assess(losses,evaluate.load_calendar(pricefile),evaluate,args.draws)
        decomp=separate_constant_and_timing(combined)
        if panel=="recurrent":
            gold_figure(byfold,decomp,args.out/"drift_gold.pdf")
        baseline=combined.loc[combined.model.isin(BASES[1:]),DATE_KEY+["model","actual","prediction"]]
        for key,rows in zip(collector,[baseline,params,scores,byfold,tests,decomp],strict=True):
            collector[key].append(rows.assign(panel=panel,units=scale))
    for key,frames in collector.items():
        suffix=".csv.gz" if key=="predictions" else ".csv"
        pd.concat(frames,ignore_index=True).to_csv(args.out/("drift_"+key+suffix),index=False)


if __name__=="__main__":
    main()
