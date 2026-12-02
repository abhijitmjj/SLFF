"""Draw the gold drift comparison from the published short- and long-budget forecasts."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drift-dir",type=Path,required=True)
    p.add_argument("--wide-forecasts",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    short=pd.read_csv(args.drift_dir/"drift_fold_metrics.csv").query("panel=='recurrent' and asset=='gold' and horizon==22").pivot(index="fold",columns="model",values="rmse")
    components=pd.read_csv(args.drift_dir/"drift_decomposition.csv").query("panel=='recurrent' and asset=='gold' and horizon==22 and model=='teacher'").copy()
    components["budget"]="Short"
    longer=pd.read_csv(args.wide_forecasts).query("asset=='gold' and horizon==22").copy()
    assert len(longer)==3*(230+229+230)
    rows=[]
    for (year,seed),g in longer.groupby(["year","seed"]):
        f=g.teacher.to_numpy(); y=g.actual.to_numpy(); d=g.drift.to_numpy()
        assert np.isclose(np.max(d),np.min(d),atol=1.e-14)
        base=np.mean((y-d)**2);err=np.mean((y-f)**2)
        level=(y.mean()-d.mean())**2-(y.mean()-f.mean())**2
        timing=2*np.mean((y-y.mean())*(f-f.mean()))-np.var(f)
        np.testing.assert_allclose(level+timing,base-err,atol=1e-12)
        rows.append(dict(fold=year,seed=seed,budget="Long",n=len(g),constant_mse_component=level,
                         timing_mse_component=timing,base_mse=base,model_mse=err))
    values = pd.concat([components[rows[0].keys()],pd.DataFrame(rows)],ignore_index=True)
    summaries=values.groupby(["budget","fold"],as_index=False)[["n","constant_mse_component","timing_mse_component","base_mse","model_mse"]].mean()
    levels=[];timings=[]
    for budget,g in summaries.groupby('budget'):
        for key in ('constant_mse_component','timing_mse_component','model_mse','base_mse'):
            assert np.isfinite(g[key]).all()
        levels.append(100*np.average(g.constant_mse_component,weights=g.n)/np.average(g.base_mse,weights=g.n))
        timings.append(100*np.average(g.timing_mse_component,weights=g.n)/np.average(g.base_mse,weights=g.n))
    summaries.to_csv(args.out/"drift_budget_gold_components.csv",index=False)
    print("Pooled gain contributions (percent of drift MSE), Long then Short:",levels,timings)
    long_rmse=np.sqrt(((longer.actual-longer.teacher)**2).groupby(longer.year).mean())
    long_base=np.sqrt(((longer.actual-longer.drift)**2).groupby(longer.year).mean())
    np.testing.assert_allclose(short.drift_train,long_base,rtol=1e-10)

    fig,axs=plt.subplots(1,2,figsize=(8.2,3.65),gridspec_kw={"width_ratios":[1.1,1]},
                         constrained_layout=True)
    short["long"]=long_rmse
    palette={"drift_train":"#323C50","drift_rolling252":"#37857C","teacher":"#965B24","long":"#963F5A"}
    years=short.index.to_numpy()
    yy=np.arange(len(years))[::-1]
    for i,(name,label,symbol) in enumerate([
        ("drift_train","Training drift","s"),("drift_rolling252","Rolling drift","^"),
        ("teacher","Short training","o"),("long","Long training","D")]):
        gains=100*(1-short[name]/short.persistence)
        axs[0].scatter(gains,yy+.12*(1.5-i),marker=symbol,s=38,color=palette[name],label=label,zorder=4)
    axs[0].set_yticks(yy,labels=[str(k) for k in years])
    axs[0].set_ylim(-.47,len(years)-.44)
    axs[0].set_title("A  Forecast gain over no change",loc="left",fontsize=10,weight="bold")
    axs[0].set_xlabel("Reduction in log-price RMSE (%)",fontsize=9)

    row_positions=[];row_labels=[]
    panels=summaries.set_index(["budget","fold"])
    for i,year in enumerate(years):
        for j,budget in enumerate(["Short","Long"]):
            y=2.6*(len(years)-1-i)-j
            row_positions.append(y);row_labels.append(f"{year}   {budget.lower()}" if j==0 else "long")
            a=panels.loc[(budget,year)]
            for k,(key,col,label) in enumerate([("constant_mse_component","#323C50","Mean forecast"),
                                               ("timing_mse_component","#37857C","Within-year variation")]):
                effect=100*a[key]/a.base_mse
                axs[1].barh(y+(.14 if k==0 else -.14),effect,height=.23,color=col,
                           label=label if (i,j)==(0,0) else None)
    axs[1].set_yticks(row_positions,labels=row_labels)
    axs[1].set_ylim(min(row_positions)-.52,max(row_positions)+.61)
    axs[1].set_title("B  Contributions over training drift",loc="left",fontsize=10,weight="bold")
    axs[1].set_xlabel("Contribution to squared-error gain (%)",fontsize=9)
    for ax in axs:
        ax.axvline(0,color="#60686B",lw=.8,zorder=1)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="both",labelsize=8,length=2)
        ax.grid(axis="x",color="#e3e7e7",linewidth=.6);ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.19),ncol=2,fontsize=7.8,
                  handlelength=1.05,columnspacing=.85,frameon=False)
    fig.savefig(args.out/"drift_budget_gold.pdf",bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
