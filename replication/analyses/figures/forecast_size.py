"""Measure the size of issued recurrent forecasts and audit matched RMSE comparisons.

Invoked as python forecast_size.py --package /path/to/replication --out /path/to/results
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def describe(part):
    y, direct, teacher = (part[k].to_numpy() for k in ("actual", "direct", "teacher"))
    result = {"origin_count": part[["asset", "fold", "date"]].drop_duplicates().shape[0],
              "seed_rows": len(part), "actual_mean": y.mean(), "actual_rms": rms(y),
              "actual_sd": y.std(ddof=0)}
    for name, f in (("direct", direct), ("teacher", teacher)):
        result.update({f"{name}_mean": f.mean(), f"{name}_rms": rms(f),
                       f"{name}_sd": f.std(ddof=0), f"{name}_rms_over_actual": rms(f) / rms(y),
                       f"{name}_rmse": rms(y-f), f"{name}_rmse_over_persistence": rms(y-f)/rms(y),
                       f"{name}_correlation_actual": np.corrcoef(f, y)[0, 1],
                       f"{name}_direction_hit_nonzero": np.mean(np.sign(f[y != 0]) == np.sign(y[y != 0]))})
    k = direct @ teacher / (direct @ direct)
    result.update({"teacher_over_direct_rms": rms(teacher)/rms(direct),
                   "teacher_direct_correlation": np.corrcoef(direct, teacher)[0, 1],
                   "same_signed_direction": np.mean(np.sign(direct) == np.sign(teacher)),
                   "projection_coefficient": k,
                   "projection_unexplained_teacher_energy": (rms(teacher-k*direct)/rms(teacher))**2,
                   "teacher_gain_vs_direct_pct": 100*(1-rms(y-teacher)/rms(y-direct))})
    return result


def grouped(frame, keys):
    return pd.DataFrame([dict(zip(keys,k if isinstance(k,tuple) else (k,)), **describe(part))
                         for k,part in frame.groupby(keys,sort=True)])


def geom(values):
    return float(np.exp(np.mean(np.log(values))))


def summarize_cells(cells, keys):
    by = cells.groupby(keys,sort=True) if keys else [((),cells)]
    records=[]
    for k, part in by:
        summary=dict(zip(keys,k if isinstance(k,tuple) else (k,)))
        for name in ("teacher","direct"):
            summary[f"{name}_rms_over_actual"]=geom(part[f"{name}_rms_over_actual"])
            summary[f"{name}_rmse_over_persistence"]=geom(part[f"{name}_rmse_over_persistence"])
        summary.update({"cells":len(part), "teacher_over_direct_rms":geom(part.teacher_over_direct_rms),
                        "teacher_smaller_cells":int((part.teacher_over_direct_rms<1).sum()),
                        "teacher_better_cells":int((part.teacher_gain_vs_direct_pct>0).sum()),
                        "teacher_gain_vs_direct_pct":100*(1-geom(1-part.teacher_gain_vs_direct_pct/100)),
                        "median_teacher_direct_correlation":part.teacher_direct_correlation.median(),
                        "median_same_direction":part.same_signed_direction.median(),
                        "median_projection_unexplained_teacher_energy":part.projection_unexplained_teacher_energy.median()})
        records.append(summary)
    return pd.DataFrame(records)


def check_panel(frame, markets):
    keys=["asset","fold","horizon","date","target_date"]
    assert not frame.duplicated(keys+["seed"]).any()
    assert set(frame.seed)=={11,29,47} and set(frame.fold)=={2021,2023,2025}
    assert frame.asset.nunique()==markets and set(frame.horizon)=={1,5,22}
    assert (frame.groupby(keys).seed.count()==3).all() and (frame.persistence==0).all()
    assert (frame.groupby(keys).actual.nunique()==1).all() and frame[["actual","direct","teacher"]].notna().all().all()


def make_plot(wti_all, wti, external, out):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42})
    fig, (left,right) = plt.subplots(1,2,figsize=(7.1,2.38),layout="constrained",
                                      gridspec_kw={"width_ratios":[1.03,1]})
    wti=pd.concat([wti, wti_all.assign(fold="Pooled")],ignore_index=True)
    labels=wti.fold.astype(str).tolist()
    for idx, (model, color, marker, shift) in enumerate([
            ("direct","#2b5974","o",-0.08),("teacher","#b55332","s",0.08)]):
        x=np.arange(len(wti))+shift
        left.scatter(x,100*wti[f"{model}_rms_over_actual"],s=24,c=color,marker=marker,
                     label=model.capitalize(),zorder=4)
    left.set_xticks(range(len(labels)),labels)
    left.set_ylabel("Forecast RMS / realized RMS (%)")
    left.axhline(100,color="#69727b",ls="--",lw=.85)
    left.legend(frameon=False,loc="upper left",fontsize=7.3,ncol=2)
    left.set_title("A   WTI, 22-session log change",loc="left",fontsize=9.1,fontweight="bold")
    # One point per market, with the three test years weighted equally.
    asset_offsets={asset:offset for asset,offset in zip(sorted(external.asset.unique()),np.linspace(-.19,.19,12))}
    for i,h in enumerate((1,5,22)):
        group=external[external.horizon==h]
        right.scatter([i+asset_offsets[a] for a in group.asset],100*group.teacher_over_direct_rms,
                      s=13,facecolor="#a1adb4",edgecolor="white",linewidth=.22,zorder=3)
        right.scatter(i,100*geom(group.teacher_over_direct_rms),s=29,color="#00776f",
                      marker="D",label="Geometric mean" if i==0 else None,zorder=5)
    right.axhline(100,color="#69727b",lw=.85,ls="--")
    right.set_xticks([0,1,2],["1 session","5 sessions","22 sessions"])
    right.set_ylabel("Teacher RMS / direct RMS (%)")
    right.set_title("B   Twelve additional markets",loc="left",fontsize=9.1,fontweight="bold")
    right.legend(loc="upper left",fontsize=7.2,frameon=False)
    for ax in [left,right]:
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dde2e4",lw=.5)
        ax.spines[["right","top"]].set_visible(False)
        ax.set_ylim(0,max(119,ax.get_ylim()[1]*1.12))
    fig.savefig(out/"wide_forecast_size.pdf",bbox_inches="tight",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def audit_references(root):
    protected=root/"breadth/redesign_score/protected_results/protected_comparisons.csv"
    scores=pd.read_csv(protected)
    scores=scores.query("scope=='all' and L==22")
    get=lambda m,b:float(scores.loc[(scores.focal==m)&(scores.comparator==b),"gain_pct"].item())
    gp,gt=get("pool","persistence"),get("pool","slff")
    gt_p=100*(1-(1-gp/100)/(1-gt/100))
    panel=root/"breadth/redesign_incumbent/results"
    frames=[pd.read_csv(p,usecols=["asset","horizon","actual","slff"]) for p in sorted(panel.glob("forecasts_*.csv.gz"))]
    d=pd.concat(frames)
    d["teacher_loss"]=(d.actual-d.slff)**2
    d["persistence_loss"]=d.actual**2
    by=d.groupby(["asset","horizon"])[["teacher_loss","persistence_loss"]].mean()
    ratio=geom(np.sqrt(by.teacher_loss/by.persistence_loss))
    np.testing.assert_allclose(gt_p,100*(1-ratio),rtol=1e-11)
    def tab(study,focal,comp):
        rows=pd.read_csv(root/f"breadth/stats/{study}/aggregate_results.csv")
        row=rows.query("scope=='all' and L==22 and focal==@focal and comparator==@comp").iloc[0]
        return {k:float(row[k]) for k in ("gain_pct","ci_low_pct","ci_high_pct")}
    return {"protected_gain_pool_vs_persistence_pct":gp,"protected_gain_pool_vs_teacher_pct":gt,
            "protected_teacher_rmse_over_persistence_ratio":ratio,
            "compact_validation_blend_teacher_vs_direct":tab("blend_results","blend_slff","blend_direct"),
            "wide_raw_teacher_vs_direct":tab("wide_results","slff","direct")}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--package",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    dev=pd.read_csv(args.package/"studies/wide/all_forecasts.csv.gz").rename(columns={"year":"fold"})
    ext=pd.read_csv(args.package/"breadth/wide/results/forecasts.csv.gz").rename(columns={"slff":"teacher"})
    check_panel(dev,3);check_panel(ext,12)
    base=grouped(dev,["asset","horizon"]);base.to_csv(out/"development_by_market_horizon.csv",index=False)
    wti=dev.query("asset=='wti' and horizon==22")
    byyear=grouped(wti,["fold"]);byyear.to_csv(out/"wti22_by_year.csv",index=False)
    grouped(wti,["seed"]).to_csv(out/"wti22_by_seed.csv",index=False)
    grouped(wti,["fold","seed"]).to_csv(out/"wti22_by_year_seed.csv",index=False)
    for scale,df in [("native",ext),("log",ext.assign(actual=ext.actual_log,teacher=ext.slff_log,direct=ext.direct_log))]:
        cells=grouped(df,["asset","horizon","fold"])
        cells.to_csv(out/f"external_{scale}_cells.csv",index=False)
        market_cells=summarize_cells(cells,["asset","horizon"])
        market_cells.to_csv(out/f"external_{scale}_by_market_horizon.csv",index=False)
        byh=summarize_cells(cells,["horizon"])
        pooled=summarize_cells(cells,[]).assign(horizon="all")
        pd.concat([byh,pooled],ignore_index=True).to_csv(out/f"external_{scale}_summary.csv",index=False)
        if scale=="native":
            make_plot(base.query("asset=='wti' and horizon==22"),byyear,market_cells,out)
    ref=audit_references(args.package)
    (out/"matched_reference_audit.json").write_text(json.dumps(ref,indent=2)+"\n")


if __name__=="__main__":
    main()
