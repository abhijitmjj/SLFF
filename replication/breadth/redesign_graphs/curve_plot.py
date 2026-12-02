"""Compare contract targets and decompose active-quote gains across roll windows."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    metrics = pd.read_csv(args.scores / "aggregate.csv")
    comparison = metrics.loc[(metrics.block == 22) & (metrics.model == "curve")
                             & (metrics.comparator == "simple_selected")].set_index("target")
    attribution = json.loads((args.scores / "roll_attribution.json").read_text())
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.5, "pdf.fonttype":42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.25,2.45), layout="constrained")
    for target,y in [("fixed_contract",1),("active_quote",0)]:
        r = comparison.loc[target]
        left.hlines(y,r.ci_low_pct,r.ci_high_pct,color="#315a75",linewidth=2)
        left.scatter(r.gain_pct,y,color="#315a75",s=30,zorder=3)
    left.set_yticks([1,0],["Same contract","Active quote"])
    left.set_xlabel("RMSE gain over selected rule (%)")
    left.set_title("A  Forecast target",loc="left",fontsize=10,weight="bold")
    for i,(group,label,color) in enumerate([("switch","Contract switched","#007d71"),
                                             ("unchanged","No switch","#ae6238")]):
        vals=[attribution[k][f"{k}_{group}_reduction_pct"] for k in ["curve","nojump"]]
        ys=np.array([1,0])+(.12 if i==0 else -.12)
        right.barh(ys,vals,height=.215,color=color,label=label)
    right.set_yticks([1,0],["Full curve model","Roll term removed"])
    right.set_xlabel("Contribution to MSE reduction (pp)")
    right.set_title("B  Active-quote error by roll status",loc="left",fontsize=10,weight="bold")
    right.legend(loc="upper right",bbox_to_anchor=(1.0,-.24),ncol=2,fontsize=7.1,frameon=False)
    for ax in [left,right]:
        ax.axvline(0,color="#586875",ls="--",lw=.85,zorder=0)
        ax.set_ylim(-.48,1.48)
        ax.grid(axis="x",lw=.42,alpha=.25)
        ax.set_axisbelow(True)
        ax.spines[["left","top","right"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    args.out.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.out/"contract_targets.pdf",bbox_inches="tight",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    main()
