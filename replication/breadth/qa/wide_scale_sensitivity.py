"""Post hoc log-change scoring of the dated wide predictors and frozen native-price baselines."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wide",required=True,type=Path)
    ap.add_argument("--bench",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args()
    keys=["asset","fold","horizon","date","target_date"]
    wide=pd.read_csv(args.wide/"forecasts.csv.gz")
    bench=pd.concat([pd.read_csv(f) for f in sorted(args.bench.glob("forecasts_*.csv.gz"))],ignore_index=True)
    paired=wide.merge(bench[keys+["simple_selected","drift_train","ar_ridge","drift_252"]],on=keys,validate="many_to_one")
    assert len(wide)==len(paired)
    loss=paired[["asset","fold","horizon"]].copy()
    models=["persistence","drift_train","drift_252","simple_selected","ar_ridge","slff","direct"]
    for name in models:
        if ((1+paired[name]/paired.origin_price)<=0).any():
            raise ValueError("Nonpositive implied price would change common support for "+name)
        forecast=paired[name+"_log"] if name in ["slff","direct"] else np.log1p(paired[name]/paired.origin_price)
        loss[name]=(forecast-paired.actual_log)**2
    mse=loss.groupby(["asset","fold","horizon"]).mean()
    results=[]
    for reference in [m for m in models if m!="slff"]:
        gain=-100*np.expm1(.5*np.log(mse.slff/mse[reference]).mean())
        results.append(dict(focal="slff",comparator=reference,cells=len(mse),dated_seed_predictions=len(wide),
                            scoring_scale="log_change",skill_pct=gain))
    args.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(args.out/"wide_log_scores.csv",index=False)

if __name__=="__main__":
    main()
