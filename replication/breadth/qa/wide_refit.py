"""Replay a fixed recurrent pair using independently built silver inputs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from refit_check import read, matrix


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ["core","prices","wide","out"]:
        ap.add_argument("--"+name,required=True,type=Path)
    args=ap.parse_args()
    sys.path[:0]=[str(args.core/"src"),str(args.core/"analyses/wide")]
    from wide_experiment import fit_mode
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    asset,fold,seed="silver",2021,11
    data=read(args.prices).loc["2007":"2025",asset].dropna()
    external=read(args.core/"data/prices.csv").loc["2007":"2025",["copper","gold"]]
    macro=read(args.core/"data/aux_asof.csv")
    pos,features,_,_=matrix(data,external,macro)
    price=data.to_numpy()
    actual=price[pos[:,None]+np.array([1,5,22])]
    origin=price[pos,None]
    positive=(origin[:,0]>0)&(actual>0).all(axis=1)
    first=data.index.year.to_numpy()[pos]; last=data.index.year.to_numpy()[pos+22]
    tr=(first>=fold-7)&(last<=fold-2)&positive
    va=(first>=fold-1)&(last<=fold-1)&positive
    te=(first==fold)&(last==fold)&positive
    # Use the reference code's log subtraction, preserving single-precision targets during optimization.
    target=np.full_like(actual,np.nan)
    target[positive]=np.log(actual[positive])-np.log(origin[positive])
    scale=(target[tr]**2).mean(axis=0)**.5
    x=features[:,:,np.isfinite(features[tr]).any(axis=(0,1))]
    mu=np.nanmean(x[tr],axis=(0,1),dtype=np.float64)
    sd=np.nanstd(x[tr],axis=(0,1),dtype=np.float64)
    x=torch.tensor(np.nan_to_num(np.clip((x-mu)/np.where(sd>1e-8,sd,1),-8,8)).astype(np.float32))
    y=torch.tensor(target/scale,dtype=torch.float32)
    pair=args.wide/"pairs"
    if pair.is_dir():
        pred=pd.read_csv(pair/f"{asset}_{fold}_{seed}_forecasts.csv.gz")
        curves=pd.read_csv(pair/f"{asset}_{fold}_{seed}_curves.csv")
    else:
        pred=pd.read_csv(args.wide/"forecasts.csv.gz").query("asset==@asset and fold==@fold and seed==@seed")
        curves=pd.read_csv(args.wide/"curves.csv").query("asset==@asset and fold==@fold and seed==@seed")
    pred=pred.sort_values(["date","horizon"])
    worst={}
    for algorithm,name in [("direct","direct"),("teacher","slff")]:
        est,initial,fit,trace=fit_mode(algorithm,x,y,(tr,va,te),seed,args.out)
        native=(np.expm1(est*scale)*origin[te]).reshape(-1)
        logged=curves[curves.model==name].sort_values("epoch")
        np.testing.assert_allclose(logged[["training_mse","validation_mse"]],np.asarray(trace)[:,1:],rtol=1e-12,atol=1e-14)
        np.testing.assert_allclose(pred[name],native,rtol=6e-13,atol=1e-12)
        worst[name]=float(abs(pred[name].to_numpy()-native).max())
    metadata=dict(asset=asset,fold=fold,seed=seed,origins=int(te.sum()),curves_reproduced=2,
                  native_prediction_max_abs_difference=worst,train_count=int(tr.sum()),validation_count=int(va.sum()))
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"independent_wide_refit.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata,indent=2))

if __name__=="__main__":
    main()
