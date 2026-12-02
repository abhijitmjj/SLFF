"""Prespecified 2025 copper anchor sweep, with all other procedure settings fixed."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from model_run import panel, dataset, standardize, split_masks, train_network


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prices',type=Path,required=True)
    p.add_argument('--features',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--asset',default='copper')
    p.add_argument('--year',default=2025,type=int)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    settings=SimpleNamespace(patch=5,latent=16,width=16,lr=.002,steps=10,lam=.04,mu=.1,beta=1.,encoder_l1=.005,batch=256,epochs=12,patience=3)
    horizons=[1,5,22]
    d=dataset(panel(args.prices),panel(args.features),args.asset,60,horizons,20)
    tr,val,te=split_masks(d,args.year,6)
    x,_=standardize(d['x'],tr)
    y=torch.tensor(d['ys'])
    if min(tr.sum(),val.sum(),te.sum())<=0:
        raise ValueError('Empty sweep split')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in [11,29,47]:
        for mu in [.01,.1,1.0]:
            settings.mu=mu
            model,meta=train_network('slff',x,y,tr,val,settings,seed)
            with torch.no_grad():
                h,z=model.encode(x[te])
                teacher=model.refine(h,z,y[te],settings.lam,mu,settings.steps)
                pred=(h+model.dictionary(z)).numpy()*d['scales'][te]
            target=teacher.numpy()
            denom=np.square(target-target.mean(0)).sum()
            alignment=1-np.square(z.numpy()-target).sum()/denom if denom>0 else np.nan
            threshold=float((np.abs(z.numpy())>1.e-3).sum(1).mean())
            for j,horizon in enumerate(horizons):
                rmse=np.sqrt(np.mean((pred[:,j]-d['y'][te,j])**2))
                rows.append((args.asset,args.year,seed,mu,horizon,len(pred),rmse,alignment,threshold,meta['epoch']))
    with args.out.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('asset,year,seed,mu,horizon,n,rmse,alignment_r2,active,epoch'.split(','))
        w.writerows(rows)
    print(args.out,flush=True)


if __name__=='__main__':main()
