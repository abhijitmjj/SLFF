"""Limited 2023 source-architecture sensitivity, run separately by asset.

python src/short_recurrent.py --asset copper
python src/short_recurrent.py --asset wti
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from model_run import dataset,panel,split_masks,standardize


class SourceArchitecture(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.history=nn.LSTM(channels,128,2,dropout=.2,batch_first=True)
        self.encoder=nn.LSTM(channels,128,2,dropout=0.,batch_first=True)
        self.project=nn.Linear(128,16)
        self.head=nn.Sequential(nn.Linear(144,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3))
        # Start at the last observed positive log price under the residual parameterization.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def encode(self,x):
        return self.history(x)[1][0][-1],self.project(self.encoder(x)[1][0][-1])

    def forecast(self,h,z):
        return self.head(torch.cat([h,z],1))

    def forward(self,x):
        return self.forecast(*self.encode(x))


def infer(model,h,z,y):
    anchor=z.detach()
    v=anchor.clone()
    for _ in range(10):
        with torch.enable_grad():
            var=v.detach().requires_grad_(True)
            score=(model.forecast(h.detach(),var)-y).square().mean(1).sum()+.1*(var-anchor).square().sum()
            grad=torch.autograd.grad(score,var)[0].detach()
        v=F.softshrink(v-.01*grad,lambd=.01*.0001)
    return v.detach()


def fit(kind,x,y,tr,va,asset,a):
    torch.manual_seed(a.seed)
    gen=torch.Generator().manual_seed(a.seed+100)
    model=SourceArchitecture(x.shape[-1])
    opt_h=torch.optim.Adam(list(model.history.parameters())+list(model.head.parameters()),lr=1.e-4)
    opt_e=torch.optim.Adam(list(model.encoder.parameters())+list(model.project.parameters()),lr=1.e-4)
    sched=[torch.optim.lr_scheduler.CosineAnnealingLR(o,a.epochs) for o in (opt_h,opt_e)]
    best, weights, chosen=float('inf'),None,0
    xt,yt=x[tr],y[tr]
    for epoch in range(1,a.epochs+1):
        model.train()
        for ids in torch.randperm(len(xt),generator=gen).split(64):
            h,z=model.encode(xt[ids])
            opt_h.zero_grad();opt_e.zero_grad()
            if kind=='teacher':
                target=infer(model,h,z,yt[ids])
                output=F.mse_loss(model.forecast(h,target),yt[ids])
                match=5.*(z-target).square().sum(1).mean()
                output.backward()
                nn.utils.clip_grad_norm_(list(model.history.parameters())+list(model.head.parameters()),1.)
                opt_h.step()
                match.backward()
                nn.utils.clip_grad_norm_(list(model.encoder.parameters())+list(model.project.parameters()),1.)
                opt_e.step()
            else:
                F.mse_loss(model.forecast(h,z),yt[ids]).backward()
                nn.utils.clip_grad_norm_(list(model.history.parameters())+list(model.head.parameters()),1.)
                nn.utils.clip_grad_norm_(list(model.encoder.parameters())+list(model.project.parameters()),1.)
                opt_h.step();opt_e.step()
        for s in sched:s.step()
        model.eval()
        with torch.no_grad(): score=F.mse_loss(model(x[va]),y[va]).item()
        if score<best:
            best,weights,chosen=score,copy.deepcopy(model.state_dict()),epoch
        if epoch-chosen>=2:break
        print(asset,kind,epoch,score,flush=True)
    model.load_state_dict(weights)
    return model,chosen,best


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset',required=True,choices=['copper','wti'])
    p.add_argument('--prices',type=Path,default=Path('data/prices.csv'))
    p.add_argument('--features',type=Path,default=Path('data/aux_asof.csv'))
    p.add_argument('--out',type=Path,default=Path('short_recurrent'))
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--epochs',type=int,default=4)
    a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(exist_ok=True,parents=True)
    d=dataset(panel(a.prices),panel(a.features),a.asset,60,[1,5,22],20)
    tr,va,te=split_masks(d,2023,6)
    orig=d['price'][:,None]
    future=orig+d['y']
    valid=(orig[:,0]>0)&(future>0).all(1)
    before=[int(q.sum()) for q in (tr,va,te)]
    tr,va,te=tr&valid,va&valid,te&valid
    ylog=np.full_like(future,np.nan)
    ylog[valid]=np.log(future[valid])-np.log(orig[valid])
    x,used=standardize(d['x'],tr)
    y=torch.tensor(ylog,dtype=torch.float32)
    stats=[]
    rows=[]
    for mode in ['persistence','direct','teacher']:
        if mode=='persistence':
            pred=np.zeros_like(ylog[te]); chosen=None;score=None;count=0
        else:
            net,chosen,score=fit(mode,x,y,tr,va,a.asset,a)
            with torch.no_grad():
                pred=net(x[te]).numpy()
            count=sum(v.numel() for v in net.parameters())
        for j,horizon in enumerate([1,5,22]):
            rmse=np.sqrt(np.mean((pred[:,j]-ylog[te,j])**2))
            stats.append(dict(asset=a.asset,mode=mode,horizon=horizon,n=int(te.sum()),log_rmse=rmse,
                              parameters=count,val_log_mse=score,selected_epoch=chosen))
            for i,ix in enumerate(np.flatnonzero(te)):
                rows.append(dict(asset=a.asset,mode=mode,horizon=horizon,date=d['dates'][ix].date(),
                    target_date=pd.Timestamp(d['ends'][ix,j]).date(),origin_price=float(orig[ix,0]),
                    actual_log_price=np.log(future[ix,j]),forecast_log_price=float(np.log(orig[ix,0])+pred[i,j])))
        pd.DataFrame(stats).to_csv(a.out/(a.asset+'_metrics.csv'),index=False)
        pd.DataFrame(rows).to_csv(a.out/(a.asset+'_forecasts.csv'),index=False)
    meta=dict(architecture='separate two layer LSTM 128/128; history dropout .2, encoder 0; 16 codes; decoder ReLU 64/32; 60 observations',
          learning='Adam 1e-4 cosine decay; gradient norm clip 1 separately per block; batch 64; beta 5, mu .1, fixed lambda .0001, K10 step .01; no contrastive term',
          departures='10 public predictors, PyTorch, last log-price skip and zero residual head initialization, four-epoch budget, lambda fixed to one grid value instead of selecting, one year/one seed',
          features=[f for f,u in zip(d['features'],used) if u],
          all_counts=before,positive_counts=[int(q.sum()) for q in (tr,va,te)],seed=a.seed,max_epochs=a.epochs)
    (a.out/(a.asset+'_config.json')).write_text(json.dumps(meta,indent=2))


if __name__=='__main__':main()
