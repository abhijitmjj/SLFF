"""Forecast public close series with date-purged, matched forecasting experiments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def panel(path):
    frame = pd.read_csv(path)
    frame = frame.rename(columns={k: k.strip().lower() for k in frame})
    if 'date' not in frame:
        raise ValueError(f'{path} needs date and numeric columns')
    frame['date'] = pd.to_datetime(frame.date, utc=True).dt.tz_convert(None).dt.normalize()
    if frame.date.duplicated().any():
        raise ValueError(f'Duplicate dates in {path}')
    return frame.set_index('date').sort_index().apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)


def rms(s, n):
    return s.pow(2).rolling(n).mean().pow(.5)


def dataset(prices, aux, asset, window, horizons, vol_window):
    # All targets refer to this asset's own observed sessions, never an imputed date.
    p = prices[asset].dropna()
    d = p.diff()
    v = rms(d, vol_window).replace(0, np.nan)
    f = pd.DataFrame(index=p.index)
    f['own_shock'] = d / v.shift(1)
    f['own_short_move'] = p.diff(5) / (np.sqrt(5) * v)
    f['own_long_move'] = p.diff(vol_window) / (np.sqrt(vol_window) * v)
    f['own_vol_ratio'] = v / rms(d, max(vol_window * 2, window)).replace(0, np.nan)
    # Other markets and external measurements enter strictly before the origin date.
    for other in prices:
        if other == asset:
            continue
        q = prices[other].dropna()
        qd = q.diff()
        ratio = qd / rms(qd, vol_window).shift(1).replace(0, np.nan)
        f['lagged_' + other] = ratio.reindex(ratio.index.union(f.index)).sort_index().ffill().reindex(f.index - pd.Timedelta(days=1), method='ffill').to_numpy()
    if aux is not None:
        for key in aux:
            observable = aux[key].dropna()
            if len(observable):
                f['aux_' + key] = observable.reindex(f.index - pd.Timedelta(days=1), method='ffill').to_numpy()
    # Missing channels remain NaN until training-only imputation and standardization.
    xs = np.lib.stride_tricks.sliding_window_view(f.to_numpy(), window, axis=0).transpose(0, 2, 1)
    origins = np.arange(window - 1, len(p) - max(horizons))
    xs = xs[:len(origins)]
    points = p.to_numpy()
    y = np.stack([points[origins + h] - points[origins] for h in horizons], axis=1)
    scales = v.to_numpy()[origins, None] * np.sqrt(horizons)[None, :]
    eligible = np.isfinite(xs[:, :, :4]).all(axis=(1,2)) & np.isfinite(scales).all(axis=1)
    origins = origins[eligible]
    return dict(x=xs[eligible].astype('float32'), y=y[eligible], ys=(y[eligible]/scales[eligible]).astype('float32'), scales=scales[eligible], rv=v.to_numpy()[origins], price=points[origins], dates=p.index[origins], ends=np.stack([p.index.to_numpy()[origins+h] for h in horizons],1), features=list(f.columns))


def split_masks(sample, year, train_years):
    t, end = sample['dates'], sample['ends'][:, -1]
    a, b, c, d = map(np.datetime64, [f'{year-train_years-1}-01-01',f'{year-1}-01-01',f'{year}-01-01',f'{year+1}-01-01'])
    return (t>=a)&(end<b), (t>=b)&(end<c), (t>=c)&(end<d)


def standardize(x, mask):
    # Training dates only, even when a feature starts late in the panel.
    with np.errstate(invalid='ignore', divide='ignore'):
        usable = np.isfinite(x[mask]).any(axis=(0,1))
        x = x[:,:,usable]
        mean = np.nanmean(x[mask], axis=(0,1), dtype=np.float64)
        sd = np.nanstd(x[mask], axis=(0,1), dtype=np.float64)
    scaled = (x - mean) / np.where(sd > 1.e-8, sd, 1.)
    return torch.from_numpy(np.nan_to_num(np.clip(scaled, -8, 8)).astype('float32')), usable


class Bottleneck(nn.Module):
    def __init__(self, window, channels, patch, latent, outputs, width):
        super().__init__()
        self.patch = patch
        flat = (window // patch) * channels * 2
        self.context = nn.Sequential(nn.Linear(flat, width), nn.Tanh(), nn.Linear(width,outputs))
        self.encoder = nn.Sequential(nn.Linear(flat, width), nn.Tanh(), nn.Linear(width,latent))
        self.dictionary = nn.Linear(latent,outputs,bias=False)
        self.threshold = 0.06

    def encode(self, x):
        pieces = x.reshape(len(x), x.shape[1]//self.patch, self.patch, x.shape[2])
        x = torch.cat((pieces.mean(2), pieces[:,:,-1,:]),dim=-1).flatten(1)
        return self.context(x), F.softshrink(self.encoder(x), lambd=self.threshold)

    def refine(self, h, encoded, y, lam, mu, steps):
        # E=0.5||y-h-Dz||² + lambda*||z||1 + mu/2*||z-encoded||².
        with torch.no_grad():
            w = self.dictionary.weight
            # Frobenius majorizes spectral norm and bounds the full smooth gradient.
            alpha = 1/(w.square().sum()+mu)
            z = encoded.detach()
            for _ in range(steps):
                grad = (h + z@w.T - y)@w + mu*(z-encoded)
                cur = z-alpha*grad
                z = cur.sign()*torch.relu(cur.abs()-alpha*lam)
        return z

    def forward(self, x):
        h,z = self.encode(x)
        return h+self.dictionary(z)


class PatchAttention(nn.Module):
    """Compact joint-channel patch transformer, distinct from canonical PatchTST."""
    def __init__(self, window, channels, patch, outputs, width):
        super().__init__()
        self.patch = patch
        n = window//patch
        self.project = nn.Linear(channels*patch,width)
        self.position = nn.Parameter(torch.randn(1,n,width)*0.02)
        self.block = nn.TransformerEncoderLayer(width, nhead=2, dim_feedforward=2*width, dropout=0., batch_first=True, norm_first=False)
        self.output = nn.Linear(width*n,outputs)

    def forward(self,x):
        patches=x.reshape(len(x),x.shape[1]//self.patch,-1)
        return self.output(self.block(self.project(patches)+self.position).flatten(1))


def train_network(kind, x, ys, tr, val, args, seed):
    torch.manual_seed(seed)
    ctor = (x.shape[1],x.shape[2],args.patch)
    if kind=='patch_attention':
        model=PatchAttention(*ctor,ys.shape[1],args.width)
    else:
        model=Bottleneck(*ctor,args.latent,ys.shape[1],args.width)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1.e-3)
    tx,ty=x[tr],ys[tr]
    vx,vy=x[val],ys[val]
    best, best_epoch, state=float('inf'),0,None
    gen = torch.Generator().manual_seed(seed + 100)
    for epoch in range(1,args.epochs+1):
        model.train()
        for idx in torch.randperm(len(tx),generator=gen).split(args.batch):
            xb,yb=tx[idx],ty[idx]
            opt.zero_grad()
            if kind=='patch_attention':
                loss=F.mse_loss(model(xb),yb)
            else:
                h,z=model.encode(xb)
                if kind=='slff':
                    target=model.refine(h,z,yb,args.lam,args.mu,args.steps)
                    loss=F.mse_loss(h+model.dictionary(target),yb)+args.beta*F.mse_loss(z,target)
                else:
                    loss=F.mse_loss(h+model.dictionary(z),yb)
                # Identical encoder threshold and activation penalty in both models.
                loss = loss + args.encoder_l1*z.abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        model.eval()
        with torch.no_grad(): score=F.mse_loss(model(vx),vy).item()
        if score < best-1.e-7:
            best, best_epoch = score,epoch
            state = {k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch>=args.patience:
            break
    if state is None:raise ValueError('No finite validation model')
    model.load_state_dict(state)
    num_params=sum(p.numel() for p in model.parameters())
    return model,dict(epoch=best_epoch,val_normalized_mse=best,parameters=num_params)


def ridge(x, y, tr, val, test, patch):
    # Same chronological patch means and endpoints used by both latent models.
    blocks=x.numpy().reshape(len(x), x.shape[1]//patch, patch, x.shape[2])
    features=np.concatenate((blocks.mean(2),blocks[:,:,-1,:]),2).reshape(len(x),-1).astype('float64')
    features=np.column_stack((features,np.ones(len(x))))
    gram=features[tr].T@features[tr]
    xy=features[tr].T@y[tr]
    best,saved,alpha=float('inf'),None,None
    for strength in [0.01,0.1,1.0]:
        reg=np.zeros_like(gram)
        np.fill_diagonal(reg, strength*int(tr.sum()))
        reg[-1,-1]=0
        w=np.linalg.solve(gram+reg,xy)
        score=np.square(features[val]@w-y[val]).mean()
        if score<best: best,saved,alpha=score,w,strength
    return features[test]@saved, dict(val_normalized_mse=float(best),ridge_alpha=alpha)


def boosting(x, y, tr, val, test, patch):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits
    blocks=x.numpy().reshape(len(x),x.shape[1]//patch,patch,x.shape[2])
    f=np.concatenate((blocks.mean(2),blocks[:,:,-1,:]),2).reshape(len(x),-1)
    preds,chosen=[],[]
    with threadpool_limits(limits=1):
        for j in range(y.shape[1]):
            best, kept, winning = float('inf'), None, None
            for leaves in (4, 8):
                model=HistGradientBoostingRegressor(learning_rate=.05,max_iter=45,max_leaf_nodes=leaves,
                    max_bins=32,min_samples_leaf=32,l2_regularization=1.,early_stopping=False,random_state=0)
                model.fit(f[tr],y[tr,j])
                loss=np.square(model.predict(f[val])-y[val,j]).mean()
                if loss < best: best,kept,winning=loss,model,leaves
            preds.append(kept.predict(f[test]));chosen.append(winning)
    return np.column_stack(preds),dict(boost_leaves='|'.join(map(str,chosen)))


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prices',required=True,type=Path)
    p.add_argument('--features',type=Path)
    p.add_argument('--out',type=Path,default=Path('output'))
    p.add_argument('--years',nargs='+',type=int,default=[2013,2015,2017,2019,2021,2023,2025])
    p.add_argument('--horizons',nargs='+',type=int,default=[1,5,22])
    p.add_argument('--seeds',nargs='+',type=int,default=[11,29])
    p.add_argument('--assets',nargs='+')
    p.add_argument('--test-start',help='Optional minimum test forecast origin (inclusive)')
    p.add_argument('--test-end',help='Optional latest test outcome date (inclusive, all horizons)')
    p.add_argument('--models',nargs='+',choices=['persistence','ridge','boosting','slff','direct_sparse','patch_attention'],default=['persistence','ridge','boosting','slff','direct_sparse','patch_attention'])
    for flag,initial in [('window',60),('patch',5),('vol-window',20),('latent',16),('width',16),('steps',10),('epochs',12),('patience',3),('batch',256),('train-years',6),('min-train',250),('min-val',32),('min-test',32),('threads',1)]:
        p.add_argument('--'+flag,type=int,default=initial)
    for flag,initial in [('lam',.04),('mu',.1),('beta',1.),('encoder-l1',.005),('lr',.002)]:
        p.add_argument('--'+flag,type=float,default=initial)
    return p.parse_args()


def main():
    args=cli()
    if args.window%args.patch or args.horizons!=sorted(set(args.horizons)) or min(args.horizons)<1:
        raise ValueError('Require window divisible by patch and increasing positive horizons')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    prices=panel(args.prices)
    aux=panel(args.features) if args.features else None
    args.out.mkdir(parents=True,exist_ok=True)
    predcols='date target_date asset horizon fold split model seed actual prediction origin_price actual_price predicted_price'.split()
    latcols='date asset fold split seed coordinate encoded refined rv20'.split()
    fit_info=[]
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config['torch']=str(torch.__version__)
    config['numpy']=np.__version__
    config['input_sha256']={str(v):hashlib.sha256(v.read_bytes()).hexdigest() for v in [args.prices,args.features] if v}
    config['feature_names']={}
    config['command']=sys.argv
    with (args.out/'predictions.csv').open('w',newline='') as pf, (args.out/'latents.csv').open('w',newline='') as lf:
        predictions,latents=csv.writer(pf),csv.writer(lf)
        predictions.writerow(predcols);latents.writerow(latcols)
        for asset in (args.assets or list(prices.columns)):
            data=dataset(prices,aux,asset,args.window,args.horizons,args.vol_window)
            ys=torch.tensor(data['ys'])
            for year in args.years:
                tr,val,test=split_masks(data,year,args.train_years)
                if args.test_start:
                    test &= data['dates'] >= np.datetime64(args.test_start)
                if args.test_end:
                    test &= data['ends'][:, -1] <= np.datetime64(args.test_end)
                counts=[int(v.sum()) for v in (tr,val,test)]
                if any(a<b for a,b in zip(counts,[args.min_train,args.min_val,args.min_test])):
                    print('insufficient split',asset,year,counts,flush=True)
                    continue
                x,usable=standardize(data['x'],tr)
                config['feature_names'][f'{asset}-{year}']=[f for f,u in zip(data['features'],usable) if u]
                for kind in args.models:
                    for seed in ([-1] if kind in ['persistence','ridge','boosting'] else args.seeds):
                        info={}
                        if kind=='persistence':
                            pred=np.zeros_like(data['ys'][test])
                        elif kind=='boosting':
                            pred,info=boosting(x,data['ys'],tr,val,test,args.patch)
                        elif kind=='ridge':
                            pred,info=ridge(x,data['ys'],tr,val,test,args.patch)
                        else:
                            model,info=train_network(kind,x,ys,tr,val,args,seed)
                            model.eval()
                            with torch.no_grad():
                                pred=model(x[test]).numpy()
                                if kind=='slff':
                                    for split,mask in [('validation',val),('test',test)]:
                                        h,enc=model.encode(x[mask])
                                        ref=model.refine(h,enc,ys[mask],args.lam,args.mu,args.steps)
                                        for ix,a,b in zip(np.flatnonzero(mask),enc.numpy(),ref.numpy()):
                                            date=data['dates'][ix].date()
                                            for j,(e,r) in enumerate(zip(a,b)):
                                                latents.writerow([date,asset,year,split,seed,j,e,r,data['rv'][ix]])
                        pred=pred*data['scales'][test]
                        for i,ix in enumerate(np.flatnonzero(test)):
                            orig=data['price'][ix]
                            for j,hh in enumerate(args.horizons):
                                actual=float(data['y'][ix,j]); estimate=float(pred[i,j])
                                predictions.writerow([data['dates'][ix].date(),pd.Timestamp(data['ends'][ix,j]).date(),asset,hh,year,'test',kind,seed,actual,estimate,orig,orig+actual,orig+estimate])
                        fit_info.append(dict(asset=asset,fold=year,model=kind,seed=seed,train_n=counts[0],val_n=counts[1],test_n=counts[2],**info))
                pf.flush();lf.flush()
                print(asset,year,counts,flush=True)
    pd.DataFrame(fit_info).to_csv(args.out/'fits.csv',index=False)
    (args.out/'model_config.json').write_text(json.dumps(config,indent=2))
    if not fit_info:raise ValueError('No eligible folds')


if __name__=='__main__':
    main()
