"""Train and score matched recurrent forecasters on public commodity prices.

python wide_experiment.py --root REPLICATION_ROOT --out OUTPUT_DIRECTORY --jobs 5
The runner writes each completed asset/year/seed pair atomically and can resume.
"""
import argparse
import concurrent.futures
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ASSETS = ('copper', 'wti', 'gold')
YEARS = (2021, 2023, 2025)
SEEDS = (11, 29, 47)
HORIZONS = (1, 5, 22)
MAX_EPOCHS = 36
MIN_EPOCHS = 12
PATIENCE = 8


def drift_estimate(prices, first, last):
    """Adjacent observed positive closes whose two dates fall in the training window."""
    p = prices.dropna()
    eligible = (p.index >= first) & (p.index <= last)
    y = np.log(p.where(p > 0)).diff()
    keep = eligible & pd.Series(eligible, index=p.index).shift(1, fill_value=False)
    values = y[keep].dropna()
    return float(values.mean()), len(values)


def fit_mode(mode, x, y, masks, seed, path):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from short_recurrent import SourceArchitecture, infer

    train, validation, test = masks
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 100)
    model = SourceArchitecture(x.shape[-1])
    nn.init.xavier_uniform_(model.head[-1].weight, gain=0.5)
    nn.init.zeros_(model.head[-1].bias)
    head_initial = model.head[-1].weight.detach().clone()
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    history, best_epoch, weights = [], 0, None
    tx, ty, vx, vy, ex = x[train], y[train], x[validation], y[validation], x[test]
    model.eval()
    with torch.no_grad():
        initial_validation = float(F.mse_loss(model(vx), vy))
        initial_train = float(F.mse_loss(model(tx[::4]), ty[::4]))
        initial_test = model(ex).numpy()
    best = float('inf')
    history.append((0, initial_train, initial_validation))
    # Epoch zero is a logged diagnostic, excluded from candidate fitted checkpoints.
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss = 0.
        for batch in torch.randperm(len(tx),generator=generator).split(128):
            h,z = model.encode(tx[batch])
            deployed = model.forecast(h,z)
            if mode == 'teacher':
                target = infer(model,h,z,ty[batch])
                objective = F.mse_loss(model.forecast(h,target),ty[batch]) + 5.0 * (z-target).square().sum(1).mean()
            else:
                objective = F.mse_loss(deployed, ty[batch])
            opt.zero_grad()
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            train_loss += float((deployed.detach()-ty[batch]).square().mean()) * len(batch)
        model.eval()
        with torch.no_grad():
            validation_mse = float(F.mse_loss(model(vx),vy))
        history.append((epoch,train_loss/len(tx),validation_mse))
        if validation_mse < best:
            best, best_epoch = validation_mse, epoch
            weights = copy.deepcopy(model.state_dict())
        if epoch >= MIN_EPOCHS and epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(weights)
    model.eval()
    with torch.no_grad():
        prediction = model(ex).numpy()
        selected_train = float(F.mse_loss(model(tx[::4]),ty[::4]))
        head_move = float((model.head[-1].weight-head_initial).norm()/head_initial.norm())
    fits = dict(initial_validation_mse=initial_validation, selected_validation_mse=best, initial_train_subsample_mse=initial_train,
                selected_train_subsample_mse=selected_train, best_epoch=best_epoch, epochs_run=epoch, head_relative_change=head_move,
                parameters=sum(p.numel() for p in model.parameters()))
    return prediction, initial_test, fits, history


def worker(args):
    sys.path.insert(0,str(args.root/'src'))
    import torch
    from model_run import dataset,panel,split_masks,standardize

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    asset,year,seed = args.asset,args.year,args.seed
    tag = f'{asset}_{year}_{seed}'
    raw = panel(args.root/'data/prices.csv')
    sample = dataset(raw,panel(args.root/'data/aux_asof.csv'),asset,60,list(HORIZONS),20)
    original = split_masks(sample,year,6)
    origin = sample['price'][:,None]
    future = origin+sample['y']
    positive = (origin[:,0]>0)&(future>0).all(1)
    tr,va,te = [row & positive for row in original]
    log_change = np.full_like(future,np.nan)
    log_change[positive] = np.log(future[positive]) - np.log(origin[positive])
    scale = np.sqrt(np.mean(log_change[tr]**2, axis=0))
    assert np.all(scale>0)
    x,_ = standardize(sample['x'],tr)
    y = torch.tensor(log_change/scale, dtype=torch.float32)
    drift, n_drift = drift_estimate(raw[asset], pd.Timestamp(f'{year-7}-01-01'),pd.Timestamp(f'{year-2}-12-31'))
    modes = {}
    curves,summary,records = [],[],[]
    dates = sample['dates'][te]
    ends = sample['ends'][te]
    actual = log_change[te]
    for mode in ('direct','teacher'):
        started = time.monotonic()
        pred,init,info,hist = fit_mode(mode,x,y,(tr,va,te),seed,args.out)
        modes[mode]=pred*scale
        modes[mode+'_init']=init*scale
        info.update(asset=asset,year=year,seed=seed,model=mode,training_n=int(tr.sum()),val_n=int(va.sum()),test_n=int(te.sum()),
                    drift_log_per_session=drift,drift_n=n_drift,excluded_train=int((original[0]&~positive).sum()),
                    excluded_val=int((original[1]&~positive).sum()),excluded_test=int((original[2]&~positive).sum()))
        summary.append(info)
        curves.extend(dict(asset=asset,year=year,seed=seed,model=mode,epoch=e,training_mse=t,validation_mse=v) for e,t,v in hist)
        print(tag,mode,'run',info['epochs_run'],'chosen',info['best_epoch'],'seconds',int(time.monotonic()-started),flush=True)
    assert np.array_equal(modes['direct_init'],modes['teacher_init'])
    for j,q in enumerate(HORIZONS):
        for i,date in enumerate(dates):
            records.append(dict(asset=asset,year=year,seed=seed,horizon=q,date=date.date(),
                    target_date=pd.Timestamp(ends[i,j]).date(),origin_price=origin[te][i,0],actual=actual[i,j],
                    persistence=0.,drift=drift*q,initial=modes['direct_init'][i,j],
                    direct=modes['direct'][i,j],teacher=modes['teacher'][i,j],training_target_rms=scale[j]))
    for suffix,rows in [('forecasts',records),('curves',curves),('fits',summary)]:
        dest = args.out/f'{tag}_{suffix}.csv'
        temp = dest.with_suffix('.tmp')
        pd.DataFrame(rows).to_csv(temp,index=False)
        temp.replace(dest)


def run_all(args):
    tasks=[(asset,year,seed) for seed in SEEDS for year in YEARS for asset in ASSETS]
    def launch(task):
        a,y,s=task;tag=f'{a}_{y}_{s}'
        if all((args.out/f'{tag}_{suffix}.csv').exists() for suffix in ('forecasts','fits','curves')):
            return
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
        subprocess.run([sys.executable,__file__,'--root',str(args.root),'--out',str(args.out),'--asset',a,'--year',str(y),'--seed',str(s)],
                       check=True,env=env)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(launch,tasks))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--asset',choices=ASSETS)
    p.add_argument('--year',type=int,choices=YEARS)
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--summary-only',action='store_true')
    args=p.parse_args()
    args.root=args.root.resolve();args.out=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.asset:worker(args)
    else:
        if not args.summary_only:run_all(args)
        from wide_summarize import summarize
        summarize(args.root,args.out)

if __name__=='__main__':main()
