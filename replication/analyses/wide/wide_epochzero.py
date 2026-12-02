"""Post hoc selection sensitivity permitting untrained recurrent checkpoints.

python wide_epochzero.py --root . --wide-results results/recurrent_wide --out DESTINATION
Requires the aggregated forecasts, curves and fit diagnostics from wide_experiment.py.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def replay_initial(root,pred,fit):
    import torch
    from torch.nn import functional as F
    sys.path.insert(0,str(root/'src'))
    from model_run import dataset,panel,split_masks,standardize
    from short_recurrent import SourceArchitecture
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    prices=panel(root/'data/prices.csv')
    aux=panel(root/'data/aux_asof.csv')
    records=[]
    for asset in sorted(fit.asset.unique()):
        samples=dataset(prices,aux,asset,60,[1,5,22],20)
        origin=samples['price'][:,None]
        future=origin+samples['y']
        positive=(origin[:,0]>0)&(future>0).all(axis=1)
        target=np.full_like(future,np.nan)
        target[positive]=np.log(future[positive])-np.log(origin[positive])
        for year in sorted(fit.year.unique()):
            tr,va,te=[mask & positive for mask in split_masks(samples,year,6)]
            scale=np.sqrt(np.mean(target[tr]**2,axis=0))
            x,_=standardize(samples['x'],tr)
            y=torch.tensor(target/scale,dtype=torch.float32)
            for seed in sorted(fit.seed.unique()):
                torch.manual_seed(int(seed))
                net=SourceArchitecture(x.shape[-1])
                torch.nn.init.xavier_uniform_(net.head[-1].weight,gain=.5)
                torch.nn.init.zeros_(net.head[-1].bias)
                net.eval()
                with torch.no_grad():
                    val=float(F.mse_loss(net(x[va]),y[va]))
                    test=net(x[te]).numpy()*scale
                fg=fit.query('asset==@asset and year==@year and seed==@seed')
                pg=pred.query('asset==@asset and year==@year and seed==@seed')
                assert len(fg)==2
                vmax=np.max(np.abs(fg.initial_validation_mse-val))
                grid=pg.pivot(index='date',columns='horizon',values='initial').reindex(columns=[1,5,22])
                assert pd.DatetimeIndex(grid.index).equals(pd.DatetimeIndex(samples['dates'][te]))
                pmax=np.max(np.abs(grid.to_numpy()-test))
                assert vmax<2e-12 and pmax<2e-13,(asset,year,seed,vmax,pmax)
                records.append(dict(asset=asset,year=year,seed=seed,validation_mse=val,
                                    max_validation_mse_difference=vmax,max_prediction_difference=pmax))
    return pd.DataFrame(records)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['root','wide-results','out']:
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    root=args.root.resolve();wide=args.wide_results;out=args.out
    out.mkdir(parents=True,exist_ok=True)
    pred=pd.read_csv(wide/'all_forecasts.csv.gz',parse_dates=['date'])
    fit=pd.read_csv(wide/'all_fit_diagnostics.csv')
    curves=pd.read_csv(wide/'all_curves.csv')
    keys=['asset','year','seed','model']
    epoch0=curves[curves.epoch==0].set_index(keys)
    chk=fit.set_index(keys);assert len(chk)==len(epoch0)==54
    assert np.allclose(chk.initial_validation_mse,epoch0.reindex(chk.index).validation_mse,atol=1e-13,rtol=0)
    minima=curves[curves.epoch>0].groupby(keys).validation_mse.min()
    assert np.allclose(chk.selected_validation_mse,minima.reindex(chk.index),atol=1e-13,rtol=0)
    replay=replay_initial(root,pred,fit)
    replay.to_csv(out/'initial_replay.csv',index=False)
    fit['take_initial']=fit.initial_validation_mse<=fit.selected_validation_mse
    fit['sensitivity_epoch']=np.where(fit.take_initial,0,fit.best_epoch)
    fit[keys+['initial_validation_mse','selected_validation_mse','best_epoch','sensitivity_epoch','take_initial']].to_csv(out/'decisions.csv',index=False)
    for mode in ['direct','teacher']:
        decision=fit.loc[fit.model.eq(mode),['asset','year','seed','take_initial']]
        pred=pred.merge(decision,on=['asset','year','seed'],validate='many_to_one')
        pred[mode]=np.where(pred.take_initial,pred.initial,pred[mode])
        pred=pred.rename(columns={'take_initial':mode+'_uses_initial'})
    pred.to_csv(out/'forecasts.csv.gz',index=False)
    from evaluate import comparisons,load_calendar
    data=pred.melt(id_vars=['asset','year','seed','date','horizon','actual'],value_vars=['persistence','drift','direct','teacher'],
                   var_name='model',value_name='predicted')
    data['sq']=(data.predicted-data.actual)**2
    daily=data.groupby(['asset','year','date','horizon','model'],as_index=False).sq.mean().rename(columns={'year':'fold'})
    calendar=load_calendar(root/'data/prices.csv')
    paired=pd.concat([comparisons(daily,'teacher',99999,calendar),comparisons(daily[daily.model!='teacher'],'direct',99999,calendar)],ignore_index=True)
    paired.to_csv(out/'paired.csv',index=False)
    rmse=daily.groupby(['asset','horizon','model']).sq.mean().pow(.5).unstack()
    teacher=paired[paired.focal.eq('teacher')]
    gain=teacher.pivot(index=['asset','horizon'],columns='comparator',values='rmse_gain_pct')
    stats=rmse.join(gain.add_prefix('teacher_gain_vs_'))
    stats.to_csv(out/'pooled.csv')
    ix=teacher[teacher.comparator.eq('direct')].set_index(['asset','horizon'])
    lines=[r'\begin{table}[htbp]\centering\small',
           r'\caption{Post hoc recurrent sensitivity including epoch zero. Entries give percentage RMSE gain for the teacher against each named reference; intervals use the matched direct comparison.}',
           r'\label{tab:zero-recurrent}\begin{tabular}{lrrrrrr}\toprule',
           r'Market & $q$ & vs. direct & 95\% interval & Holm $p$ & vs. drift & vs. no change \\ \midrule']
    for a in ('copper','wti','gold'):
        for h in (1,5,22):
            r=ix.loc[a,h];s=gain.loc[a,h]
            row=[('WTI' if a=='wti' else a.capitalize()) if h==1 else '',str(h),f'{s.direct:+.2f}',
                 f'[{r.gain_ci_lower:.2f}, {r.gain_ci_upper:.2f}]',f'{r.p_holm:.4f}',f'{s.drift:+.2f}',f'{s.persistence:+.2f}']
            lines.append(' & '.join(row)+r' \\')
    lines.append(r'\bottomrule\end{tabular}\end{table}')
    (out/'epochzero_table.tex').write_text('\n'.join(lines)+'\n')
    print(teacher[['asset','horizon','comparator','rmse_gain_pct','gain_ci_lower','gain_ci_upper','p_holm']].to_string(index=False),flush=True)
    print(fit.groupby('model').take_initial.sum(),flush=True)
    print('Max replay residuals', replay[['max_validation_mse_difference','max_prediction_difference']].max().to_dict(),flush=True)

if __name__=='__main__':main()
