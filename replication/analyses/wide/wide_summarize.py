"""Create numerical summaries and manuscript assets for the recurrent experiment."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

MODELS = ('persistence', 'drift', 'initial', 'direct', 'teacher')


def combine(out, suffix):
    paths = sorted(out.glob(f'*_20??_*_{suffix}.csv'))
    if not paths:
        aggregate = {'forecasts':'all_forecasts.csv.gz','fits':'all_fit_diagnostics.csv','curves':'all_curves.csv'}[suffix]
        return pd.read_csv(out / aggregate, float_precision='round_trip')
    if len(paths) != 27:
        raise ValueError(f'Expected 27 complete fit pairs for {suffix}, found {len(paths)}')
    return pd.concat((pd.read_csv(f) for f in paths), ignore_index=True)


def curves_plot(curves, out):
    os.environ.setdefault('MPLBACKEND','Agg')
    import matplotlib.pyplot as plt
    colors={'direct':'#21696e','teacher':'#a6512c'}
    fig,axes=plt.subplots(1,2,figsize=(7.0,2.75),sharex=True,layout='constrained')
    for ax,metric,title in zip(axes,['training_mse','validation_mse'],['Training loss','Validation loss']):
        for mode,color in colors.items():
            g=curves[curves.model==mode].copy()
            g['rel']=100*g[metric]/g.groupby(['asset','year','seed'])[metric].transform('first')
            # Every fit trained for at least 12 epochs. At later epochs the composition changes.
            g=g[g.epoch<=12]
            bands=g.groupby('epoch').rel.quantile([.25,.5,.75]).unstack()
            ax.fill_between(bands.index,bands[.25],bands[.75],color=color,alpha=.1)
            ax.plot(bands.index,bands[.5],color=color,lw=1.65,label=mode.capitalize())
        ax.axhline(100,color='#555555',ls='--',lw=.7)
        ax.set_title(title,fontsize=9)
        ax.set_xlabel('Epoch')
        ax.set_xticks([0,3,6,9,12])
        ax.grid(alpha=.15)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('MSE (% of initialization)')
    axes[0].legend(fontsize=8, frameon=False)
    fig.savefig(out/'wide_curves.pdf')
    plt.close(fig)


def summarize(root,out):
    sys.path.insert(0,str(root/'src'))
    from evaluate import comparisons,load_calendar
    pred, fits, curves=(combine(out,part) for part in ['forecasts','fits','curves'])
    assert not pred.duplicated(['asset','year','seed','date','horizon']).any()
    assert len(fits)==54 and fits.parameters.eq(421075).all()
    pred.date=pd.to_datetime(pred.date)
    basekey=['asset','year','horizon','date']
    for name in ['actual','persistence','drift','target_date','origin_price']:
        assert pred.groupby(basekey)[name].nunique().eq(1).all(), name
    reshaped=pred.melt(id_vars=basekey+['seed','actual'],value_vars=list(MODELS),
                       var_name='model',value_name='forecast')
    reshaped['sq']=(reshaped.forecast-reshaped.actual)**2
    daily=reshaped.groupby(basekey+['model'],as_index=False).sq.mean().rename(columns={'year':'fold'})
    calendar=load_calendar(root/'data/prices.csv')
    blocks=[]
    for focal,comparators in [('teacher',['direct','persistence','drift']),('direct',['drift','persistence'])]:
        included=daily[daily.model.isin([focal,*comparators])]
        blocks.append(comparisons(included,focal,99999,calendar))
    contrasts=pd.concat(blocks,ignore_index=True)
    contrasts.to_csv(out/'paired_comparisons.csv',index=False)
    ranges=[]
    for keys,part in reshaped.groupby(['asset','horizon','model']):
        within=part.groupby(['year','seed'])[['forecast','actual']].transform('mean')
        centered=part[['forecast','actual']]-within
        within_ratio=np.sqrt(centered.forecast.pow(2).sum()/centered.actual.pow(2).sum())
        ranges.append(dict(within_fold_forecast_sd_over_actual=within_ratio,asset=keys[0],horizon=keys[1],model=keys[2],
                           forecast_sd_over_actual=part.forecast.std()/part.actual.std(),
                           forecast_mean=part.forecast.mean(), forecast_sd=part.forecast.std(),
                           actual_sd=part.actual.std(), actual_mean=part.actual.mean()))
    disp=pd.DataFrame(ranges)
    disp.to_csv(out/'dispersion.csv',index=False)
    terms=[]
    for (asset,year,horizon,seed),g in pred.groupby(['asset','year','horizon','seed']):
        actual=g.actual.to_numpy()
        for model_name in ('teacher','direct'):
            estimate=g[model_name].to_numpy()
            reference=g.drift.iloc[0]
            reference_mse=np.mean((actual-reference)**2)
            level=(actual.mean()-reference)**2 - (actual.mean()-estimate.mean())**2
            covariance=2*np.mean((actual-actual.mean())*(estimate-estimate.mean()))
            variance=np.var(estimate)
            timing=covariance-variance
            total=reference_mse-np.mean((actual-estimate)**2)
            assert np.isclose(level+timing,total,atol=1e-14)
            terms.append(dict(asset=asset,year=year,horizon=horizon,seed=seed,model=model_name,n=len(g),
                              drift_mse=reference_mse,level=level,timing=timing,
                              twice_covariance=covariance,forecast_variance=variance,total=total))
    fold_terms=pd.DataFrame(terms)
    fold_terms.to_csv(out/'drift_decomposition_by_fold.csv',index=False)
    normalized=[]
    for keys,g in fold_terms.groupby(['asset','horizon','model']):
        denominator=np.dot(g.n,g.drift_mse)
        normalized.append(dict(asset=keys[0],horizon=keys[1],model=keys[2],
                            **{col+'_pct_of_drift_mse':100*np.dot(g.n,g[col])/denominator
                               for col in ['level','timing','twice_covariance','forecast_variance','total']}))
    pd.DataFrame(normalized).to_csv(out/'drift_decomposition.csv',index=False)
    pool=daily.groupby(['asset','horizon','model']).sq.mean().pow(.5).unstack()
    for base in ('direct','persistence','drift'):
        pool['teacher_vs_'+base]=100*(1-pool.teacher/pool[base])
    pool['direct_vs_drift']=100*(1-pool.direct/pool.drift)
    pool.to_csv(out/'pooled_metrics.csv')
    yearly=daily.groupby(['asset','fold','horizon','model']).sq.mean().pow(.5).unstack()
    yearly.to_csv(out/'fold_rmse.csv')
    fits['validation_gain_pct']=100*(1-fits.selected_validation_mse/fits.initial_validation_mse)
    fits['train_gain_pct']=100*(1-fits.selected_train_subsample_mse/fits.initial_train_subsample_mse)
    fits.to_csv(out/'all_fit_diagnostics.csv',index=False)
    curves.to_csv(out/'all_curves.csv',index=False)
    pred.to_csv(out/'all_forecasts.csv.gz',index=False)
    curves_plot(curves,out)
    lines=[r'\begin{table}[htbp]\centering\small',
           r'\caption{Recurrent forecasts in log-price units, pooled over the 2021, 2023 and 2025 test years. All four scores use identical origins. Relative gains are $100(1-\mathrm{RMSE}_{\mathrm{teacher}}/\mathrm{RMSE}_{b})$.}',
           r'\label{tab:long-recurrent}\begin{tabular}{lrrrrrrr}\toprule',
           r' & & \multicolumn{4}{c}{Test RMSE} & \multicolumn{2}{c}{Teacher gain (\%)}\\',
           r'\cmidrule(lr){3-6}\cmidrule(lr){7-8}Market & $q$ & No change & Drift & Direct & Teacher & vs. direct & vs. drift \\ \midrule']
    for a in ('copper','wti','gold'):
        for h in (1,5,22):
            s=pool.loc[a,h]
            label=('WTI' if a=='wti' else a.capitalize()) if h==1 else ''
            row=[label,str(h),*[f'{s[m]:.5f}' for m in ['persistence','drift','direct','teacher']],
                 f'{s.teacher_vs_direct:+.2f}',f'{s.teacher_vs_drift:+.2f}']
            lines.append(' & '.join(row)+r' \\')
    lines.extend([r'\bottomrule\end{tabular}\end{table}',''])
    (out/'wide_table.tex').write_text('\n'.join(lines))
    print(pool.to_string(),flush=True)
    print(fits.groupby('model')[['best_epoch','epochs_run','train_gain_pct','validation_gain_pct','head_relative_change']].median(),flush=True)
