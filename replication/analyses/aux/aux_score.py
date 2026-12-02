"""Score prespecified auxiliary-matching contrasts on archived and new dated predictions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

KEY = ['asset','horizon','fold','date','target_date','seed']
PAIRS = [('aux1','direct_sparse'),('aux01','direct_sparse'),('aux10','direct_sparse'),
         ('permuted','direct_sparse'),('aux1','permuted'),('aux1','slff'),('aux1','persistence')]
HORIZONS = [1,5,22]
REPEATS = 99999


def read_inputs(root,out,period):
    files = sorted(out.glob('aux_predictions_*.csv.gz'))
    if len(files) != 3:
        raise ValueError('Expected three asset-specific prediction files')
    fresh = pd.concat([pd.read_csv(f, float_precision='round_trip') for f in files])
    fresh = fresh.loc[fresh.period.eq(period)].copy()
    folder = 'output' if period=='history' else 'output_2026'
    old = pd.read_csv(root/folder/'predictions.csv',float_precision='round_trip')
    old = old[old.model.isin(['direct_sparse','slff','persistence'])]
    zero = fresh[fresh.model.eq('aux0')].set_index(KEY).sort_index()
    control = old[old.model.eq('direct_sparse')].set_index(KEY).sort_index()
    if not zero.index.equals(control.index) or not np.array_equal(zero.actual,control.actual):
        raise ValueError('Observed dates or prices differ from the matching direct control')
    err = np.abs(zero.prediction-control.prediction).max()
    if not np.allclose(zero.prediction, control.prediction, atol=2.e-12,rtol=1.e-14):
        raise ValueError(f'Zero auxiliary weight failed to recreate direct forecasts ({err})')
    print(period, len(zero), 'direct forecasts checked; largest deviation',err, flush=True)
    joint = pd.concat([old, fresh[fresh.model.ne('aux0')]], ignore_index=True)
    joint['date'] = pd.to_datetime(joint.date)
    joint['sq'] = (joint.prediction-joint.actual)**2
    daily = joint.groupby(['asset','horizon','fold','date','model']).sq.mean().unstack('model')
    if daily.isna().any().any():
        raise ValueError('Unpaired model forecast dates')
    return daily,dict(period=period,rows=len(zero),max_abs_native_error=err,
                     bit_identical=np.array_equal(zero.prediction,control.prediction))


def hac_pvalue(differences, segments, length):
    """Two-sided Gaussian test on a date-level mean loss difference, fixed-fold Bartlett HAC."""
    meat = 0.
    for ids in segments:
        series = differences[ids] - differences[ids].mean()
        meat += series @ series
        for lag in range(1,min(length,len(series))):
            meat += 2 * (1 - lag/length) * (series[lag:] @ series[:-lag])
    if meat <= 0:
        raise ValueError("Nonpositive HAC variance")
    se = np.sqrt(meat) / len(differences)
    return float(2 * norm.sf(abs(differences.mean()) / se)), se


def compare(scores,period,calendar,ev):
    rows=[]
    for (asset,h),s in scores.groupby(level=['asset','horizon']):
        s = s.droplevel(['asset','horizon']).sort_index(level='date')
        dates=s.index.get_level_values('date')
        dates_pos=calendar[asset].get_indexer(dates)
        if np.any(dates_pos<0):
            raise ValueError('Market date missing from the study calendar')
        segments=ev.split_blocks(dates,s.index.get_level_values('fold'),dates_pos)
        draws=ev.block_samples(s.to_numpy(),segments,max(20,h),REPEATS,ev.stable_rng((asset,h))) / len(s)
        means=s.mean()
        modelidx=dict(zip(s.columns,range(len(s.columns))))
        for focal,base in PAIRS:
            obs=means[base]-means[focal]
            b=draws[:,modelidx[base]]
            f=draws[:,modelidx[focal]]
            null=b-f-obs
            tails=int(np.sum(np.abs(null)>=abs(obs)))
            gains=100*(1-np.sqrt(f/b))
            pr=(tails+1)/(REPEATS+1)
            nw, nw_se=hac_pvalue((s[base]-s[focal]).to_numpy(),segments,max(20,h))
            lower,upper=np.quantile(gains,[.025,.975])
            fol=s.groupby(level='fold')[[focal,base]].mean()
            rows.append(dict(period=period,asset=asset,horizon=h,focal=focal,comparator=base,n=len(s),
                    folds=len(fol),fold_wins=int((fol[focal]<fol[base]).sum()),
                    focal_rmse=np.sqrt(means[focal]),comp_rmse=np.sqrt(means[base]),
                    rmse_gain_pct=100*(1-np.sqrt(means[focal]/means[base])),gain_ci_lower=lower,
                    gain_ci_upper=upper,bootstrap_draws=REPEATS,mc_null_tail_count=tails,p_two_sided=pr,p_hac=nw,hac_se_mean_mse=nw_se))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.root/'src'))
    import evaluate as ev
    results, checks=[],[]
    for period in ['history','later']:
        s,validation=read_inputs(args.root,args.out,period)
        checks.append(validation)
        calfile='prices.csv' if period=='history' else 'prices_to_2026_10.csv'
        results.extend(compare(s,period,ev.load_calendar(args.root/'data'/calfile),ev))
    records=pd.DataFrame(results)
    records['p_holm']=records.groupby(['period','focal','comparator']).p_two_sided.transform(ev.holm)
    records['p_hac_holm']=records.groupby(['period','focal','comparator']).p_hac.transform(ev.holm)
    records.to_csv(args.out/'aux_comparisons.csv',index=False)
    pd.DataFrame(checks).to_csv(args.out/'aux_reproduction_check.csv',index=False)
    cols=['period','asset','horizon','rmse_gain_pct','gain_ci_lower','gain_ci_upper','p_holm']
    print(records.query("focal=='aux1' and comparator=='direct_sparse'")[cols].to_string(index=False))


if __name__=='__main__':
    main()
