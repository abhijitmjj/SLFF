"""Evaluate native-price forecasts in original log-price units on common positive prices."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def rescore(path):
    df=pd.read_csv(path)
    # One model with inadmissible predictions excludes that origin for every comparator.
    valid=(df.actual_price>0) & (df.predicted_price>0)
    cell=['asset','fold','horizon','date']
    admissible=valid.groupby([df[k] for k in cell]).transform('all')
    all_origins=df[cell].drop_duplicates().groupby(['asset','horizon']).size().rename('original_origins')
    sub=df.loc[admissible].copy()
    logerr=np.log(sub.predicted_price)-np.log(sub.actual_price)
    scores=(sub.assign(sq=logerr**2,ab=logerr.abs())
            .groupby(cell+['model'])[['sq','ab']].mean()
            .groupby(['asset','horizon','model']).agg(log_mse=('sq','mean'),log_mae=('ab','mean'),n=('sq','size')).reset_index())
    scores['log_rmse']=np.sqrt(scores.pop('log_mse'))
    scores=scores.join(all_origins,on=['asset','horizon'])
    direct=scores[scores.model=='direct_sparse'].set_index(['asset','horizon']).log_rmse.rename('direct_rmse')
    scores=scores.join(direct,on=['asset','horizon'])
    scores['relative_gain_vs_direct_pct']=100*(1-scores.log_rmse/scores.direct_rmse)
    return scores.drop(columns='direct_rmse')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rescore(a.predictions).to_csv(a.out,index=False)
