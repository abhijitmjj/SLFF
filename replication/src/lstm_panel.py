"""Exploratory pooled recurrent check over all seven years, one previously fixed seed.

The latest-year four-model diagnostic remains in lstm_* outputs. This supplement
uses the same architecture, initial seed, budgets and metrics for K=10 and direct
in each historical year. Summary effects average losses by date in each asset.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

def inference(root):
    from evaluate import comparisons, load_calendar
    out = root/'results'/'lstm_panel'
    d = pd.read_csv(out/'predictions.csv.gz', parse_dates=['date'])
    d = d.rename(columns={'year': 'fold'})
    d['sq'] = (d.deployed - d.y)**2
    hist = comparisons(d, 'teacher10', 4999, load_calendar(root/'data'/'prices.csv'))
    hist.to_csv(out/'paired.csv', index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default=Path(__file__).resolve().parents[1],type=Path)
    parser.add_argument('--jobs',default=3,type=int)
    parser.add_argument('--inference-only',action='store_true')
    a=parser.parse_args()
    root=a.root.resolve()
    if a.inference_only:
        inference(root)
        return
    years=[2013,2015,2017,2019,2021,2023,2025]
    out=root/'results'/'lstm_panel'
    out.mkdir(parents=True,exist_ok=True)
    def fit(year):
        cmd=[sys.executable,str(root/'src'/'lstm_check.py'),'--prices',str(root/'data'/'prices.csv'),
             '--features',str(root/'data'/'aux_asof.csv'),'--year',str(year),
             '--output',str(out/str(year)), '--modes','direct','teacher10']
        env=dict(os.environ,OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        subprocess.run(cmd,env=env,check=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as pool: list(pool.map(fit,years))
    rows=[]
    for y in years:
        d=pd.read_csv(out/str(y)/'lstm_predictions.csv')
        d['year']=y
        rows.append(d)
    p=pd.concat(rows,ignore_index=True)
    p.to_csv(out/'predictions.csv.gz',index=False)
    piv=p.pivot(index=['asset','horizon','year','date','target_date','y'],columns='model',values='deployed').reset_index()
    if piv[['direct','teacher10']].isna().any().any():
        raise ValueError('Incomplete pair')
    effects=[]
    for (asset,h),g in piv.groupby(['asset','horizon']):
        d=np.sqrt(np.mean((g.y-g.direct)**2)); t=np.sqrt(np.mean((g.y-g.teacher10)**2))
        effects.append(dict(asset=asset,horizon=h,origins=len(g),folds=g.year.nunique(),
              rmse_direct=d,rmse_teacher10=t,pct_lower_rmse=100*(1-t/d)))
    pd.DataFrame(effects).to_csv(out/'summary.csv',index=False)
    inference(root)

if __name__=='__main__': main()
