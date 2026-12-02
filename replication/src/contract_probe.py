"""Compare errors on dated, unchanged-contract windows from the public pysystemtrade snapshot."""
import argparse
import hashlib
import io
from pathlib import Path
import urllib.request

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'copper': ('COPPER','24484800f72cae1639fa7d0dad46ee5359c5e66a'),
    'gold': ('GOLD','8659a644c3214dcd76475642060b56f9489da298'),
    'winter_wti': ('CRUDE_W','c75a13ef8c456f35d2d75b3fa0532ba58842413c'),
}

def download():
    import base64
    import json
    for name,sha in SOURCES.values():
        url = f'https://api.github.com/repos/pst-group/pysystemtrade/git/blobs/{sha}'
        blob = json.loads(urllib.request.urlopen(url).read())
        raw = base64.b64decode(blob['content'])
        if hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=sha:
            raise ValueError('upstream blob mismatch')
        d=pd.read_csv(io.BytesIO(raw),dtype=str)
        d=d[d['PRICE'].notna()].copy()
        d['date']=d.DATETIME.str[:10]
        d=d[(d.date>='2004')&(d.date<'2026')].drop_duplicates('date',keep='last')
        d=d.rename(columns={'PRICE':'price','PRICE_CONTRACT':'contract','FORWARD':'forward','FORWARD_CONTRACT':'forward_contract'})
        d[['date','price','contract','forward','forward_contract']].to_csv(ROOT/'contract_check'/f'{name}.csv',index=False)

def panels():
    frames={}
    for asset,(name,_) in SOURCES.items():
        x=pd.read_csv(ROOT/'contract_check'/f'{name}.csv',parse_dates=['date']).set_index('date').sort_index()
        frames[asset]=x[x.index.dayofweek<5].copy()
    wide=pd.concat({k:v.price for k,v in frames.items()},axis=1).rename_axis('date')
    wide.to_csv(ROOT/'contract_check'/'prices.csv')
    return frames

def score(frames):
    base=ROOT/'contract_check'
    p=pd.read_csv(base/'output'/'predictions.csv',parse_dates=['date','target_date'])
    outcomes=[]
    for asset,x in frames.items():
        for h in [1,5,22]:
            z=p[(p.asset==asset)&(p.horizon==h)].copy()
            # A sequential contract transition is flagged even if endpoints match.
            switches=x.contract.ne(x.contract.shift()).cumsum().to_dict()
            z['stable']=z.apply(lambda r:switches[r.date]==switches[r.target_date],axis=1)
            for kind,part in z.groupby('model'):
                for s,g in [('all',part),('same',part[part.stable])]:
                    outcomes.append(dict(asset=asset,horizon=h,model=kind,scope=s,n_origins=len(g),rmse=np.sqrt(np.mean((g.prediction-g.actual)**2))))
    pd.DataFrame(outcomes).to_csv(ROOT/'results'/'roll_check.csv',index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--fetch',action='store_true');ap.add_argument('--score',action='store_true')
    a=ap.parse_args(); (ROOT/'contract_check').mkdir(exist_ok=True)
    if a.fetch: download()
    frames=panels()
    if a.score:score(frames)
