"""Check selected forecasts by rebuilding each ridge system directly from all matured rows."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from online_forecast import ASSETS, Q, SECTORS, arrays, price_panel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prices",type=Path,required=True)
    p.add_argument("--history",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    panel=price_panel(args.prices,"2025-12-31")
    x,scale,targets,leads=arrays(panel)
    forecasts=pd.read_csv(args.history/"forecasts.csv.gz",parse_dates=["date"])
    groups=forecasts.groupby(["asset","fold","horizon"],sort=True)
    cases=groups.nth(19).copy()
    # One forecast in each historical market–year–horizon cell.
    max_error=max_peer=0.
    count=0
    for r in cases.itertuples():
        t=panel.index.get_loc(r.date)
        a=ASSETS.index(r.asset)
        h=list(Q).index(r.horizon)
        d=x.shape[-1]
        own_S=[]; own_u=[]
        for j,m in enumerate(ASSETS):
            eligible=np.isfinite(x[:,j]).all(axis=1)&(leads[:,j,h]>=0)&(leads[:,j,h]<t)
            ix=np.flatnonzero(eligible)
            released=leads[ix,j,h]+1
            assert (released<=t).all()
            market_clock=panel[m].notna().to_numpy().cumsum()
            weight=2.**(-(market_clock[t]-market_clock[released])/r.half_life)/r.horizon
            local=x[ix,j]
            response=targets[ix,j,h]/(scale[ix,j]*np.sqrt(r.horizon))
            own_S.append(local.T@(local*weight[:,None]))
            own_u.append(local.T@(response*weight))
        S=np.stack(own_S);u=np.stack(own_u)
        other=np.arange(len(ASSETS))!=a
        ridge=r.ridge*np.eye(d)
        local=np.linalg.solve(S[a]+ridge,u[a])
        pooled=np.linalg.solve(S[other].sum(axis=0)+ridge,u[other].sum(axis=0))
        # Independent peer features: crop each actual source price series before the origin.
        feats=x[t,a].copy()
        for k,lag in [(5,5),(6,22)]:
            vals=[]
            for m in ASSETS:
                if m==r.asset or SECTORS[m]!=SECTORS[r.asset]:
                    continue
                previous=panel.loc[panel.index<r.date,m].dropna()
                vol=np.sqrt(np.square(previous.diff().iloc[-20:]).mean())
                if len(previous)>max(lag,20) and vol>0:
                    vals.append(np.clip((previous.iloc[-1]-previous.iloc[-1-lag])/(np.sqrt(lag)*vol),-4,4))
            v=np.mean(vals) if vals else 0.
            max_peer=max(max_peer,abs(v-feats[k]))
            feats[k]=v
        published=np.clip(feats@(.5*(local+pooled)),-2,2)*scale[t,a]*np.sqrt(r.horizon)
        max_error=max(max_error,abs(published-r.online_raw))
        count+=1
    if max_error>1e-9 or max_peer>1e-9:
        raise RuntimeError(f"Unmatched forecast: {max_error}, peer feature: {max_peer}")
    record={"checks":count,"method":"Direct weighted historical label rows, separate verified previous-day sector features. Each check uses one historical forecast per market, year, and horizon.","max_abs_price_change_discrepancy":max_error,"max_abs_peer_feature_discrepancy":max_peer,"latest_price_read":str(panel.index[-1].date())}
    args.out.write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2))


if __name__=="__main__":
    main()
