"""Delayed, partially pooled online ridge on public daily futures price changes."""
import argparse
import glob
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd


SECTORS = {
    "silver":"metals", "brent":"energy", "gasoline":"energy", "heating_oil":"energy", "natural_gas":"energy",
    "corn":"grains", "wheat":"grains", "soybeans":"grains", "cocoa":"softs", "coffee":"softs", "sugar":"softs",
    "live_cattle":"livestock",
}
ASSETS = sorted(SECTORS)
Q = np.array([1, 5, 22])
# Tie priority is large regularization followed by long memory.
GRID = [(252,16), (63,16), (252,4), (63,4)]
YEARS = list(range(2013, 2026, 2))
KEY = ["asset","fold","date","target_date","horizon"]


def price_panel(path, cutoff):
    # Filter by the ISO date prefix before parsing any numeric values.
    with path.open() as f:
        header = next(f)
        lines = [line for line in f if line[:10] <= cutoff]
    p = pd.read_csv(io.StringIO(header + "".join(lines)), parse_dates=["date"]).set_index("date")
    p = p[ASSETS].sort_index()
    if p.index.has_duplicates or (p.index.dayofweek >= 5).any():
        raise ValueError("Unexpected duplicate or weekend price date")
    return p


def arrays(panel):
    n, a = panel.shape
    dates = panel.index
    X = np.full((n,a,7), np.nan)
    scales = np.full((n,a), np.nan)
    targets = np.full((n,a,len(Q)), np.nan)
    target_ix = np.full((n,a,len(Q)), -1, dtype=int)
    for j, market in enumerate(ASSETS):
        prices = panel[market].dropna()
        idx = dates.get_indexer(prices.index)
        vol = prices.diff().pow(2).rolling(20).mean().pow(.5).replace(0,np.nan)
        scales[idx,j] = vol
        X[idx,j,0] = 1
        for k,lag in enumerate((1,5,22,63),1):
            X[idx,j,k] = (prices.diff(lag)/(np.sqrt(lag)*vol)).clip(-4,4)
        for h,q in enumerate(Q):
            targets[idx[:-q],j,h] = prices.to_numpy()[q:] - prices.to_numpy()[:-q]
            target_ix[idx[:-q],j,h] = idx[q:]
    for k,own in [(5,2),(6,3)]:
        # ffill then shift the union calendar: no same-day peer closing price enters.
        previous = pd.DataFrame(X[:,:,own], index=dates,columns=ASSETS).ffill().shift(1)
        for j,asset in enumerate(ASSETS):
            peers=[name for name in ASSETS if name!=asset and SECTORS[name]==SECTORS[asset]]
            X[:,j,k]=previous[peers].mean(axis=1).fillna(0) if peers else 0.
    return X,scales,targets,target_ix


def fit_calendar(panel, X, scales, targets, target_ix):
    n, assets, features = X.shape
    horizons=len(Q)
    # At the next union-calendar session after the target, release the stored origin regressors
    # and its normalized outcome. An asset realizes at most one label per horizon on any day.
    pending_x = np.zeros((n,assets,horizons,features))
    pending_y = np.zeros((n,assets,horizons))
    released = np.zeros((n,assets,horizons), dtype=bool)
    viable = np.isfinite(X).all(axis=2)
    for j in range(assets):
        for h, q in enumerate(Q):
            indexes = np.flatnonzero(viable[:,j] & (target_ix[:,j,h] >= 0) & (target_ix[:,j,h] < n-1))
            delivery = target_ix[indexes,j,h]+1
            if len(np.unique(delivery))!=len(delivery):
                raise ValueError("Repeated release day within a market and horizon")
            pending_x[delivery,j,h] = X[indexes,j]
            pending_y[delivery,j,h] = targets[indexes,j,h] / (scales[indexes,j] * np.sqrt(q))
            released[delivery,j,h] = True
            assert np.all(delivery > target_ix[indexes,j,h])
    # The score/output code uses no per-origin training labels from these arrays.
    moves = np.full((n,assets,horizons,len(GRID)),np.nan)
    eye = np.eye(features)
    zeroed = np.nan_to_num(X)
    density = np.isfinite(panel.to_numpy())
    for life in (63,252):
        S = np.zeros((assets,horizons,features,features))
        u = np.zeros((assets,horizons,features))
        decay = 2**(-1/life)
        for t in range(n):
            weights=np.where(density[t],decay,1.)
            S*=weights[:,None,None,None]
            u*=weights[:,None,None]
            x=pending_x[t]
            S += x[:,:,:,None]*x[:,:,None,:]/Q[None,:,None,None]
            u += x*pending_y[t,:,:,None]/Q[None,:,None]
            S_peer=S.sum(axis=0,keepdims=True)-S
            u_peer=u.sum(axis=0,keepdims=True)-u
            for ridge in (4,16):
                k=GRID.index((life,ridge))
                own=np.linalg.solve(S+ridge*eye,u[...,None])[...,0]
                peer=np.linalg.solve(S_peer+ridge*eye,u_peer[...,None])[...,0]
                issued=np.einsum("ahf,af->ah",.5*(own+peer),zeroed[t]).clip(-2,2)
                moves[t,:,:,k]=issued*scales[t,:,None]*np.sqrt(Q)[None,:]
    moves[~viable,:,:]=np.nan
    return moves, int(released.sum())


def annual_losses(years, idx, values, target_ix, moves):
    count = np.zeros((len(years),len(ASSETS),len(Q)),int)
    ratio = np.full(count.shape+(len(GRID),),np.nan)
    calendar_year=idx.year.to_numpy()
    for yi,year in enumerate(years):
        for j in range(len(ASSETS)):
            last=target_ix[:,j,-1]
            take=(calendar_year==year)&(last>=0)&(calendar_year[np.maximum(last,0)]==year)&np.isfinite(moves[:,j,0,0])
            actual=values[take,j,:]
            if not len(actual):
                continue
            denominator=np.square(actual).mean(axis=0)
            if np.any(denominator<=0):
                raise ValueError("Undefined persistence normalization")
            ratio[yi,j] = np.square(moves[take,j]-actual[:,:,None]).mean(axis=0)/denominator[:,None]
            count[yi,j] = len(actual)
    return count,ratio


def decision(year, years, ratio):
    previous=np.array(years)<year
    cells=ratio[previous]
    if not np.isfinite(cells).all():
        raise ValueError(f"Incomplete validation support before {year}")
    scores=cells.mean(axis=(0,1,2))
    selected=int(np.argmin(scores))
    latest=years.index(year-1)
    gate = ratio[latest,:,:,selected] < 1.0
    return selected,gate,scores


def read_calendar(patterns, years):
    paths=sorted({p for pattern in patterns for p in glob.glob(pattern)})
    if not paths:
        raise ValueError(f"No calendars match {patterns}")
    frames=[]
    for path in paths:
        frame=pd.read_csv(path,usecols=lambda col: col in KEY+["actual","origin_price","actual_price"])
        frame=frame.loc[frame.fold.isin(years)].drop_duplicates(KEY)
        frames.append(frame)
    frame=pd.concat(frames,ignore_index=True).sort_values(KEY).reset_index(drop=True)
    if frame.duplicated(KEY).any():
        raise ValueError("Duplicate target key")
    for col in ("date","target_date"):
        frame[col]=pd.to_datetime(frame[col])
    return frame


def run(args):
    history = args.stage=="history"
    if not history and not args.frozen_decision:
        raise ValueError("Protected mode requires precomputed historical decision file")
    cutoff = "2025-12-31" if history else "2026-10-23"
    panel=price_panel(args.prices,cutoff)
    X,scales,actual,leads=arrays(panel)
    moves,released=fit_calendar(panel,X,scales,actual,leads)
    calibration=list(range(2010,2026))
    counts,ratios=annual_losses(calibration,panel.index,actual,leads,moves)
    args.out.mkdir(parents=True,exist_ok=True)
    choices={}
    logs=[]
    for year in YEARS+[2026]:
        selected,gate,scores=decision(year,calibration,ratios)
        life,ridge=GRID[selected]
        entry={"half_life":life,"ridge":ridge,"gate":{f"{m}/{q}":int(gate[i,j]) for i,m in enumerate(ASSETS) for j,q in enumerate(Q)},
               "validation_end":str(year-1)+"-12-31",
               "settings_normalized_loss":{f"{s[0]}/{s[1]}":float(loss) for s,loss in zip(GRID,scores)}}
        choices[str(year)]=entry
        for i,m in enumerate(ASSETS):
            for j,q in enumerate(Q):
                logs.append(dict(year=year,asset=m,horizon=q,half_life=life,ridge=ridge,
                                 gate=int(gate[i,j]),last_year_validation_ratio=ratios[calibration.index(year-1),i,j,selected],
                                 validation_origins=counts[calibration.index(year-1),i,j]))
    if not history:
        frozen=json.loads(args.frozen_decision.read_text())
        if choices["2026"] != frozen["2026"]:
            raise ValueError("Protected computation changed an architecture choice made in development")
    else:
        (args.out/"choices.json").write_text(json.dumps(choices,indent=2)+"\n")
        pd.DataFrame(logs).to_csv(args.out/"selection.csv",index=False)
    issue_years = YEARS if history else [2026]
    rows=read_calendar(args.calendar,issue_years)
    dates=panel.index.get_indexer(rows.date)
    if np.any(dates<0) or rows.empty:
        raise ValueError("Missing price dates for selected forecasts")
    by_asset={a:i for i,a in enumerate(ASSETS)}
    by_h={q:i for i,q in enumerate(Q)}
    a=rows.asset.map(by_asset).to_numpy(dtype=int)
    h=rows.horizon.map(by_h).to_numpy(dtype=int)
    targets_ix=leads[dates,a,h]
    if np.any(targets_ix<0) or not np.array_equal(panel.index.to_numpy()[targets_ix],rows.target_date.to_numpy()):
        raise ValueError("Market observed-session target mismatch")
    y=actual[dates,a,h]
    if not np.allclose(y,rows.actual,atol=1e-8,rtol=1e-10):
        raise ValueError("Target differs from independent observation calendar")
    selected=np.array([GRID.index((choices[str(year)]["half_life"],choices[str(year)]["ridge"])) for year in rows.fold])
    gates=np.array([choices[str(year)]["gate"][f"{m}/{q}"] for year,m,q in zip(rows.fold,rows.asset,rows.horizon)],int)
    rows["online_raw"]=moves[dates,a,h,selected]
    rows["gate"]=gates
    rows["online_gated"]=gates*rows.online_raw
    rows["persistence"]=0.
    rows["half_life"]=[GRID[k][0] for k in selected]
    rows["ridge"]=[GRID[k][1] for k in selected]
    if not np.isfinite(rows.online_gated).all():
        raise ValueError("Invalid issued prediction on requested calendar")
    rows.to_csv(args.out/"forecasts.csv.gz",index=False,compression={"method":"gzip","mtime":0,"compresslevel":5})
    check={"first_date":str(panel.index.min().date()),"last_date":str(panel.index.max().date()),"released_past_labels":released,
           "n_dated_forecasts":len(rows),"mode":args.stage,"first_forecast":str(rows.date.min().date()),
           "last_forecast":str(rows.date.max().date()),"last_target":str(rows.target_date.max().date()),
           "protected_outcomes_read":not history,"dates_sorted":True,
           "update_convention":"Targets are first released at next union-calendar observation. Cross-market features carry the latest observation through yesterday."}
    (args.out/"execution.json").write_text(json.dumps(check,indent=2)+"\n")
    print(json.dumps(check,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices",type=Path,required=True)
    parser.add_argument("--calendar",nargs="+",required=True,help="Native observed-date forecast calendar CSV or CSV.GZ globs")
    parser.add_argument("--stage",choices=["history","protected"],required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--frozen-decision",type=Path)
    run(parser.parse_args())
