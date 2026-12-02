"""Recreate one new-market input tensor, train the archived networks, and verify dated forecasts."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch


def read(path):
    return pd.read_csv(path, parse_dates=["date"], index_col="date").sort_index()


def rms(x,n):
    return x.pow(2).rolling(n).mean().pow(.5).replace(0,np.nan)


def matrix(own, external, macro):
    d=own.diff()
    scale=rms(d,20)
    features=[d/scale.shift(), own.diff(5)/(np.sqrt(5)*scale), own.diff(20)/(np.sqrt(20)*scale), scale/rms(d,60)]
    prev=own.index-pd.Timedelta(days=1)
    for name in ["copper","gold"]:
        other=external[name].dropna()
        delta=other.diff()
        standardized=delta/rms(delta,20).shift()
        features.append(pd.Series(standardized.dropna().asof(prev).to_numpy(),index=own.index))
    for name in macro:
        features.append(pd.Series(macro[name].dropna().asof(prev).to_numpy(),index=own.index))
    feature_rows=pd.concat(features,axis=1).to_numpy()
    position=np.arange(59,len(own)-22)
    # Each slice is made explicitly; nothing at a later date can enter the forecast tensor.
    histories=np.stack([feature_rows[i-59:i+1] for i in position])
    good=np.isfinite(histories[:,:,:4]).all(axis=(1,2))&np.isfinite(scale.to_numpy()[position])
    position=position[good]
    histories=histories[good].astype(np.float32)
    hs=np.asarray([1,5,22])
    scales=scale.to_numpy()[position,None]*np.sqrt(hs)[None,:]
    ys=(own.to_numpy()[position[:,None]+hs] - own.to_numpy()[position,None])/scales
    return position,histories,scales,ys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ["core","prices","model","out"]:
        parser.add_argument("--"+key, type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    base=args.core
    sys.path[:0]=[str(base/"src"),str(base/"analyses/aux")]
    import model_run as archived
    import aux_fit
    asset, fold, seed = "wheat", 2019, 29
    own=read(args.prices).loc["2007":"2025",asset].dropna()
    peers=read(base/"data/prices.csv").loc["2007":"2025",["copper","gold"]]
    macro=read(base/"data/aux_asof.csv")
    position,x,scales,ys=matrix(own,peers,macro)
    # Independently recreate the same fold from target dates, not the stored split masks.
    dates=own.index[position]
    latest=own.index[position+22]
    train=np.asarray((dates.year>=fold-7)&(latest.year<=fold-2))
    valid=np.asarray((dates.year>=fold-1)&(latest.year<=fold-1))
    test=np.asarray((dates.year>=fold)&(latest.year<=fold))
    # Verify the historical Fed source dates on every day an input observation is available.
    vintage=pd.read_csv(base/"data/aux_asof_origins.csv",parse_dates=["date"])
    for field,delay in {"DGS2":7,"DGS10":7,"DEXUSEU":10}.items():
        time_lags=vintage.date-pd.to_datetime(vintage[field])
        assert time_lags.dropna().dt.days.min()>=delay
    stop=pd.Timestamp(f"{fold}-06-30")
    modified=own.copy(); modified.loc[modified.index>stop]*=1.07
    perturbed_position,perturbed_x,perturbed_scales,_=matrix(modified,peers,macro)
    original_before=own.index[position]<=stop
    changed_before=own.index[perturbed_position]<=stop
    np.testing.assert_array_equal(position[original_before],perturbed_position[changed_before])
    np.testing.assert_allclose(x[original_before],perturbed_x[changed_before],rtol=0,atol=0,equal_nan=True)
    np.testing.assert_array_equal(scales[original_before],perturbed_scales[changed_before])

    # The reference archive standardizes after casting inputs to single precision.
    take=np.isfinite(x[train]).any(axis=(0,1))
    centered=x[:,:,take]
    mean=np.nanmean(centered[train],axis=(0,1),dtype=np.float64)
    std=np.nanstd(centered[train],axis=(0,1),dtype=np.float64)
    normalized=np.nan_to_num(np.clip((centered-mean)/np.where(std>1e-8,std,1.),-8,8)).astype(np.float32)
    x=torch.from_numpy(normalized); y=torch.tensor(ys.astype(np.float32))
    original_args=SimpleNamespace(patch=5,width=16,latent=16,lr=.002,epochs=12,batch=256,
                                   lam=.04,mu=.1,steps=10,beta=1.,encoder_l1=.005,patience=3)
    supplied=pd.read_csv(args.model/f"forecasts_{asset}.csv.gz")
    supplied=supplied[(supplied.fold==fold)&(supplied.seed==seed)].sort_values(["date","horizon"])
    errors={}
    for name,model_kind in [("slff","slff"),("direct","direct_sparse"),("aux1","aux1")]:
        if name=="aux1":
            model=aux_fit.train(archived,x,y,train,valid,seed,1.,False)[0]
        else:
            model=archived.train_network(model_kind,x,y,train,valid,original_args,seed)[0]
        model.eval()
        with torch.no_grad():
            change=model(x[test]).numpy()*scales[test]
        ref=supplied[name].to_numpy()
        diff=float(np.max(np.abs(change.reshape(-1)-ref)))
        # CSV parser rounds near a binary64 ulp; the network predictions themselves
        # are generated in single precision prior to multiplying the native scales.
        np.testing.assert_allclose(change.reshape(-1),ref,rtol=4e-14,atol=4e-13)
        errors[name]=diff
    result=dict(market=asset,fold=fold,seed=seed,origins=int(test.sum()),horizons=[1,5,22],
                training_origins=int(train.sum()),validation_origins=int(valid.sum()),
                features=int(take.sum()),max_forecast_residual_native_units=errors,
                perturbation_cutoff=str(stop.date()),perturbed_future_price_factor=1.07,
                unchanged_prior_feature_windows=int(original_before.sum()),
                tested_unperturbed_training_features=True,
                release_lag_minimum_days={"DGS2":7,"DGS10":7,"DEXUSEU":10})
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"independent_refit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
