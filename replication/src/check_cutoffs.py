"""Verify time boundaries, missing price handling and the sparse solver on a synthetic fixture."""
import numpy as np
import pandas as pd
import torch
from model_run import Bottleneck, dataset, split_masks, standardize


def main():
    rng = np.random.default_rng(4904)
    dates = pd.bdate_range("2004-01-01", "2014-12-31")
    prices = pd.DataFrame(rng.normal(size=(len(dates),2)).cumsum(0)+15.,index=dates,columns=["first","second"])
    prices.loc[dates[::151],"first"] = np.nan
    metadata = pd.DataFrame({"public_measure":rng.normal(size=len(dates))},index=dates)
    settings=dict(asset="first",window=60,horizons=[1,5,22],vol_window=20)
    s=dataset(prices,metadata,**settings)
    tr,va,te=split_masks(s,2013,6)
    assert not (tr&va | tr&te | va&te).any()
    assert s["ends"][tr,-1].max()<np.datetime64("2012-01-01")
    assert s["ends"][va,-1].max()<np.datetime64("2013-01-01")
    assert s["ends"][te,-1].max()<np.datetime64("2014-01-01")
    assert np.isfinite(s["ys"]).all()
    assert (s["price"]<0).any()
    assert all(pd.Timestamp(t) in prices["first"].dropna().index for t in s["ends"].ravel())
    cut=s["dates"][te][25]
    polluted=prices.copy()
    polluted.loc[polluted.index>cut]+=10000
    metadata.loc[metadata.index>cut]+=10000
    after=dataset(polluted,metadata,**settings)
    i=s["dates"].get_loc(cut)
    np.testing.assert_allclose(s["x"][i],after["x"][i],equal_nan=True)
    x,_=standardize(s["x"],tr)
    torch.manual_seed(10)
    model=Bottleneck(60,x.shape[2],5,16,3,16)
    h,z=model.encode(x[-15:])
    y=torch.as_tensor(s["ys"][-15:])
    def energy(code):
        residual=h+model.dictionary(code)-y
        return .5*residual.square().sum(1)+.04*code.abs().sum(1)+.05*(code-z).square().sum(1)
    previous=energy(z)
    for k in range(1,11):
        current=energy(model.refine(h,z,y,.04,.1,k))
        assert (current<=previous+1e-5).all()
        previous=current
    print("Passed split purging, negative and missing prices, future perturbation, and iterative energy descent.")


if __name__=="__main__":
    main()
