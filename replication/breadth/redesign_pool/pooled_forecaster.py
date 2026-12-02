"""Pooled, volatility-scaled OHLCV correction to last-close forecasts."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits


HORIZONS = (1, 5, 22)
HISTORICAL_YEARS = (2013, 2015, 2017, 2019, 2021, 2023, 2025)
GROUPS = {"silver":"metals", "brent":"energy", "gasoline":"energy", "heating_oil":"energy",
          "natural_gas":"energy", "corn":"grains", "soybeans":"grains", "wheat":"grains",
          "cocoa":"softs", "coffee":"softs", "sugar":"softs", "live_cattle":"livestock"}


def raw_frame(data, last_year):
    metadata = json.loads((data / "manifest.json").read_text())
    result = {}
    for instrument in metadata["instruments"]:
        asset = instrument["asset"]
        # Historical fitting never parses a single 2026 OHLCV number.
        with (data / instrument["raw_path"]).open("rb") as stream:
            rows = [next(stream)]
            for line in stream:
                if line[:4] > str(last_year).encode():
                    break
                rows.append(line)
        ohlcv = pd.read_csv(io.BytesIO(b"".join(rows)), parse_dates=["data"], float_precision="round_trip")
        ohlcv = ohlcv.loc[ohlcv.data.dt.weekday < 5].set_index("data").sort_index()
        if ohlcv.index.has_duplicates or not np.isfinite(ohlcv.Close).all():
            raise ValueError("Duplicate date or missing close in " + asset)
        result[asset] = ohlcv
    if set(result) != set(GROUPS):
        raise ValueError("Incomplete fixed external market universe")
    return result


def create_features(raw):
    frames = {}
    for asset, ohlcv in raw.items():
        close = ohlcv.Close
        diff = close.diff()
        sigma = diff.pow(2).rolling(20).mean().pow(.5).replace(0,np.nan)
        long_sigma = diff.pow(2).rolling(60).mean().pow(.5).replace(0,np.nan)
        f = pd.DataFrame({"asset":asset, "origin_price":close, "sigma":sigma},index=close.index)
        for q in HORIZONS:
            f[f"x_move{q}"] = close.diff(q) / (sigma * np.sqrt(q))
            f[f"y{q}"] = close.shift(-q) - close
            f[f"target{q}"] = pd.Series(close.index, index=close.index).shift(-q)
        spread = ohlcv.High - ohlcv.Low
        f["x_vol_ratio"] = sigma / long_sigma
        f["x_gap"] = (ohlcv.Open - close.shift(1)) / sigma
        f["x_intraday"] = (close - ohlcv.Open) / sigma
        f["x_range"] = spread / sigma
        f["x_location"] = (close - ohlcv.Low) / spread.where(spread>0) - .5
        log_volume = np.log1p(ohlcv.Volume.where(ohlcv.Volume>=0))
        f["x_volume_surprise"] = (log_volume - log_volume.rolling(20,min_periods=20).median()).shift(1)
        for q in (1,5,22):
            f[f"x_move{q}_vol"] = f[f"x_move{q}"] * f.x_vol_ratio
        frames[asset] = f
    for q in (1,5):
        universe = pd.DataFrame({a:f[f"x_move{q}"] for a,f in frames.items()}).sort_index().ffill()
        for asset, f in frames.items():
            known = universe.reindex(f.index - pd.Timedelta(days=1), method="ffill")
            known.index = f.index
            all_peers = known.drop(columns=asset)
            peer_members = [b for b in all_peers if GROUPS[b]==GROUPS[asset]]
            sector = all_peers[peer_members] if peer_members else all_peers
            f[f"x_overall{q}"] = all_peers.median(axis=1)
            f[f"x_sector{q}"] = sector.median(axis=1)
            f[f"x_overall_relative{q}"] = f[f"x_move{q}"] - f[f"x_overall{q}"]
            f[f"x_sector_relative{q}"] = f[f"x_move{q}"] - f[f"x_sector{q}"]
    for asset, f in frames.items():
        for name in sorted(GROUPS):
            f[f"x_asset_{name}"] = float(asset==name)
        for sector in sorted(set(GROUPS.values())):
            f[f"x_group_{sector}"] = float(GROUPS[asset]==sector)
    frame = pd.concat(frames.values()).rename_axis("date").reset_index()
    return frame.replace([np.inf,-np.inf], np.nan)


def read_support(calendar, years):
    keys = ["asset", "date", "target_date", "split", "fold", "horizon"]
    dates = []
    for asset in GROUPS:
        s = pd.read_csv(calendar / f"eligible_{asset}.csv.gz", usecols=keys,
                        parse_dates=["date", "target_date"])
        s = s[(s.horizon==22)&s.fold.isin(years)].copy()
        s["split"] = s.split.replace({"val":"validation","valid":"validation","training":"train"})
        if s.duplicated(["fold","asset","date"]).any() or not s.asset.eq(asset).all():
            raise ValueError("Duplicate or mislabelled calendar for " + asset)
        dates.append(s)
    return pd.concat(dates,ignore_index=True)


def processed_fit(train, features):
    x = train[features].to_numpy().copy()
    with np.errstate(invalid="ignore"):
        medians = np.nanmedian(x, axis=0)
    medians = np.nan_to_num(medians)
    x = np.where(np.isfinite(x),x,medians)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std==0] = 1.
    return np.clip((x-mean)/std,-8,8), (medians,mean,std)


def train_candidate(name, train, features, q):
    x, preprocess = processed_fit(train, features)
    target = train[f"y{q}"].to_numpy() / (train.sigma.to_numpy()*np.sqrt(q))
    if not np.isfinite(target).all():
        raise ValueError("Model-eligible training target or volatility is invalid")
    if name=="ridge":
        estimator=Ridge(alpha=float(len(train)),fit_intercept=True,solver="cholesky")
    else:
        estimator=HistGradientBoostingRegressor(max_depth=2, max_iter=80, learning_rate=.05,
                 min_samples_leaf=100,l2_regularization=10,early_stopping=False,random_state=811)
    estimator.fit(x, target)
    return dict(estimator=estimator, preprocess=preprocess, features=features, q=q)


def predict(state, sample):
    x = sample[state["features"]].to_numpy()
    median,mean,std=state["preprocess"]
    x=np.where(np.isfinite(x),x,median)
    scaled=state["estimator"].predict(np.clip((x-mean)/std,-8,8))
    return scaled * sample.sigma.to_numpy() * np.sqrt(state["q"])


def validation_loss(sample, q, predictions):
    target=sample[f"y{q}"].to_numpy()
    sq=pd.DataFrame({"asset":sample.asset.to_numpy(),"candidate":np.square(target-predictions),
                     "persistence":np.square(target)}).groupby("asset").mean()
    if len(sq)!=len(GROUPS) or not sq.persistence.gt(0).all():
        raise ValueError("Incomplete market basket")
    return (sq.candidate/sq.persistence).mean()


def clipped_slope(cross, energy):
    return np.clip(cross/energy,0.,1.) if energy>0 else 0.


def calibrate(sample, q, predicted):
    target = sample[f"y{q}"].to_numpy()
    moment = pd.DataFrame({"asset":sample.asset.to_numpy(), "cross":target*predicted,
                           "energy":predicted**2, "target2":target**2}).groupby("asset").mean()
    if not moment.target2.gt(0).all() or len(moment)!=len(GROUPS):
        raise ValueError("Degenerate calibration sample")
    norm=moment.div(moment.target2, axis=0)
    pooled=clipped_slope(norm.cross.mean(), norm.energy.mean())
    weights, audit={}, []
    for asset, row in norm.iterrows():
        local=clipped_slope(row.cross,row.energy)
        weights[asset]=.5*(pooled+local)
        audit.append({"asset":asset, "calibration_cross":row.cross,"calibration_energy":row.energy,
                      "global_weight":pooled, "local_weight":local, "weight":weights[asset]})
    return weights, audit


def merge_sample(raw_features, dates):
    merged = dates.merge(raw_features,on=["asset","date"],how="left",validate="many_to_one")
    if not merged.sigma.gt(0).all() or not merged.target_date.eq(merged.target22).all():
        raise ValueError("Raw price features and matched origin/target coverage do not agree")
    return merged.sort_values(["date","asset"])


def estimate_year(sample, year, features):
    train = sample[sample.split=="train"]
    at=pd.Timestamp(f"{year-2}-01-01")
    early=train.loc[train.target22<at]
    selection=train.loc[train.date>=at]
    calibration=sample[sample.split=="validation"]
    if min(len(early),len(selection),len(calibration))==0:
        raise ValueError(f"Incomplete nested validation partitions for {year}")
    if not (early.target22.max()<selection.date.min() and
            selection.target22.max()<calibration.date.min() and calibration.target22.max().year==year-1):
        raise ValueError("A label crossed a selection boundary")
    states, decisions, slopes = {}, [], []
    for q in HORIZONS:
        losses = {}
        for name in ("ridge","hgb"):
            candidate=train_candidate(name,early,features,q)
            losses[name]=validation_loss(selection,q,predict(candidate,selection))
        winner=min(losses, key=losses.get)
        state=train_candidate(winner,train,features,q)
        weights, audit=calibrate(calibration,q,predict(state,calibration))
        state.update(name=winner,weights=weights)
        states[q]=state
        slopes.extend({**r,"fold":year,"horizon":q} for r in audit)
        decisions.append({"fold":year,"horizon":q,"architecture":winner,
            "ridge_selection_relative_mse":losses["ridge"],"hgb_selection_relative_mse":losses["hgb"],
            "early_fit_end":early.target22.max(),"choice_start":selection.date.min(),
            "choice_end":selection.target22.max(),"fit_end":train.target22.max(),
            "calibration_start":calibration.date.min(),"calibration_end":calibration.target22.max(),
            "n_early":len(early),"n_choice":len(selection),"n_final_fit":len(train),
            "n_calibration":len(calibration)})
    return states, decisions, slopes


def issue(states, sample, year):
    parts=[]
    for q, state in states.items():
        raw=predict(state,sample)
        weights=sample.asset.map(state["weights"]).to_numpy()
        if not np.isfinite(raw).all() or not np.isfinite(weights).all():
            raise ValueError("Nonfinite forecast")
        parts.append(pd.DataFrame({"asset":sample.asset,"date":sample.date,
            "target_date":sample[f"target{q}"],"horizon":q,"fold":year,
            "origin_price":sample.origin_price,"actual":sample[f"y{q}"],
            "actual_price":sample.origin_price+sample[f"y{q}"],"seed":0,"persistence":0.,
            "pooled":weights*raw,"pooled_raw":raw}))
    return pd.concat(parts,ignore_index=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--calendar",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=["historical","lock","issue"],required=True)
    p.add_argument("--state",type=Path,help="Fitted coefficients and calibration, required for protected use")
    args=p.parse_args()
    if args.mode!="historical" and args.state is None:
        p.error("--state is required")
    args.out.mkdir(parents=True,exist_ok=True)
    years=HISTORICAL_YEARS if args.mode=="historical" else (2026,)
    last=2026 if args.mode=="issue" else 2025
    features=create_features(raw_frame(args.data,last))
    xnames=[c for c in features if c.startswith("x_")]
    calendar=read_support(args.calendar,years)
    if args.mode=="lock":
        calendar=calendar[calendar.split!="test"]
    elif args.mode=="issue":
        calendar=calendar[calendar.split=="test"]
    master=merge_sample(features,calendar)
    decisions,calibration,predictions=[],[],[]
    for year in years:
        sample=master[master.fold==year]
        if args.mode=="issue":
            states=joblib.load(args.state)
        else:
            states, choice, weights=estimate_year(sample,year,xnames)
            decisions.extend(choice)
            calibration.extend(weights)
        if args.mode=="lock":
            args.state.parent.mkdir(parents=True,exist_ok=True)
            joblib.dump(states,args.state,compress=3)
        else:
            test=sample[sample.split=="test"]
            if test.empty or test.date.min().year!=year or (year==2026 and test.date.min()<pd.Timestamp("2026-02-17")):
                raise ValueError("Unexpected test calendar")
            predictions.append(issue(states,test,year))
        print(f"{args.mode}: {year} complete",flush=True)
    if decisions:
        pd.DataFrame(decisions).to_csv(args.out/"choices.csv",index=False)
        pd.DataFrame(calibration).to_csv(args.out/"attenuation.csv",index=False)
    if predictions:
        result=pd.concat(predictions,ignore_index=True)
        for asset, chunk in result.groupby("asset"):
            chunk.to_csv(args.out/f"forecasts_{asset}.csv.gz",index=False,
                         compression={"method":"gzip","mtime":0})
    if args.mode=="lock":
        digest=hashlib.sha256(args.state.read_bytes()).hexdigest()
        (args.out/"locked_state_sha256.txt").write_text(digest+"\n")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
