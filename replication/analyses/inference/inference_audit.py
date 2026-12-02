"""Audit matched forecast-loss inference directly from dated model predictions.

python inference_audit.py --root . --out inference_results
The root contains output/, output_2026/, results/lstm_panel/ and data/.
"""
import argparse
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
from scipy.stats import beta, norm


def holm(p):
    values = np.asarray(p, dtype=float)
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        values[order] * np.arange(len(values), 0, -1)))
    return adjusted


def price_calendar(path):
    prices = pd.read_csv(path, parse_dates=["date"])
    if "asset" in prices:
        return {a: pd.Index(v.date.dropna().unique()).sort_values()
                for a, v in prices.groupby("asset")}
    return {a: pd.Index(prices.loc[prices[a].notna(), "date"]).sort_values()
            for a in prices if a != "date"}


def compact_losses(path, later):
    d = pd.read_csv(path, parse_dates=["date", "target_date"])
    d = d[d.model.isin(["slff", "direct_sparse"]) & d.split.eq("test")].copy()
    if later:
        d = d[d.date.ge("2026-02-17") & d.target_date.le("2026-10-23")].copy()
    keys = ["asset", "horizon", "fold", "date"]
    assert not d.duplicated(keys + ["model", "seed"]).any()
    assert d.groupby(keys).actual.nunique().eq(1).all()
    assert d.groupby(keys + ["model"]).seed.nunique().eq(3).all()
    d["sq"] = (d.prediction - d.actual) ** 2
    return d.groupby(keys + ["model"], as_index=False).sq.mean()


def recurrent_losses(path):
    d = pd.read_csv(path, parse_dates=["date"]).rename(columns={"year": "fold"})
    d = d[d.model.isin(["teacher10", "direct"])].copy()
    d["sq"] = (d.deployed - d.y) ** 2
    assert not d.duplicated(["asset", "horizon", "fold", "date", "model"]).any()
    return d


def groups(index, calendar):
    dates = pd.DatetimeIndex(index.get_level_values("date"))
    folds = np.asarray(index.get_level_values("fold"))
    positions = calendar.get_indexer(dates)
    assert (positions >= 0).all()
    gap = (np.diff(positions) != 1) | (np.diff(folds) != 0)
    gap |= np.diff(dates.values).astype("timedelta64[D]").astype(int) > 7
    return np.split(np.arange(len(index)), 1 + np.flatnonzero(gap))


def tables(x, partitions, block):
    out = []
    for ids in partitions:
        part = x[ids]
        n = len(ids)
        starts = np.arange(n)
        length = min(n, block)
        nfull, remaining = divmod(n, length)
        cumulative = np.vstack([np.zeros(2), np.tile(part, (2, 1)).cumsum(axis=0)])
        whole = cumulative[starts + length] - cumulative[starts]
        tail = cumulative[starts + remaining] - cumulative[starts]
        out.append((n, nfull, remaining, whole, tail))
    return out


def sums(t, rng, draws):
    tot = np.zeros((draws, 2))
    for n, nfull, remaining, whole, tail in t:
        tot += whole[rng.integers(0, n, size=(draws, nfull))].sum(axis=1)
        if remaining:
            tot += tail[rng.integers(0, n, size=draws)]
    return tot


def binomial_ci(k, n):
    low = 0. if k == 0 else beta.ppf(.025, k, n-k+1)
    high = 1. if k == n else beta.ppf(.975, k+1, n-k)
    return low, high


def hac(x, partitions, block):
    # For independent segments estimate their variances about their own means.
    # At most block-1 Bartlett-weighted autocovariances per segment, no wrapping.
    n = len(x)
    total = 0.
    for idx in partitions:
        v = x[idx] - np.mean(x[idx])
        total += v @ v
        for lag in range(1, min(len(v),block)):
            total += 2 * (1-lag/block) * (v[lag:] @ v[:-lag])
    return np.sqrt(max(total, 0)) / n


def inference(x, parts, length, rng, repeats, exact_archival=False):
    n = len(x)
    f, b = x.mean(0)
    d = x[:, 1] - x[:, 0]
    obs = b - f
    observed_ratio = np.sqrt(f/b)
    gain_obs = 100*(1-observed_ratio)
    t = tables(x, parts, length)
    if exact_archival:
        boot = sums(t, rng, repeats) / n
    else:
        chunk = 3000
        boot = np.concatenate([sums(t, rng, min(chunk,repeats-i))
                               for i in range(0,repeats,chunk)]) / n
    diff = boot[:,1] - boot[:,0]
    gain = 100*(1-np.sqrt(boot[:,0]/boot[:,1]))
    centered = diff - obs
    k = int(np.count_nonzero(np.abs(centered) >= abs(obs)))
    lo, hi = binomial_ci(k, repeats)
    intervals = np.quantile(gain, [.025,.975])
    gain_influence = 50 * observed_ratio * (x[:,1]/b - x[:,0]/f)
    se_diff = hac(d, parts, length)
    se_gain = hac(gain_influence, parts, length)
    return dict(days=n, segments=len(parts), block_sessions=length,
                draws=repeats, focal_rmse=np.sqrt(f), direct_rmse=np.sqrt(b),
                gain_pct=gain_obs, gain_ci_low=intervals[0], gain_ci_high=intervals[1],
                delta_mse=obs, bootstrap_se_delta=diff.std(ddof=1), extreme_draws=k,
                p_boot=(k+1)/(repeats+1), conditional_mc_lower=lo, conditional_mc_upper=hi,
                censoring_floor=(k==0), se_hac_mse=se_diff, z_hac_mse=obs/se_diff,
                p_hac_mse=2*norm.sf(abs(obs/se_diff)), se_hac_gain=se_gain,
                z_hac_gain=gain_obs/se_gain, p_hac_gain=2*norm.sf(abs(gain_obs/se_gain)),
                null_lower_extremes=int(sum(centered <= -abs(obs))),
                null_upper_extremes=int(sum(centered >= abs(obs))))


def adjust(frame):
    keys = ["panel","window"]
    for col in ("p_boot","p_hac_mse","p_hac_gain"):
        frame[col+"_holm"] = frame.groupby(keys)[col].transform(holm)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--draws",type=int,default=99999)
    ap.add_argument("--gold-draws",type=int,default=999999)
    args=ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panels=[("historical",compact_losses(args.root/"output/predictions.csv",False),
             "slff","direct_sparse","prices.csv"),
            ("later",compact_losses(args.root/"output_2026/predictions.csv",True),
             "slff","direct_sparse","prices_to_2026_10.csv"),
            ("recurrent",recurrent_losses(args.root/"results/lstm_panel/predictions.csv.gz"),
             "teacher10","direct","prices.csv")]
    full=[]; small=[]
    for panel,losses,teacher,direct,calendar_name in panels:
        cal = price_calendar(args.root/"data"/calendar_name)
        for (asset,h), rows in losses.groupby(["asset","horizon"]):
            grid=rows.pivot(index=["fold","date"],columns="model",values="sq").sort_index()
            assert grid[[teacher,direct]].notna().all().all()
            parts=groups(grid.index,cal[asset])
            x=grid[[teacher,direct]].to_numpy()
            for window in (10,20,40):
                length=max(window,h)
                ids=dict(panel=panel,asset=asset,horizon=h,window=window)
                # The first stream recreates the 4,999-draw protocol verbatim;
                # the new stream uses an independent seed and bounded memory.
                seed=zlib.crc32(str((asset,h)).encode())+91072026
                archived=inference(x,parts,length,np.random.default_rng(seed),4999,True)
                small.append({**ids,**archived})
                audit_seed=zlib.crc32(f"paired-audit-{panel}-{asset}-{h}-{length}".encode())
                repeats=args.gold_draws if asset=="gold" and h==5 and panel in ("later","recurrent") else args.draws
                checked=inference(x,parts,length,np.random.default_rng(audit_seed),repeats)
                full.append({**ids,**checked})
        print(panel, "complete", flush=True)
    adjust(pd.DataFrame(full)).to_csv(args.out/"inference_audit.csv",index=False)
    adjust(pd.DataFrame(small)).to_csv(args.out/"inference_replay.csv",index=False)


if __name__ == "__main__":
    main()
