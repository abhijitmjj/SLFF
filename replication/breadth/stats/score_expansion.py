"""Score dated native-price-change forecasts on a balanced, fixed market panel."""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["asset", "fold", "date", "target_date", "horizon"]
REFERENCE = ["persistence", "drift_train", "drift_252", "ar_ridge", "simple_selected"]
FOCAL = ["slff", "direct", "aux1"]
YEARS = [2013, 2015, 2017, 2019, 2021, 2023, 2025]
HORIZONS = [1, 5, 22]
SEEDS = [11, 29, 47]


def read_files(patterns):
    paths = sorted({Path(path) for pattern in patterns for path in glob.glob(pattern)})
    if not paths:
        raise ValueError(f"No forecast inputs matched {patterns}")
    frame = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    for key in ["date", "target_date"]:
        frame[key] = pd.to_datetime(frame[key]).dt.normalize()
    frame["fold"] = frame["fold"].astype(int)
    frame["horizon"] = frame["horizon"].astype(int)
    return frame


def matched_losses(model, baselines, focal, years, allow_subset, out):
    if model.duplicated(KEY + ["seed"]).any() or baselines.duplicated(KEY).any():
        raise ValueError("A forecast key is repeated")
    if not (model["target_date"] > model["date"]).all():
        raise ValueError("An outcome precedes its forecast origin")
    if not (model["date"].dt.year == model["fold"]).all():
        raise ValueError("Fold labels do not match origin dates")
    if set(model.horizon.unique()) != set(HORIZONS) or set(model.seed.unique()) != set(SEEDS):
        raise ValueError("Unexpected horizons or seeds")
    model = model[model.fold.isin(years)].copy()
    for col in ["actual", "origin_price", "persistence"] + focal:
        if not np.isfinite(model[col]).all():
            raise ValueError(f"Invalid neural input in {col}")
    all_keys = model.drop_duplicates(KEY)
    group = model.groupby(KEY, sort=False, observed=True)
    if not (group.size() == len(SEEDS)).all():
        raise ValueError("Missing seed at one or more market origins")
    for col in ["actual", "origin_price", "persistence"]:
        if (group[col].max() - group[col].min()).abs().max() > 1e-9:
            raise ValueError(f"Neural seeds disagree on {col}")
    baselines = baselines[baselines.fold.isin(years) & baselines.asset.isin(model.asset.unique())].copy()
    audit = all_keys[KEY].merge(baselines[KEY], on=KEY, how="outer", indicator=True)
    support_audit = audit.groupby(["asset", "fold", "_merge"], observed=True).size().rename("horizon_origins").reset_index()
    support_audit.to_csv(out/"support_overlap.csv",index=False)
    acceptable = ["both", "right_only"] if allow_subset else ["both"]
    if not audit["_merge"].isin(acceptable).all():
        raise ValueError(f"Forecast supports differ: {audit['_merge'].value_counts().to_dict()}")
    neural_errors = model[KEY].copy()
    for name in focal:
        neural_errors[name] = (model[name] - model["actual"]) ** 2
    daily = neural_errors.groupby(KEY, sort=False, observed=True, as_index=False).mean()
    daily = daily.merge(all_keys[KEY + ["actual", "origin_price", "persistence"]], on=KEY, validate="one_to_one")
    daily = daily.merge(baselines[KEY + ["actual", "origin_price"] + REFERENCE],
                        on=KEY, validate="one_to_one", suffixes=("", "_benchmark"))
    for col in ["actual", "origin_price", "persistence"]:
        if not np.allclose(daily[col], daily[col + "_benchmark"], rtol=5e-12, atol=5e-10):
            raise ValueError(f"The matched data disagree on {col}")
    if not np.allclose(daily["persistence"], 0, rtol=0, atol=1e-12):
        raise ValueError("Inputs must use native price changes, with persistence equal to zero")
    for name in REFERENCE:
        daily[name] = (daily[name] - daily.actual) ** 2
    if not np.isfinite(daily[focal + REFERENCE]).all().all():
        raise ValueError("A dated loss is nonfinite")
    return daily


def panel_support(daily, universe, years):
    full = pd.MultiIndex.from_product([universe, years, HORIZONS], names=["asset", "fold", "horizon"])
    support = daily.groupby(["asset", "fold", "horizon"]).size().reindex(full, fill_value=0).rename("origins").reset_index()
    complete = support.groupby("asset").origins.min()
    assets = sorted(complete[complete > 0].index)
    support["in_balanced_panel"] = support.asset.isin(assets)
    if not assets:
        raise ValueError("No market supplies all prespecified cells")
    return support, assets


def fold_matrix(daily, year, assets, models):
    sample = daily.loc[(daily.fold == year) & daily.asset.isin(assets)]
    dates = pd.Index(sorted(sample.date.unique()))
    idx = pd.MultiIndex.from_product([dates, assets, HORIZONS], names=["date", "asset", "horizon"])
    values = sample.set_index(["date", "asset", "horizon"])[models].reindex(idx)
    array = values.to_numpy().reshape(len(dates), len(assets), len(HORIZONS), len(models))
    mask = np.isfinite(array[..., 0])
    if not (mask[..., None] == np.isfinite(array)).all():
        raise ValueError("Model support differs within a cell")
    # All horizons are purged at the longest horizon by design.
    if not (mask == mask[..., :1]).all():
        raise ValueError("Horizons do not share complete daily origins")
    return np.nan_to_num(array), mask


def circular_sums(array, length):
    n = len(array)
    if not 1 <= length <= n:
        raise ValueError(f"Block length {length} invalid for {n} calendar dates")
    stacked = np.concatenate([array, array[:length-1]], axis=0)
    zero = np.zeros_like(array[:1])
    cumul = np.concatenate([zero, np.cumsum(stacked, axis=0)], axis=0)
    return cumul[length:] - cumul[:-length]


def resampled_log_errors(values, mask, length, draws, rng):
    n, assets, horizons, models = values.shape
    blocks, remainder = divmod(n, length)
    # Precomputed full and final partial circular block sums allow a shared
    # calendar draw for every observed market, horizon, model and benchmark.
    packed = np.concatenate([values, mask[..., None].astype(float)], axis=-1)
    full = circular_sums(packed, length)
    last = circular_sums(packed, remainder) if remainder else None
    out = np.empty((draws, assets, horizons, models))
    for start in range(0, draws, 128):
        stop = min(draws, start + 128)
        locations = rng.integers(n, size=(stop-start, blocks + bool(remainder)))
        sums = full[locations[:, :blocks]].sum(axis=1)
        if remainder:
            sums += last[locations[:, -1]]
        if (sums[..., -1] < 1).any() or (sums[..., :-1] <= 0).any():
            raise ValueError("An empty or zero-error bootstrap cell prevents log-ratio inference")
        out[start:stop] = 0.5 * np.log(sums[..., :-1] / sums[..., -1:])
    return out


def gain(log_ratio):
    return -100 * np.expm1(log_ratio)


def row(scope, level, name, ref, observed, sim, length, draws):
    # The point statistic is a mean log-RMSE ratio. Null is zero (no difference).
    extremes = np.count_nonzero(np.abs(sim - observed) >= abs(observed))
    lo, hi = np.quantile(sim, [0.025, 0.975])
    return dict(scope=scope, level=level, focal=name, comparator=ref, L=length, draws=draws,
                gain_pct=gain(observed), log_ratio=observed, ci_low_pct=gain(hi), ci_high_pct=gain(lo),
                p2_centered=(extremes + 1) / (draws + 1), extreme_draws=extremes)


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    focal = args.focal
    years = args.years
    neural = read_files(args.forecasts)
    benchmarks = read_files(args.benchmarks)
    universe = args.universe or sorted(neural.asset.unique())
    if set(neural.asset) - set(universe):
        raise ValueError("Neural predictions contain markets outside the specified universe")
    daily = matched_losses(neural, benchmarks, focal, years, args.allow_neural_subset, out)
    support, assets = panel_support(daily, universe, years)
    support.to_csv(out/"support.csv", index=False)
    all_models = focal + REFERENCE
    matrices = [fold_matrix(daily, year, assets, all_models) for year in years]
    counts = np.stack([mask.sum(axis=0) for _, mask in matrices])
    errors = np.stack([value.sum(axis=0) / mask.sum(axis=0)[..., None] for value,mask in matrices])
    if (errors <= 0).any():
        raise ValueError("A zero cell MSE makes the registered ratio undefined")
    official = 0.5 * np.log(errors)
    cell_rows, loo, summary = [], [], []
    pairs = [(i, all_models.index(ref)) for i, name in enumerate(focal)
             for ref in REFERENCE + ([args.matched_direct] if args.matched_direct in focal and name != args.matched_direct else [])]
    for fi, ri in pairs:
        ratio = official[..., fi] - official[..., ri]
        for yi, year in enumerate(years):
            for ai, asset in enumerate(assets):
                for hi, horizon in enumerate(HORIZONS):
                    lr = ratio[yi, ai, hi]
                    cell_rows.append(dict(fold=year,asset=asset,horizon=horizon,days=counts[yi,ai,hi],
                        focal=all_models[fi],comparator=all_models[ri],focal_rmse=np.sqrt(errors[yi,ai,hi,fi]),
                        reference_rmse=np.sqrt(errors[yi,ai,hi,ri]),log_ratio=lr,gain_pct=gain(lr)))
        for axis, levels, unit in [(0, years, "fold"), (1, assets, "asset")]:
            if len(levels) < 2:
                continue
            for j, level in enumerate(levels):
                loo.append(dict(focal=all_models[fi],comparator=all_models[ri],omitted_unit=unit,omitted=level,
                                gain_pct=gain(np.delete(ratio,j,axis=axis).mean())))
        summary.append(dict(focal=all_models[fi],comparator=all_models[ri],
                            geometric_gain_pct=gain(ratio.mean()),arithmetic_gain_pct=gain(ratio).mean(),
                            winning_cells=int((ratio < 0).sum()),cells=ratio.size,
                            winning_assets=int((ratio.mean(axis=(0,2)) < 0).sum()),assets=len(assets),
                            winning_folds=int((ratio.mean(axis=(1,2)) < 0).sum()),folds=len(years)))
    pd.DataFrame(cell_rows).to_csv(out/"cell_metrics.csv",index=False)
    pd.DataFrame(loo).to_csv(out/"leave_one_out.csv",index=False)
    pd.DataFrame(summary).to_csv(out/"descriptive_summary.csv",index=False)

    aggregate = []
    for length in args.blocks:
        rng = np.random.default_rng(args.seed + length)
        pooled = np.zeros((args.draws,len(assets),len(HORIZONS),len(all_models)))
        by_year = np.empty((args.draws,len(years),len(all_models)))
        for yi, (values, mask) in enumerate(matrices):
            sampled = resampled_log_errors(values, mask, length, args.draws, rng)
            pooled += sampled / len(years)
            by_year[:, yi] = sampled.mean(axis=(1,2))
        for fi, ri in pairs:
            obs = official[..., fi] - official[..., ri]
            sims = pooled[..., fi] - pooled[..., ri]
            year_sims = by_year[..., fi] - by_year[..., ri]
            parts = [("all","all",obs.mean(),sims.mean(axis=(1,2)))]
            parts += [("asset",asset,obs[:,j,:].mean(),sims[:,j,:].mean(axis=1)) for j,asset in enumerate(assets)]
            parts += [("horizon",h,obs[:,:,j].mean(),sims[:,:,j].mean(axis=1)) for j,h in enumerate(HORIZONS)]
            parts += [("fold",year,obs[j,:,:].mean(),year_sims[:,j]) for j,year in enumerate(years)]
            for scope, level, estimate, draws in parts:
                aggregate.append(row(scope,level,all_models[fi],all_models[ri],estimate,draws,length,args.draws))
        print("Completed synchronized calendar block length", length, flush=True)
    table = pd.DataFrame(aggregate)
    table.to_csv(out/"aggregate_results.csv",index=False)
    primary = table[(table.scope == "all") & (table.focal == focal[0]) & (table.L == 22)]
    gate = primary[primary.comparator.isin(["simple_selected", "persistence", "drift_train"])]
    decision = {
        "focal":focal[0], "assets":list(assets), "years":years, "horizons":HORIZONS, "seeds":SEEDS,
        "excluded":sorted(set(universe)-set(assets)), "registered_block_length":22, "rng_base_seed":args.seed,
        "draws_each_length":args.draws, "positive_lower_bounds_for_all_three":bool(len(gate)==3 and (gate.ci_low_pct>0).all()),
        "negative_upper_bound_against_selector":bool((gate.loc[gate.comparator=="simple_selected","ci_high_pct"]<0).all()),
        "min_origins_per_cell":int(counts.min()), "max_origins_per_cell":int(counts.max()),
        "calendar_sizes":{str(y):len(v) for y,(v,_) in zip(years,matrices)},
        "uncertainty":"Conditional on the specified fitted models, years and markets. Common calendar dates resampled within year. All horizons share within-market origin support. Model seeds are averaged in squared-loss space.",
    }
    (out/"panel_decision.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(primary[["focal","comparator","gain_pct","ci_low_pct","ci_high_pct","p2_centered"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecasts", nargs="+", required=True, help="One or more CSV/CSV.GZ paths or glob patterns")
    parser.add_argument("--benchmarks", nargs="+", required=True, help="Native-price-change baseline forecasts")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--universe", nargs="+", help="All eligible market identifiers, even if some fits are missing")
    parser.add_argument("--focal", nargs="+", default=FOCAL, help="First column is registered focal method")
    parser.add_argument("--matched-direct", default="direct", help="Optional directly trained column for matched neural comparisons")
    parser.add_argument("--allow-neural-subset", action="store_true", help="Allow benchmark-only origins; write all overlap counts")
    parser.add_argument("--years", nargs="+",type=int,default=YEARS)
    parser.add_argument("--blocks", nargs="+",type=int,default=[22,44,66])
    parser.add_argument("--draws", type=int, default=9999)
    parser.add_argument("--seed", type=int, default=9202601)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
