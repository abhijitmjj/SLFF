"""Independently rebuild calendars, baseline forecasts, and balanced-panel RMSE ratios."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = ("silver", "gasoline", "live_cattle", "brent", "cocoa", "coffee",
          "natural_gas", "heating_oil", "wheat", "corn", "soybeans", "sugar")
YEARS = range(2013, 2026, 2)
Q = (1, 5, 22)
SEEDS = {11, 29, 47}
FOCAL = ("slff", "direct", "aux1")
SIMPLE = ("persistence", "drift_train", "drift_252", "ar_ridge")
KEY = ["asset", "fold", "horizon", "date", "target_date"]


def check_close(left, right, label, atol=2e-7, rtol=2e-8):
    a, b = np.asarray(left), np.asarray(right)
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, err_msg=label)


def eligible_positions(prices):
    # Four own-price features must be available at all 60 input positions. Their
    # denominators are two moving RMS differences and one lagged moving RMS.
    one = prices.diff()
    vol20 = (one * one).rolling(20).mean().pow(.5)
    vol60 = (one * one).rolling(60).mean().pow(.5)
    feats = pd.concat([one / vol20.shift(1), prices.diff(5)/(np.sqrt(5)*vol20),
                       prices.diff(20)/(np.sqrt(20)*vol20), vol20/vol60], axis=1)
    valid = pd.Series(np.isfinite(feats.to_numpy()).all(axis=1), index=prices.index)
    complete = valid.astype(int).rolling(60).sum().eq(60).to_numpy()
    loc = np.flatnonzero(complete & vol20.gt(0).to_numpy())
    return loc[loc + max(Q) < len(prices)]


def history_masks(prices, loc, fold):
    begin = prices.index.year.to_numpy()[loc]
    last = prices.index.year.to_numpy()[loc + max(Q)]
    return dict(train=loc[(begin >= fold-7) & (last <= fold-2)],
                validation=loc[(begin >= fold-1) & (last <= fold-1)],
                test=loc[(begin >= fold) & (last <= fold)])


def audit_calendar(rows, series, indices, fold):
    for split, idx in indices.items():
        eligible = rows.loc[(rows.fold == fold) & (rows.split == split)]
        assert len(eligible) == len(idx)*len(Q)
        for q in Q:
            observed = eligible.loc[eligible.horizon == q].sort_values("date")
            assert observed.date.to_list() == list(series.index[idx])
            assert observed.target_date.to_list() == list(series.index[idx+q])
            check_close(observed.origin_price, series.iloc[idx], "origin")
            check_close(observed.actual_price, series.iloc[idx+q], "actual price")
            check_close(observed.actual, series.to_numpy()[idx+q] - series.to_numpy()[idx], "target")


def ar_candidates(series, history, q):
    price = series.to_numpy()
    delta = np.diff(price, prepend=np.nan)
    tr, va, te = (history[s] for s in ("train", "validation", "test"))
    observed = price[tr+q]-price[tr]
    result = []
    for order in [1, 5, 22]:
        lags = np.arange(order)
        matrices = [delta[idx[:, None]-lags] for idx in [tr, va, te]]
        mean, std = np.mean(matrices[0], axis=0), np.std(matrices[0], axis=0)
        standard = [(m-mean)/np.where(std == 0, 1., std) for m in matrices]
        # With centered training inputs and a free intercept, the intercept is the target mean.
        x = standard[0]
        for alpha in [.01, .1, 1.]:
            gram = x.T@x / len(x) + alpha*np.eye(order)
            coef = np.linalg.solve(gram, x.T@(observed - np.mean(observed))/len(x))
            val = np.mean(observed) + standard[1]@coef
            te_pred = np.mean(observed) + standard[2]@coef
            mse = np.mean((price[va+q] - price[va] - val)**2)
            result.append((mse, order, alpha, val, te_pred))
    return min(result, key=lambda fit: fit[0])


def check_bench(series, history, year, q, frame, selection):
    train_prices = series.loc[(series.index.year >= year-7) & (series.index.year <= year-2)]
    increments = np.diff(train_prices.to_numpy())
    idx = history["validation"]
    actual = series.to_numpy()[idx+q]-series.to_numpy()[idx]
    ar_loss, order, alpha, ar_val, ar_test = ar_candidates(series, history, q)
    val_pred = [0., q*increments.mean(), q*increments[-252:].mean(), ar_val]
    test_pred = [*val_pred[:3], ar_test]
    val_errors = [np.mean((actual-v)**2) for v in val_pred]
    for name, val_mse, prediction in zip(SIMPLE, val_errors, test_pred):
        check_close(selection["val_mse_"+name], val_mse, "validation "+name)
        check_close(frame[name], prediction, "test "+name)
    check_close([selection.ar_order, selection.ar_alpha], [order, alpha], "selected AR configuration")
    check_close(selection.drift_n, len(increments), "drift n")
    selected = int(np.argmin(val_errors))
    assert selection.selected_name == SIMPLE[selected] and frame.selected_name.eq(SIMPLE[selected]).all()
    check_close(frame.simple_selected, test_pred[selected], "selection from validation only")


def read_forecasts(path):
    return pd.read_csv(path, parse_dates=["date", "target_date"])


def run(args):
    panel = pd.read_csv(args.prices, index_col="date", parse_dates=["date"])
    panel = panel.loc["2007-01-01":"2025-12-31"]
    assert set(panel.columns) == set(ASSETS)
    cell_records, dated_confirmatory = [], []
    n_test = n_calendar = n_fit = n_baselines = 0
    for asset in ASSETS:
        series = panel[asset].dropna().sort_index()
        assert series.index.is_unique
        loc = eligible_positions(series)
        full = read_forecasts(args.model / f"forecasts_{asset}.csv.gz")
        eligible = read_forecasts(args.model / f"eligible_{asset}.csv.gz")
        bench = read_forecasts(args.bench / f"forecasts_{asset}.csv.gz")
        selection = pd.read_csv(args.bench / f"selection_{asset}.csv")
        assert not full.duplicated(KEY+["seed"]).any()
        assert not eligible.duplicated(KEY+["split"]).any()
        assert not bench.duplicated(KEY).any()
        joined = full.merge(bench, on=KEY, how="outer", validate="many_to_one",
                            suffixes=("", "_bench"), indicator=True)
        assert joined["_merge"].eq("both").all(), "unpaired dates"
        assert joined.groupby(KEY)["seed"].agg(lambda x: set(x) == SEEDS).all()
        for col in ["origin_price", "actual_price", "actual", "persistence"]:
            check_close(joined[col],joined[col+"_bench"],col)
        assert (joined.persistence == 0).all()
        fit_file = pd.read_csv(args.model / f"fit_{asset}.csv")
        for year in YEARS:
            history = history_masks(series, loc, year)
            sufficient = all(len(history[s]) >= m for s,m in zip(["train","validation","test"],[250,32,32]))
            if not sufficient:
                assert not joined.fold.eq(year).any()
                continue
            audit_calendar(eligible, series, history, year)
            expected = eligible.loc[(eligible.fold==year)&eligible.split.eq("test"), KEY]
            obs = full.loc[full.fold==year,KEY].drop_duplicates()
            assert len(obs.merge(expected, on=KEY, how="inner", validate="one_to_one")) == len(obs) == len(expected)
            fits = fit_file[fit_file.fold==year]
            assert len(fits)==9 and set(fits.method)==set(FOCAL) and set(fits.seed)==SEEDS
            assert not fits.duplicated(["method","seed"]).any()
            for k, split in zip(["train_n","val_n","test_n"],["train","validation","test"]):
                assert fits[k].eq(len(history[split])).all()
            n_fit += len(fits)
            for q in Q:
                bench_cell = bench[(bench.fold==year)&(bench.horizon==q)].sort_values("date")
                sel = selection[(selection.fold==year)&(selection.horizon==q)]
                assert len(sel)==1
                check_bench(series,history,year,q,bench_cell,sel.iloc[0])
                n_baselines+=1
        n_test += len(full)
        n_calendar += len(eligible)
        cols = [*FOCAL,*SIMPLE, "simple_selected"]
        daily = joined[KEY].copy()
        daily[cols] = np.square(joined[cols].to_numpy() - joined["actual"].to_numpy()[:,None])
        # This is conditional mean risk across fitted seeds, not risk of their prediction average.
        daily = daily.groupby(KEY,as_index=False)[cols].mean()
        cell = daily.groupby(["asset","fold","horizon"],as_index=False)[cols].mean()
        cell_records.append(cell)
        dated_confirmatory.append(daily[KEY+["slff","simple_selected"]])
    cells = pd.concat(cell_records,ignore_index=True)
    assert len(cells) and (cells[FOCAL[0]] > 0).all()
    support = cells.groupby("asset").size()
    stat = pd.read_csv(args.stats/"aggregate_results.csv")
    errors = []
    for focal in FOCAL:
        for comparator in [*SIMPLE, "simple_selected"]:
            log_ratio = .5*np.log(cells[focal] / cells[comparator])
            gains = 100*(-np.expm1(np.mean(log_ratio)))
            row = stat[stat.scope.eq("all") & stat.focal.eq(focal) & stat.comparator.eq(comparator)]
            if row.empty:
                continue
            check_close(row.gain_pct, gains, "aggregate equal-weight skill",atol=1e-9)
            errors.append(abs(float(row.gain_pct.iloc[0])-float(gains)))
    assert errors, "No matching published comparisons"
    out = dict(markets=len(support), groups=len(cells), cells_by_market=support.to_dict(), calibrated_fits=n_fit,
               checked_train_val_test_horizon_rows=n_calendar, checked_neural_test_seed_horizon_rows=n_test,
               checked_validation_selected_rules=n_baselines,
               aggregate_comparisons_matched=len(errors), largest_aggregate_deviation_percentage_points=max(errors))
    return out, pd.concat(dated_confirmatory,ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ["prices","model","bench","stats","out"]:
        ap.add_argument("--"+name,required=True,type=Path)
    args = ap.parse_args()
    checks,daily = run(args)
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"independent_audit.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(json.dumps(checks,indent=2))


if __name__=="__main__":
    main()
