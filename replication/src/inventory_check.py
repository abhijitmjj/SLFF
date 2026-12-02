"""Independent forecast-origin test against next week's EIA inventory change.

Expected latent archive fields: asset, fold, split, seed, date, coordinate,
encoded. Only DEPLOYED encoder output is read. Refined outputs are ignored.
Dates denote market closes. Inventory levels are ex-post evaluation outcomes.
"""
import argparse
import csv
from datetime import date, timedelta
import gzip
from pathlib import Path

import numpy as np


WEEK = timedelta(days=7)
DAY = timedelta(days=1)
DEFAULT_ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, mode="rt", newline="") as handle:
        return list(csv.DictReader(handle))


def save(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def week_targets(inventory):
    levels = {date.fromisoformat(r["week_ending"]): float(r["stock_thousand_bbl"]) for r in inventory}
    return {t: (levels[t + WEEK] - level) / 1000 for t, level in levels.items()
            if t.weekday() == 4 and t + WEEK in levels}


def match_outcomes(dates, targets):
    # Use the previous Friday close; Thursday/Wednesday/Tuesday for exchange holidays.
    matched = []
    for friday, target in sorted(targets.items()):
        for back in range(4):
            origin = friday - back * DAY
            if origin in dates:
                matched.append((friday, origin, target, dates[origin]))
                break
    return matched


def calendar_terms(fridays):
    days = np.array([d.toordinal() for d in fridays])
    phase = 2 * np.pi * days / 365.2425
    return np.column_stack([np.ones(len(days)), np.sin(phase), np.cos(phase)])


def load_latents(path, asset):
    groups, dims = {}, set()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, mode="rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["asset"].upper() != asset.upper() or row["split"] not in ("validation", "test"):
                continue
            group = groups.setdefault((row["fold"], row["seed"]), {"val": {}, "test": {}})
            split = "val" if row["split"] == "validation" else "test"
            d = date.fromisoformat(row["date"])
            values = group[split].setdefault(d, {})
            coord = int(row["coordinate"])
            if coord in values:
                raise ValueError(f"Duplicate coordinate for {d}, {row['seed']}, {row['fold']}")
            values[coord] = float(row["encoded"])
            dims.add(coord)
    if not groups:
        raise ValueError("No matching validation/test latents found")
    coords = sorted(dims)
    for group in groups.values():
        for table in group.values():
            for d, values in table.items():
                table[d] = np.array([values[i] for i in coords])
                if not np.isfinite(table[d]).all():
                    raise ValueError(f"Nonfinite coordinate on {d}")
    return groups, [f"z{i}" for i in coords]


def select_and_score(groups, targets, columns):
    selections, ensemble = [], {}
    for (fold, seed), group in sorted(groups.items()):
        val = match_outcomes(group["val"], targets)
        test = [r for r in match_outcomes(group["test"], targets) if r[0].year == int(fold)]
        if not test:
            raise ValueError(f"No test data for {fold}, {seed}")
        first_test = min(group["test"])
        # Allow a 21-day gap from label week-end to first use; historical
        # publication timestamps and interim revisions are not reconstructed.
        val = [r for r in val if r[0] + WEEK + 21 * DAY < first_test]
        if len(val) < 24 or len(test) < 12:
            raise ValueError(f"Insufficient matched data for {fold}, {seed}: {len(val)}, {len(test)}")
        x = np.stack([r[3] for r in val])
        y = np.array([r[2] for r in val])
        x_mean, x_sd = x.mean(axis=0), x.std(axis=0)
        valid = x_sd > 1e-9
        if not valid.any():
            raise ValueError(f"All validation factors constant for {fold}, {seed}")
        x_centered = (x - x_mean) / np.where(valid, x_sd, 1)
        y_mean, y_sd = y.mean(), y.std()
        corr = x_centered.T @ ((y - y_mean) / y_sd) / len(y)
        j = int(np.argmax(np.where(valid, np.abs(corr), -1)))
        seasonal = np.linalg.lstsq(calendar_terms([r[0] for r in val]), y, rcond=None)[0]
        selections.append(dict(fold=fold, seed=seed, n_validation=len(val), n_test=len(test),
                               selected=columns[j], validation_corr=corr[j],
                               validation_first=val[0][0], validation_last=val[-1][0]))
        for friday, origin, target, z in test:
            draw = ensemble.setdefault((fold, friday), dict(fold=fold, origin=origin,
                target_week_ending=friday + WEEK, inventory_change_million_bbl=target,
                target_std=(target - y_mean)/y_sd, validation_mean=y_mean,
                calendar_prediction=float((calendar_terms([friday]) @ seasonal)[0]), scores=[],
                predictions=[]))
            if draw["origin"] != origin:
                raise ValueError("Model seeds use different forecast dates")
            score = (z[j] - x_mean[j]) / x_sd[j]
            draw["scores"].append(np.sign(corr[j]) * score)
            draw["predictions"].append(y_mean + y_sd * corr[j] * score)
    results = []
    seeds_per_fold = {fold: sum(f == fold for f, _ in groups) for fold, _ in groups}
    for row in ensemble.values():
        forecasts = row.pop("predictions")
        n_seeds = len(forecasts)
        if n_seeds != seeds_per_fold[row["fold"]]:
            raise ValueError("A market date is missing for one or more fitted seeds")
        row["oriented_score"] = np.mean(row.pop("scores"))
        row["inventory_prediction"] = np.mean(forecasts)
        row["n_seeds"] = n_seeds
        results.append(row)
    return selections, sorted(results, key=lambda r: r["origin"])


def measures(data):
    o, y, ys, score, guess, mean, seasonal = np.asarray(data).T
    rmse = lambda a: np.sqrt(np.mean(a*a))
    rho = np.corrcoef(score, ys)[0, 1] if np.std(score) > 0 and np.std(ys) > 0 else np.nan
    return np.array([rho, rmse(guess - y), rmse(y), rmse(mean - y), rmse(seasonal - y),
                     rmse(guess - y) - rmse(y)])


def summarize(rows, n_boot=4000):
    keys = ["corr", "rmse", "zero_rmse", "val_mean_rmse", "calendar_rmse", "rmse_minus_zero"]
    arr = np.array([[r["origin"].toordinal(), r["inventory_change_million_bbl"], r["target_std"],
                     r["oriented_score"], r["inventory_prediction"], r["validation_mean"],
                     r["calendar_prediction"]] for r in rows])
    folds = np.array([r["fold"] for r in rows])
    indices = [np.where(folds == fold)[0] for fold in sorted(set(folds))]
    pooled = dict(fold="pooled", n=len(arr), **dict(zip(keys, measures(arr))))
    rng = np.random.default_rng(20261122)
    draws = np.empty((n_boot, len(keys)))
    for i in range(n_boot):
        blocks = []
        for ix in indices:
            starts = rng.integers(0, len(ix), size=(len(ix) + 3) // 4)
            offsets = (starts[:, None] + np.arange(4)) % len(ix)
            blocks.extend(ix[offsets.flatten()[:len(ix)]])
        draws[i] = measures(arr[blocks])
    for k, (lo, hi) in zip(keys, np.nanquantile(draws, [0.025, 0.975], axis=0).T):
        pooled[k + "_lo"], pooled[k + "_hi"] = lo, hi
    each = [dict(fold=folds[ix[0]], n=len(ix), **dict(zip(keys, measures(arr[ix]))))
            for ix in indices]
    return pooled, each


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_ROOT/"data"/"eia_inventory.csv")
    parser.add_argument("--latents", type=Path, default=DEFAULT_ROOT/"output"/"latents.csv")
    parser.add_argument("--asset", default="WTI")
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT/"results")
    args = parser.parse_args()
    groups, columns = load_latents(args.latents, args.asset)
    selections, rows = select_and_score(groups, week_targets(read_csv(args.inventory)), columns)
    pooled, each = summarize(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, data in (("selection", selections), ("weekly", rows),
                       ("summary", [pooled]), ("folds", each)):
        save(args.out / ("inventory_" + name + ".csv"), data)
    print(pooled)


if __name__ == "__main__":
    main()
