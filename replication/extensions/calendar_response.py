"""Match next-session forecast errors after scheduled FOMC statements to calendar controls."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = ("slff", "direct_sparse", "persistence")


def run(study_root, out):
    forecasts = pd.read_csv(study_root / "output/predictions.csv", parse_dates=["date", "target_date"])
    p = forecasts.loc[(forecasts.horizon == 1) & forecasts.model.isin(MODELS)].copy()
    p['sq'] = (p['prediction'] - p['actual']) ** 2
    prices = pd.read_csv(study_root / "data/prices.csv", parse_dates=['date']).set_index('date')
    scheduled = pd.read_csv(study_root / "data/holdout_events.csv", parse_dates=['date'])
    matched_rows = []
    for asset, rows in p.groupby('asset'):
        calendar = prices[asset].dropna().index
        idx = calendar.searchsorted(scheduled.date, side='right')
        dates = {calendar[i]: d for i, d in zip(idx, scheduled.date)
                 if i < len(calendar) and calendar[i] - d <= pd.Timedelta(days=7)}
        losses = rows.groupby(['date','model']).sq.mean().unstack()
        y = rows.groupby('date').target_date.first()
        assert (y.index < y).all() and losses[list(MODELS)].notna().all().all()
        eligible = losses.index
        reference = [d for d in eligible if d not in dates]
        for d in eligible.intersection(pd.DatetimeIndex(dates)):
            controls = [other for other in reference if other.year == d.year and other.month == d.month
                        and other.weekday() == d.weekday()]
            if not controls:
                raise ValueError(f'No eligible controls for {asset} {d.date()}')
            r = dict(asset=asset, statement=dates[d], origin=d, target_date=y.loc[d], fold=d.year,
                     controls_count=len(controls), controls="|".join(x.strftime("%Y-%m-%d") for x in controls))
            for model in MODELS:
                r[f'event_{model}'] = losses.at[d, model]
                r[f'control_{model}'] = losses.loc[controls, model].mean()
            matched_rows.append(r)
    matched = pd.DataFrame(matched_rows)
    matched.to_csv(out / "calendar_response_pairs.csv", index=False)
    results = []
    for asset, entries in matched.groupby("asset"):
        for model in MODELS:
            e, c = entries[f"event_{model}"], entries[f"control_{model}"]
            loss_diff = (e - entries.event_persistence) - (c - entries.control_persistence)
            unit = entries.control_persistence.mean()
            results.append(dict(asset=asset, model=model, events=len(entries), control_memberships=entries.controls_count.sum(),
                                distinct_controls=len(set("|".join(entries.controls).split("|"))),
                                event_rmse=np.sqrt(e.mean()), matched_rmse=np.sqrt(c.mean()),
                                event_excess_mse=(e - entries.event_persistence).mean(),
                                control_excess_mse=(c - entries.control_persistence).mean(),
                                difference_in_excess_mse=loss_diff.mean(),
                                difference_scaled_pct=100 * loss_diff.mean() / unit,
                                folds_positive=int(loss_diff.groupby(entries.fold).mean().gt(0).sum()),
                                folds_total=entries.fold.nunique()))
    pd.DataFrame(results).to_csv(out / "calendar_response_summary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study-root', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run(a.study_root, a.out)
