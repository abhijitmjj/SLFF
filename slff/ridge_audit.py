"""Expanded Ridge and AR-Ridge regularization grid audit.

Resolves upper-boundary penalty saturation identified in the replication code:
- Core 3-market Ridge (src/model_run.py): 20/21 folds hit alpha = 1.0.
- External 12-market AR-Ridge (breadth/bench/benchmark_forecasts.py): 125/252 cells hit alpha = 1.0.

Reproduces the original {0.01, 0.1, 1.0} predictions to numerical precision, then expands
the penalty grid to {0.01, 0.1, 1, 10, 100, 1000, 10000} on the exact purged splits and
scores against persistence and archived neural forecasts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from slff.econometrics import contiguous_segments, hln_dm_test

ORIG_PENALTIES: tuple[float, ...] = (0.01, 0.1, 1.0)
EXPANDED_PENALTIES: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
LAG_ORDERS: tuple[int, ...] = (1, 5, 22)
CORE_ASSETS: tuple[str, ...] = ("copper", "wti", "gold")
CORE_YEARS: tuple[int, ...] = (2013, 2015, 2017, 2019, 2021, 2023, 2025)
HORIZONS: tuple[int, ...] = (1, 5, 22)
EXTERNAL_ASSETS: tuple[str, ...] = (
    "brent",
    "cocoa",
    "coffee",
    "corn",
    "gasoline",
    "heating_oil",
    "live_cattle",
    "natural_gas",
    "silver",
    "soybeans",
    "sugar",
    "wheat",
)


def load_panel(path: Path) -> pd.DataFrame:
    """Exact pure-NumPy/Pandas replica of src/model_run.py::panel."""
    frame = pd.read_csv(path)
    frame = frame.rename(columns={k: k.strip().lower() for k in frame})
    frame["date"] = pd.to_datetime(frame["date"], utc=True).dt.tz_convert(None).dt.normalize()
    if frame["date"].duplicated().any():
        raise ValueError(f"Duplicate dates in {path}")
    return (
        frame.set_index("date")
        .sort_index()
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )


def build_core_dataset(
    prices: pd.DataFrame,
    aux: pd.DataFrame | None,
    asset: str,
    window: int = 60,
    horizons: Sequence[int] = HORIZONS,
    vol_window: int = 20,
) -> dict[str, object]:
    """Exact replica of src/model_run.py::dataset without PyTorch dependency."""
    p = prices[asset].dropna()
    d = p.diff()
    v = d.pow(2).rolling(vol_window).mean().pow(0.5).replace(0, np.nan)
    f = pd.DataFrame(index=p.index)
    f["own_shock"] = d / v.shift(1)
    f["own_short_move"] = p.diff(5) / (np.sqrt(5.0) * v)
    f["own_long_move"] = p.diff(vol_window) / (np.sqrt(vol_window) * v)
    long_v = d.pow(2).rolling(max(vol_window * 2, window)).mean().pow(0.5).replace(0, np.nan)
    f["own_vol_ratio"] = v / long_v
    for other in prices:
        if other == asset:
            continue
        q = prices[other].dropna()
        qd = q.diff()
        qv = qd.pow(2).rolling(vol_window).mean().pow(0.5).shift(1).replace(0, np.nan)
        ratio = qd / qv
        f["lagged_" + other] = (
            ratio.reindex(ratio.index.union(f.index))
            .sort_index()
            .ffill()
            .reindex(f.index - pd.Timedelta(days=1), method="ffill")
            .to_numpy()
        )
    if aux is not None:
        for key in aux:
            obs = aux[key].dropna()
            if len(obs):
                f["aux_" + key] = obs.reindex(f.index - pd.Timedelta(days=1), method="ffill").to_numpy()
    xs = np.lib.stride_tricks.sliding_window_view(f.to_numpy(), window, axis=0).transpose(0, 2, 1)
    origins = np.arange(window - 1, len(p) - max(horizons))
    xs = xs[: len(origins)]
    points = p.to_numpy()
    y = np.stack([points[origins + h] - points[origins] for h in horizons], axis=1)
    scales = v.to_numpy()[origins, None] * np.sqrt(np.asarray(horizons))[None, :]
    eligible = np.isfinite(xs[:, :, :4]).all(axis=(1, 2)) & np.isfinite(scales).all(axis=1)
    origins = origins[eligible]
    return {
        "x": xs[eligible].astype("float32"),
        "y": y[eligible],
        "ys": (y[eligible] / scales[eligible]).astype("float32"),
        "scales": scales[eligible],
        "price": points[origins],
        "dates": p.index[origins],
        "ends": np.stack([p.index.to_numpy()[origins + h] for h in horizons], axis=1),
        "features": list(f.columns),
    }


def split_masks(sample: dict[str, object], year: int, train_years: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact purged split masks matching src/model_run.py::split_masks."""
    t = sample["dates"]
    end = sample["ends"][:, -1]
    a, b, c, d = map(np.datetime64, [f"{year - train_years - 1}-01-01", f"{year - 1}-01-01", f"{year}-01-01", f"{year + 1}-01-01"])
    return (t >= a) & (end < b), (t >= b) & (end < c), (t >= c) & (end < d)


def standardize_np(x: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact training-only standardization matching src/model_run.py::standardize."""
    with np.errstate(invalid="ignore", divide="ignore"):
        usable = np.isfinite(x[mask]).any(axis=(0, 1))
        x_use = x[:, :, usable]
        mean = np.nanmean(x_use[mask], axis=(0, 1), dtype=np.float64)
        sd = np.nanstd(x_use[mask], axis=(0, 1), dtype=np.float64)
    scaled = (x_use - mean) / np.where(sd > 1e-8, sd, 1.0)
    return np.nan_to_num(np.clip(scaled, -8.0, 8.0)).astype("float32"), usable


def fit_core_ridge(
    x: np.ndarray,
    ys: np.ndarray,
    tr: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
    patch: int,
    penalties: Sequence[float],
) -> tuple[np.ndarray, dict[str, object]]:
    """Multi-horizon patch Ridge matching src/model_run.py::ridge with configurable penalty grid."""
    blocks = x.reshape(len(x), x.shape[1] // patch, patch, x.shape[2])
    features = np.concatenate((blocks.mean(2), blocks[:, :, -1, :]), axis=2).reshape(len(x), -1).astype("float64")
    features = np.column_stack((features, np.ones(len(x), dtype="float64")))
    gram = features[tr].T @ features[tr]
    xy = features[tr].T @ ys[tr]
    n_tr = int(tr.sum())
    best = float("inf")
    saved = None
    chosen = None
    curve = []
    for strength in penalties:
        reg = np.zeros_like(gram)
        np.fill_diagonal(reg, strength * n_tr)
        reg[-1, -1] = 0.0
        w = np.linalg.solve(gram + reg, xy)
        val_mse = float(np.square(features[val] @ w - ys[val]).mean())
        test_mse = float(np.square(features[test] @ w - ys[test]).mean())
        curve.append({"alpha": float(strength), "val_norm_mse": val_mse, "test_norm_mse": test_mse})
        if val_mse < best:
            best = val_mse
            saved = w
            chosen = float(strength)
    assert saved is not None and chosen is not None
    return features[test] @ saved, {"val_normalized_mse": best, "ridge_alpha": chosen, "curve": curve}


def audit_core_ridge(
    root: Path,
    penalties: Sequence[float] = EXPANDED_PENALTIES,
) -> dict[str, object]:
    """Run core 3-market Ridge audit on original and expanded grids; verify against archived output."""
    prices = load_panel(root / "data" / "prices.csv")
    aux = load_panel(root / "data" / "aux_asof.csv")
    archived = pd.read_csv(root / "output" / "predictions.csv", parse_dates=["date"])
    archived = archived[archived["split"].str.lower().eq("test")].copy()

    # Verify archived ridge reproduction first
    orig_preds: list[pd.DataFrame] = []
    exp_preds: list[pd.DataFrame] = []
    fit_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []

    for asset in CORE_ASSETS:
        data = build_core_dataset(prices, aux, asset, window=60, horizons=HORIZONS, vol_window=20)
        for year in CORE_YEARS:
            tr, val, test = split_masks(data, year, train_years=6)
            x, _ = standardize_np(data["x"], tr)
            pred_orig, info_orig = fit_core_ridge(x, data["ys"], tr, val, test, 5, ORIG_PENALTIES)
            pred_exp, info_exp = fit_core_ridge(x, data["ys"], tr, val, test, 5, penalties)
            pred_orig_nat = pred_orig * data["scales"][test]
            pred_exp_nat = pred_exp * data["scales"][test]

            dates = data["dates"][test]
            actuals = data["y"][test]
            for j, h in enumerate(HORIZONS):
                orig_preds.append(
                    pd.DataFrame(
                        {
                            "asset": asset,
                            "fold": year,
                            "horizon": h,
                            "date": dates,
                            "actual": actuals[:, j],
                            "ridge_orig": pred_orig_nat[:, j],
                        }
                    )
                )
                exp_preds.append(
                    pd.DataFrame(
                        {
                            "asset": asset,
                            "fold": year,
                            "horizon": h,
                            "date": dates,
                            "actual": actuals[:, j],
                            "ridge_expanded": pred_exp_nat[:, j],
                        }
                    )
                )

            fit_rows.append(
                {
                    "asset": asset,
                    "fold": year,
                    "alpha_orig": info_orig["ridge_alpha"],
                    "val_mse_orig": info_orig["val_normalized_mse"],
                    "alpha_expanded": info_exp["ridge_alpha"],
                    "val_mse_expanded": info_exp["val_normalized_mse"],
                    "orig_hit_upper": bool(info_orig["ridge_alpha"] == max(ORIG_PENALTIES)),
                    "expanded_hit_upper": bool(info_exp["ridge_alpha"] == max(penalties)),
                }
            )
            for row in info_exp["curve"]:
                curve_rows.append({"asset": asset, "fold": year, **row})

    orig_df = pd.concat(orig_preds, ignore_index=True)
    exp_df = pd.concat(exp_preds, ignore_index=True)

    # Check exact reproduction against replication/output/predictions.csv
    arch_ridge = archived[archived["model"] == "ridge"][["asset", "fold", "horizon", "date", "prediction"]].rename(
        columns={"prediction": "ridge_archived"}
    )
    check = orig_df.merge(arch_ridge, on=["asset", "fold", "horizon", "date"], validate="one_to_one")
    max_repro_diff = float(np.max(np.abs(check["ridge_orig"] - check["ridge_archived"])))
    if max_repro_diff > 1e-6:
        raise ValueError(f"Original Ridge mismatch vs archive: {max_repro_diff}")

    # Merge with archived persistence, direct_sparse, slff daily seed-averaged squared losses
    archived["sq"] = (archived["prediction"] - archived["actual"]) ** 2
    arch_daily = (
        archived[archived["model"].isin(["persistence", "direct_sparse", "slff", "ridge"])]
        .groupby(["asset", "fold", "horizon", "date", "model"], as_index=False)["sq"]
        .mean()
        .pivot(index=["asset", "fold", "horizon", "date"], columns="model", values="sq")
        .reset_index()
    )
    merged = (
        arch_daily.merge(orig_df[["asset", "fold", "horizon", "date", "actual", "ridge_orig"]], on=["asset", "fold", "horizon", "date"])
        .merge(exp_df[["asset", "fold", "horizon", "date", "ridge_expanded"]], on=["asset", "fold", "horizon", "date"])
    )
    merged["sq_ridge_orig"] = (merged["ridge_orig"] - merged["actual"]) ** 2
    merged["sq_ridge_expanded"] = (merged["ridge_expanded"] - merged["actual"]) ** 2

    metric_rows: list[dict[str, object]] = []
    for (asset, h), g in merged.groupby(["asset", "horizon"], sort=True):
        g = g.sort_values(["fold", "date"])
        segs = contiguous_segments(g["date"], g["fold"])
        r_pers = float(np.sqrt(g["persistence"].mean()))
        r_orig = float(np.sqrt(g["sq_ridge_orig"].mean()))
        r_exp = float(np.sqrt(g["sq_ridge_expanded"].mean()))
        r_slff = float(np.sqrt(g["slff"].mean()))
        r_dir = float(np.sqrt(g["direct_sparse"].mean()))

        hln_exp_vs_orig = hln_dm_test(g["sq_ridge_orig"].to_numpy(), g["sq_ridge_expanded"].to_numpy(), int(h), segs)
        hln_exp_vs_pers = hln_dm_test(g["persistence"].to_numpy(), g["sq_ridge_expanded"].to_numpy(), int(h), segs)
        hln_slff_vs_exp = hln_dm_test(g["sq_ridge_expanded"].to_numpy(), g["slff"].to_numpy(), int(h), segs)
        metric_rows.append(
            {
                "asset": asset,
                "horizon": int(h),
                "days": int(len(g)),
                "rmse_persistence": r_pers,
                "rmse_ridge_orig": r_orig,
                "rmse_ridge_expanded": r_exp,
                "rmse_direct_sparse": r_dir,
                "rmse_slff": r_slff,
                "ridge_orig_vs_persist_pct": 100.0 * (1.0 - r_orig / r_pers),
                "ridge_expanded_vs_persist_pct": 100.0 * (1.0 - r_exp / r_pers),
                "ridge_expanded_vs_orig_pct": 100.0 * (1.0 - r_exp / r_orig),
                "p_hln_expanded_vs_orig": hln_exp_vs_orig["p_two_sided"],
                "p_hln_expanded_vs_persist": hln_exp_vs_pers["p_two_sided"],
                "slff_vs_ridge_orig_pct": 100.0 * (1.0 - r_slff / r_orig),
                "slff_vs_ridge_expanded_pct": 100.0 * (1.0 - r_slff / r_exp),
                "p_hln_slff_vs_ridge_expanded": hln_slff_vs_exp["p_two_sided"],
            }
        )

    return {
        "fits": pd.DataFrame(fit_rows),
        "curves": pd.DataFrame(curve_rows),
        "metrics": pd.DataFrame(metric_rows),
        "max_repro_diff": max_repro_diff,
    }


def _ar_ridge_cell(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    penalties: Sequence[float],
) -> tuple[int, float, np.ndarray, np.ndarray, list[dict[str, float]]]:
    """Direct AR-Ridge matching breadth/bench/benchmark_forecasts.py::ridge_forecasts."""
    train_mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale == 0] = 1.0
    x_tr = (x_train - train_mean) / scale
    x_va = (x_val - train_mean) / scale
    x_te = (x_test - train_mean) / scale
    y_mean = float(y_train.mean())

    best_loss = np.inf
    best = None
    grid_rows: list[dict[str, float]] = []
    for order in LAG_ORDERS:
        design = x_tr[:, :order]
        gram = design.T @ design / len(design)
        response = design.T @ (y_train - y_mean) / len(design)
        for alpha in penalties:
            slope = np.linalg.solve(gram + alpha * np.eye(order), response)
            v_pred = y_mean + x_va[:, :order] @ slope
            t_pred = y_mean + x_te[:, :order] @ slope
            v_loss = float(np.mean(np.square(y_val - v_pred)))
            grid_rows.append({"order": float(order), "alpha": float(alpha), "val_mse": v_loss})
            if v_loss < best_loss:
                best_loss = v_loss
                best = (order, float(alpha), v_pred, t_pred)
    assert best is not None
    return best[0], best[1], best[2], best[3], grid_rows


def audit_external_ar_ridge(
    root: Path,
    penalties: Sequence[float] = EXPANDED_PENALTIES,
    draws: int = 4999,
) -> dict[str, object]:
    """Run external 12-market AR-Ridge audit on original vs expanded penalty grids."""
    prices = pd.read_csv(root / "breadth" / "data_external" / "prices.csv", parse_dates=["date"]).set_index("date").sort_index()
    model_results = root / "breadth" / "model" / "results"
    bench_results = root / "breadth" / "bench" / "results"

    sel_rows: list[dict[str, object]] = []
    pred_frames: list[pd.DataFrame] = []
    max_repro_diff = 0.0

    for asset in EXTERNAL_ASSETS:
        closes = prices[asset].dropna().astype(float)
        increments = closes.diff()
        design = pd.concat([increments.shift(lag) for lag in range(max(LAG_ORDERS))], axis=1)
        eligible = pd.read_csv(model_results / f"eligible_{asset}.csv.gz", parse_dates=["date", "target_date"])
        eligible["split"] = eligible["split"].replace({"validation": "val", "valid": "val", "training": "train"})
        arch_bench = pd.read_csv(bench_results / f"forecasts_{asset}.csv.gz", parse_dates=["date", "target_date"])

        asset_preds: list[pd.DataFrame] = []
        for year, fold in eligible.groupby("fold", sort=True):
            training = closes.loc[f"{year - 7}-01-01" : f"{year - 2}-12-31"].dropna()
            drift_inc = training.diff().dropna()
            mu_full, mu_252 = float(drift_inc.mean()), float(drift_inc.iloc[-252:].mean())
            for q, horizon in fold.groupby("horizon", sort=True):
                t, v, h = [horizon.loc[horizon["split"] == cut].sort_values("date") for cut in ("train", "val", "test")]
                inputs = [design.loc[part["date"]].to_numpy() for part in (t, v, h)]
                y_tr = t["actual"].to_numpy()
                y_va = v["actual"].to_numpy()

                o_orig, a_orig, v_ar_orig, h_ar_orig, _ = _ar_ridge_cell(inputs[0], y_tr, inputs[1], y_va, inputs[2], ORIG_PENALTIES)
                o_exp, a_exp, v_ar_exp, h_ar_exp, _ = _ar_ridge_cell(inputs[0], y_tr, inputs[1], y_va, inputs[2], penalties)

                v_base = {"persistence": 0.0, "drift_train": q * mu_full, "drift_252": q * mu_252}
                losses_orig = {k: float(np.mean((y_va - val) ** 2)) for k, val in {**v_base, "ar_ridge": v_ar_orig}.items()}
                losses_exp = {k: float(np.mean((y_va - val) ** 2)) for k, val in {**v_base, "ar_ridge": v_ar_exp}.items()}
                cand = ("persistence", "drift_train", "drift_252", "ar_ridge")
                sel_orig = min(cand, key=losses_orig.get)
                sel_exp = min(cand, key=losses_exp.get)

                frame = h[["asset", "fold", "horizon", "date", "target_date", "actual"]].copy()
                frame["persistence"] = 0.0
                frame["drift_train"] = q * mu_full
                frame["drift_252"] = q * mu_252
                frame["ar_ridge_orig"] = h_ar_orig
                frame["ar_ridge_expanded"] = h_ar_exp
                frame["simple_selected_orig"] = frame["ar_ridge_orig"] if sel_orig == "ar_ridge" else frame[sel_orig]
                frame["simple_selected_expanded"] = frame["ar_ridge_expanded"] if sel_exp == "ar_ridge" else frame[sel_exp]
                asset_preds.append(frame)

                sel_rows.append(
                    {
                        "asset": asset,
                        "fold": int(year),
                        "horizon": int(q),
                        "ar_order_orig": o_orig,
                        "ar_alpha_orig": a_orig,
                        "selected_orig": sel_orig,
                        "ar_order_expanded": o_exp,
                        "ar_alpha_expanded": a_exp,
                        "selected_expanded": sel_exp,
                        "orig_hit_upper": bool(a_orig == max(ORIG_PENALTIES)),
                        "expanded_hit_upper": bool(a_exp == max(penalties)),
                    }
                )

        asset_df = pd.concat(asset_preds, ignore_index=True)
        chk = asset_df.merge(
            arch_bench[["asset", "fold", "horizon", "date", "ar_ridge", "simple_selected"]],
            on=["asset", "fold", "horizon", "date"],
            validate="one_to_one",
        )
        diff = float(np.max(np.abs(chk["ar_ridge_orig"] - chk["ar_ridge"])))
        max_repro_diff = max(max_repro_diff, diff)
        if diff > 1e-8:
            raise ValueError(f"Original AR-Ridge mismatch for {asset}: {diff}")
        pred_frames.append(asset_df)

    all_bench = pd.concat(pred_frames, ignore_index=True)
    # Merge with archived neural predictions (seed-averaged squared errors)
    neural = pd.concat(
        [pd.read_csv(model_results / f"forecasts_{a}.csv.gz", parse_dates=["date", "target_date"]) for a in EXTERNAL_ASSETS],
        ignore_index=True,
    )
    neural["sq_slff"] = (neural["slff"] - neural["actual"]) ** 2
    neural["sq_direct"] = (neural["direct"] - neural["actual"]) ** 2
    neural_daily = neural.groupby(["asset", "fold", "horizon", "date"], as_index=False)[["sq_slff", "sq_direct"]].mean()

    merged = all_bench.merge(neural_daily, on=["asset", "fold", "horizon", "date"], validate="one_to_one")
    models = [
        "persistence",
        "drift_train",
        "ar_ridge_orig",
        "ar_ridge_expanded",
        "simple_selected_orig",
        "simple_selected_expanded",
        "slff",
        "direct",
    ]
    for m in ("persistence", "drift_train", "ar_ridge_orig", "ar_ridge_expanded", "simple_selected_orig", "simple_selected_expanded"):
        merged[f"sq_{m}"] = (merged[m] - merged["actual"]) ** 2

    # Compute equal-weighted geometric RMSE gains across 252 cells with synchronized 22-session circular blocks
    sq_cols = [f"sq_{m}" for m in models]
    assets_list = list(EXTERNAL_ASSETS)
    years_list = list(CORE_YEARS)
    horizons_list = list(HORIZONS)

    matrices = []
    for year in years_list:
        sub = merged[merged["fold"] == year]
        dates = pd.Index(sorted(sub["date"].unique()))
        idx = pd.MultiIndex.from_product([dates, assets_list, horizons_list], names=["date", "asset", "horizon"])
        vals = sub.set_index(["date", "asset", "horizon"])[sq_cols].reindex(idx).to_numpy().reshape(len(dates), len(assets_list), len(horizons_list), len(models))
        mask = np.isfinite(vals[..., 0])
        matrices.append((np.nan_to_num(vals), mask))

    errors = np.stack([v.sum(axis=0) / mask.sum(axis=0)[..., None] for v, mask in matrices])
    log_rmse = 0.5 * np.log(errors)  # (Y, A, H, M)

    rng = np.random.default_rng(9202601 + 22)
    pooled_boot = np.zeros((draws, len(assets_list), len(horizons_list), len(models)), dtype=float)
    for v, mask in matrices:
        n_d = len(v)
        blocks, rem = divmod(n_d, 22)
        packed = np.concatenate([v, mask[..., None].astype(float)], axis=-1)
        # circular sums
        def csum(arr: np.ndarray, length: int) -> np.ndarray:
            stacked = np.concatenate([arr, arr[: length - 1]], axis=0)
            cum = np.concatenate([np.zeros_like(arr[:1]), np.cumsum(stacked, axis=0)], axis=0)
            return cum[length:] - cum[:-length]

        full = csum(packed, 22)
        last = csum(packed, rem) if rem else None
        for start in range(0, draws, 128):
            stop = min(draws, start + 128)
            locs = rng.integers(n_d, size=(stop - start, blocks + bool(rem)))
            s = full[locs[:, :blocks]].sum(axis=1)
            if rem and last is not None:
                s += last[locs[:, -1]]
            pooled_boot[start:stop] += 0.5 * np.log(s[..., :-1] / s[..., -1:]) / len(years_list)

    pairs = [
        ("ar_ridge_orig", "persistence"),
        ("ar_ridge_expanded", "persistence"),
        ("ar_ridge_expanded", "ar_ridge_orig"),
        ("simple_selected_orig", "persistence"),
        ("simple_selected_expanded", "persistence"),
        ("simple_selected_expanded", "simple_selected_orig"),
        ("slff", "ar_ridge_orig"),
        ("slff", "ar_ridge_expanded"),
        ("slff", "simple_selected_orig"),
        ("slff", "simple_selected_expanded"),
        ("direct", "ar_ridge_expanded"),
    ]
    agg_rows: list[dict[str, object]] = []
    for focal, comp in pairs:
        fi, ci = models.index(focal), models.index(comp)
        obs_cell = log_rmse[..., fi] - log_rmse[..., ci]
        obs_all = float(obs_cell.mean())
        sim_all = (pooled_boot[..., fi] - pooled_boot[..., ci]).mean(axis=(1, 2))
        lo_lr, hi_lr = np.quantile(sim_all, [0.025, 0.975])
        ext = int(np.count_nonzero(np.abs(sim_all - obs_all) >= abs(obs_all)))
        agg_rows.append(
            {
                "scope": "all_252_cells",
                "focal": focal,
                "comparator": comp,
                "gain_pct": float(-100.0 * np.expm1(obs_all)),
                "ci_low_pct": float(-100.0 * np.expm1(hi_lr)),
                "ci_high_pct": float(-100.0 * np.expm1(lo_lr)),
                "p_two_sided": float((ext + 1) / (draws + 1)),
                "winning_cells_of_252": int((obs_cell < 0).sum()),
            }
        )

    return {
        "selections": pd.DataFrame(sel_rows),
        "aggregate": pd.DataFrame(agg_rows),
        "max_repro_diff": max_repro_diff,
    }


def run_ridge_audit(root: Path, out_dir: Path, draws: int = 4999) -> dict[str, Path]:
    """Execute both core and external Ridge/AR-Ridge penalty audits and persist outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    core = audit_core_ridge(root)
    ext = audit_external_ar_ridge(root, draws=draws)

    paths = {
        "core_fits": out_dir / "ridge_audit_core_fits.csv",
        "core_curves": out_dir / "ridge_audit_core_curves.csv",
        "core_metrics": out_dir / "ridge_audit_core_metrics.csv",
        "external_selections": out_dir / "ridge_audit_external_selections.csv",
        "external_aggregate": out_dir / "ridge_audit_external_aggregate.csv",
        "summary_json": out_dir / "ridge_audit_summary.json",
    }
    core["fits"].to_csv(paths["core_fits"], index=False)
    core["curves"].to_csv(paths["core_curves"], index=False)
    core["metrics"].to_csv(paths["core_metrics"], index=False)
    ext["selections"].to_csv(paths["external_selections"], index=False)
    ext["aggregate"].to_csv(paths["external_aggregate"], index=False)

    cf = core["fits"]
    es = ext["selections"]
    summary = {
        "core_max_repro_diff": core["max_repro_diff"],
        "external_max_repro_diff": ext["max_repro_diff"],
        "core_orig_upper_hits": int(cf["orig_hit_upper"].sum()),
        "core_orig_total": int(len(cf)),
        "core_expanded_upper_hits": int(cf["expanded_hit_upper"].sum()),
        "core_expanded_alpha_counts": {str(k): int(v) for k, v in cf["alpha_expanded"].value_counts().sort_index().items()},
        "external_orig_upper_hits": int(es["orig_hit_upper"].sum()),
        "external_orig_total": int(len(es)),
        "external_expanded_upper_hits": int(es["expanded_hit_upper"].sum()),
        "external_expanded_alpha_counts": {str(k): int(v) for k, v in es["ar_alpha_expanded"].value_counts().sort_index().items()},
        "external_selected_orig_counts": {str(k): int(v) for k, v in es["selected_orig"].value_counts().items()},
        "external_selected_expanded_counts": {str(k): int(v) for k, v in es["selected_expanded"].value_counts().items()},
        "core_slff_wins_vs_ridge_orig_of_9": int((core["metrics"]["slff_vs_ridge_orig_pct"] > 0).sum()),
        "core_slff_wins_vs_ridge_expanded_of_9": int((core["metrics"]["slff_vs_ridge_expanded_pct"] > 0).sum()),
    }
    paths["summary_json"].write_text(json.dumps(summary, indent=2) + "\n")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("replication"))
    parser.add_argument("--out", type=Path, default=Path("replication/studies/audit_upgrades"))
    parser.add_argument("--draws", type=int, default=4999)
    args = parser.parse_args()
    paths = run_ridge_audit(args.root.resolve(), args.out.resolve(), draws=args.draws)
    print(json.dumps(json.loads(paths["summary_json"].read_text()), indent=2))


if __name__ == "__main__":
    main()
