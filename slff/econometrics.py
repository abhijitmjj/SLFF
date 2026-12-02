"""Publication-grade econometric forecast evaluation on archived SLFF predictions.

Implements:
1. Clark-West (2007) MSPE-adjusted test for nested forecast comparisons.
2. Harvey-Leybourne-Newbold (1997) finite-sample adjusted Diebold-Mariano test
   with segment-respecting Bartlett HAC variance.
3. Hansen, Lunde & Nason (2011) Model Confidence Set (T_max circular block bootstrap).
4. Pesaran-Timmermann (1992) directional accuracy test and Matthews Correlation Coefficient.
5. Exact seed-ensemble vs. expected single-seed squared-error risk decomposition.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

CORE_ASSETS = ("copper", "wti", "gold")
HORIZONS = (1, 5, 22)
KEY = ["asset", "horizon", "fold", "date"]


def holm_adjust(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down family-wise error adjustment."""
    values = np.asarray(p_values, dtype=float)
    valid = np.flatnonzero(np.isfinite(values))
    out = np.full(len(values), np.nan, dtype=float)
    if not len(valid):
        return out
    order = valid[np.argsort(values[valid], kind="stable")]
    m = len(order)
    scaled = values[order] * np.arange(m, 0, -1, dtype=float)
    out[order] = np.minimum(1.0, np.maximum.accumulate(scaled))
    return out


def contiguous_segments(
    dates: Sequence[pd.Timestamp] | pd.Series,
    folds: Sequence[int] | np.ndarray | pd.Series | None = None,
    max_gap_days: int = 7,
) -> list[np.ndarray]:
    """Partition chronologically sorted origins into contiguous segments."""
    ts = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    if len(ts) == 0:
        return []
    cut = ts.diff().dt.days.fillna(0).gt(max_gap_days).to_numpy(copy=True)
    if folds is not None:
        fold_arr = np.asarray(folds)
        cut[1:] |= fold_arr[1:] != fold_arr[:-1]
    return [seg for seg in np.split(np.arange(len(ts)), np.flatnonzero(cut)) if len(seg)]


def segment_hac_variance_of_mean(
    series: np.ndarray,
    bandwidth: int,
    segments: Sequence[np.ndarray] | None = None,
) -> float:
    """Bartlett-kernel HAC variance of the sample mean without crossing segment breaks.

    For bandwidth B >= 1, includes lags 1..(B-1) with Bartlett weight 1 - lag / B.
    When B == 1 (e.g., h = 1), reduces to segment-centered sample variance / n^2.
    """
    x = np.asarray(series, dtype=float)
    n = len(x)
    if n < 2:
        return float("nan")
    parts = [np.arange(n)] if segments is None else list(segments)
    bw = max(int(bandwidth), 1)
    total = 0.0
    for idx in parts:
        seg = x[idx]
        if len(seg) == 0:
            continue
        v = seg - np.mean(seg)
        total += float(v @ v)
        max_lag = min(len(v), bw)
        for lag in range(1, max_lag):
            weight = 1.0 - lag / bw
            total += 2.0 * weight * float(v[lag:] @ v[:-lag])
    return max(total, 0.0) / (n * n)


def clark_west_test(
    actual: np.ndarray,
    pred_nested: np.ndarray,
    pred_larger: np.ndarray,
    horizon: int,
    segments: Sequence[np.ndarray] | None = None,
    bandwidth: int | None = None,
) -> dict[str, float]:
    """Clark-West (2007) MSPE-adjusted test of nested models.

    Null hypothesis: parsimonious nested model has equal or lower MSPE.
    Alternative (one-sided upper tail): larger model has lower population MSPE.
    """
    y = np.asarray(actual, dtype=float)
    f1 = np.asarray(pred_nested, dtype=float)
    f2 = np.asarray(pred_larger, dtype=float)
    n = len(y)
    e1_sq = (y - f1) ** 2
    e2_sq = (y - f2) ** 2
    adj = (f1 - f2) ** 2
    cw_series = e1_sq - (e2_sq - adj)
    mean_cw = float(np.mean(cw_series))
    bw = max(int(horizon), 1) if bandwidth is None else max(int(bandwidth), 1)
    var_mean = segment_hac_variance_of_mean(cw_series, bandwidth=bw, segments=segments)
    se = float(np.sqrt(var_mean))
    if not np.isfinite(se) or se <= 0.0:
        stat = 0.0 if abs(mean_cw) <= 1e-15 else float(np.sign(mean_cw) * np.inf)
    else:
        stat = mean_cw / se
    p_one = float(norm.sf(stat)) if np.isfinite(stat) else (0.0 if stat > 0 else 1.0)
    raw_rmse_gain = 100.0 * (1.0 - float(np.sqrt(np.mean(e2_sq) / np.mean(e1_sq))))
    return {
        "n": float(n),
        "bandwidth": float(bw),
        "cw_mean": mean_cw,
        "cw_se": se,
        "cw_stat": float(stat),
        "p_one_sided": p_one,
        "raw_rmse_gain_pct": raw_rmse_gain,
    }


def hln_dm_test(
    loss_base: np.ndarray,
    loss_focal: np.ndarray,
    horizon: int,
    segments: Sequence[np.ndarray] | None = None,
    bandwidth: int | None = None,
) -> dict[str, float]:
    """Harvey-Leybourne-Newbold (1997) finite-sample adjusted Diebold-Mariano test.

    Loss differential d_t = loss_base_t - loss_focal_t (positive favors focal).
    """
    lb = np.asarray(loss_base, dtype=float)
    lf = np.asarray(loss_focal, dtype=float)
    n = len(lb)
    diff = lb - lf
    mean_diff = float(np.mean(diff))
    bw = max(int(horizon), 1) if bandwidth is None else max(int(bandwidth), 1)
    var_mean = segment_hac_variance_of_mean(diff, bandwidth=bw, segments=segments)
    se = float(np.sqrt(var_mean))
    if not np.isfinite(se) or se <= 0.0:
        dm_stat = 0.0 if abs(mean_diff) <= 1e-15 else float(np.sign(mean_diff) * np.inf)
    else:
        dm_stat = mean_diff / se
    h = max(int(horizon), 1)
    hln_factor_sq = (n + 1.0 - 2.0 * h + (h * (h - 1.0)) / n) / n
    hln_factor = float(np.sqrt(max(hln_factor_sq, 1e-12)))
    hln_stat = dm_stat * hln_factor
    p_two = (
        float(2.0 * student_t.sf(abs(hln_stat), df=max(n - 1, 1)))
        if np.isfinite(hln_stat)
        else 0.0
    )
    rmse_gain = 100.0 * (1.0 - float(np.sqrt(np.mean(lf) / np.mean(lb))))
    return {
        "n": float(n),
        "bandwidth": float(bw),
        "delta_mse": mean_diff,
        "se_hac": se,
        "dm_stat": float(dm_stat),
        "hln_factor": hln_factor,
        "hln_stat": float(hln_stat),
        "p_two_sided": p_two,
        "rmse_gain_pct": rmse_gain,
    }


def _circular_block_boot_means(
    matrix: np.ndarray,
    segments: Sequence[np.ndarray],
    block_len: int,
    draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synchronized circular block bootstrap means across columns of `matrix` (T x M)."""
    n, m = matrix.shape
    total = np.zeros((draws, m), dtype=float)
    for idx in segments:
        part = matrix[idx]
        seg_n = len(part)
        if seg_n == 0:
            continue
        length = min(max(int(block_len), 1), seg_n)
        full, rest = divmod(seg_n, length)
        doubled = np.concatenate([part, part], axis=0)
        prefix = np.vstack([np.zeros((1, m), dtype=float), np.cumsum(doubled, axis=0)])
        starts_all = np.arange(seg_n)
        whole = prefix[starts_all + length] - prefix[starts_all]
        if full:
            chosen = rng.integers(0, seg_n, size=(draws, full))
            total += whole[chosen].sum(axis=1)
        if rest:
            tail = prefix[starts_all + rest] - prefix[starts_all]
            chosen_tail = rng.integers(0, seg_n, size=draws)
            total += tail[chosen_tail]
    return total / n


def model_confidence_set(
    loss_matrix: np.ndarray,
    model_names: Sequence[str],
    block_len: int,
    draws: int = 4999,
    seed: int = 202602,
    segments: Sequence[np.ndarray] | None = None,
) -> pd.DataFrame:
    """Hansen, Lunde & Nason (2011) Model Confidence Set using T_max circular block bootstrap."""
    losses = np.asarray(loss_matrix, dtype=float)
    n, m = losses.shape
    if m != len(model_names):
        raise ValueError("loss_matrix columns must match model_names length")
    parts = [np.arange(n)] if segments is None else list(segments)
    rng = np.random.default_rng(seed)
    boot_means = _circular_block_boot_means(losses, parts, block_len, draws, rng)
    obs_means = losses.mean(axis=0)

    active = list(range(m))
    eliminated_order: list[int] = []
    mcs_pvals = np.ones(m, dtype=float)
    running_max_p = 0.0

    while len(active) > 1:
        sub_obs = obs_means[active]
        sub_boot = boot_means[:, active]
        d_obs = sub_obs - sub_obs.mean()
        d_boot = sub_boot - sub_boot.mean(axis=1, keepdims=True)
        centered = d_boot - d_obs[None, :]
        se = centered.std(axis=0, ddof=1)
        se = np.where(se > 1e-15, se, np.inf)
        t_obs = d_obs / se
        t_max_obs = float(np.max(t_obs))
        t_boot = centered / se[None, :]
        t_max_boot = np.max(t_boot, axis=1)
        p_step = float((1 + np.count_nonzero(t_max_boot >= t_max_obs)) / (1 + draws))
        running_max_p = max(running_max_p, p_step)
        worst_local = int(np.argmax(t_obs))
        worst_idx = active.pop(worst_local)
        mcs_pvals[worst_idx] = running_max_p
        eliminated_order.append(worst_idx)

    survivor = active[0]
    mcs_pvals[survivor] = 1.0
    eliminated_order.append(survivor)

    rank_map = {idx: m - pos for pos, idx in enumerate(eliminated_order)}
    rows = []
    for i, name in enumerate(model_names):
        rows.append(
            {
                "model": name,
                "mean_loss": float(obs_means[i]),
                "rmse_or_sqrt_loss": float(np.sqrt(obs_means[i])),
                "mcs_rank": int(rank_map[i]),
                "mcs_p_value": float(mcs_pvals[i]),
                "in_mcs_90": bool(mcs_pvals[i] >= 0.10),
                "in_mcs_95": bool(mcs_pvals[i] >= 0.05),
            }
        )
    return pd.DataFrame(rows).sort_values("mcs_rank").reset_index(drop=True)


def pesaran_timmermann_test(
    actual: np.ndarray,
    pred: np.ndarray,
) -> dict[str, float]:
    """Pesaran-Timmermann (1992) directional accuracy test & Matthews Correlation Coefficient."""
    y_raw = np.asarray(actual, dtype=float)
    x_raw = np.asarray(pred, dtype=float)
    moved = np.isfinite(y_raw) & np.isfinite(x_raw) & (y_raw != 0.0)
    n_moved = int(np.sum(moved))
    called = moved & (x_raw != 0.0)
    n_called = int(np.sum(called))
    coverage = n_called / n_moved if n_moved > 0 else float("nan")
    if n_called < 10:
        return {
            "n_moved": float(n_moved),
            "n_called": float(n_called),
            "coverage": float(coverage),
            "da_pct": float("nan"),
            "mcc": float("nan"),
            "pt_stat": float("nan"),
            "pt_p_one_sided": float("nan"),
            "pt_p_two_sided": float("nan"),
        }
    y = (y_raw[called] > 0.0).astype(float)
    x = (x_raw[called] > 0.0).astype(float)
    n = float(len(y))
    p_hat = float(np.mean(y == x))
    py = float(np.mean(y))
    px = float(np.mean(x))
    p_star = py * px + (1.0 - py) * (1.0 - px)

    tp = float(np.sum((y == 1.0) & (x == 1.0)))
    tn = float(np.sum((y == 0.0) & (x == 0.0)))
    fp = float(np.sum((y == 0.0) & (x == 1.0)))
    fn = float(np.sum((y == 1.0) & (x == 0.0)))
    denom_mcc = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = float((tp * tn - fp * fn) / denom_mcc) if denom_mcc > 0.0 else float("nan")

    var_p = p_star * (1.0 - p_star) / n
    var_p_star = (
        ((2.0 * py - 1.0) ** 2) * px * (1.0 - px) / n
        + ((2.0 * px - 1.0) ** 2) * py * (1.0 - py) / n
        + 4.0 * py * px * (1.0 - py) * (1.0 - px) / (n * n)
    )
    denom = var_p - var_p_star
    if denom <= 1e-15:
        pt_stat = float("nan")
        p_one = float("nan")
        p_two = float("nan")
    else:
        pt_stat = float((p_hat - p_star) / np.sqrt(denom))
        p_one = float(norm.sf(pt_stat))
        p_two = float(2.0 * norm.sf(abs(pt_stat)))
    return {
        "n_moved": float(n_moved),
        "n_called": float(n_called),
        "coverage": float(coverage),
        "da_pct": 100.0 * p_hat,
        "mcc": mcc,
        "pt_stat": pt_stat,
        "pt_p_one_sided": p_one,
        "pt_p_two_sided": p_two,
    }


def _load_core_predictions(
    root: Path,
    later: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load core model predictions (+ CI-Patch + LSTM panel for historical)."""
    if later:
        base_path = root / "output_2026" / "predictions.csv"
        ci_path = root / "results" / "forward2026_ci" / "ci_patch_predictions.csv"
    else:
        base_path = root / "output" / "predictions.csv"
        ci_path = root / "results" / "ci_patch_predictions.csv"

    main = pd.read_csv(base_path, parse_dates=["date", "target_date"])
    main = main[main["split"].str.lower().eq("test")].copy()
    if later:
        main = main[
            main["date"].ge("2026-02-17") & main["target_date"].le("2026-10-23")
        ].copy()

    ci = pd.read_csv(ci_path, parse_dates=["date", "target_date"])
    ci = ci[ci["split"].str.lower().eq("test")].copy()
    if later:
        ci = ci[
            ci["date"].ge("2026-02-17") & ci["target_date"].le("2026-10-23")
        ].copy()

    frames = [main[KEY + ["model", "seed", "actual", "prediction"]], ci[KEY + ["model", "seed", "actual", "prediction"]]]

    if not later:
        lstm = pd.read_csv(
            root / "results" / "lstm_panel" / "predictions.csv.gz",
            parse_dates=["date", "target_date"],
        ).rename(columns={"year": "fold", "y": "actual", "deployed": "prediction"})
        lstm = lstm[lstm["model"].isin(["direct", "teacher10"])].copy()
        lstm["model"] = lstm["model"].replace({"direct": "lstm_direct", "teacher10": "lstm_teacher"})
        lstm["seed"] = 11
        frames.append(lstm[KEY + ["model", "seed", "actual", "prediction"]])

    combined = pd.concat(frames, ignore_index=True)
    combined["sq"] = (combined["prediction"] - combined["actual"]) ** 2
    daily = combined.groupby(KEY + ["model"], as_index=False).agg(
        sq=("sq", "mean"),
        prediction=("prediction", "mean"),
        actual=("actual", "first"),
        n_seed=("seed", "nunique"),
    )
    return combined, daily


def run_core_econometrics(
    root: Path,
    draws: int = 4999,
) -> dict[str, pd.DataFrame]:
    """Run CW, HLN-DM, MCS, and PT across core historical and 2026 later panels."""
    cw_rows: list[dict[str, object]] = []
    hln_rows: list[dict[str, object]] = []
    mcs_rows: list[dict[str, object]] = []
    pt_rows: list[dict[str, object]] = []

    for panel_name, later in [("core_historical", False), ("core_later_2026", True)]:
        _, daily = _load_core_predictions(root, later=later)
        for (asset, h), g in daily.groupby(["asset", "horizon"], sort=True):
            loss_piv = g.pivot(index=["fold", "date"], columns="model", values="sq").dropna().sort_index(level="date")
            pred_piv = g.pivot(index=["fold", "date"], columns="model", values="prediction").reindex(loss_piv.index)
            act = g.drop_duplicates(["fold", "date"]).set_index(["fold", "date"]).reindex(loss_piv.index)["actual"].to_numpy()
            idx_df = loss_piv.index.to_frame(index=False)
            segs = contiguous_segments(idx_df["date"], idx_df["fold"])

            # 1. Clark-West nested tests vs persistence (0)
            for mod in sorted(c for c in loss_piv.columns if c != "persistence"):
                res_h = clark_west_test(act, np.zeros_like(act), pred_piv[mod].to_numpy(), horizon=int(h), segments=segs)
                res_20 = clark_west_test(
                    act,
                    np.zeros_like(act),
                    pred_piv[mod].to_numpy(),
                    horizon=int(h),
                    segments=segs,
                    bandwidth=max(20, int(h)),
                )
                cw_rows.append(
                    {
                        "panel": panel_name,
                        "asset": asset,
                        "horizon": int(h),
                        "nested_model": "persistence",
                        "larger_model": mod,
                        "n": int(res_h["n"]),
                        "raw_rmse_gain_pct": res_h["raw_rmse_gain_pct"],
                        "cw_stat_h": res_h["cw_stat"],
                        "p_cw_one_sided_h": res_h["p_one_sided"],
                        "cw_stat_bw20": res_20["cw_stat"],
                        "p_cw_one_sided_bw20": res_20["p_one_sided"],
                    }
                )

            # 2. HLN-adjusted Diebold-Mariano: slff vs direct_sparse, persistence, ridge, ci_patch
            for comp in [c for c in ("direct_sparse", "persistence", "ridge", "ci_patch", "patch_attention") if c in loss_piv.columns]:
                res_h = hln_dm_test(loss_piv[comp].to_numpy(), loss_piv["slff"].to_numpy(), horizon=int(h), segments=segs)
                res_20 = hln_dm_test(
                    loss_piv[comp].to_numpy(),
                    loss_piv["slff"].to_numpy(),
                    horizon=int(h),
                    segments=segs,
                    bandwidth=max(20, int(h)),
                )
                hln_rows.append(
                    {
                        "panel": panel_name,
                        "asset": asset,
                        "horizon": int(h),
                        "focal": "slff",
                        "comparator": comp,
                        "n": int(res_h["n"]),
                        "rmse_gain_pct": res_h["rmse_gain_pct"],
                        "dm_stat_h": res_h["dm_stat"],
                        "hln_stat_h": res_h["hln_stat"],
                        "p_hln_two_sided_h": res_h["p_two_sided"],
                        "hln_stat_bw20": res_20["hln_stat"],
                        "p_hln_two_sided_bw20": res_20["p_two_sided"],
                    }
                )

            # 3. Hansen (2011) Model Confidence Set across all available models in this cell
            models = sorted(loss_piv.columns)
            mcs_df = model_confidence_set(
                loss_piv[models].to_numpy(),
                models,
                block_len=max(20, int(h)),
                draws=draws,
                seed=202602 + (1000 if later else 0) + hash((asset, int(h))) % 10000,
                segments=segs,
            )
            mcs_df.insert(0, "horizon", int(h))
            mcs_df.insert(0, "asset", asset)
            mcs_df.insert(0, "panel", panel_name)
            mcs_rows.extend(mcs_df.to_dict("records"))

            # 4. Pesaran-Timmermann directional test & MCC
            for mod in models:
                pt = pesaran_timmermann_test(act, pred_piv[mod].to_numpy())
                pt_rows.append(
                    {
                        "panel": panel_name,
                        "asset": asset,
                        "horizon": int(h),
                        "model": mod,
                        **pt,
                    }
                )

    # 5. Clark-West & HLN-DM for code-zeroing nested ablation (slff vs slff_zero)
    code_df = pd.read_csv(root / "studies" / "code" / "code_predictions.csv.gz", parse_dates=["date"])
    for (period, asset, h), g in code_df.groupby(["period", "asset", "horizon"], sort=True):
        daily_c = g.groupby(["fold", "date"], sort=True).agg(
            actual=("actual", "first"),
            slff=("slff", "mean"),
            slff_zero=("slff_zero", "mean"),
            sq_slff=("slff", lambda s: float(np.mean((s - g.loc[s.index, "actual"]) ** 2))),
            sq_zero=("slff_zero", lambda s: float(np.mean((s - g.loc[s.index, "actual"]) ** 2))),
        ).sort_index(level="date")
        idx_df = daily_c.index.to_frame(index=False)
        segs = contiguous_segments(idx_df["date"], idx_df["fold"])
        act = daily_c["actual"].to_numpy()
        # Exact seed-averaged CW term equals 2*(y - h)*c evaluated on seed-averaged predictions
        res_h = clark_west_test(act, daily_c["slff_zero"].to_numpy(), daily_c["slff"].to_numpy(), horizon=int(h), segments=segs)
        res_20 = clark_west_test(
            act,
            daily_c["slff_zero"].to_numpy(),
            daily_c["slff"].to_numpy(),
            horizon=int(h),
            segments=segs,
            bandwidth=max(20, int(h)),
        )
        cw_rows.append(
            {
                "panel": f"code_ablation_{period}",
                "asset": asset,
                "horizon": int(h),
                "nested_model": "slff_zero",
                "larger_model": "slff",
                "n": int(res_h["n"]),
                "raw_rmse_gain_pct": 100.0 * (1.0 - float(np.sqrt(daily_c["sq_slff"].mean() / daily_c["sq_zero"].mean()))),
                "cw_stat_h": res_h["cw_stat"],
                "p_cw_one_sided_h": res_h["p_one_sided"],
                "cw_stat_bw20": res_20["cw_stat"],
                "p_cw_one_sided_bw20": res_20["p_one_sided"],
            }
        )
        hln_c = hln_dm_test(daily_c["sq_zero"].to_numpy(), daily_c["sq_slff"].to_numpy(), horizon=int(h), segments=segs)
        hln_c20 = hln_dm_test(
            daily_c["sq_zero"].to_numpy(),
            daily_c["sq_slff"].to_numpy(),
            horizon=int(h),
            segments=segs,
            bandwidth=max(20, int(h)),
        )
        hln_rows.append(
            {
                "panel": f"code_ablation_{period}",
                "asset": asset,
                "horizon": int(h),
                "focal": "slff",
                "comparator": "slff_zero",
                "n": int(hln_c["n"]),
                "rmse_gain_pct": hln_c["rmse_gain_pct"],
                "dm_stat_h": hln_c["dm_stat"],
                "hln_stat_h": hln_c["hln_stat"],
                "p_hln_two_sided_h": hln_c["p_two_sided"],
                "hln_stat_bw20": hln_c20["hln_stat"],
                "p_hln_two_sided_bw20": hln_c20["p_two_sided"],
            }
        )

    # 6. Wide 128-unit recurrent development (studies/wide/all_forecasts.csv.gz)
    wide = pd.read_csv(root / "studies" / "wide" / "all_forecasts.csv.gz", parse_dates=["date"]).rename(columns={"year": "fold"})
    for (asset, h), g in wide.groupby(["asset", "horizon"], sort=True):
        g = g.copy()
        for m in ("persistence", "drift", "direct", "teacher"):
            g[f"sq_{m}"] = (g[m] - g["actual"]) ** 2
        daily_w = g.groupby(["fold", "date"], sort=True).agg(
            actual=("actual", "first"),
            direct=("direct", "mean"),
            teacher=("teacher", "mean"),
            drift=("drift", "first"),
            sq_persistence=("sq_persistence", "mean"),
            sq_drift=("sq_drift", "mean"),
            sq_direct=("sq_direct", "mean"),
            sq_teacher=("sq_teacher", "mean"),
        ).sort_index(level="date")
        idx_df = daily_w.index.to_frame(index=False)
        segs = contiguous_segments(idx_df["date"], idx_df["fold"])
        act = daily_w["actual"].to_numpy()
        for mod in ("teacher", "direct"):
            res_h = clark_west_test(act, np.zeros_like(act), daily_w[mod].to_numpy(), horizon=int(h), segments=segs)
            res_20 = clark_west_test(act, np.zeros_like(act), daily_w[mod].to_numpy(), horizon=int(h), segments=segs, bandwidth=max(20, int(h)))
            cw_rows.append(
                {
                    "panel": "wide_recurrent_dev",
                    "asset": asset,
                    "horizon": int(h),
                    "nested_model": "persistence",
                    "larger_model": mod,
                    "n": int(res_h["n"]),
                    "raw_rmse_gain_pct": 100.0 * (1.0 - float(np.sqrt(daily_w[f"sq_{mod}"].mean() / daily_w["sq_persistence"].mean()))),
                    "cw_stat_h": res_h["cw_stat"],
                    "p_cw_one_sided_h": res_h["p_one_sided"],
                    "cw_stat_bw20": res_20["cw_stat"],
                    "p_cw_one_sided_bw20": res_20["p_one_sided"],
                }
            )
        for comp in ("direct", "persistence", "drift"):
            res_h = hln_dm_test(daily_w[f"sq_{comp}"].to_numpy(), daily_w["sq_teacher"].to_numpy(), horizon=int(h), segments=segs)
            res_20 = hln_dm_test(
                daily_w[f"sq_{comp}"].to_numpy(),
                daily_w["sq_teacher"].to_numpy(),
                horizon=int(h),
                segments=segs,
                bandwidth=max(20, int(h)),
            )
            hln_rows.append(
                {
                    "panel": "wide_recurrent_dev",
                    "asset": asset,
                    "horizon": int(h),
                    "focal": "teacher",
                    "comparator": comp,
                    "n": int(res_h["n"]),
                    "rmse_gain_pct": res_h["rmse_gain_pct"],
                    "dm_stat_h": res_h["dm_stat"],
                    "hln_stat_h": res_h["hln_stat"],
                    "p_hln_two_sided_h": res_h["p_two_sided"],
                    "hln_stat_bw20": res_20["hln_stat"],
                    "p_hln_two_sided_bw20": res_20["p_two_sided"],
                }
            )
        mcs_w = model_confidence_set(
            daily_w[["sq_persistence", "sq_drift", "sq_direct", "sq_teacher"]].to_numpy(),
            ["persistence", "drift", "direct", "teacher"],
            block_len=max(20, int(h)),
            draws=draws,
            seed=302602 + hash((asset, int(h))) % 10000,
            segments=segs,
        )
        mcs_w.insert(0, "horizon", int(h))
        mcs_w.insert(0, "asset", asset)
        mcs_w.insert(0, "panel", "wide_recurrent_dev")
        mcs_rows.extend(mcs_w.to_dict("records"))

    cw_df = pd.DataFrame(cw_rows)
    cw_df["p_cw_holm_h"] = cw_df.groupby(["panel", "nested_model", "larger_model"])["p_cw_one_sided_h"].transform(holm_adjust)
    cw_df["p_cw_holm_bw20"] = cw_df.groupby(["panel", "nested_model", "larger_model"])["p_cw_one_sided_bw20"].transform(holm_adjust)

    hln_df = pd.DataFrame(hln_rows)
    hln_df["p_hln_holm_h"] = hln_df.groupby(["panel", "focal", "comparator"])["p_hln_two_sided_h"].transform(holm_adjust)
    hln_df["p_hln_holm_bw20"] = hln_df.groupby(["panel", "focal", "comparator"])["p_hln_two_sided_bw20"].transform(holm_adjust)

    pt_df = pd.DataFrame(pt_rows)
    pt_df["pt_p_holm_two_sided"] = pt_df.groupby(["panel", "model"])["pt_p_two_sided"].transform(holm_adjust)

    return {
        "clark_west": cw_df,
        "hln_dm": hln_df,
        "mcs_core": pd.DataFrame(mcs_rows),
        "pesaran_timmermann": pt_df,
    }


def run_protected_2026_mcs_and_cw(root: Path, draws: int = 4999) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Hansen MCS and CW on the 2026 12-market protected panel (5,472 obs) incl. Chronos-Bolt."""
    keys = ["asset", "fold", "date", "target_date", "horizon"]
    bolt = pd.read_csv(root / "studies" / "foundation" / "forecasts.csv.gz", parse_dates=["date", "target_date"])
    inc = pd.concat(
        [pd.read_csv(p, parse_dates=["date", "target_date"]) for p in sorted((root / "breadth" / "redesign_incumbent" / "results").glob("forecasts_*.csv.gz"))],
        ignore_index=True,
    )
    pooled = pd.concat(
        [pd.read_csv(p, parse_dates=["date", "target_date"]) for p in sorted((root / "breadth" / "redesign_pool" / "protected").glob("forecasts_*.csv.gz"))],
        ignore_index=True,
    )
    bench = pd.concat(
        [pd.read_csv(p, parse_dates=["date", "target_date"]) for p in sorted((root / "breadth" / "redesign_score" / "benchmarks").glob("forecasts_*.csv.gz"))],
        ignore_index=True,
    )

    inc["sq_slff"] = (inc["slff"] - inc["actual"]) ** 2
    inc["sq_direct"] = (inc["direct"] - inc["actual"]) ** 2
    inc_daily = inc.groupby(keys, as_index=False).agg(
        sq_slff=("sq_slff", "mean"),
        sq_direct=("sq_direct", "mean"),
        pred_slff=("slff", "mean"),
        pred_direct=("direct", "mean"),
    )

    df = (
        bolt[keys + ["actual", "bolt"]]
        .merge(inc_daily, on=keys, validate="one_to_one")
        .merge(pooled[keys + ["pooled"]], on=keys, validate="one_to_one")
        .merge(bench[keys + ["drift_train", "simple_selected"]], on=keys, validate="one_to_one")
    )
    df["sq_persistence"] = df["actual"] ** 2
    df["sq_drift_train"] = (df["drift_train"] - df["actual"]) ** 2
    df["sq_simple_selected"] = (df["simple_selected"] - df["actual"]) ** 2
    df["sq_pooled"] = (df["pooled"] - df["actual"]) ** 2
    df["sq_bolt"] = (df["bolt"] - df["actual"]) ** 2

    # Normalize each (asset, horizon) cell's daily squared error by that cell's persistence MSE
    # so all 12 markets contribute equally on a dimensionless scale (mean persistence loss = 1.0).
    cell_scale = df.groupby(["asset", "horizon"])["sq_persistence"].transform("mean")
    models = ["persistence", "drift_train", "simple_selected", "pooled", "slff", "direct", "bolt"]
    for m in models:
        df[f"norm_{m}"] = df[f"sq_{m}"] / cell_scale

    mcs_rows: list[dict[str, object]] = []
    cw_rows: list[dict[str, object]] = []

    for scope_label, subset in [("all", df)] + [(str(h), df[df["horizon"] == h]) for h in HORIZONS]:
        daily_panel = subset.groupby("date", sort=True)[[f"norm_{m}" for m in models]].mean()
        segs = contiguous_segments(daily_panel.index)
        mcs_df = model_confidence_set(
            daily_panel.to_numpy(),
            models,
            block_len=22,
            draws=draws,
            seed=402602 + (0 if scope_label == "all" else int(scope_label)),
            segments=segs,
        )
        mcs_df.insert(0, "horizon", scope_label)
        mcs_df.insert(0, "panel", "protected_2026_12markets")
        mcs_rows.extend(mcs_df.to_dict("records"))

        # Equal-weighted cross-market CW adjusted differential vs persistence (normalized by cell persistence MSE)
        for m, pred_col in [
            ("drift_train", "drift_train"),
            ("simple_selected", "simple_selected"),
            ("pooled", "pooled"),
            ("slff", "pred_slff"),
            ("direct", "pred_direct"),
            ("bolt", "bolt"),
        ]:
            # f_t = 2 * y * yhat normalized by cell persistence MSE
            cw_cell = (2.0 * subset["actual"] * subset[pred_col]) / subset.groupby(["asset", "horizon"])["sq_persistence"].transform("mean")
            cw_daily = cw_cell.groupby(subset["date"]).mean().sort_index()
            bw = 22 if scope_label == "all" else max(int(scope_label), 1)
            se_h = float(np.sqrt(segment_hac_variance_of_mean(cw_daily.to_numpy(), bandwidth=bw, segments=segs)))
            se_22 = float(np.sqrt(segment_hac_variance_of_mean(cw_daily.to_numpy(), bandwidth=22, segments=segs)))
            mean_cw = float(cw_daily.mean())
            stat_h = mean_cw / se_h if se_h > 0 else float("nan")
            stat_22 = mean_cw / se_22 if se_22 > 0 else float("nan")
            cw_rows.append(
                {
                    "panel": "protected_2026_12markets",
                    "horizon": scope_label,
                    "nested_model": "persistence",
                    "larger_model": m,
                    "days": int(len(cw_daily)),
                    "mean_norm_cw": mean_cw,
                    "cw_stat_h": stat_h,
                    "p_cw_one_sided_h": float(norm.sf(stat_h)) if np.isfinite(stat_h) else float("nan"),
                    "cw_stat_bw22": stat_22,
                    "p_cw_one_sided_bw22": float(norm.sf(stat_22)) if np.isfinite(stat_22) else float("nan"),
                }
            )

    return pd.DataFrame(mcs_rows), pd.DataFrame(cw_rows)


def run_seed_ensemble_decomposition(root: Path) -> pd.DataFrame:
    """Exact decomposition: E_seed[(f_s - y)^2] = (E_seed[f_s] - y)^2 + Var_seed(f_s)."""
    rows: list[dict[str, object]] = []

    def summarize_multi_seed(
        panel_name: str,
        df: pd.DataFrame,
        pred_col: str,
        model_label: str,
        group_cols: list[str],
    ) -> None:
        # Compute per-origin single-seed MSE, ensemble-mean MSE, and cross-seed variance
        origin_cols = group_cols + ["fold", "date"]
        g = df.copy()
        g["sq"] = (g[pred_col] - g["actual"]) ** 2
        g["persist_sq"] = g["actual"] ** 2
        per_origin = g.groupby(origin_cols, as_index=False).agg(
            single_seed_mse=("sq", "mean"),
            ens_pred=(pred_col, "mean"),
            actual=("actual", "first"),
            persist_mse=("persist_sq", "first"),
            n_seeds=("seed", "nunique"),
        )
        per_origin["ensemble_mse"] = (per_origin["ens_pred"] - per_origin["actual"]) ** 2
        per_origin["seed_var"] = per_origin["single_seed_mse"] - per_origin["ensemble_mse"]
        # Verify exact algebraic identity up to floating-point rounding
        if not np.allclose(
            per_origin["single_seed_mse"],
            per_origin["ensemble_mse"] + per_origin["seed_var"],
            rtol=1e-10,
            atol=1e-12,
        ):
            raise ValueError(f"Bias-variance identity failed for {panel_name}/{model_label}")

        for key, part in per_origin.groupby(group_cols, sort=True):
            ss_mse = float(part["single_seed_mse"].mean())
            ens_mse = float(part["ensemble_mse"].mean())
            s_var = float(part["seed_var"].mean())
            p_mse = float(part["persist_mse"].mean())
            ss_rmse = float(np.sqrt(ss_mse))
            ens_rmse = float(np.sqrt(ens_mse))
            p_rmse = float(np.sqrt(p_mse))
            rec = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))
            rows.append(
                {
                    "panel": panel_name,
                    "model": model_label,
                    **rec,
                    "origins": int(len(part)),
                    "n_seeds": int(part["n_seeds"].iloc[0]),
                    "single_seed_rmse": ss_rmse,
                    "ensemble_rmse": ens_rmse,
                    "persistence_rmse": p_rmse,
                    "ensemble_gain_over_single_seed_pct": 100.0 * (1.0 - ens_rmse / ss_rmse),
                    "single_seed_gain_vs_persist_pct": 100.0 * (1.0 - ss_rmse / p_rmse),
                    "ensemble_gain_vs_persist_pct": 100.0 * (1.0 - ens_rmse / p_rmse),
                    "seed_var_share_of_mse_pct": 100.0 * s_var / ss_mse,
                }
            )

    # 1. Core Historical & Later 2026
    for panel_name, path, later in [
        ("core_historical", root / "output" / "predictions.csv", False),
        ("core_later_2026", root / "output_2026" / "predictions.csv", True),
    ]:
        df = pd.read_csv(path, parse_dates=["date", "target_date"])
        df = df[df["split"].str.lower().eq("test")].copy()
        if later:
            df = df[df["date"].ge("2026-02-17") & df["target_date"].le("2026-10-23")].copy()
        for mod in ("slff", "direct_sparse", "patch_attention"):
            sub = df[df["model"] == mod]
            summarize_multi_seed(panel_name, sub, "prediction", mod, ["asset", "horizon"])

    # 2. Wide 128-unit Recurrent Dev
    wide = pd.read_csv(root / "studies" / "wide" / "all_forecasts.csv.gz", parse_dates=["date"]).rename(columns={"year": "fold"})
    for mod in ("teacher", "direct"):
        summarize_multi_seed("wide_recurrent_dev", wide, mod, mod, ["asset", "horizon"])

    # 3. 12-Market Transfer Compact (geometric aggregate over 252 cells)
    tr_compact = pd.concat(
        [pd.read_csv(p, parse_dates=["date"]) for p in sorted((root / "breadth" / "model" / "results").glob("forecasts_*.csv.gz"))],
        ignore_index=True,
    )
    for mod in ("slff", "direct", "aux1"):
        g = tr_compact[["asset", "fold", "horizon", "date", "seed", "actual", mod]].copy()
        g["sq"] = (g[mod] - g["actual"]) ** 2
        g["p_sq"] = g["actual"] ** 2
        per_o = g.groupby(["asset", "fold", "horizon", "date"], as_index=False).agg(
            ss=("sq", "mean"), ens_pred=(mod, "mean"), actual=("actual", "first"), p=("p_sq", "mean")
        )
        per_o["ens"] = (per_o["ens_pred"] - per_o["actual"]) ** 2
        cells = per_o.groupby(["asset", "fold", "horizon"], as_index=False)[["ss", "ens", "p"]].mean()
        g_ens_vs_ss = -100.0 * float(np.expm1(0.5 * np.log(cells["ens"] / cells["ss"]).mean()))
        g_ss_vs_p = -100.0 * float(np.expm1(0.5 * np.log(cells["ss"] / cells["p"]).mean()))
        g_ens_vs_p = -100.0 * float(np.expm1(0.5 * np.log(cells["ens"] / cells["p"]).mean()))
        var_share = 100.0 * float(((cells["ss"] - cells["ens"]) / cells["ss"]).mean())
        rows.append(
            {
                "panel": "transfer_compact_12markets",
                "model": mod,
                "asset": "all_12_geom",
                "horizon": 0,
                "origins": int(len(per_o)),
                "n_seeds": 3,
                "single_seed_rmse": float("nan"),
                "ensemble_rmse": float("nan"),
                "persistence_rmse": float("nan"),
                "ensemble_gain_over_single_seed_pct": g_ens_vs_ss,
                "single_seed_gain_vs_persist_pct": g_ss_vs_p,
                "ensemble_gain_vs_persist_pct": g_ens_vs_p,
                "seed_var_share_of_mse_pct": var_share,
            }
        )

    # 4. 12-Market Transfer Wide Recurrent (geometric aggregate over 108 cells)
    tr_wide = pd.read_csv(root / "breadth" / "wide" / "results" / "forecasts.csv.gz", parse_dates=["date"])
    for mod in ("slff", "direct"):
        g = tr_wide[["asset", "fold", "horizon", "date", "seed", "actual", mod]].copy()
        g["sq"] = (g[mod] - g["actual"]) ** 2
        g["p_sq"] = g["actual"] ** 2
        per_o = g.groupby(["asset", "fold", "horizon", "date"], as_index=False).agg(
            ss=("sq", "mean"), ens_pred=(mod, "mean"), actual=("actual", "first"), p=("p_sq", "mean")
        )
        per_o["ens"] = (per_o["ens_pred"] - per_o["actual"]) ** 2
        cells = per_o.groupby(["asset", "fold", "horizon"], as_index=False)[["ss", "ens", "p"]].mean()
        g_ens_vs_ss = -100.0 * float(np.expm1(0.5 * np.log(cells["ens"] / cells["ss"]).mean()))
        g_ss_vs_p = -100.0 * float(np.expm1(0.5 * np.log(cells["ss"] / cells["p"]).mean()))
        g_ens_vs_p = -100.0 * float(np.expm1(0.5 * np.log(cells["ens"] / cells["p"]).mean()))
        var_share = 100.0 * float(((cells["ss"] - cells["ens"]) / cells["ss"]).mean())
        rows.append(
            {
                "panel": "transfer_wide_12markets",
                "model": mod,
                "asset": "all_12_geom",
                "horizon": 0,
                "origins": int(len(per_o)),
                "n_seeds": 3,
                "single_seed_rmse": float("nan"),
                "ensemble_rmse": float("nan"),
                "persistence_rmse": float("nan"),
                "ensemble_gain_over_single_seed_pct": g_ens_vs_ss,
                "single_seed_gain_vs_persist_pct": g_ss_vs_p,
                "ensemble_gain_vs_persist_pct": g_ens_vs_p,
                "seed_var_share_of_mse_pct": var_share,
            }
        )

    return pd.DataFrame(rows)


def run_all_econometrics(
    root: Path,
    out_dir: Path,
    draws: int = 4999,
) -> dict[str, Path]:
    """Run the full econometric suite and save CSV/JSON outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    core = run_core_econometrics(root, draws=draws)
    prot_mcs, prot_cw = run_protected_2026_mcs_and_cw(root, draws=draws)
    ens_df = run_seed_ensemble_decomposition(root)

    paths = {
        "clark_west": out_dir / "econometrics_clark_west.csv",
        "hln_dm": out_dir / "econometrics_hln_dm.csv",
        "mcs_core": out_dir / "econometrics_mcs_core.csv",
        "mcs_protected_2026": out_dir / "econometrics_mcs_protected_2026.csv",
        "cw_protected_2026": out_dir / "econometrics_cw_protected_2026.csv",
        "pesaran_timmermann": out_dir / "econometrics_pesaran_timmermann.csv",
        "seed_ensemble": out_dir / "econometrics_seed_ensemble.csv",
        "summary_json": out_dir / "econometrics_summary.json",
    }

    core["clark_west"].to_csv(paths["clark_west"], index=False)
    core["hln_dm"].to_csv(paths["hln_dm"], index=False)
    core["mcs_core"].to_csv(paths["mcs_core"], index=False)
    prot_mcs.to_csv(paths["mcs_protected_2026"], index=False)
    prot_cw.to_csv(paths["cw_protected_2026"], index=False)
    core["pesaran_timmermann"].to_csv(paths["pesaran_timmermann"], index=False)
    ens_df.to_csv(paths["seed_ensemble"], index=False)

    # Compact machine-readable summary
    mcs_hist = core["mcs_core"].query("panel == 'core_historical'")
    mcs_hist_90 = mcs_hist.groupby("model")["in_mcs_90"].sum().to_dict()
    mcs_hist_95 = mcs_hist.groupby("model")["in_mcs_95"].sum().to_dict()
    cw_hist_slff = core["clark_west"].query(
        "panel == 'core_historical' and nested_model == 'persistence' and larger_model == 'slff'"
    )
    hln_hist_dir = core["hln_dm"].query("panel == 'core_historical' and comparator == 'direct_sparse'")
    hln_later_dir = core["hln_dm"].query("panel == 'core_later_2026' and comparator == 'direct_sparse'")
    summary = {
        "bootstrap_draws": draws,
        "core_historical_mcs90_counts_of_9": {k: int(v) for k, v in mcs_hist_90.items()},
        "core_historical_mcs95_counts_of_9": {k: int(v) for k, v in mcs_hist_95.items()},
        "core_historical_cw_slff_vs_persist_sig_holm_05": int((cw_hist_slff["p_cw_holm_h"] < 0.05).sum()),
        "core_historical_hln_slff_vs_direct_sig_holm_05": int((hln_hist_dir["p_hln_holm_h"] < 0.05).sum()),
        "core_later_gold5_hln_p_two_sided_h": float(
            hln_later_dir.query("asset == 'gold' and horizon == 5")["p_hln_two_sided_h"].iloc[0]
        ),
        "core_later_gold5_hln_p_holm_h": float(
            hln_later_dir.query("asset == 'gold' and horizon == 5")["p_hln_holm_h"].iloc[0]
        ),
        "core_later_gold5_hln_p_holm_bw20": float(
            hln_later_dir.query("asset == 'gold' and horizon == 5")["p_hln_holm_bw20"].iloc[0]
        ),
        "protected_2026_all_mcs90_models": prot_mcs.query("horizon == 'all' and in_mcs_90")["model"].tolist(),
        "protected_2026_all_mcs95_models": prot_mcs.query("horizon == 'all' and in_mcs_95")["model"].tolist(),
        "seed_ensemble_flips_core_hist_slff_vs_persist": int(
            (ens_df.query("panel == 'core_historical' and model == 'slff'")["ensemble_gain_vs_persist_pct"] > 0).sum()
        ),
    }
    paths["summary_json"].write_text(json.dumps(summary, indent=2) + "\n")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("replication"))
    parser.add_argument("--out", type=Path, default=Path("replication/studies/audit_upgrades"))
    parser.add_argument("--draws", type=int, default=4999)
    args = parser.parse_args()
    paths = run_all_econometrics(args.root.resolve(), args.out.resolve(), draws=args.draws)
    print(json.dumps(json.loads(paths["summary_json"].read_text()), indent=2))


if __name__ == "__main__":
    main()
