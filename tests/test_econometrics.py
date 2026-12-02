"""Unit and artifact tests for slff.econometrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from slff.econometrics import (
    clark_west_test,
    contiguous_segments,
    hln_dm_test,
    holm_adjust,
    model_confidence_set,
    pesaran_timmermann_test,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = REPO_ROOT / "replication" / "studies" / "audit_upgrades"


def test_holm_adjust_monotonic_and_bounded() -> None:
    raw = np.array([0.04, 0.01, 0.20, np.nan])
    adj = holm_adjust(raw)
    np.testing.assert_allclose(adj[:3], [0.08, 0.03, 0.20])
    assert np.isnan(adj[3])


def test_clark_west_detects_signal_and_is_null_on_noise() -> None:
    rng = np.random.default_rng(42)
    n = 2000
    x = rng.standard_normal(n)
    y_sig = 0.25 * x + rng.standard_normal(n)
    res_sig = clark_west_test(y_sig, np.zeros(n), 0.25 * x, horizon=1)
    assert res_sig["cw_stat"] > 5.0
    assert res_sig["p_one_sided"] < 1e-6

    y_null = rng.standard_normal(n)
    f_noise = 0.05 * rng.standard_normal(n)
    res_null = clark_west_test(y_null, np.zeros(n), f_noise, horizon=1)
    assert res_null["p_one_sided"] > 0.05


def test_hln_dm_symmetry_and_factor() -> None:
    rng = np.random.default_rng(7)
    n = 152
    a = rng.chisquare(df=2, size=n) + 0.5
    b = rng.chisquare(df=2, size=n)
    r_ab = hln_dm_test(a, b, horizon=5)
    r_ba = hln_dm_test(b, a, horizon=5)
    assert np.isclose(r_ab["hln_stat"], -r_ba["hln_stat"])
    expected_factor = np.sqrt((n + 1 - 2 * 5 + 5 * 4 / n) / n)
    assert np.isclose(r_ab["hln_factor"], expected_factor)


def test_model_confidence_set_identifies_best_and_eliminates_worst() -> None:
    rng = np.random.default_rng(123)
    n = 400
    base = rng.exponential(scale=1.0, size=n)
    losses = np.column_stack(
        [
            base,
            base + 0.005 * rng.standard_normal(n),
            base + 0.8 + 0.1 * rng.standard_normal(n),
        ]
    )
    mcs = model_confidence_set(losses, ["best", "tied", "bad"], block_len=10, draws=499, seed=1)
    row_bad = mcs[mcs["model"] == "bad"].iloc[0]
    row_best = mcs[mcs["model"] == "best"].iloc[0]
    assert not row_bad["in_mcs_95"]
    assert row_best["in_mcs_90"]


def test_pesaran_timmermann_perfect_and_persistence() -> None:
    rng = np.random.default_rng(99)
    y = rng.standard_normal(500)
    res_perf = pesaran_timmermann_test(y, y)
    assert np.isclose(res_perf["da_pct"], 100.0)
    assert np.isclose(res_perf["mcc"], 1.0)
    assert res_perf["pt_p_one_sided"] < 1e-10

    res_pers = pesaran_timmermann_test(y, np.zeros_like(y))
    assert res_pers["coverage"] == 0.0
    assert np.isnan(res_pers["da_pct"])
    assert np.isnan(res_pers["mcc"])


def test_contiguous_segments_handles_folds_and_gaps() -> None:
    dates = list(pd.date_range("2020-01-01", periods=4, freq="D")) + list(pd.date_range("2020-02-01", periods=3, freq="D"))
    segs = contiguous_segments(dates, folds=[2020] * 7)
    assert len(segs) == 2
    assert len(segs[0]) == 4 and len(segs[1]) == 3


def test_econometrics_persisted_outputs_consistent() -> None:
    summary = json.loads((AUDIT_DIR / "econometrics_summary.json").read_text())
    assert summary["core_historical_mcs90_counts_of_9"]["persistence"] == 9
    assert summary["core_historical_cw_slff_vs_persist_sig_holm_05"] == 0
    assert summary["seed_ensemble_flips_core_hist_slff_vs_persist"] == 0

    ens = pd.read_csv(AUDIT_DIR / "econometrics_seed_ensemble.csv")
    assert (ens["seed_var_share_of_mse_pct"] >= -1e-9).all()
    assert (ens["ensemble_gain_over_single_seed_pct"] >= -1e-9).all()
