"""Tests for slff.ridge_audit: exact archival reproduction and expanded penalty validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from slff.ridge_audit import (
    EXPANDED_PENALTIES,
    ORIG_PENALTIES,
    audit_core_ridge,
    build_core_dataset,
    fit_core_ridge,
    load_panel,
    split_masks,
    standardize_np,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPL_ROOT = REPO_ROOT / "replication"
AUDIT_DIR = REPL_ROOT / "studies" / "audit_upgrades"


def test_core_ridge_reproduces_archive_and_expanded_improves_validation() -> None:
    prices = load_panel(REPL_ROOT / "data" / "prices.csv")
    aux = load_panel(REPL_ROOT / "data" / "aux_asof.csv")
    data = build_core_dataset(prices, aux, "copper", window=60, horizons=(1, 5, 22), vol_window=20)
    tr, val, test = split_masks(data, 2025, train_years=6)
    x, _ = standardize_np(data["x"], tr)
    _, info_orig = fit_core_ridge(x, data["ys"], tr, val, test, 5, ORIG_PENALTIES)
    _, info_exp = fit_core_ridge(x, data["ys"], tr, val, test, 5, EXPANDED_PENALTIES)
    assert info_exp["val_normalized_mse"] <= info_orig["val_normalized_mse"] + 1e-12


def test_ridge_audit_persisted_results_and_reproduction() -> None:
    summary = json.loads((AUDIT_DIR / "ridge_audit_summary.json").read_text())
    assert summary["core_max_repro_diff"] < 1e-10
    assert summary["external_max_repro_diff"] < 1e-10
    assert summary["core_orig_upper_hits"] == 20
    assert summary["core_orig_total"] == 21
    assert summary["external_orig_upper_hits"] == 125
    assert summary["external_orig_total"] == 252
    assert summary["core_slff_wins_vs_ridge_orig_of_9"] == 4
    assert summary["core_slff_wins_vs_ridge_expanded_of_9"] == 0

    metrics = pd.read_csv(AUDIT_DIR / "ridge_audit_core_metrics.csv")
    assert len(metrics) == 9
    assert (metrics["ridge_expanded_vs_orig_pct"] > 0.0).all()
    assert (metrics["slff_vs_ridge_expanded_pct"] < 0.0).all()
