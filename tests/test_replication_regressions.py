"""Regression tests for patched bugs in replication/ scripts."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_evaluate_split_blocks_pandas3_cow_regression() -> None:
    """Regression test: split_blocks must not raise ValueError on read-only pandas 3.0 arrays."""
    ev = _load_module("repl_evaluate", REPO_ROOT / "replication" / "src" / "evaluate.py")
    dates = pd.date_range("2021-01-04", periods=10, freq="B")
    folds = np.array([2021] * 5 + [2023] * 5)
    positions = np.arange(10)
    segments = ev.split_blocks(dates, folds, positions)
    assert len(segments) == 2
    np.testing.assert_array_equal(segments[0], np.arange(5))
    np.testing.assert_array_equal(segments[1], np.arange(5, 10))
